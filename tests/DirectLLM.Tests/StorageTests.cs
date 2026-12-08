using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The host RAM / SSD tiers of the routed experts: the arena's slot bookkeeping, the unbuffered reader
/// (alignment, merging, splitting, against a temp file of known content), the expert store on real Qwen3-30B-A3B
/// experts (bytes equal to the mmap, CPU MoE parity, prefetch), and the planner's RAM / SSD tiers.</summary>
public class StorageTests(ITestOutputHelper output)
{
    // ------------------------------------------------------------------ arena

    [Fact]
    public unsafe void ArenaEvictsLeastRecentlyUsedUnpinned()
    {
        using var a = new HostExpertArena(3, 1000, 10);
        Assert.Equal(1024, a.SlotBytes); // 64-byte aligned stride
        int[] s = new int[3];
        for (int k = 0; k < 3; k++)
        {
            s[k] = a.Reserve(k, stamp: 1);
            a.Slot(s[k])[0] = (byte)k; // the slot memory is usable
            a.Publish(s[k]);
            a.Unpin(s[k]);
        }
        Assert.Equal(3, a.Used);
        // LRU order: 0, 1, 2 (oldest first). Using 0 again makes 1 the victim.
        Assert.Equal(new[] { s[0], s[1], s[2] }, a.LruOrder());
        Assert.True(a.TryPin(0, 2, out int slot0, out bool ready0));
        Assert.True(ready0);
        a.Unpin(slot0);
        Assert.Equal(new[] { s[1], s[2], s[0] }, a.LruOrder());
        // A pinned entry is not an eviction candidate.
        Assert.True(a.TryPin(1, 2, out int slot1, out _));
        int s3 = a.Reserve(3, 3);
        Assert.Equal(s[2], s3); // 1 is pinned, 2 is the least recently used unpinned
        Assert.Equal(-1, a.Find(2));
        Assert.Equal(1, a.Evictions);
        a.Publish(s3);
        // Everything pinned: no slot.
        Assert.True(a.TryPin(0, 3, out _, out _));
        Assert.Equal(-1, a.Reserve(4, 3));
        a.Unpin(slot1);
        Assert.Equal(slot1, a.Reserve(4, 3));
    }

    [Fact]
    public void ArenaPublishesOnlyCompleteSlots()
    {
        using var a = new HostExpertArena(2, 64, 4);
        int s = a.Reserve(1, 1);
        // Loading: mapped (nobody starts a second read) but not ready, and not evictable.
        Assert.True(a.TryPin(1, 1, out int same, out bool ready));
        Assert.Equal(s, same);
        Assert.False(ready);
        Assert.Empty(a.LruOrder());
        a.Publish(s);
        Assert.True(a.IsReady(s));
        Assert.Equal(2, a.PinCount(s));
        a.Unpin(s);
        a.Unpin(s);
        Assert.Equal(new[] { s }, a.LruOrder());
        Assert.Throws<InvalidOperationException>(() => a.Unpin(s));
        Assert.Throws<InvalidOperationException>(() => a.Reserve(1, 1)); // already cached
        // A failed fill: aborted, unless someone pinned it meanwhile (that pinner re-reads it).
        int t = a.Reserve(2, 1, advisory: true);
        Assert.Equal(0, a.PinCount(t));
        Assert.True(a.TryPin(2, 1, out _, out bool r2));
        Assert.False(r2);
        Assert.False(a.Abort(t));
        Assert.Equal(t, a.Find(2));
        a.Publish(t);
        a.Unpin(t);
        int u = a.Reserve(3, 5); // evicts the LRU tail
        Assert.True(a.Abort(u, force: true));
        Assert.Equal(-1, a.Find(3));
    }

    [Fact]
    public void AdvisoryReservationsNeverEvictRecentEntries()
    {
        using var a = new HostExpertArena(2, 64, 8);
        foreach (int k in new[] { 0, 1 })
        {
            int s = a.Reserve(k, stamp: 5);
            a.Publish(s);
            a.Unpin(s);
        }
        // Both used at step 5: a prefetch protecting steps >= 5 gets nothing; protecting >= 6 may evict.
        Assert.Equal(-1, a.Reserve(2, 6, advisory: true, protectFrom: 5));
        Assert.Equal(-1, a.Find(2));
        int p = a.Reserve(2, 6, advisory: true, protectFrom: 6);
        Assert.True(p >= 0);
        Assert.Equal(-1, a.Find(0)); // the older one
        // Demand reservations always take the tail.
        a.Publish(p);
        Assert.True(a.Reserve(3, 6) >= 0);
    }

    [Fact]
    public void ScanEntriesAreEvictedFirst()
    {
        using var a = new HostExpertArena(3, 64, 8);
        int keep = a.Reserve(0, 1);
        a.Publish(keep);
        a.Unpin(keep);
        int scan = a.Reserve(1, 2, scan: true);
        a.Publish(scan);
        a.Unpin(scan);
        Assert.Equal(scan, a.LruOrder()[0]);
    }

    // ------------------------------------------------------------------ reader

    [Fact]
    public void PlanAlignsMergesAndSplits()
    {
        const int align = 4096, max = 64 << 10;
        FileExtent[] extents =
        [
            new(10_000, 5_000, 0),          // [8192, 16384)
            new(15_000, 1_000, 100_000),    // overlaps the previous aligned range: merged
            new(16_384, 100, 200_000),      // touches it: merged
            new(200_000, 3_000, 300_000),   // far: own read
            new(300_001, 150_000, 400_000), // larger than one read: split
            new(420_000, 10, 50_000),       // inside the split extent, after its first piece
        ];
        (FileReadOp[] ops, FileExtent[] pieces) = ExpertFileReader.Plan(extents, align, max);
        foreach (FileReadOp op in ops)
        {
            Assert.Equal(0, op.Offset % align);
            Assert.Equal(0, op.Length % align);
            Assert.True(op.Length <= max);
            for (int p = op.FirstPiece; p < op.FirstPiece + op.PieceCount; p++)
            {
                Assert.True(pieces[p].Offset >= op.Offset && pieces[p].Offset + pieces[p].Length <= op.Offset + op.Length);
            }
        }
        Assert.Equal(3, ops[0].PieceCount);
        Assert.Equal(200_000 / align * align, ops[1].Offset);
        Assert.Equal(150_000, pieces.Where(p => p.Destination >= 400_000).Sum(p => p.Length));
        Assert.True(ops.Length >= 5); // 1 + 1 + at least 3 for the split extent
        // Pieces of the split extent land back to back.
        FileExtent[] split = pieces.Where(p => p.Destination >= 400_000).ToArray();
        for (int i = 1; i < split.Length; i++)
        {
            Assert.Equal(split[i - 1].Offset + split[i - 1].Length, split[i].Offset);
            Assert.Equal(split[i - 1].Destination + (nint)split[i - 1].Length, split[i].Destination);
        }
    }

    private static byte Pattern(long i) => (byte)((i * 2654435761L) >> 13);

    private static string PatternFile(long length)
    {
        string path = Path.Combine(Path.GetTempPath(), $"dllm-reader-{Guid.NewGuid():N}.bin");
        var data = new byte[length];
        for (long i = 0; i < length; i++)
        {
            data[i] = Pattern(i);
        }
        File.WriteAllBytes(path, data);
        return path;
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public unsafe void ReaderReturnsTheRequestedBytes(bool unbuffered)
    {
        const long length = (5 << 20) + 1234; // not a multiple of the sector size
        string path = PatternFile(length);
        try
        {
            using var reader = new ExpertFileReader(path, queueDepth: 4, maxReadBytes: 1 << 20, unbuffered);
            output.WriteLine($"unbuffered requested {unbuffered}, used {reader.Unbuffered}");
            var rng = new Random(5);
            (long Offset, long Length)[] want =
            [
                (0, 1), (1, 4095), (4095, 2), (777_777, 300_000), (1_077_777, 12_345), // adjacent: merged
                (2_000_003, 2_500_000), // several reads
                (length - 3000, 3000), // ends at the unaligned end of the file
                ..Enumerable.Range(0, 20).Select(_ => ((long)rng.Next(0, (int)length - 70_000), (long)rng.Next(1, 70_000))),
            ];
            long total = want.Sum(w => w.Length);
            byte* buffer = (byte*)NativeMemory.Alloc((nuint)total);
            try
            {
                var extents = new List<FileExtent>();
                long at = 0;
                foreach ((long o, long n) in want)
                {
                    extents.Add(new FileExtent(o, n, (nint)(buffer + at)));
                    at += n;
                }
                ReadGroup g = reader.Submit(extents.ToArray());
                g.Wait();
                g.ThrowIfFailed();
                Assert.True(g.ReadCount < extents.Count + 3, $"{g.ReadCount} reads for {extents.Count} extents");
                at = 0;
                foreach ((long o, long n) in want)
                {
                    for (long i = 0; i < n; i++)
                    {
                        if (buffer[at + i] != Pattern(o + i))
                        {
                            Assert.Fail($"extent ({o}, {n}): byte {i} differs");
                        }
                    }
                    at += n;
                }
                Assert.InRange(reader.BytesRead, 1, g.ReadBytes); // the last read stops at the end of the file
                // Adjacent extents (gate | up | down style) become one read.
                ReadGroup merged = reader.Submit([new(8192, 1000, (nint)buffer), new(9192, 1000, (nint)(buffer + 1000)),
                    new(10192, 1000, (nint)(buffer + 2000))]);
                merged.Wait();
                merged.ThrowIfFailed();
                Assert.Equal(1, merged.ReadCount);
                Assert.Equal(Pattern(9192), buffer[1000]);
                Assert.Throws<ArgumentOutOfRangeException>(() => reader.Submit([new(length - 10, 11, (nint)buffer)]));
            }
            finally
            {
                NativeMemory.Free(buffer);
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void AdvisoryGroupsCompleteAndRunCallbacks()
    {
        string path = PatternFile(1 << 20);
        try
        {
            using var reader = new ExpertFileReader(path, queueDepth: 2);
            var buf = new byte[64 * 1024];
            var handle = GCHandle.Alloc(buf, GCHandleType.Pinned);
            try
            {
                int called = 0;
                ReadGroup g = reader.Submit([new FileExtent(100, buf.Length, handle.AddrOfPinnedObject())], advisory: true,
                    onComplete: _ => Interlocked.Increment(ref called));
                g.Wait();
                Assert.Equal(1, called); // runs before waiters wake
                Assert.Equal(Pattern(100), buf[0]);
            }
            finally
            {
                handle.Free();
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    // ------------------------------------------------------------------ store on real experts

    private static ExpertStore Store(GgufFile f, ModelConfig c, int slots = 0, PrefetchMode prefetch = PrefetchMode.Off,
        CpuBackend? cpu = null) =>
        new(f, c, new ExpertStoreOptions { Slots = slots > 0 ? slots : ExpertStore.MinSlots(c), Prefetch = prefetch }, cpu: cpu);

    [SkippableFact]
    public unsafe void ArenaBytesEqualMmapBytes()
    {
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_30B_A3B);
        ModelConfig c = ModelConfig.FromGguf(f);
        using ExpertStore store = Store(f, c);
        output.WriteLine($"reader unbuffered: {store.Reader.Unbuffered}");
        foreach (int layer in new[] { 0, 1, c.LayerCount - 1 })
        {
            var mmap = new MmapExpertWeights(f, layer, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
            ArenaExpertWeights arena = store.ForLayer(layer);
            int[] experts = [0, 1, 2, 63, c.ExpertCount - 1]; // 0-2 adjacent in the file: merged reads
            arena.Acquire(experts);
            try
            {
                foreach (int e in experts)
                {
                    ExpertWeights a = arena.Get(e), m = mmap.Get(e);
                    Assert.Equal(m.Gate.Type, a.Gate.Type);
                    Assert.Equal(m.Down.Type, a.Down.Type);
                    Assert.True(new ReadOnlySpan<byte>(a.Gate.Data, (int)a.Gate.ByteSize)
                        .SequenceEqual(new ReadOnlySpan<byte>(m.Gate.Data, (int)m.Gate.ByteSize)), $"{layer}/{e} gate");
                    Assert.True(new ReadOnlySpan<byte>(a.Up.Data, (int)a.Up.ByteSize)
                        .SequenceEqual(new ReadOnlySpan<byte>(m.Up.Data, (int)m.Up.ByteSize)), $"{layer}/{e} up");
                    Assert.True(new ReadOnlySpan<byte>(a.Down.Data, (int)a.Down.ByteSize)
                        .SequenceEqual(new ReadOnlySpan<byte>(m.Down.Data, (int)m.Down.ByteSize)), $"{layer}/{e} down");
                }
            }
            finally
            {
                arena.Release();
            }
            Assert.Throws<InvalidOperationException>(() => arena.Get(0));
        }
        ExpertStatsSnapshot s = store.Stats.Snapshot();
        output.WriteLine(s.ArenaSummary);
        Assert.Equal(15, s.ArenaMisses);
        // Again: all in RAM now.
        store.ForLayer(1).Acquire([2, 63]);
        store.ForLayer(1).Release();
        Assert.Equal(2, store.Stats.Snapshot().ArenaHits);
    }

    private static HiddenState RandomHidden(int n, int nEmbd, int seed)
    {
        var h = new HiddenState(n, nEmbd);
        h.Resize(n);
        var rng = new Random(seed);
        Span<float> s = h.Span;
        for (int i = 0; i < s.Length; i++)
        {
            s[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        return h;
    }

    [SkippableFact]
    public void CpuMoeFromArenaMatchesMmap()
    {
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_30B_A3B);
        ModelConfig c = ModelConfig.FromGguf(f);
        using var cpu = new CpuBackend(c, 8);
        // A small arena: the prefill batch evicts earlier experts, decode steps re-read some.
        using ExpertStore store = Store(f, c, ExpertStore.MinSlots(c) + 8, PrefetchMode.On, cpu);
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        foreach (int layer in new[] { 0, 1 })
        {
            using var mmapBlock = new CpuMoeBlock(cpu, f, layer);
            using var arenaBlock = new CpuMoeBlock(cpu, f, layer, store);
            foreach ((int n, int seed) in new[] { (1, 1), (40, 2), (1, 3), (1, 1) })
            {
                HiddenState a = RandomHidden(n, c.EmbeddingLength, 10 * layer + seed);
                HiddenState b = RandomHidden(n, c.EmbeddingLength, 10 * layer + seed);
                mmapBlock.Run(a, ctx);
                arenaBlock.Run(b, ctx);
                Assert.True(a.Span.SequenceEqual(b.Span), $"layer {layer}, n {n}: arena and mmap outputs differ");
            }
        }
        store.WaitForPrefetches();
        ExpertStatsSnapshot s = store.Stats.Snapshot();
        output.WriteLine(s.ToString());
        Assert.True(s.ArenaMisses > 0 && s.ArenaHits > 0);
        Assert.True(s.Prefetched > 0, "decode of layer 0 prefetches layer 1"); // prefetch forced on
        Assert.True(s.SsdBytes >= s.ArenaMisses * 3_000_000L);
        Assert.Equal(0, store.Arena.LruOrder().Length - store.Arena.Used); // nothing left pinned or loading
    }

    [SkippableFact]
    public void PrefetchedExpertsAreHits()
    {
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_30B_A3B);
        ModelConfig c = ModelConfig.FromGguf(f);
        using ExpertStore store = Store(f, c, prefetch: PrefetchMode.On);
        store.BeginStep(1);
        Assert.Equal(3, store.Prefetch(5, [7, 8, 9]));
        Assert.Equal(0, store.Prefetch(5, [7])); // already loading
        // Demand right away: waits for the reads in flight instead of reading again.
        ArenaExpertWeights w = store.ForLayer(5);
        w.Acquire([7, 8, 9, 10]);
        w.Release();
        ExpertStatsSnapshot s = store.Stats.Snapshot();
        Assert.Equal(3, s.PrefetchUsed);
        Assert.Equal(3, s.ArenaHits);
        Assert.Equal(1, s.ArenaMisses);
        // A prefetch never evicts what this or the previous step used: a full arena of recent entries refuses it.
        int slots = store.Arena.Slots;
        int key = 0;
        for (int layer = 10; key < slots && layer < c.LayerCount; layer++)
        {
            ArenaExpertWeights lw = store.ForLayer(layer);
            int[] batch = Enumerable.Range(0, Math.Min(c.ExpertCount, slots - key)).ToArray();
            lw.Acquire(batch);
            lw.Release();
            key += batch.Length;
        }
        Assert.Equal(slots, store.Arena.Used);
        Assert.Equal(0, store.Prefetch(5, [100, 101]));
        store.BeginStep(1);
        store.BeginStep(1);
        Assert.Equal(2, store.Prefetch(5, [100, 101])); // old enough now
        store.WaitForPrefetches();
    }

    // ------------------------------------------------------------------ GPU with the arena

    // GPU parity lives in StorageGpuTests (the "gpu" collection).

    // ------------------------------------------------------------------ planner

    private static HardwareInfo Machine(double vramGiB, double ramGiB) => new()
    {
        Adapter = "test",
        GpuAvailable = vramGiB > 0,
        VramBudget = (ulong)(vramGiB * (1L << 30)),
        RamAvailable = (ulong)(ramGiB * (1L << 30)),
        Cost = MoeFixTests.Measured with { SsdRandomBandwidth = 0.5e9, SsdSequentialBandwidth = 0.5e9, SsdVolume = "D:\\" },
    };

    private static readonly PlanOptions Ctx4K = new() { ContextSize = 4096, MaxBatch = 256 };

    [Fact]
    public void PlannerKeepsMmapWhenExpertsFitInRam()
    {
        ModelInventory inv = MoeFixTests.Moe30B(); // 48 x 128 x 3 MiB = 18 GiB of experts
        PlacementPlan p = PlacementSolver.Solve(inv, Machine(4, 32), Ctx4K);
        Assert.Equal(ExpertSource.Mmap, p.ExpertSource);
        Assert.Equal(0UL, p.SsdReadPerToken);
        Assert.Equal(1.0, p.EstimatedRamHitRate);
        // Resident experts: nothing for the host tiers.
        PlacementPlan big = PlacementSolver.Solve(inv, Machine(40, 2), Ctx4K);
        Assert.Equal(ExpertMode.Resident, big.ExpertMode);
        Assert.Equal(ExpertSource.Mmap, big.ExpertSource);
        Assert.Equal(0UL, big.HostExpertBytes);
    }

    [Fact]
    public void PlannerUsesAnArenaForSmallRam()
    {
        ModelInventory inv = MoeFixTests.Moe30B();
        // 16 GiB free: 18 GiB of experts do not fit comfortably -> arena of free - reserve.
        PlacementPlan auto = PlacementSolver.Solve(inv, Machine(4, 16), Ctx4K);
        Assert.Equal(ExpertSource.Arena, auto.ExpertSource);
        Assert.InRange(auto.ArenaBytes, 10UL << 30, 12UL << 30);
        Assert.True(auto.SsdReadPerToken > 0);
        Assert.Contains("RAM arena", auto.Describe());
        Assert.Contains("SSD", auto.Describe());

        // An explicit budget on a big machine: the arena, sized by it; smaller budgets read more from the SSD and are
        // slower.
        PlacementPlan b8 = PlacementSolver.Solve(inv, Machine(4, 32), Ctx4K with { RamBudget = 8L << 30 });
        PlacementPlan b4 = PlacementSolver.Solve(inv, Machine(4, 32), Ctx4K with { RamBudget = 4L << 30 });
        Assert.Equal(ExpertSource.Arena, b4.ExpertSource);
        Assert.Equal((int)((4L << 30) / (long)b4.ArenaSlotBytes), b4.ArenaSlots);
        Assert.True(b4.SsdReadPerToken > b8.SsdReadPerToken);
        Assert.True(b4.EstimatedRamHitRate < b8.EstimatedRamHitRate);
        Assert.True(b4.EstimatedTokensPerSecond < b8.EstimatedTokensPerSecond);
        // The estimate pays for the SSD reads at the calibrated random rate.
        double ssdSeconds = b4.SsdReadPerToken / b4.CostModel.SsdRandomBandwidth;
        Assert.True(1 / b4.EstimatedTokensPerSecond > ssdSeconds);

        // Below the minimum: raised, with a note.
        PlacementPlan tiny = PlacementSolver.Solve(inv, Machine(4, 32), Ctx4K with { RamBudget = 64L << 20 });
        Assert.Equal(ExpertStore.MinSlots(inv.Config), tiny.ArenaSlots);
        Assert.NotEmpty(tiny.Notes);

        // Forced mmap ignores the budget.
        PlacementPlan mmap = PlacementSolver.Solve(inv, Machine(4, 32),
            Ctx4K with { RamBudget = 4L << 30, ExpertSource = ExpertSource.Mmap });
        Assert.Equal(ExpertSource.Mmap, mmap.ExpertSource);

        // CPU only (no GPU): every expert on the host.
        PlacementPlan cpu = PlacementSolver.Solve(inv, Machine(0, 32), Ctx4K with { RamBudget = 4L << 30 });
        Assert.Equal(0, cpu.GpuLayers);
        Assert.Equal(ExpertSource.Arena, cpu.ExpertSource);
        Assert.True(cpu.SsdReadPerToken > b4.SsdReadPerToken); // no VRAM tier in front of it
    }

    [Fact]
    public void TierMissRatesAreConsistent()
    {
        (double host, double ssd) = PlacementSolver.TierMissRates(0.4, 0.05, 1);
        Assert.Equal(0.6, host, 6);
        Assert.Equal(0, ssd);
        (host, ssd) = PlacementSolver.TierMissRates(0.4, 0.05, 0.2);
        Assert.InRange(ssd, 0.001, host);
        (_, double ssdMore) = PlacementSolver.TierMissRates(0.4, 0.05, 0.4);
        Assert.True(ssdMore < ssd);
        (_, double noVram) = PlacementSolver.TierMissRates(0, 0, 0.2);
        Assert.True(noVram > ssd);
    }

    [Fact]
    public void SsdCalibrationAppliesToItsVolumeOnly()
    {
        CostModel m = CostModel.Default with { SsdRandomBandwidth = 123e6, SsdVolume = "D:\\" };
        Assert.Equal(123e6, m.ForFile(@"d:\downloads\x.gguf").SsdRandomBandwidth);
        Assert.Equal(CostModel.Default.SsdRandomBandwidth, m.ForFile(@"c:\models\x.gguf").SsdRandomBandwidth);
    }

    [Fact]
    public void SizesParse()
    {
        Assert.Equal(4L << 30, ByteSize.Parse("4G"));
        Assert.Equal(512L << 20, ByteSize.Parse("512M"));
        Assert.Equal(3L << 29, ByteSize.Parse("1.5GiB"));
        Assert.Equal(2L << 30, ByteSize.Parse("2"));
        Assert.Equal(0, ByteSize.Parse(null));
        Assert.Throws<ArgumentException>(() => ByteSize.Parse("lots"));
    }
}

/// <summary>The GPU MoE block reading its misses and uploads from the host arena, against the CPU block.</summary>
[Collection("gpu")]
public class StorageGpuTests(GpuFixture fixture, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData(ExpertMissPolicy.Cpu, 16)]
    [InlineData(ExpertMissPolicy.Upload, 16)]
    [InlineData(ExpertMissPolicy.Upload, 64)]
    public void GpuMoeFromArenaMatchesCpu(ExpertMissPolicy policy, int slots)
    {
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_30B_A3B);
        ModelConfig c = ModelConfig.FromGguf(f);
        using var cpu = new CpuBackend(c, 8);
        using var gpu = new GpuBackend(device, c, 32, ownsDevice: false);
        using var store = new ExpertStore(f, c, new ExpertStoreOptions
        {
            Slots = ExpertStore.MinSlots(c) + 16,
            Prefetch = PrefetchMode.On,
        }, cpu: cpu);
        using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = slots,
            DecodeMissPolicy = policy,
            PrefillMissPolicy = policy,
        }, 4, store);
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        foreach (int layer in new[] { 0, 1, 3 })
        {
            using var gpuMoe = new GpuMoeBlock(gpu, shared, f, layer);
            using var cpuMoe = new CpuMoeBlock(cpu, f, layer);
            foreach ((int n, int seed) in new[] { (1, 1), (1, 1), (1, 2), (20, 3), (3, 4) })
            {
                HiddenState hc = Hidden(n, c.EmbeddingLength, 10 * layer + seed);
                HiddenState hg = Hidden(n, c.EmbeddingLength, 10 * layer + seed);
                float[] x0 = hc.Span.ToArray();
                cpuMoe.Run(hc, ctx);
                gpuMoe.Run(hg, ctx);
                float[] dc = hc.Span.ToArray(), dg = hg.Span.ToArray();
                for (int i = 0; i < x0.Length; i++)
                {
                    dc[i] -= x0[i];
                    dg[i] -= x0[i];
                }
                double err = QuantRandom.RmsRelError(dg, dc);
                output.WriteLine($"{policy} slots {slots}, layer {layer}, n {n}: rel err {err:E2}");
                Assert.True(err < 3e-2, $"layer {layer}, n {n}: rel err {err}");
            }
        }
        shared.CommitUploads(wait: true);
        gpu.Device.Flush("test");
        store.WaitForPrefetches();
        ExpertStatsSnapshot s = shared.Stats.Snapshot();
        output.WriteLine(s.ToString());
        Assert.True(s.ArenaEnabled && s.ArenaMisses > 0);
        Assert.Equal(store.Arena.Used, store.Arena.LruOrder().Length); // no pins leaked (incl. background uploads)
    }

    private static HiddenState Hidden(int n, int nEmbd, int seed)
    {
        var h = new HiddenState(n, nEmbd);
        h.Resize(n);
        var rng = new Random(seed);
        Span<float> s = h.Span;
        for (int i = 0; i < s.Length; i++)
        {
            s[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        return h;
    }
}
