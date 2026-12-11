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
/// (alignment, merging, splitting, against a temp file of known content), the expert store on the experts of the
/// generated <see cref="SyntheticModels.Qwen3Moe"/> (bytes equal to the mmap, CPU MoE parity, prefetch) and its failure
/// paths. The planner's side of the tiers is in PlannerTests, the SSD calibration in CalibrationTests.</summary>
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
    public unsafe void ArenaShrinksFromTheHighEndAndGrowsBack()
    {
        // 8 slots of 3 KiB: slot ends are not page aligned, so the last live slot's page must stay committed.
        using var a = new HostExpertArena(8, 3072, 16);
        for (int k = 0; k < 6; k++)
        {
            int s = a.Reserve(k, stamp: 1);
            Assert.Equal(k, s);
            a.Slot(s)[a.SlotBytes - 1] = (byte)(k + 1);
            a.Publish(s);
            a.Unpin(s);
        }
        Assert.True(a.TryPin(4, 2, out int pinned, out _)); // slot 4 pinned
        int loading = a.Reserve(6, 2, advisory: true); // slot 6 loading
        Assert.Equal(6, loading);
        // From the top: 7 (free) goes, 6 (loading) stops the walk.
        Assert.Equal(1, a.Shrink(4, floor: 2));
        Assert.Equal(7, a.LiveSlots);
        a.Publish(loading);
        // 6 (ready) and 5 (ready) go, 4 (pinned) stops it; their experts are forgotten.
        Assert.Equal(2, a.Shrink(4, floor: 2));
        Assert.Equal(5, a.LiveSlots);
        Assert.Equal(-1, a.Find(5));
        Assert.Equal(-1, a.Find(6));
        Assert.Equal(5 * a.SlotBytes, a.Bytes);
        Assert.Equal(4, a.Slot(3)[a.SlotBytes - 1]); // the live slots keep their data
        Assert.Equal(5, a.Slot(4)[a.SlotBytes - 1]);
        Assert.Throws<ArgumentOutOfRangeException>(() => a.Slot(5));
        a.Unpin(pinned);
        Assert.Equal(3, a.Shrink(10, floor: 2)); // the floor
        Assert.Equal(2, a.LiveSlots);
        Assert.Equal(2, a.Used);
        Assert.Equal(-1, a.Reserve(9, 3, advisory: true, protectFrom: 1)); // only recent entries left
        // Grow: the slots come back free and writable, handed out from the lowest.
        Assert.Equal(4, a.Grow(4));
        Assert.Equal(6, a.LiveSlots);
        Assert.Equal(2, a.Reserve(9, 3));
        a.Slot(5)[0] = 1;
        Assert.Equal(2, a.Grow(10));
        Assert.Equal(0, a.Grow(1)); // at the maximum
        Assert.Equal(8, a.LiveSlots);
        Assert.Equal(a.MaxBytes, a.Bytes);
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

    // ------------------------------------------------------------------ store on generated experts

    private static ExpertStore Store(GgufFile f, ModelConfig c, int slots = 0, PrefetchMode prefetch = PrefetchMode.Off,
        CpuBackend? cpu = null) =>
        new(f, c, new ExpertStoreOptions { Slots = slots > 0 ? slots : ExpertStore.MinSlots(c), Prefetch = prefetch }, cpu: cpu,
            routerInput: cpu is null ? null : ModelArchitectures.Of(c).CreateRouterInput(f, c));

    [Fact]
    public unsafe void ArenaBytesEqualMmapBytes()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using ExpertStore store = Store(f, c);
        output.WriteLine($"reader unbuffered: {store.Reader.Unbuffered}");
        foreach (int layer in new[] { 0, 1, c.LayerCount - 1 })
        {
            var mmap = new MmapExpertWeights(f, layer, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
            ArenaExpertWeights arena = store.ForLayer(layer);
            int[] experts = [0, 1, 2, c.ExpertCount / 2, c.ExpertCount - 1]; // 0-2 adjacent in the file: merged reads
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
        store.ForLayer(1).Acquire([2, c.ExpertCount / 2]);
        store.ForLayer(1).Release();
        Assert.Equal(2, store.Stats.Snapshot().ArenaHits);
    }

    [Fact]
    public void CpuMoeFromArenaMatchesMmap()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 8);
        // A small arena: the prefill batch evicts earlier experts, decode steps re-read some.
        using ExpertStore store = Store(f, c, ExpertStore.MinSlots(c) + 8, PrefetchMode.On, cpu);
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        foreach (int layer in new[] { 0, 1 })
        {
            using var mmapBlock = CpuPreNormBlock.Moe(cpu, f, layer);
            using var arenaBlock = CpuPreNormBlock.Moe(cpu, f, layer, store);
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
        long expertBytes = new MmapExpertWeights(f, 0, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount).Get(0).Bytes;
        Assert.True(s.SsdBytes >= s.ArenaMisses * expertBytes);
        Assert.Equal(0, store.Arena.LruOrder().Length - store.Arena.Used); // nothing left pinned or loading
    }

    [Fact]
    public void PrefetchedExpertsAreHits()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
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
        for (int layer = 0; key < slots && layer < c.LayerCount; layer++)
        {
            if (layer == 5)
            {
                continue;
            }
            ArenaExpertWeights lw = store.ForLayer(layer);
            int[] batch = Enumerable.Range(0, Math.Min(c.ExpertCount, slots - key)).ToArray();
            lw.Acquire(batch);
            lw.Release();
            key += batch.Length;
        }
        Assert.Equal(slots, store.Arena.Used);
        int[] uncached = [c.ExpertCount - 2, c.ExpertCount - 1];
        Assert.Equal(0, store.Prefetch(5, uncached));
        store.BeginStep(1);
        store.BeginStep(1);
        Assert.Equal(2, store.Prefetch(5, uncached)); // old enough now
        store.WaitForPrefetches();
    }

    // ------------------------------------------------------------------ failure paths (review test gaps)

    private static IOException Injected(string what = "injected read failure") => new(what);

    /// <summary>ERROR_INVALID_PARAMETER as RandomAccess reports it when a volume refuses an unbuffered read.</summary>
    private static IOException Refused() => new("injected: unbuffered read refused", unchecked((int)0x80070057));

    [Fact]
    public void PlanAndReaderRejectReadsSmallerThanThreeBlocks()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => ExpertFileReader.Plan([new(0, 100_000, 0)], 4096, 2 * 4096));
        (FileReadOp[] ops, _) = ExpertFileReader.Plan([new(5, 100_000, 0)], 4096, 3 * 4096); // terminates
        Assert.All(ops, o => Assert.True(o.Length <= 3 * 4096));
        string path = PatternFile(1 << 16);
        try
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => new ExpertFileReader(path, maxReadBytes: 8192));
            using var reader = new ExpertFileReader(path, maxReadBytes: 3 * 65536);
            output.WriteLine($"sector {reader.SectorSize}, alignment {reader.Alignment}, unbuffered {reader.Unbuffered}");
            Assert.True(reader.SectorSize >= 512 && (reader.SectorSize & (reader.SectorSize - 1)) == 0);
            Assert.True(reader.Alignment >= ExpertFileReader.DefaultAlignment && reader.Alignment % reader.SectorSize == 0);
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>Several lanes hit the "unbuffered refused" error at once: one switches to buffered reads, the others
    /// retry on the new handle instead of failing (review bug 1).</summary>
    [Fact]
    public unsafe void UnbufferedFallbackOnSeveralLanesAtOnce()
    {
        const long length = 8 << 20;
        string path = PatternFile(length);
        try
        {
            var logs = new List<string>();
            using var reader = new ExpertFileReader(path, queueDepth: 4, maxReadBytes: 1 << 20, log: s =>
            {
                lock (logs)
                {
                    logs.Add(s);
                }
            });
            Skip.IfNot(reader.Unbuffered, "the temp volume refuses unbuffered reads");
            using var barrier = new Barrier(4);
            int refused = 0;
            reader.ReadFault = (_, _, unbuffered, _) =>
            {
                if (!unbuffered)
                {
                    return null;
                }
                barrier.SignalAndWait(TimeSpan.FromSeconds(5)); // every lane is inside an unbuffered read
                Interlocked.Increment(ref refused);
                return Refused();
            };
            const int n = 4, size = 100_000;
            byte* buffer = (byte*)NativeMemory.Alloc(n * size);
            try
            {
                // Four far-apart extents: four separate reads, one per lane.
                var extents = Enumerable.Range(0, n)
                    .Select(i => new FileExtent(i * (2L << 20) + 17, size, (nint)(buffer + i * size))).ToArray();
                ReadGroup g = reader.Submit(extents);
                Assert.True(g.Wait(TimeSpan.FromSeconds(30)));
                g.ThrowIfFailed();
                Assert.Equal(4, refused);
                Assert.False(reader.Unbuffered);
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < size; j += 997)
                    {
                        Assert.Equal(Pattern(extents[i].Offset + j), buffer[i * size + j]);
                    }
                }
                Assert.Single(logs, s => s.Contains("buffered"));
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
    public unsafe void InjectedReadErrorsFailTheGroup()
    {
        string path = PatternFile(1 << 20);
        try
        {
            using var reader = new ExpertFileReader(path, queueDepth: 2);
            reader.ReadFault = (offset, _, _, _) => offset >= 512 << 10 ? Injected() : null;
            byte* buffer = (byte*)NativeMemory.Alloc(2 << 10);
            try
            {
                ReadGroup ok = reader.Submit([new(100, 1000, (nint)buffer)]);
                ok.Wait();
                ok.ThrowIfFailed();
                ReadGroup bad = reader.Submit([new(100, 1000, (nint)buffer), new(600 << 10, 1000, (nint)(buffer + 1000))]);
                bad.Wait();
                Assert.True(bad.Failed);
                Assert.Throws<IOException>(bad.ThrowIfFailed);
                Assert.Throws<IOException>(() => reader.Read([new(700 << 10, 10, (nint)buffer)]));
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

    /// <summary>Dispose with reads in flight (stuck until cancelled) and queued: queued groups fail at once, the
    /// stuck reads are cancelled after the grace period, and every group completes.</summary>
    [Fact]
    public unsafe void DisposeCancelsReadsInFlightAndFailsQueuedOnes()
    {
        string path = PatternFile(4 << 20);
        try
        {
            var reader = new ExpertFileReader(path, queueDepth: 2) { DisposeGrace = TimeSpan.FromMilliseconds(200) };
            int entered = 0;
            reader.ReadFault = (_, _, _, ct) =>
            {
                Interlocked.Increment(ref entered);
                ct.WaitHandle.WaitOne(); // a stuck disk, released only by the cancellation
                return new OperationCanceledException(ct);
            };
            byte* buffer = (byte*)NativeMemory.Alloc(64 << 10);
            try
            {
                var groups = Enumerable.Range(0, 6)
                    .Select(i => reader.Submit([new(i * (512L << 10), 4096, (nint)buffer)], advisory: i % 2 == 1)).ToList();
                WorkerThreads.WaitUntil(() => Volatile.Read(ref entered) == 2, "both lanes inside a read");
                // Dispose returns after the grace periods (its own Join timeouts); without the cancellation it would
                // wait for the stuck reads forever. A thread of the workers' priority, so the guard measures a hang
                // and not how long a busy machine left a normal-priority test thread waiting.
                long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
                WorkerThreads.Run(reader.Dispose, "reader-dispose");
                output.WriteLine($"dispose took {System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds:F0} ms");
                Assert.All(groups, g =>
                {
                    Assert.True(g.IsCompleted);
                    Assert.True(g.Failed);
                });
                Assert.Throws<ObjectDisposedException>(() => reader.Submit([new(0, 10, (nint)buffer)]));
                reader.Dispose(); // idempotent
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

    /// <summary>A read that ignores cancellation (hung driver): Dispose gives up after two grace periods, fails its
    /// group, and the lane never writes into the destination afterwards.</summary>
    [Fact]
    public unsafe void DisposeAbandonsLanesStuckForever()
    {
        string path = PatternFile(1 << 20);
        using var release = new ManualResetEventSlim(false);
        byte* buffer = (byte*)NativeMemory.Alloc(4096);
        try
        {
            new Span<byte>(buffer, 4096).Fill(0xCC);
            var logs = new List<string>();
            var reader = new ExpertFileReader(path, queueDepth: 1, log: s => logs.Add(s))
            {
                DisposeGrace = TimeSpan.FromMilliseconds(150),
            };
            int entered = 0;
            reader.ReadFault = (_, _, _, _) =>
            {
                Interlocked.Increment(ref entered);
                release.Wait(TimeSpan.FromSeconds(30));
                return null; // then reads for real (or fails on the closed handle)
            };
            ReadGroup g = reader.Submit([new(0, 4096, (nint)buffer)]);
            WorkerThreads.WaitUntil(() => Volatile.Read(ref entered) == 1, "the lane inside its read");
            // The read never ends: Dispose must give up on it (a hang otherwise).
            WorkerThreads.Run(reader.Dispose, "reader-dispose");
            Assert.True(g.IsCompleted && g.Failed);
            Assert.Contains(logs, s => s.Contains("abandoned"));
            release.Set();
            Thread.Sleep(300); // let the lane finish its read
            Assert.True(new ReadOnlySpan<byte>(buffer, 4096).IndexOfAnyExcept((byte)0xCC) < 0,
                "an abandoned lane wrote into the destination");
        }
        finally
        {
            release.Set();
            Thread.Sleep(50);
            NativeMemory.Free(buffer);
            File.Delete(path);
        }
    }

    [Fact]
    public void AdvisoryEntriesAreProtectedFromTheNextPrefetch()
    {
        using var a = new HostExpertArena(3, 64, 8);
        int old = a.Reserve(0, stamp: 1);
        a.Publish(old);
        a.Unpin(old);
        // Step 6: two prefetches (for L+1) land, unused so far.
        int p = a.Reserve(1, 6, advisory: true, protectFrom: 5);
        a.Publish(p);
        int q = a.Reserve(2, 6, advisory: true, protectFrom: 5);
        a.Publish(q);
        // The L+2 prefetch of the same step may evict the old entry, but not the fresh prefetches.
        int r = a.Reserve(3, 6, advisory: true, protectFrom: 5);
        Assert.Equal(old, r);
        a.Publish(r);
        Assert.Equal(-1, a.Reserve(4, 6, advisory: true, protectFrom: 5));
        Assert.Equal(p, a.Find(1));
        Assert.Equal(q, a.Find(2));
    }

    [Fact]
    public void OrphanedFillIsFreedWithItsLastPin()
    {
        using var a = new HostExpertArena(2, 64, 8);
        int s = a.Reserve(1, 1, advisory: true);
        Assert.True(a.TryPin(1, 1, out _, out bool ready));
        Assert.False(ready);
        Assert.False(a.Abort(s)); // the prefetch failed while a waiter held a pin
        Assert.Equal(1, a.Loading);
        a.Unpin(s); // the waiter's re-read failed too
        Assert.Equal(0, a.Loading);
        Assert.Equal(-1, a.Find(1));
        Assert.Equal(0, a.Used);
    }

    /// <summary>Publish, pin and unpin from several threads at once (reader threads publish while the forward thread
    /// and background uploads pin): no slot is handed out half-written, and the bookkeeping balances at the end.
    /// The run is bounded by work, not by time: the threads go on until the owners made <c>Reservations</c>
    /// reservations and the pinners checked <c>Checks</c> ready slots, both while the others run. (It used to stop
    /// after two seconds of wall time and then require 1000 checks, which a loaded machine or a starved thread pool
    /// did not always reach: the tasks started late or got few time slices.) Dedicated threads, so the thread
    /// pool's injection rate does not matter.</summary>
    [Fact]
    public void ArenaStressManyThreads()
    {
        const int keys = 64, slots = 16, Reservations = 200_000, Checks = 50_000;
        var stallLimit = TimeSpan.FromSeconds(30);
        using var a = new HostExpertArena(slots, 64, keys);
        var toPublish = new System.Collections.Concurrent.BlockingCollection<int>();
        var errors = new System.Collections.Concurrent.ConcurrentQueue<string>();
        long stamp = 1, pinsChecked = 0, reserved = 0;
        bool stop = false;

        unsafe void Owner(int part)
        {
            var rng = new Random(part);
            while (!Volatile.Read(ref stop))
            {
                int key = rng.Next(keys / 2) * 2 + part; // each owner reserves only its own keys
                if (a.Find(key) >= 0)
                {
                    continue;
                }
                long now = Interlocked.Increment(ref stamp);
                bool advisory = rng.Next(2) == 0;
                int s = a.Reserve(key, now, advisory, protectFrom: now - 4);
                if (s < 0)
                {
                    Thread.Yield();
                    continue;
                }
                Interlocked.Increment(ref reserved);
                *(int*)a.Slot(s) = key;
                if (advisory)
                {
                    toPublish.Add(s); // a "reader thread" publishes or aborts it
                }
                else
                {
                    a.Publish(s);
                    a.Unpin(s);
                }
            }
        }

        void Reader()
        {
            var rng = new Random(99);
            foreach (int s in toPublish.GetConsumingEnumerable())
            {
                if (rng.Next(10) == 0)
                {
                    a.Abort(s); // a pinner may hold it: then it is orphaned
                }
                else
                {
                    a.Publish(s);
                }
            }
        }

        unsafe void Pinner(int seed)
        {
            var rng = new Random(seed);
            while (!Volatile.Read(ref stop))
            {
                // Pinners never block: on an oversubscribed CPU they would take the owners' and the reader's turns.
                Thread.Yield();
                int key = rng.Next(keys);
                if (!a.TryPin(key, Interlocked.Read(ref stamp), out int s, out bool ready))
                {
                    continue;
                }
                if (ready)
                {
                    if (*(int*)a.Slot(s) != key)
                    {
                        errors.Enqueue($"slot {s} holds {*(int*)a.Slot(s)}, expected {key}");
                    }
                    Interlocked.Increment(ref pinsChecked);
                }
                if (rng.Next(4) == 0)
                {
                    Thread.SpinWait(50);
                }
                a.Unpin(s);
            }
        }

        // The threads run at the CPU workers' priority (WorkerThreads), so CPU tests running in parallel do not
        // starve them.
        Thread[] workers =
        [
            WorkerThreads.Start(() => Owner(0), "arena-owner-0"), WorkerThreads.Start(() => Owner(1), "arena-owner-1"),
            .. Enumerable.Range(0, 3).Select(i => WorkerThreads.Start(() => Pinner(i), $"arena-pinner-{i}")),
        ];
        Thread reader = WorkerThreads.Start(Reader, "arena-reader");
        // A guard against a livelock or a deadlock only: it fails when a count still short of its target has not moved
        // for stallLimit. On an idle machine the work takes well under a second; on one core next to other tests it
        // took minutes while both counts kept moving, which a fixed limit on the whole run (two minutes) called a
        // livelock.
        var guard = System.Diagnostics.Stopwatch.StartNew();
        TimeSpan reservedMoved = TimeSpan.Zero, pinsMoved = TimeSpan.Zero;
        long lastReserved = 0, lastPins = 0;
        bool stalled = false;
        while ((Interlocked.Read(ref reserved) < Reservations || Interlocked.Read(ref pinsChecked) < Checks) && errors.IsEmpty)
        {
            Thread.Sleep(1);
            long r = Interlocked.Read(ref reserved), p = Interlocked.Read(ref pinsChecked);
            TimeSpan now = guard.Elapsed;
            (lastReserved, reservedMoved) = r != lastReserved ? (r, now) : (lastReserved, reservedMoved);
            (lastPins, pinsMoved) = p != lastPins ? (p, now) : (lastPins, pinsMoved);
            if ((r < Reservations && now - reservedMoved > stallLimit) || (p < Checks && now - pinsMoved > stallLimit))
            {
                stalled = true;
                break;
            }
        }
        Volatile.Write(ref stop, true);
        foreach (Thread t in workers)
        {
            t.Join();
        }
        toPublish.CompleteAdding();
        reader.Join();
        output.WriteLine($"{pinsChecked} ready pins checked, {reserved} reservations, {a.Evictions} evictions in {guard.ElapsedMilliseconds} ms");
        Assert.Empty(errors);
        Assert.False(stalled, $"no progress for {stallLimit.TotalSeconds:F0} s: a livelock or a deadlock");
        Assert.True(reserved >= Reservations && pinsChecked >= Checks);
        Assert.Equal(0, a.TotalPins);
        Assert.Equal(0, a.Loading);
        Assert.Equal(a.Used, a.LruOrder().Length); // every mapped slot is an eviction candidate again
    }

    // ------------------------------------------------------------------ store failure paths (generated experts)

    /// <summary>A demand read fails: Acquire throws, nothing stays pinned or loading, and the next Acquire works.</summary>
    [Fact]
    public void DemandReadFailureReleasesEverything()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using ExpertStore store = Store(f, c);
        ArenaExpertWeights w = store.ForLayer(3);
        w.Acquire([1]); // a hit in the failing batch
        w.Release();
        bool fail = true;
        store.Reader.ReadFault = (_, _, _, _) => Volatile.Read(ref fail) ? Injected() : null;
        Assert.Throws<IOException>(() => w.Acquire([1, 2, 3, 4]));
        Assert.Equal(0, store.Arena.TotalPins);
        Assert.Equal(0, store.Arena.Loading);
        Assert.Equal(-1, store.Arena.Find(3 * c.ExpertCount + 2));
        Assert.True(store.Arena.Find(3 * c.ExpertCount + 1) >= 0); // the hit stays cached
        Volatile.Write(ref fail, false);
        w.Acquire([1, 2, 3, 4]);
        w.Release();
        Assert.Equal(0, store.Arena.TotalPins);
    }

    /// <summary>A prefetch fails while the forward thread waits for it: the waiter reads the expert itself; if that
    /// read fails too, the slot is freed instead of staying "loading" forever (review bug 3).</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public unsafe void PrefetchFailureThenWaiterReRead(bool reReadSucceeds)
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using ExpertStore store = Store(f, c, prefetch: PrefetchMode.On);
        using var gate = new ManualResetEventSlim(false);
        int phase = 0, entered = 0; // 0: block then fail, 1: read, 2: fail
        store.Reader.ReadFault = (_, _, _, _) =>
        {
            switch (Volatile.Read(ref phase))
            {
                case 0:
                    Interlocked.Increment(ref entered);
                    gate.Wait(TimeSpan.FromSeconds(30));
                    return Injected("injected prefetch failure");
                case 2:
                    return Injected("injected re-read failure");
                default:
                    return null;
            }
        };
        store.BeginStep(1);
        Assert.Equal(1, store.Prefetch(5, [7]));
        int key = 5 * c.ExpertCount + 7, slot = store.Arena.Find(key);
        Thread release = WorkerThreads.Start(() =>
        {
            // Once the waiter holds its pin and the prefetch read is stuck, let the prefetch fail.
            SpinWait.SpinUntil(() => store.Arena.PinCount(slot) > 0 && Volatile.Read(ref entered) > 0, 10_000);
            Volatile.Write(ref phase, reReadSucceeds ? 1 : 2);
            gate.Set();
        }, "release-prefetch");
        ArenaExpertWeights w = store.ForLayer(5);
        if (reReadSucceeds)
        {
            w.Acquire([7]);
            var mmap = new MmapExpertWeights(f, 5, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
            ExpertWeights a = w.Get(7), m = mmap.Get(7);
            Assert.True(new ReadOnlySpan<byte>(a.Down.Data, (int)a.Down.ByteSize)
                .SequenceEqual(new ReadOnlySpan<byte>(m.Down.Data, (int)m.Down.ByteSize)));
            w.Release();
            Assert.Equal(slot, store.Arena.Find(key));
            Assert.True(store.Arena.IsReady(slot));
        }
        else
        {
            Assert.Throws<IOException>(() => w.Acquire([7]));
            Assert.Equal(-1, store.Arena.Find(key));
        }
        Assert.True(release.Join(WorkerThreads.Hang), "the releasing thread hung");
        Assert.True(store.WaitForPrefetches(TimeSpan.FromSeconds(10)));
        Assert.Equal(0, store.Arena.TotalPins);
        Assert.Equal(0, store.Arena.Loading);
        Assert.Equal(store.Arena.Used, store.Arena.LruOrder().Length);
    }

    /// <summary>Every slot pinned by the step itself: a clear error at once, and the pins of the failed call are
    /// released. Slots that only prefetches in flight occupy: the demand waits for them and succeeds.</summary>
    [Fact]
    public void SlotExhaustionFailsWhenPermanentAndWaitsWhenTransient()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        int nExp = c.ExpertCount;
        using ExpertStore store = Store(f, c, prefetch: PrefetchMode.On);
        int slots = store.Arena.Slots, extra = slots - nExp;
        Assert.True(extra >= ExpertStore.DefaultMaxPrefetchInFlight + ExpertStore.MaxHolds);
        ArenaExpertWeights l0 = store.ForLayer(0), l1 = store.ForLayer(1);
        l0.Acquire(Enumerable.Range(0, nExp).ToArray()); // a prefill batch pins a whole layer

        // Permanent: more than the free slots, nothing outstanding. It fails at once: waiting for a slot would take
        // the store's SlotWaitTimeout (30 s), which the hang guard (10 s) catches.
        WorkerThreads.Run(() =>
        {
            var e = Assert.Throws<InvalidOperationException>(() => l1.Acquire(Enumerable.Range(0, extra + 1).ToArray()));
            output.WriteLine(e.Message);
        }, "acquire");
        Assert.Equal(nExp, store.Arena.TotalPins);
        Assert.Equal(0, store.Arena.Loading);

        // Transient: prefetches in flight hold most of the free slots; the demand needs more than are left.
        using var gate = new ManualResetEventSlim(false);
        store.Reader.ReadFault = (_, _, _, _) =>
        {
            gate.Wait(TimeSpan.FromSeconds(30));
            return null;
        };
        store.BeginStep(1);
        int prefetched = store.Prefetch(2, Enumerable.Range(0, ExpertStore.DefaultMaxPrefetchInFlight).ToArray());
        Assert.Equal(ExpertStore.DefaultMaxPrefetchInFlight, prefetched);
        int need = extra - prefetched + 2;
        // The release comes from a thread of the workers' priority: a thread-pool task could start later than the
        // store's 30 s wait on a busy machine.
        // Ordered by events, not by time: on a busy machine this thread can be descheduled for longer than the sleep.
        long releasedAt = 0;
        WorkerThreads.Start(() =>
        {
            Thread.Sleep(300);
            Volatile.Write(ref releasedAt, System.Diagnostics.Stopwatch.GetTimestamp());
            gate.Set();
        }, "release-prefetches");
        var sw = System.Diagnostics.Stopwatch.StartNew();
        l1.Acquire(Enumerable.Range(0, need).ToArray());
        output.WriteLine($"demand of {need} waited {sw.ElapsedMilliseconds} ms for {prefetched} prefetches");
        Assert.True(Volatile.Read(ref releasedAt) != 0, "the demand did not wait for the prefetches in flight");
        l1.Release();
        l0.Release();
        Assert.True(store.WaitForPrefetches(TimeSpan.FromSeconds(10)));
        Assert.Equal(0, store.Arena.TotalPins);
        Assert.Equal(0, store.Arena.Loading);
    }

    /// <summary>A hold keeps its expert through evictions; it is not counted as a miss; Dispose waits for an
    /// outstanding hold (a background upload still copying) before freeing the arena, and leaks it rather than free
    /// memory under a copy that never ends.</summary>
    [Fact]
    public unsafe void HoldSurvivesEvictionAndDelaysDispose()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        var store = Store(f, c);
        try
        {
            ArenaExpertWeights l4 = store.ForLayer(4);
            IDisposable hold = l4.Hold(9)!;
            Assert.Equal(0, store.Stats.Snapshot().ArenaMisses); // count: false
            int key = 4 * c.ExpertCount + 9, slot = store.Arena.Find(key);
            Assert.Equal(1, store.HoldsInFlight);
            // Sweep enough experts to cycle the whole arena twice.
            foreach (int layer in new[] { 0, 1, 2, 3 })
            {
                ArenaExpertWeights w = store.ForLayer(layer);
                w.Acquire(Enumerable.Range(0, c.ExpertCount).ToArray());
                w.Release();
            }
            Assert.True(store.Arena.Evictions > store.Arena.Slots);
            Assert.Equal(slot, store.Arena.Find(key));
            Assert.True(store.Arena.IsReady(slot));
            // A background copy still running when the store is disposed: Dispose waits for it.
            // On a thread of the workers' priority: a thread-pool task could start later than Dispose's 10 s wait
            // for the hold on a busy machine, and the store would then leak the arena as for a hold never released.
            Exception? copyFailure = null;
            long releasedAt = 0;
            Thread copy = WorkerThreads.Start(() =>
            {
                try
                {
                    Thread.Sleep(300);
                    _ = *store.Arena.Slot(slot); // the slot memory is still mapped while the hold is out
                    Volatile.Write(ref releasedAt, System.Diagnostics.Stopwatch.GetTimestamp());
                    hold.Dispose();
                }
                catch (Exception e)
                {
                    copyFailure = e;
                }
            }, "background-copy");
            var sw = System.Diagnostics.Stopwatch.StartNew();
            store.Dispose();
            output.WriteLine($"dispose waited {sw.ElapsedMilliseconds} ms for the hold");
            // Ordered by events, not by time (this thread can be descheduled for longer than the copy's sleep).
            Assert.True(Volatile.Read(ref releasedAt) != 0, "Dispose returned before the hold was released");
            Assert.True(copy.Join(WorkerThreads.Hang), "the background copy hung");
            Assert.Null(copyFailure);
            Assert.Throws<ObjectDisposedException>(() => store.Arena.Slot(0));
        }
        finally
        {
            store.Dispose();
        }

        // A hold that is never released: Dispose gives up and leaks the arena instead of freeing it.
        var logs = new List<string>();
        var leaky = new ExpertStore(f, c, new ExpertStoreOptions
        {
            Slots = ExpertStore.MinSlots(c),
            Prefetch = PrefetchMode.Off,
            HoldDisposeTimeout = TimeSpan.FromMilliseconds(100),
            Log = logs.Add,
        });
        IDisposable stuck = leaky.ForLayer(0).Hold(1)!;
        leaky.Dispose();
        Assert.Contains(logs, s => s.Contains("not freed"));
        _ = leaky.Arena.Slot(0); // still mapped
        stuck.Dispose();
        leaky.Arena.Dispose();
    }

    [Fact]
    public void StoreDisposeWithPrefetchesInFlight()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        var store = Store(f, c, prefetch: PrefetchMode.On);
        store.Reader.DisposeGrace = TimeSpan.FromMilliseconds(200);
        store.Reader.ReadFault = (_, _, _, ct) =>
        {
            ct.WaitHandle.WaitOne(TimeSpan.FromSeconds(30));
            return new OperationCanceledException();
        };
        store.BeginStep(1);
        Assert.Equal(12, store.Prefetch(6, Enumerable.Range(0, 12).ToArray())); // some in flight, some queued
        store.Dispose();
        Assert.Equal(0, store.PrefetchesInFlight);
        Assert.True(store.IsDisposed);
        Assert.Equal(0, store.Prefetch(7, [1])); // advisory after dispose: dropped, not thrown
    }

    [Fact]
    public unsafe void LookaheadWantsAtMostEveryExpert()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 4);
        using var store = new ExpertStore(f, c, new ExpertStoreOptions
        {
            Slots = ExpertStore.MinSlots(c) + 64,
            Prefetch = PrefetchMode.On,
            PrefetchPerLayer = c.ExpertCount + 50,
            MaxPrefetchInFlight = 4,
        }, cpu: cpu, routerInput: ModelArchitectures.Of(c).CreateRouterInput(f, c));
        store.BeginStep(1);
        HiddenState h = RandomHidden(1, c.EmbeddingLength, 3);
        fixed (float* x = h.Span)
        {
            store.Lookahead(0, x);
        }
        store.IssuePrefetch();
        Assert.True(store.WaitForPrefetches(TimeSpan.FromSeconds(30)));
        Assert.Equal(4, store.Stats.Snapshot().Prefetched);
    }

    [Fact]
    public void MinSlotsLeavesRoomForPrefetchesAndHolds()
    {
        ModelConfig c = PlannerInputs.Moe30B().Config;
        Assert.Equal(c.ExpertCount + 4 * c.ExpertUsedCount, ExpertStore.MinSlots(c)); // 4k = 32 >= 26
        ModelConfig small = c with { ExpertUsedCount = 2 };
        Assert.Equal(c.ExpertCount + ExpertStore.DefaultMaxPrefetchInFlight + ExpertStore.MaxHolds,
            ExpertStore.MinSlots(small));
    }

    [Fact]
    public void MaxHoldsCoversTheUploadersAsyncSlots() =>
        // A literal in Storage (no dependency on Gpu), so the two must be kept in step by hand.
        Assert.True(ExpertStore.MaxHolds >= ExpertUploader.AsyncSlots);
}

/// <summary>The GPU MoE block reading its misses and uploads from the host arena, against the CPU block.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class StorageGpuTests(GpuFixture fixture, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData(ExpertMissPolicy.Cpu, 16)]
    [InlineData(ExpertMissPolicy.Upload, 16)]
    [InlineData(ExpertMissPolicy.Upload, 64)]
    public void GpuMoeFromArenaMatchesCpu(ExpertMissPolicy policy, int slots)
    {
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 8);
        using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        using var store = new ExpertStore(f, c, new ExpertStoreOptions
        {
            Slots = ExpertStore.MinSlots(c) + 16,
            Prefetch = PrefetchMode.On,
        }, cpu: cpu, routerInput: ModelArchitectures.Of(c).CreateRouterInput(f, c));
        using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = slots,
            DecodeMissPolicy = policy,
            PrefillMissPolicy = policy,
        }, 4, store, store.RouterInput);
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        foreach (int layer in new[] { 0, 1, 3 })
        {
            using var gpuMoe = GpuPreNormBlock.Moe(gpu, shared, f, layer);
            using var cpuMoe = CpuPreNormBlock.Moe(cpu, f, layer);
            foreach ((int n, int seed) in new[] { (1, 1), (1, 1), (1, 2), (20, 3), (3, 4) })
            {
                HiddenState hc = RandomHidden(n, c.EmbeddingLength, 10 * layer + seed);
                HiddenState hg = RandomHidden(n, c.EmbeddingLength, 10 * layer + seed);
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

    /// <summary>Device loss on an engine whose experts come from the host arena: recovery disposes the old store
    /// (reader threads, arena memory) and builds a new one, and decoding continues with the same result. Slow (a
    /// whole 18 GB engine, twice): set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [Trait("Category", "Model")]
    [SkippableFact]
    [Trait("Category", "Huge")]
    public unsafe void DeviceLossRecoveryRebuildsTheArena()
    {
        Slow.Require();
        fixture.Require();
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        var logs = new List<string>();
        using Engine engine = BigEngines.Load(TestModels.Qwen3_30B_A3B, new EngineOptions
        {
            Context = 256,
            Device = ComputeDevice.Gpu,
            Log = s =>
            {
                lock (logs)
                {
                    logs.Add(s);
                }
            },
            Tuning = new TuningOptions { GpuLayers = 8, ExpertArena = 4L << 30, PrefillBatch = 64 },
        });
        ExpertStore before = engine.Model.Owned.OfType<ExpertStore>().Single();
        output.WriteLine(engine.DeviceSummary);
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        float[] first = s.Sync(prompt, out _);

        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Eval([12095]));
        float[] after = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(1, engine.Recoveries);
        Assert.True(before.IsDisposed);
        Assert.Throws<ObjectDisposedException>(() => before.Arena.Slot(0));
        ExpertStore now = engine.Model.Owned.OfType<ExpertStore>().Single();
        Assert.NotSame(before, now);
        Assert.Equal(0, now.Arena.TotalPins);
        Assert.Equal(Array.IndexOf(first, first.Max()), Array.IndexOf(after, after.Max()));
        float diff = first.Zip(after).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"max |logit diff| before/after recovery: {diff}");
        Assert.True(diff < 1e-2f, $"{diff}");
    }

}
