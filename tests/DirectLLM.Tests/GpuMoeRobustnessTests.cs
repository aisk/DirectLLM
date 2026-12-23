using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The expert cache's failure paths and corner cases on the GPU: discarded work resets the LRU and the GPU
/// slot map, InvalidateSlot, background uploads, a cache split over several pages, the top-k kernel's ties, NaN and
/// k == n_exp, the non-finite router diagnostic, Resident vs Cache equality, and gate/up of different quant types.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class GpuMoeRobustnessTests(GpuFixture fixture, ITestOutputHelper output)
{
    private sealed class Setup : IDisposable
    {
        public required GgufFile File;
        public required ModelConfig Config;
        public required CpuBackend Cpu;
        public required GpuBackend Gpu;
        public required GpuMoeShared Shared;

        public void Dispose()
        {
            Shared.Dispose();
            Gpu.Dispose();
            Cpu.Dispose();
            File.Dispose();
        }
    }

    private Setup Create(GpuMoeOptions options, int gpuLayers = 4, int maxBatch = 32)
    {
        GpuDevice device = fixture.Require();
        GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        var cpu = new CpuBackend(c, 8);
        var gpu = new GpuBackend(device, c, maxBatch, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        return new Setup { File = f, Config = c, Cpu = cpu, Gpu = gpu, Shared = new GpuMoeShared(gpu, cpu, f, options, gpuLayers) };
    }

    /// <summary>Relative error of the GPU block's update of the hidden state against the CPU block's.</summary>
    private static double Compare(IBlockExecutor cpuMoe, IBlockExecutor gpuMoe, int n, int nEmbd, int seed)
    {
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        HiddenState hc = RandomHidden(n, nEmbd, seed);
        HiddenState hg = RandomHidden(n, nEmbd, seed);
        float[] x0 = hc.Span.ToArray();
        cpuMoe.Run(hc, ctx);
        gpuMoe.Run(hg, ctx);
        float[] dc = hc.Span.ToArray(), dg = hg.Span.ToArray();
        for (int i = 0; i < x0.Length; i++)
        {
            dc[i] -= x0[i];
            dg[i] -= x0[i];
        }
        return ErrorMetrics.L2Rel(dg, dc);
    }

    private static uint[] ReadMap(Setup s)
    {
        s.Shared.EnsureMapValid();
        s.Gpu.Device.Flush();
        return s.Gpu.Device.Readback<uint>(s.Shared.SlotMap!, s.Config.LayerCount * s.Config.ExpertCount);
    }

    [SkippableFact]
    public void DiscardedWorkResetsCacheAndSlotMap()
    {
        using Setup s = Create(new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 });
        int nExp = s.Config.ExpertCount;
        using var gpuMoe = GpuPreNormBlock.Moe(s.Gpu, s.Shared, s.File, 1);
        using var cpuMoe = CpuPreNormBlock.Moe(s.Cpu, s.File, 1);
        // Warm the cache: decode steps (background uploads) and a prefill batch (synchronous uploads).
        Compare(cpuMoe, gpuMoe, 20, s.Config.EmbeddingLength, 1);
        Compare(cpuMoe, gpuMoe, 1, s.Config.EmbeddingLength, 2);
        ExpertSlotLru lru = s.Shared.Cache!.LruFor(1, out int slotBase, out int keyBase);
        Assert.True(lru.Used > 0);
        Assert.Contains(ReadMap(s).Skip(nExp).Take(nExp), v => v != ExpertPages.Skip);

        // A recorded upload that never runs: the device drops the list (as after a failed Submit).
        int expert = Enumerable.Range(0, nExp).First(e => lru.Find(keyBase + e) < 0);
        int slot = s.Shared.AllocateSlot(1, expert);
        Assert.True(slot >= 0);
        s.Shared.Uploader!.Upload(s.Shared.Cache.SlotRange(slot), ((GpuMoeBody)gpuMoe.Body).Experts.Get(expert));
        // (The uploader may have submitted already: the next slot's map update stays recorded.)
        int expert2 = Enumerable.Range(expert + 1, nExp - expert - 1).First(e => lru.Find(keyBase + e) < 0);
        Assert.True(s.Shared.AllocateSlot(1, expert2) >= 0);
        Assert.True(s.Gpu.Device.HasPendingWork);
        int resets = s.Shared.Resets;
        s.Gpu.Device.DiscardPendingWork();

        Assert.Equal(resets + 1, s.Shared.Resets);
        Assert.Equal(0, lru.Used);
        Assert.All(ReadMap(s), v => Assert.Equal(ExpertPages.Skip, v));
        // The cache works again from scratch, with correct results.
        for (int i = 0; i < 3; i++)
        {
            double err = Compare(cpuMoe, gpuMoe, 1, s.Config.EmbeddingLength, 3);
            Assert.True(err < 3e-2, $"after reset: rel err {err}");
        }
        Assert.True(Compare(cpuMoe, gpuMoe, 20, s.Config.EmbeddingLength, 4) < 3e-2);
        _ = slotBase;
    }

    [SkippableFact]
    public void AbortForwardAfterFailedSubmitResetsTheCache()
    {
        using Setup s = Create(new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 });
        using var gpuMoe = GpuPreNormBlock.Moe(s.Gpu, s.Shared, s.File, 1);
        using var cpuMoe = CpuPreNormBlock.Moe(s.Cpu, s.File, 1);
        Compare(cpuMoe, gpuMoe, 20, s.Config.EmbeddingLength, 1);
        // The Engine path: a forward fails with work recorded, AbortForward cannot submit it and discards it.
        using var other = GpuPreNormBlock.Moe(s.Gpu, s.Shared, s.File, 2);
        s.Gpu.Device.Flush();
        int slot = s.Shared.AllocateSlot(2, 0);
        s.Shared.Uploader!.Upload(s.Shared.Cache!.SlotRange(slot), ((GpuMoeBody)other.Body).Experts.Get(0));
        s.Shared.AllocateSlot(2, 1); // a recorded map update
        Assert.True(s.Gpu.Device.HasPendingWork);
        int resets = s.Shared.Resets;
        s.Gpu.Device.DiscardPendingWork();
        s.Gpu.AbortForward();
        Assert.Equal(resets + 1, s.Shared.Resets);
        Assert.True(Compare(cpuMoe, gpuMoe, 1, s.Config.EmbeddingLength, 5) < 3e-2);
    }

    [SkippableFact]
    public void InvalidateSlotUpdatesLruAndSlotMap()
    {
        using Setup s = Create(new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 });
        int nExp = s.Config.ExpertCount;
        int slot = s.Shared.AllocateSlot(2, 7);
        Assert.Equal((uint)slot, ReadMap(s)[2 * nExp + 7]);
        ExpertSlotLru lru = s.Shared.Cache!.LruFor(2, out _, out int keyBase);
        Assert.True(lru.Find(keyBase + 7) >= 0);
        s.Shared.InvalidateSlot(2, 7);
        Assert.True(lru.Find(keyBase + 7) < 0);
        Assert.Equal(ExpertPages.Skip, ReadMap(s)[2 * nExp + 7]);
        s.Shared.InvalidateSlot(2, 7); // not cached: a no-op
        Assert.Equal(ExpertPages.Skip, ReadMap(s)[2 * nExp + 7]);
    }

    [SkippableFact]
    public unsafe void BackgroundUploadsLandInTheirSlots()
    {
        using Setup s = Create(new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 });
        int nExp = s.Config.ExpertCount;
        var experts = new MmapExpertWeights(s.File, 3, s.Config.EmbeddingLength, s.Config.ExpertFeedForwardLength, nExp);
        ExpertUploader up = s.Shared.Uploader!;
        Assert.True(up.TryBeginAsync(3, 10, experts.Get(10)));
        Assert.True(up.TryBeginAsync(3, 11, experts.Get(11)));
        Assert.True(up.AsyncPending(3, 10) && up.AsyncPending(3, 11));
        Assert.False(up.TryBeginAsync(3, 12, experts.Get(12)), "only AsyncSlots copies may be in flight");
        s.Shared.CommitUploads(wait: true);
        Assert.False(up.AsyncPending(3, 10));
        ExpertSlotLru lru = s.Shared.Cache!.LruFor(3, out int slotBase, out int keyBase);
        uint[] map = ReadMap(s);
        foreach (int e in new[] { 10, 11 })
        {
            int slot = slotBase + lru.Find(keyBase + e);
            Assert.True(slot >= slotBase);
            Assert.Equal((uint)slot, map[3 * nExp + e]);
            // The slot holds the expert's bytes: [gate | up | down] as in the file.
            ExpertWeights w = experts.Get(e);
            GpuBufferRange range = s.Shared.Cache.SlotRange(slot);
            using GpuBuffer copy = s.Gpu.Device.CreateBuffer((ulong)w.Bytes, GpuBufferKind.Device, "copy");
            s.Gpu.Device.Copy(copy.Slice(0, (ulong)w.Bytes), range.Slice(0, (ulong)w.Bytes));
            s.Gpu.Device.Flush();
            byte[] got = s.Gpu.Device.Readback<byte>(copy, (int)w.Bytes);
            Assert.True(new ReadOnlySpan<byte>(w.Gate.Data, (int)w.Gate.ByteSize).SequenceEqual(got.AsSpan(0, (int)w.Gate.ByteSize)));
            Assert.True(new ReadOnlySpan<byte>(w.Down.Data, (int)w.Down.ByteSize)
                .SequenceEqual(got.AsSpan((int)(w.Gate.ByteSize + w.Up.ByteSize))));
        }
        // A cached expert is not uploaded twice.
        Assert.True(up.TryBeginAsync(3, 10, experts.Get(10)));
        int used = lru.Used;
        s.Shared.CommitUploads(wait: true);
        Assert.Equal(used, lru.Used);
    }

    /// <summary>A layer's upload stream with fewer staging buffers than experts: work recorded in the callback after an
    /// expert's copy reads the expert's bytes, on the compute and on the copy queue, and so do the slots at the
    /// end.</summary>
    [SkippableTheory]
    [InlineData(false, 2)]
    [InlineData(false, 5)]
    [InlineData(true, 2)]
    [InlineData(true, 5)]
    public unsafe void AnUploadStreamCopiesBeforeWhatReadsIt(bool copyQueue, int ring)
    {
        using Setup s = Create(new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 });
        GpuDevice device = s.Gpu.Device;
        int nExp = s.Config.ExpertCount;
        var experts = new MmapExpertWeights(s.File, 1, s.Config.EmbeddingLength, s.Config.ExpertFeedForwardLength, nExp);
        ulong stride = s.Shared.MaxSlotBytes;
        ExpertWeights[] weights = Enumerable.Range(0, nExp).Select(experts.Get).ToArray();
        ulong bytes = (ulong)weights[0].Bytes;
        using var uploader = new ExpertUploader(s.Gpu, s.Cpu.Pool, stride, ring, 2);
        using GpuBuffer slots = device.CreateBuffer(stride * (ulong)nExp, GpuBufferKind.Device, "test-slots");
        using GpuBuffer seen = device.CreateBuffer(stride * (ulong)nExp, GpuBufferKind.Device, "test-seen");
        GpuBufferRange[] to = Enumerable.Range(0, nExp).Select(e => slots.Slice((ulong)e * stride, stride)).ToArray();
        for (int round = 0; round < 2; round++)
        {
            Array.Reverse(weights); // the second round overwrites every slot with another expert
            var order = new List<int>();
            uploader.UploadLayer(to, weights, nExp, copyQueue, e =>
            {
                order.Add(e);
                device.Copy(seen.Slice((ulong)e * stride, bytes), slots.Slice((ulong)e * stride, bytes));
                if (e % 3 == 0)
                {
                    device.Submit("test pass");
                }
            });
            Assert.Equal(Enumerable.Range(0, nExp), order);
            device.Flush();
            foreach (GpuBuffer buffer in new[] { slots, seen })
            {
                byte[] got = device.Readback<byte>(buffer, (int)(stride * (ulong)nExp));
                for (int e = 0; e < nExp; e++)
                {
                    int at = (int)((ulong)e * stride);
                    foreach (WeightRef w in new[] { weights[e].Gate, weights[e].Up, weights[e].Down })
                    {
                        Assert.True(new ReadOnlySpan<byte>(w.Data, (int)w.ByteSize).SequenceEqual(got.AsSpan(at, (int)w.ByteSize)),
                            $"round {round}, {buffer.Name}, expert {e}, {w.Name}");
                        at += (int)w.ByteSize;
                    }
                }
            }
            if (copyQueue)
            {
                // The next round overwrites slots the copies into seen read.
                device.CopyAfter(device.LastSubmittedFence);
            }
        }
    }

    /// <summary>A prefill batch whose uploads are cancelled leaves no expert in the cache without its bytes: the next batch
    /// gives the output of a fresh cache.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void CancelledUploadsLeaveNoSlotBehind(bool copyQueue)
    {
        var options = new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64, CopyQueue = copyQueue, PrefillPassExperts = 3 };
        using Setup s = Create(options);
        using var block = GpuPreNormBlock.Moe(s.Gpu, s.Shared, s.File, 1);
        float[] expected = RunGpu(block, 30, 9);
        s.Shared.ResetCache();
        ExpertSlotLru lru = s.Shared.Cache!.LruFor(1, out _, out _);
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        s.Gpu.Device.UploadCancellation = cts.Token;
        try
        {
            Assert.ThrowsAny<OperationCanceledException>(() => RunGpu(block, 30, 9));
        }
        finally
        {
            s.Gpu.Device.UploadCancellation = default;
        }
        Assert.Equal(0, lru.Used);
        s.Gpu.AbortForward();
        Assert.All(ReadMap(s), v => Assert.Equal(ExpertPages.Skip, v));
        Assert.Equal(expected, RunGpu(block, 30, 9));
    }

    /// <summary>A prefill batch whose uploads stop halfway (a cancellation, a failed copy, a source that throws), after
    /// some experts were copied: the cache keeps only those, and the next batch gives the output of a fresh cache.</summary>
    [SkippableTheory]
    [InlineData("cancel", false)]
    [InlineData("cancel", true)]
    [InlineData("copy", false)]
    [InlineData("copy", true)]
    [InlineData("source", false)]
    [InlineData("source", true)]
    public void UploadsThatStopHalfwayLeaveOnlyCopiedExperts(string how, bool copyQueue)
    {
        var options = new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64, CopyQueue = copyQueue, PrefillPassExperts = 3 };
        using Setup s = Create(options);
        using var block = GpuPreNormBlock.Moe(s.Gpu, s.Shared, s.File, 1);
        var body = (GpuMoeBody)block.Body;
        float[] expected = RunGpu(block, 30, 9);
        ExpertSlotLru lru = s.Shared.Cache!.LruFor(1, out _, out _);
        int all = lru.Used;
        s.Shared.ResetCache();
        ExpertCopyStream stream = s.Shared.Uploader!.Stream;
        IExpertWeightProvider source = body.Experts;
        using var cts = new CancellationTokenSource();
        s.Gpu.Device.UploadCancellation = cts.Token;
        if (how == "source")
        {
            body.Experts = new FailingExperts(source, 6);
        }
        else
        {
            stream.BeforePiece = _ =>
            {
                if (stream.Queued < 5)
                {
                    return;
                }
                if (how == "copy")
                {
                    throw new IOException("injected copy failure");
                }
                cts.Cancel();
            };
        }
        try
        {
            Assert.ThrowsAny<Exception>(() => RunGpu(block, 30, 9));
        }
        finally
        {
            s.Gpu.Device.UploadCancellation = default;
            stream.BeforePiece = null;
            body.Experts = source;
        }
        output.WriteLine($"{lru.Used} of {all} experts left");
        if (how == "source")
        {
            Assert.Equal(0, lru.Used); // slots were assigned, nothing was copied yet
        }
        else
        {
            Assert.InRange(lru.Used, 5, all - 1);
            Assert.Equal(stream.Queued, lru.Used);
        }
        s.Gpu.AbortForward();
        Assert.Equal(lru.Used, ReadMap(s).Count(v => v != ExpertPages.Skip));
        Assert.Equal(expected, RunGpu(block, 30, 9));
        Assert.Equal(all, lru.Used);
    }

    /// <summary>Experts from the mmap; the n-th <see cref="Get"/> fails.</summary>
    private sealed class FailingExperts(IExpertWeightProvider inner, int n) : IExpertWeightProvider
    {
        private int _calls;

        public int Layer => inner.Layer;

        public int ExpertCount => inner.ExpertCount;

        public ExpertWeights Get(int expert) =>
            ++_calls == n ? throw new IOException("injected source failure") : inner.Get(expert);
    }

    /// <summary>Slots spread over several page buffers (small MaxPageBytes): the kernels pick the page per slot.</summary>
    [SkippableTheory]
    [InlineData(ExpertMissPolicy.Upload)]
    [InlineData(ExpertMissPolicy.Cpu)]
    public void MultiPageCacheMatchesCpu(Enum policyArg)
    {
        ExpertMissPolicy policy = (ExpertMissPolicy)policyArg;
        GpuDevice device = fixture.Require();
        using GgufFile probe = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(probe);
        ulong slotBytes = Enumerable.Range(0, 4).Max(l => ExpertSlotLayout.Of(probe, l, c).SlotBytes);
        using Setup s = Create(new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = 156,
            MaxPageBytes = 10 * slotBytes, // ExpertPages.MaxPages (16) pages: 15 x 10 + 6 slots
            DecodeMissPolicy = policy,
            PrefillMissPolicy = policy,
            PerLayerCache = false,
        });
        Assert.Equal(10, s.Shared.Cache!.SlotsPerPage);
        Assert.Equal(ExpertPages.MaxPages, s.Shared.Cache.Pages.Count);
        foreach (int layer in new[] { 1, 3 })
        {
            using var gpuMoe = GpuPreNormBlock.Moe(s.Gpu, s.Shared, s.File, layer);
            using var cpuMoe = CpuPreNormBlock.Moe(s.Cpu, s.File, layer);
            foreach ((int n, int seed) in new[] { (20, 1), (1, 2), (1, 2), (1, 3), (24, 4), (1, 5) })
            {
                double err = Compare(cpuMoe, gpuMoe, n, c.EmbeddingLength, 10 * layer + seed);
                output.WriteLine($"{policy} layer {layer} n {n}: {err:E2}");
                Assert.True(err < 3e-2, $"layer {layer}, n {n}: rel err {err}");
            }
        }
        Assert.True(s.Shared.Stats.Hits > 0);
    }

    /// <summary>Pages dropped between steps (the memory governor's shrink): their experts become uncached in the LRU
    /// and the GPU slot map, their slots are never handed out again, the kernels bind a placeholder for them, and the
    /// block still matches the CPU, down to a cache with no page left and with pages added back.</summary>
    [SkippableTheory]
    [InlineData(ExpertMissPolicy.Upload, false)]
    [InlineData(ExpertMissPolicy.Cpu, false)]
    [InlineData(ExpertMissPolicy.Cpu, true)]
    public void DroppedPagesMatchCpu(Enum policyArg, bool perLayer)
    {
        ExpertMissPolicy policy = (ExpertMissPolicy)policyArg;
        GpuDevice device = fixture.Require();
        using GgufFile probe = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(probe);
        ulong slotBytes = Enumerable.Range(0, 4).Max(l => ExpertSlotLayout.Of(probe, l, c).SlotBytes);
        using Setup s = Create(new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = 64,
            MaxPageBytes = 8 * slotBytes, // 8 pages of 8 slots
            DecodeMissPolicy = policy,
            PrefillMissPolicy = policy,
            PerLayerCache = perLayer,
        });
        GpuExpertCache cache = s.Shared.Cache!;
        Assert.Equal(8, cache.PageCount);
        Assert.Equal(perLayer, cache.PerLayer);
        int nExp = c.ExpertCount;
        using var gpuMoe = GpuPreNormBlock.Moe(s.Gpu, s.Shared, s.File, 1);
        using var cpuMoe = CpuPreNormBlock.Moe(s.Cpu, s.File, 1);
        int seed = 0;
        void Steps()
        {
            foreach (int n in new[] { 12, 1, 1, 1, 6, 1 })
            {
                double err = Compare(cpuMoe, gpuMoe, n, c.EmbeddingLength, ++seed);
                output.WriteLine($"{policy}{(perLayer ? " per layer" : "")}, {cache.LivePages} pages, n {n}: {err:E2}");
                Assert.True(err < 3e-2, $"{cache.LivePages} pages, n {n}: rel err {err}");
            }
        }
        Steps();
        ExpertSlotLru lru = cache.LruFor(1, out int slotBase, out int keyBase);
        Assert.True(lru.Used > 0);
        ulong freed = s.Shared.DropCachePage(2) + s.Shared.DropCachePage(5);
        Assert.Equal(2 * 8 * slotBytes, freed);
        Assert.Equal(0UL, s.Shared.DropCachePage(2)); // dropped already
        Assert.Equal(6, cache.LivePages);
        Assert.Equal(48, cache.LiveSlots);
        // No expert maps to a dropped slot, in the LRU or on the GPU.
        uint[] map = ReadMap(s);
        foreach (uint slot in map.Where(x => x != ExpertPages.Skip))
        {
            Assert.False(slot / 8 is 2 or 5, $"slot {slot} of a dropped page is mapped");
        }
        Steps();
        for (int e = 0; e < nExp; e++)
        {
            int slot = lru.Find(keyBase + e) is int l and >= 0 ? slotBase + l : -1;
            Assert.False(slot >= 0 && slot / 8 is 2 or 5, $"expert {e} cached in dropped slot {slot}");
        }
        for (int p = 0; p < cache.PageCount; p++)
        {
            s.Shared.DropCachePage(p);
        }
        Assert.Equal(0, cache.LivePages);
        Assert.All(ReadMap(s), x => Assert.Equal(ExpertPages.Skip, x));
        long hits = s.Shared.Stats.Hits;
        Steps(); // every expert on the CPU now
        Assert.Equal(hits, s.Shared.Stats.Hits);
        // Pages allocated again (the governor's grow): their slots are free for any expert, the rest stays dropped.
        Assert.True(cache.AddPage(5) > 0);
        Assert.Equal(0UL, cache.AddPage(5)); // live already
        Assert.True(cache.AddPage(0) > 0);
        Assert.Equal(2, cache.LivePages);
        Assert.Equal(16, cache.LiveSlots);
        Steps();
        Steps();
        if (policy == ExpertMissPolicy.Upload)
        {
            Assert.True(s.Shared.Stats.Hits > hits, "no hit in the pages added back");
        }
    }

    /// <summary>Resident experts and a warm slot cache run the same kernels on the same bytes: their outputs agree
    /// to rounding (a dropped or swapped low-weight expert would not hide under a loose tolerance).</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(20)]
    public void ResidentAndCacheAgree(int n)
    {
        float[] r;
        using (Setup resident = Create(new GpuMoeOptions { Mode = ExpertMode.Resident }, gpuLayers: 2))
        using (var rBlock = GpuPreNormBlock.Moe(resident.Gpu, resident.Shared, resident.File, 1))
        {
            r = RunGpu(rBlock, n, 7);
        }
        using Setup cache = Create(new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = 256,
            DecodeMissPolicy = ExpertMissPolicy.Upload,
        }, gpuLayers: 2);
        using var cBlock = GpuPreNormBlock.Moe(cache.Gpu, cache.Shared, cache.File, 1);
        RunGpu(cBlock, n, 7); // misses: uploads
        float[] g = RunGpu(cBlock, n, 7); // all hits
        Assert.True(cache.Shared.Stats.Hits > 0);
        double maxRef = r.Max(Math.Abs), maxDiff = 0;
        for (int i = 0; i < r.Length; i++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(r[i] - g[i]));
        }
        output.WriteLine($"n {n}: max |resident - cache| {maxDiff:E2} (max |x| {maxRef:F3})");
        Assert.True(maxDiff <= 1e-6 * Math.Max(1, maxRef), $"max diff {maxDiff}");
    }

    private static float[] RunGpu(GpuPreNormBlock block, int n, int seed)
    {
        using var kv = new KvCache([], 0);
        HiddenState h = RandomHidden(n, SyntheticModels.Embd, seed);
        block.Run(h, new BlockContext(0, kv, default));
        return h.Span.ToArray();
    }

    /// <summary>NaN activations reach the router: every path fails the forward with a clear error instead of
    /// routing to arbitrary experts, and the status is cleared for the next forward.</summary>
    [SkippableTheory]
    [InlineData(ExpertMode.Cache, 1)]
    [InlineData(ExpertMode.Cache, 20)]
    [InlineData(ExpertMode.Resident, 1)]
    [InlineData(ExpertMode.Cpu, 1)]
    public void NonFiniteRouterLogitsFailTheForward(Enum modeArg, int n)
    {
        ExpertMode mode = (ExpertMode)modeArg;
        using Setup s = Create(new GpuMoeOptions { Mode = mode, CacheSlots = 64 }, gpuLayers: 2);
        using var block = GpuPreNormBlock.Moe(s.Gpu, s.Shared, s.File, 1);
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        HiddenState bad = RandomHidden(n, s.Config.EmbeddingLength, 1, nanAt: 5);
        var e = Assert.Throws<NonFiniteRouterLogitsException>(() =>
        {
            block.Run(bad, ctx);
            s.Gpu.CompleteBatch(); // resident decode reports at the end of the batch
        });
        Assert.Equal(1, e.Layer);
        output.WriteLine(e.Message);
        s.Gpu.AbortForward();
        // Finite input afterwards works.
        HiddenState good = RandomHidden(n, s.Config.EmbeddingLength, 2);
        block.Run(good, ctx);
        s.Gpu.CompleteBatch();
        Assert.All(good.Span.ToArray(), v => Assert.True(float.IsFinite(v)));
    }

    private (int[] Ids, float[] W, uint Status) TopK(float[] logits, int n, int nExp, int k)
    {
        GpuDevice gpu = fixture.Require();
        using GpuBuffer l = gpu.CreateBuffer((ulong)logits.Length * 4, GpuBufferKind.Device, "logits");
        using GpuBuffer ids = gpu.CreateBuffer((ulong)(n * k * 4), GpuBufferKind.Device, "ids");
        using GpuBuffer w = gpu.CreateBuffer((ulong)(n * k * 4), GpuBufferKind.Device, "w");
        using GpuBuffer status = gpu.CreateBuffer(16, GpuBufferKind.Device, "status");
        gpu.Upload(l, logits.AsSpan());
        gpu.Upload(status, new uint[4].AsSpan());
        new GpuKernels(gpu).MoeTopK(l, ids, w, n, nExp, k, status, 2);
        gpu.Flush();
        return (gpu.Readback<int>(ids, n * k), gpu.Readback<float>(w, n * k), gpu.Readback<uint>(status, 4)[2]);
    }

    [SkippableFact]
    public unsafe void TopKTiesNaNAndAllExperts()
    {
        // Ties: all equal -> the k lowest ids, equal weights.
        const int nExp = 128, k = 8;
        (int[] ids, float[] w, uint status) = TopK(new float[nExp], 1, nExp, k);
        Assert.Equal(Enumerable.Range(0, k), ids);
        Assert.All(w, x => Assert.True(Math.Abs(x - 1f / k) < 1e-6, $"weight {x}"));
        Assert.Equal(0u, status);
        // Partial ties: same as the CPU routing (lowest id first among equals).
        var tied = new float[nExp];
        foreach (int e in new[] { 3, 40, 41, 90, 100, 120, 7, 8, 9, 10 })
        {
            tied[e] = e is 3 or 40 or 41 ? 2 : 1;
        }
        (ids, _, _) = TopK(tied, 1, nExp, k);
        var cIds = new int[k];
        var cW = new float[k];
        fixed (float* p = (float[])tied.Clone())
        {
            MoeRouting.Route(p, 1, nExp, k, cIds, cW);
        }
        Assert.Equal(cIds, ids);

        // k == n_exp: every expert, by descending logit.
        float[] all = [0.5f, -1, 3, 2, 0, 1, -2, 0.25f];
        (ids, w, _) = TopK(all, 1, 8, 8);
        Assert.Equal(new[] { 2, 3, 5, 0, 7, 4, 1, 6 }, ids);
        Assert.Equal(1.0, w.Sum(), 5);

        // NaN / Inf in one token: the status word is set; the ids stay distinct and in range.
        var logits = new float[3 * nExp];
        var rng = new Random(1);
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] = (float)rng.NextDouble();
        }
        logits[nExp + 17] = float.NaN;
        logits[2 * nExp + 3] = float.PositiveInfinity;
        (ids, _, status) = TopK(logits, 3, nExp, k);
        Assert.Equal(1u, status);
        for (int t = 0; t < 3; t++)
        {
            int[] row = ids[(t * k)..((t + 1) * k)];
            Assert.Equal(k, row.Distinct().Count());
            Assert.All(row, id => Assert.InRange(id, 0, nExp - 1));
        }
        (_, _, status) = TopK(logits[..nExp], 1, nExp, k);
        Assert.Equal(0u, status);
    }

    /// <summary>The expert matvec and the grouped expert GEMM of every expert weight type (Qwen3.5-35B-A3B has Q5_K
    /// down experts) against a double-precision reference: three experts in slots, a slot table with a skipped pair,
    /// and a tile table whose tiles cover an expert's pairs in two parts.</summary>
    [SkippableTheory]
    [InlineData(GgmlType.Q8_0)]
    [InlineData(GgmlType.Q4_0)]
    [InlineData(GgmlType.Q4_K)]
    [InlineData(GgmlType.Q5_K)]
    [InlineData(GgmlType.Q6_K)]
    [InlineData(GgmlType.Q4_1)]
    [InlineData(GgmlType.Q5_0)]
    [InlineData(GgmlType.Q5_1)]
    [InlineData(GgmlType.Q2_K)]
    [InlineData(GgmlType.Q3_K)]
    [InlineData(GgmlType.IQ4_NL)]
    [InlineData(GgmlType.IQ4_XS)]
    [InlineData(GgmlType.IQ3_XXS)]
    [InlineData(GgmlType.IQ3_S)]
    [InlineData(GgmlType.IQ2_XXS)]
    [InlineData(GgmlType.IQ2_XS)]
    [InlineData(GgmlType.IQ2_S)]
    [InlineData(GgmlType.MXFP4)]
    public unsafe void ExpertKernelsMatchReference(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        GpuDevice gpu = fixture.Require();
        Assert.True(GpuKernels.SupportsExperts(type));
        const int nIn = 512, nOut = 72, experts = 3, pairs = 6;
        var rng = new Random(7 + (int)type);
        ulong matBytes = GpuKernels.WeightBytes(type, nIn, nOut);
        ulong stride = (matBytes + GpuKernels.WeightTailPadding + 255) & ~255UL;
        var slots = new byte[stride * experts];
        var wf = new float[experts][];
        for (int e = 0; e < experts; e++)
        {
            byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
            w.CopyTo(slots, (long)stride * e);
            wf[e] = QuantRandom.Dequantize(type, w, nIn, nOut);
        }
        float[] x = QuantRandom.Floats(pairs * nIn, rng);
        uint[] table = [2, 0, ExpertPages.Skip, 1, 2, 2];
        double[] Want(int p, uint slot)
        {
            var y = new double[nOut];
            for (int r = 0; r < nOut && slot != ExpertPages.Skip; r++)
            {
                double s = 0;
                for (int i = 0; i < nIn; i++)
                {
                    s += (double)wf[slot][(long)r * nIn + i] * x[p * nIn + i];
                }
                y[r] = s;
            }
            return y;
        }
        using GpuBuffer page = gpu.CreateBuffer((ulong)slots.Length, GpuBufferKind.Device, "slots");
        using GpuBuffer xb = gpu.CreateBuffer((ulong)x.Length * 4, GpuBufferKind.Device, "x");
        using GpuBuffer tb = gpu.CreateBuffer(256, GpuBufferKind.Device, "table");
        using GpuBuffer yb = gpu.CreateBuffer((ulong)pairs * nOut * 4, GpuBufferKind.Device, "y");
        gpu.Upload(page, slots);
        gpu.Upload(xb, x.AsSpan());
        gpu.Upload(tb, table.AsSpan());
        var kr = new GpuKernels(gpu);
        ExpertPages pages = ExpertPages.Single(page, stride);

        void Check(string what, Func<int, bool> computed)
        {
            gpu.Flush();
            float[] got = gpu.Readback<float>(yb, pairs * nOut);
            for (int p = 0; p < pairs; p++)
            {
                if (!computed(p))
                {
                    continue;
                }
                float[] want = Want(p, table[p]).Select(v => (float)v).ToArray();
                double err = table[p] == ExpertPages.Skip
                    ? got.AsSpan(p * nOut, nOut).ToArray().Max(MathF.Abs)
                    : ErrorMetrics.L2Rel(got[(p * nOut)..((p + 1) * nOut)], want);
                Assert.True(err < 1e-4, $"{type} {what}, pair {p}: err {err}");
            }
        }

        // Matvec: one pair per token (x_div 1); the skipped pair's row is zeroed.
        kr.MatVecExpert(type, pages, 0, nIn, nOut, xb, 1, tb, pairs, yb);
        Check("matvec", _ => true);

        // Grouped GEMM: tiles {slot, start, count} over an order of pair ids (expert 2's pairs in two tiles).
        uint[] order = [1, 3, 0, 4, 5];
        uint[] tiles = [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 4, 1];
        const ulong orderOffset = 64;
        uint[] tableData = new uint[64];
        tiles.CopyTo(tableData, 0);
        order.CopyTo(tableData, (int)(orderOffset / 4));
        gpu.Upload(tb, tableData.AsSpan());
        foreach ((int bm, int bn) in new[] { (16, 64), (32, 64), (48, 128), (64, 64), (64, 128) })
        {
            // Two runs of two tiles, as the mixed tile paths record them.
            gpu.Upload(yb, new float[pairs * nOut].AsSpan());
            kr.GemmExpert(type, pages, 0, nIn, nOut, xb, pairs, 1, tb, orderOffset, order.Length,
                [new ExpertTileRun(bm, bn, 2, 0, 2), new ExpertTileRun(16, 64, 2, 2, 2)], pairs, yb);
            // The tiles give the same slots as the matvec table; pair 2 is in no tile.
            Check($"gemm {bm}x{bn}", p => p != 2);
        }
    }

    /// <summary>Gate and up of different quant types (Q8_0 gate, Q4_K up, Q4_K down) in one slot: two gate/up
    /// kernels and the split swiglu against a double-precision reference.</summary>
    [SkippableFact]
    public unsafe void MixedGateUpTypesOnGpu()
    {
        GpuDevice gpu = fixture.Require();
        const int nEmbd = 256, nff = 256, nTok = 2, k = 2, pairs = nTok * k;
        var rng = new Random(5);
        MixedExpert[] experts = [MixedExpert.Create(nEmbd, nff, rng), MixedExpert.Create(nEmbd, nff, rng)];
        var layout = new ExpertSlotLayout(GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q4_K,
            (ulong)experts[0].Gate.Length, (ulong)experts[0].Up.Length, (ulong)experts[0].Down.Length);
        Assert.False(layout.FusedGateUp);
        ulong stride = layout.SlotBytes;
        var slots = new byte[stride * 2];
        for (int e = 0; e < 2; e++)
        {
            experts[e].Gate.CopyTo(slots, (long)stride * e);
            experts[e].Up.CopyTo(slots, (long)stride * e + (long)layout.UpOffset);
            experts[e].Down.CopyTo(slots, (long)stride * e + (long)layout.DownOffset);
        }
        float[] x = Enumerable.Range(0, nTok * nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        uint[] table = [0, 1, 1, 0]; // token 0: experts 0, 1; token 1: experts 1, 0
        using GpuBuffer page = gpu.CreateBuffer((ulong)slots.Length, GpuBufferKind.Device, "slots");
        using GpuBuffer xb = gpu.CreateBuffer((ulong)x.Length * 4, GpuBufferKind.Device, "x");
        using GpuBuffer tb = gpu.CreateBuffer(pairs * 4, GpuBufferKind.Device, "table");
        using GpuBuffer gu = gpu.CreateBuffer((ulong)pairs * nff * 8, GpuBufferKind.Device, "gu");
        using GpuBuffer act = gpu.CreateBuffer((ulong)pairs * nff * 4, GpuBufferKind.Device, "act");
        using GpuBuffer down = gpu.CreateBuffer((ulong)pairs * nEmbd * 4, GpuBufferKind.Device, "down");
        gpu.Upload(page, slots);
        gpu.Upload(xb, x.AsSpan());
        gpu.Upload(tb, table.AsSpan());
        var kr = new GpuKernels(gpu);
        ExpertPages pages = ExpertPages.Single(page, stride);
        ulong half = (ulong)pairs * nff * 4;
        kr.MatVecExpert(layout.GateType, pages, 0, nEmbd, nff, xb, k, tb, pairs, gu.Slice(0, half));
        kr.MatVecExpert(layout.UpType, pages, layout.UpOffset, nEmbd, nff, xb, k, tb, pairs, gu.Slice(half, half));
        kr.MoeSwiglu(gu, act, pairs, nff, split: true);
        kr.MatVecExpert(layout.DownType, pages, layout.DownOffset, nff, nEmbd, act, 1, tb, pairs, down);
        gpu.Flush();
        float[] got = gpu.Readback<float>(down, pairs * nEmbd);
        for (int p = 0; p < pairs; p++)
        {
            double[] want = experts[table[p]].Reference(x.AsSpan((p / k) * nEmbd, nEmbd));
            float[] row = got[(p * nEmbd)..((p + 1) * nEmbd)];
            double err = ErrorMetrics.L2Rel(row, want.Select(v => (float)v).ToArray());
            Assert.True(err < 1e-4, $"pair {p}: rel err {err}");
        }
    }
}
