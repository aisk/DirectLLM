using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.GpuTestData;

namespace DirectLLM.Tests;

/// <summary>GPU-side robustness: long-context attention slicing, arena simulation vs. real allocation, submit
/// timeouts, transfers, guards, padded output heads.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public unsafe class GpuDeviceTests(GpuFixture fixture, ITestOutputHelper output)
{
    /// <summary>A long prefill batch at the end of a context over 8K: the attention is split into several
    /// submissions (budget lowered to force it) and still matches a double-precision CPU attention, and the
    /// unsplit result.</summary>
    [SkippableFact]
    public void LongContextAttentionIsSplitAndMatchesCpu()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        int n = 256, pos0 = 8000, nHead = 4, nKv = 1, hd = 128;
        int slots = pos0 + n, qDim = nHead * hd, kvDim = nKv * hd;
        var rng = new Random(8192);
        float[] q = QuantRandom.Floats(n * qDim, rng, 0.5f);
        var kCache = new ushort[slots * kvDim];
        var vCache = new ushort[slots * kvDim];
        for (int i = 0; i < kCache.Length; i++)
        {
            kCache[i] = Fp16.FromFloat((float)(rng.NextDouble() * 2 - 1));
            vCache[i] = Fp16.FromFloat((float)(rng.NextDouble() * 2 - 1));
        }
        using GpuBuffer qb = Buffer<float>(gpu, q, "q");
        using GpuBuffer kb = Buffer<ushort>(gpu, kCache, "kc");
        using GpuBuffer vb = Buffer<ushort>(gpu, vCache, "vc");
        using GpuBuffer whole = gpu.CreateBuffer((ulong)n * (ulong)qDim * 4, GpuBufferKind.Device, "o1");
        using GpuBuffer split = gpu.CreateBuffer((ulong)n * (ulong)qDim * 4, GpuBufferKind.Device, "o2");
        int maxSlots = 65536;
        using GpuBuffer pb = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(maxSlots, hd), GpuBufferKind.Device, "partials");

        kernels.Attention(qb, kb, vb, whole, pb, maxSlots, n, pos0, nHead, nKv, hd); // compiles the kernels
        gpu.Flush();
        var sw = System.Diagnostics.Stopwatch.StartNew();
        kernels.Attention(qb, kb, vb, whole, pb, maxSlots, n, pos0, nHead, nKv, hd);
        Assert.Equal(1, kernels.LastAttentionPasses);
        gpu.Flush();
        output.WriteLine($"one pass over {(long)n * (pos0 + n / 2) * nHead / 1e6:F1}M query-key pairs: {sw.Elapsed.TotalMilliseconds:F2} ms");
        ulong before = gpu.SubmissionCount;
        kernels = kernels.With(kernels.Paths with { AttentionWorkBudget = 1L << 21 }); // ~8000 keys x 4 heads x 64 tokens
        kernels.Attention(qb, kb, vb, split, pb, maxSlots, n, pos0, nHead, nKv, hd);
        int passes = kernels.LastAttentionPasses;
        output.WriteLine($"{passes} passes, {gpu.SubmissionCount - before} submissions in between");
        Assert.True(passes >= 4, $"{passes} passes");
        Assert.Equal((ulong)(passes - 1), gpu.SubmissionCount - before);
        gpu.Flush();
        float[] gotWhole = gpu.Readback<float>(whole, n * qDim);
        float[] gotSplit = gpu.Readback<float>(split, n * qDim);

        float[] expected = Fp64Reference.CausalAttention(q, kCache, vCache, n, pos0, nHead, nKv, hd);
        double errWhole = ErrorMetrics.MaxRel(gotWhole, expected);
        double errSplit = ErrorMetrics.MaxRel(gotSplit, expected);
        output.WriteLine($"rel err whole {errWhole:E2}, split {errSplit:E2}");
        Assert.True(errWhole < 1e-5, $"whole {errWhole}");
        Assert.True(errSplit < 1e-5, $"split {errSplit}");
    }

    [SkippableFact]
    public void ArenaSimulationMatchesRealAllocation()
    {
        GpuDevice gpu = fixture.Require();
        const ulong chunk = 1UL << 20;
        var rng = new Random(5);
        ulong[] requests = Enumerable.Range(0, 40)
            .Select(i => i % 13 == 7 ? (ulong)rng.Next(1 << 20, 3 << 20) : (ulong)rng.Next(16, 400 << 10)).ToArray();
        using var arena = new GpuArena(gpu, "sim-test", chunk)
        {
            ExpectedBytes = requests.Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r)),
        };
        foreach (ulong r in requests)
        {
            GpuBufferRange range = arena.Allocate(r, "t");
            Assert.True(range.Length >= r + GpuArena.TailPadding);
        }
        Assert.Equal(GpuArena.Simulate(requests, chunk), arena.ReservedBytes);
    }

    [SkippableFact]
    public void ReservedArenaCreatesTheLargestBuffersFirstAndHandsOutThePackedRanges()
    {
        GpuDevice gpu = fixture.Require();
        const ulong chunk = 1UL << 20;
        ulong[] requests = [300 << 10, 3UL << 20, 500 << 10, 600 << 10, 2UL << 20, 100 << 10];
        using var arena = new GpuArena(gpu, "packed-test", chunk);
        arena.Reserve(requests, chunk);
        (List<ulong> sizes, (int Buffer, ulong Offset)[] places) = GpuArena.Pack(requests, chunk);
        Assert.Equal(sizes.OrderByDescending(s => s), arena.Chunks.Select(c => c.Size));
        var data = new byte[requests.Length][];
        var ranges = new GpuBufferRange[requests.Length];
        for (int i = 0; i < requests.Length; i++)
        {
            ranges[i] = arena.Allocate(requests[i], $"t{i}");
            Assert.Equal(places[i].Offset, ranges[i].Offset);
            data[i] = Enumerable.Range(0, 256).Select(x => (byte)(x * 7 + i)).ToArray();
            gpu.Upload(ranges[i].Buffer, data[i], ranges[i].Offset);
        }
        Assert.Equal(GpuArena.Packed(requests, chunk), arena.ReservedBytes);
        for (int i = 0; i < requests.Length; i++)
        {
            Assert.Equal(data[i], gpu.Readback<byte>(ranges[i].Buffer, 256, ranges[i].Offset));
        }
        // A request off the layout still gets memory.
        Assert.True(arena.Allocate(1000, "extra").Length >= 1000);
    }

    /// <summary>A wait that times out inside Submit (allocator still busy) leaves the device unusable: it must be
    /// marked lost (DeviceRemovedException) instead of leaving a closed, un-reset list behind.</summary>
    [SkippableFact]
    public void SubmitWaitTimeoutMarksDeviceLost()
    {
        fixture.Require();
        var gpu = new GpuDevice(new GpuDeviceOptions { FramesInFlight = 2, WaitTimeout = TimeSpan.Zero });
        var kernels = new GpuKernels(gpu);
        const int count = 16 << 20;
        GpuBuffer g = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.Device, "g");
        GpuBuffer u = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.Device, "u");
        try
        {
            DeviceRemovedException? lost = null;
            for (int attempt = 0; attempt < 20 && lost is null; attempt++)
            {
                try
                {
                    for (int i = 0; i < 8; i++)
                    {
                        kernels.SiluMul(g, u, count);
                    }
                    gpu.Submit("heavy"); // waits (zero timeout) for the allocator two submissions back
                }
                catch (DeviceRemovedException e)
                {
                    lost = e;
                }
            }
            Assert.NotNull(lost);
            Assert.True(gpu.IsLost);
            Assert.Throws<DeviceRemovedException>(() => kernels.SiluMul(g, u, count));
        }
        finally
        {
            // The GPU is not really removed: Dispose waits for the submitted work before releasing anything.
            gpu.Dispose();
            g.Dispose();
            u.Dispose();
        }
    }

    /// <summary>A copy on the copy queue held behind compute work (<see cref="GpuDevice.CopyAfter"/>) keeps its
    /// source alive when the source is disposed right away, the next compute submission sees the copied bytes, and a
    /// device disposed with such a copy in flight (a cancelled prefill unloading) waits for it before releasing
    /// anything.</summary>
    [SkippableFact]
    public void CopyQueueReleasesWaitForTheirCopies()
    {
        fixture.Require();
        var gpu = new GpuDevice();
        try
        {
            var kernels = new GpuKernels(gpu);
            const int count = 16 << 20;
            using GpuBuffer g = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.Device, "g");
            using GpuBuffer u = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.Device, "u");
            using GpuBuffer dst = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.Device, "dst");
            float[] data = Enumerable.Range(0, count).Select(i => i * 0.25f).ToArray();
            ulong Heavy()
            {
                for (int i = 0; i < 8; i++)
                {
                    kernels.SiluMul(g, u, count);
                }
                return gpu.Submit("heavy");
            }

            GpuBuffer src = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.HostVisible, "src");
            gpu.Upload<float>(src, data);
            gpu.CopyAfter(Heavy());
            gpu.QueueCopy(dst.Slice(0, dst.Size), src.Slice(0, src.Size));
            src.Dispose();
            gpu.Flush();
            Assert.Equal(data, gpu.Readback<float>(dst, count));

            GpuBuffer src2 = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.HostVisible, "src2");
            GpuBuffer dst2 = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.Device, "dst2");
            gpu.CopyAfter(Heavy());
            gpu.QueueCopy(dst2.Slice(0, dst2.Size), src2.Slice(0, src2.Size));
            src2.Dispose();
            dst2.Dispose();
        }
        finally
        {
            gpu.Dispose();
        }
    }

    /// <summary>A detached copy (decode's background uploads) runs after the compute work recorded before it, which
    /// still reads the old bytes, a reader ordered by <see cref="GpuDevice.RequestCopyWait"/> sees the new ones, and
    /// discarded compute work leaves the copy complete (its destination may be handed out again at once).</summary>
    [SkippableFact]
    public void DetachedCopiesRunAfterTheOpenList()
    {
        fixture.Require();
        var gpu = new GpuDevice();
        try
        {
            const int count = 16 << 20;
            float[] oldData = Enumerable.Range(0, count).Select(i => i * 0.5f).ToArray();
            float[] newData = Enumerable.Range(0, count).Select(i => -i * 0.25f).ToArray();
            using GpuBuffer slot = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.Device, "slot");
            using GpuBuffer before = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.Device, "before");
            using GpuBuffer after = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.Device, "after");
            using GpuBuffer staging = gpu.CreateBuffer((ulong)count * 4, GpuBufferKind.HostVisible, "staging");
            gpu.Upload<float>(slot, oldData);
            gpu.Upload<float>(staging, newData);

            gpu.Copy(before.Slice(0, before.Size), slot.Slice(0, slot.Size)); // a reader of the old expert
            ulong fence = gpu.QueueCopy(slot.Slice(0, slot.Size), staging.Slice(0, staging.Size), detached: true);
            Assert.False(gpu.CopySubmitted(fence));
            gpu.Submit("readers");
            Assert.True(gpu.CopySubmitted(fence));
            gpu.RequestCopyWait(fence);
            gpu.Copy(after.Slice(0, after.Size), slot.Slice(0, slot.Size)); // a reader of the new one
            gpu.Flush();
            Assert.Equal(oldData, gpu.Readback<float>(before, count));
            Assert.Equal(newData, gpu.Readback<float>(after, count));

            // Discarded readers: the copy still runs, and is complete when the discard returns.
            gpu.Upload<float>(staging, oldData);
            gpu.Copy(before.Slice(0, before.Size), slot.Slice(0, slot.Size));
            fence = gpu.QueueCopy(slot.Slice(0, slot.Size), staging.Slice(0, staging.Size), detached: true);
            gpu.DiscardPendingWork();
            Assert.True(gpu.CopyComplete(fence));
            Assert.Equal(oldData, gpu.Readback<float>(slot, count));
        }
        finally
        {
            gpu.Dispose();
        }
    }

    [SkippableFact]
    public void TransfersAreNotCountedAsSubmissions()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        using GpuBuffer a = gpu.CreateBuffer(4096, GpuBufferKind.Device, "a");
        using GpuBuffer b = gpu.CreateBuffer(4096, GpuBufferKind.Device, "b");
        ulong count = gpu.SubmissionCount;
        gpu.Upload<float>(a, new float[1024]);
        gpu.Readback<float>(a, 16);
        Assert.Equal(count, gpu.SubmissionCount);
        kernels.SiluMul(a, b, 1024);
        gpu.Flush();
        Assert.Equal(count + 1, gpu.SubmissionCount);
        gpu.SetResidencyPriority(a, Vortice.Direct3D12.ResidencyPriority.High);
    }

    /// <summary>A tiled buffer (the KV cache's storage) grows and shrinks in place: rows written before a growth read
    /// back after it and after a shrink that keeps them, no heap holds more than 64 MiB, and a shrink keeps the heaps
    /// that still hold kept rows.</summary>
    [SkippableFact]
    public void TiledBufferGrowsAndShrinksInPlace()
    {
        GpuDevice gpu = fixture.Require();
        Skip.IfNot(gpu.TiledBuffers, "no tiled buffers on this adapter");
        const ulong MiB = 1UL << 20;
        using GpuBuffer b = gpu.CreateTiledBuffer(200 * MiB, 1 * MiB, "tiled-test");
        Assert.True(b.Tiled);
        Assert.Equal(200 * MiB, b.Size);
        Assert.Equal(1 * MiB, b.MappedBytes);
        var rng = new Random(64);
        byte[] head = new byte[1 << 20];
        byte[] tail = new byte[1 << 20];
        rng.NextBytes(head);
        rng.NextBytes(tail);
        gpu.Upload(b, head);
        gpu.MapTiles(b, 150 * MiB);
        Assert.Equal(150 * MiB, b.MappedBytes);
        Assert.All(b.Heaps!, h => Assert.True(h.Tiles * GpuDevice.TileBytes <= GpuDevice.TileHeapBytes));
        Assert.Equal(4, b.Heaps!.Count); // 1 + 64 + 64 + 21 MiB
        gpu.Upload(b, tail, 140 * MiB);
        Assert.Equal(head, gpu.Readback<byte>(b, head.Length));
        Assert.Equal(tail, gpu.Readback<byte>(b, tail.Length, 140 * MiB));

        gpu.MapTiles(b, 2 * MiB); // keeps the 1 MiB heap and the 64 MiB one the second MiB lies in
        Assert.Equal(65 * MiB, b.MappedBytes);
        Assert.Equal(head, gpu.Readback<byte>(b, head.Length));
        gpu.MapTiles(b, 100 * MiB);
        Assert.Equal(100 * MiB, b.MappedBytes);
        Assert.Equal(head, gpu.Readback<byte>(b, head.Length));
    }

    /// <summary>A GPU KV layer keeps its rows across a growth and a shrink (tiled buffers where the adapter has them,
    /// else new buffers and a copy).</summary>
    [SkippableFact]
    public void KvLayerKeepsRowsAcrossResize()
    {
        GpuDevice gpu = fixture.Require();
        const int kvDim = 256, length = 3000;
        using var layer = new GpuKvLayer(gpu, 0, 70000, kvDim * 2, kvDim * 2);
        var rng = new Random(3);
        byte[] k = new byte[length * kvDim * 2];
        byte[] v = new byte[length * kvDim * 2];
        rng.NextBytes(k);
        rng.NextBytes(v);
        layer.Load(new KvLayerState { Length = length, K = k, V = v });
        long small = layer.Bytes;
        layer.Resize(65536, length);
        Assert.Equal(65536, layer.Allocated);
        Assert.True(layer.Bytes >= 2L * 65536 * kvDim * 2);
        KvLayerState grown = layer.Save(length);
        Assert.Equal(k, grown.K);
        Assert.Equal(v, grown.V);
        layer.Resize(4096, length);
        Assert.Equal(4096, layer.Allocated);
        Assert.True(layer.Bytes < 2L * 65536 * kvDim * 2, $"{layer.Bytes} bytes after the shrink");
        KvLayerState shrunk = layer.Save(length);
        Assert.Equal(k, shrunk.K);
        Assert.Equal(v, shrunk.V);
        output.WriteLine($"tiled {layer.K.Tiled}: {small >> 20} -> {grown.Length} rows, {layer.Bytes >> 20} MiB after the shrink");
    }

    /// <summary>A growth or shrink into new buffers whose copies cannot be submitted leaves a KV layer as it was, and the next
    /// one works: K/V alone, and a QSA layer with its indexer keys, which submits twice.</summary>
    [SkippableTheory]
    [InlineData(false, "kv resize")]
    [InlineData(true, "kv resize")]
    [InlineData(true, "kv index resize")]
    public void AFailedResizeKeepsTheRows(bool qsa, string failing)
    {
        GpuDevice gpu = fixture.Require();
        const int length = 3000, dim = 64, ratio = 4;
        ModelConfig c = PlannerInputs.Dense8B().Config with
        {
            Qwen4 = new Qwen4Config
            {
                HcCount = 4, HcLowRank = 1, CompressRatios = [ratio], CompressRatio = ratio,
                IndexerHeads = 1, IndexerDim = dim, IndexerTopK = 8,
            },
        };
        int rowBytes = c.KvDim * 2;
        gpu.CommittedBuffersForTest = true;
        try
        {
            using IKvLayer layer = qsa ? new GpuQsaKvLayer(gpu, 0, 20000, c, indexed: true) : new GpuKvLayer(gpu, 0, 20000, rowBytes, rowBytes);
            var rng = new Random(5);
            byte[] Bytes(int n)
            {
                byte[] b = new byte[n];
                rng.NextBytes(b);
                return b;
            }
            ushort[] Halves(int n) => Enumerable.Range(0, n).Select(_ => (ushort)rng.Next(1, 30000)).ToArray();
            ushort[] pooled = Halves((length / ratio + 1) * dim);
            pooled.AsSpan(length / ratio * dim).Clear(); // the pool that is not complete is saved as zeros
            layer.Load(new KvLayerState
            {
                Length = length, K = Bytes(length * rowBytes), V = Bytes(length * rowBytes),
                IndexRaw = qsa ? Halves(length * dim) : null, IndexPooled = qsa ? pooled[..(CpuQsaKvLayer.PoolsOf(length, ratio, 20000 / ratio + 1) * dim)] : null,
            });
            KvLayerState expected = layer.Save(length);
            void Same()
            {
                KvLayerState now = layer.Save(length);
                Assert.Equal(expected.K, now.K);
                Assert.Equal(expected.V, now.V);
                Assert.Equal(expected.IndexRaw, now.IndexRaw);
                Assert.Equal(expected.IndexPooled, now.IndexPooled);
            }
            foreach (int positions in new[] { 16384, 8192 }) // up from 4096, then down
            {
                (int allocated, long bytes) = (layer.Allocated, layer.Bytes);
                gpu.FailSubmitForTest = what => what == failing;
                try
                {
                    Assert.Throws<InvalidOperationException>(() => layer.Resize(positions, length));
                }
                finally
                {
                    gpu.FailSubmitForTest = null;
                }
                Assert.Equal((allocated, bytes), (layer.Allocated, layer.Bytes));
                Same();
                layer.Resize(positions, length);
                Assert.Equal(positions, layer.Allocated);
                Same();
            }
        }
        finally
        {
            gpu.CommittedBuffersForTest = false;
        }
    }

    [SkippableFact]
    public void HostVisibleReadbackGoesThroughACopy()
    {
        GpuDevice gpu = fixture.Require();
        using GpuBuffer hv = gpu.CreateBuffer(4096, GpuBufferKind.HostVisible, "hv");
        float[] data = Enumerable.Range(0, 1024).Select(i => i * 0.5f).ToArray();
        gpu.Upload<float>(hv, data);
        Assert.Equal(data, gpu.Readback<float>(hv, 1024));
    }

    [SkippableFact]
    public void QkNormRopeRejectsHeadDimsWithoutPowerOfTwoThreads()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        using GpuBuffer x = gpu.CreateBuffer(1 << 20, GpuBufferKind.Device, "x");
        using GpuBuffer y = gpu.CreateBuffer(1 << 20, GpuBufferKind.Device, "y");
        // 96 is a multiple of 8 but 96 / 4 = 24 threads would break the tree reduction.
        Assert.Throws<ArgumentException>(() => kernels.QkNormRope(x, x, x, x, x, y, y, 1, 0, 1, 1, 96, 1e-6f));
        gpu.DiscardPendingWork();
    }

    /// <summary>Output tensors with more rows than the vocabulary (padded heads) used to throw "logits buffer too
    /// small": the heads now compute every row and return the first vocab of each.</summary>
    [Trait("Category", "Model")]
    [SkippableFact]
    public void OutputHeadsWithMoreRowsThanVocabulary()
    {
        GpuDevice gpu = fixture.Require();
        using GgufFile file = GgufFile.Open(TestModels.Require(TestModels.Qwen3_06B));
        ModelConfig full = ModelArchitectures.ReadConfig(file);
        ModelConfig small = full with { VocabSize = full.VocabSize - 1000 };
        int m = 2;
        var hidden = new HiddenState(m, full.EmbeddingLength);
        hidden.Resize(m);
        var rng = new Random(3);
        for (int i = 0; i < hidden.Span.Length; i++)
        {
            hidden.Span[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        float[] reference = new float[m * full.VocabSize];
        float[] cut = new float[m * small.VocabSize];
        using (var cpuFull = new CpuBackend(full, 4))
        using (var cpuSmall = new CpuBackend(small, 4))
        {
            new CpuOutputHead(cpuFull, file).Logits(hidden, [0, 1], reference);
            new CpuOutputHead(cpuSmall, file).Logits(hidden, [0, 1], cut);
        }
        for (int r = 0; r < m; r++)
        {
            Assert.Equal(reference.AsSpan(r * full.VocabSize, small.VocabSize).ToArray(),
                cut.AsSpan(r * small.VocabSize, small.VocabSize).ToArray());
        }

        using var gpuSmall = new GpuBackend(gpu, small, 4, ModelArchitectures.Of(small).GpuScratch(small), ownsDevice: false);
        using var pool = new CpuThreadPool(4);
        using var head = new GpuOutputHead(gpuSmall, pool, file);
        float[] gpuCut = new float[m * small.VocabSize];
        head.Logits(hidden, [0, 1], gpuCut);
        double err = ErrorMetrics.MaxRel(gpuCut, cut);
        output.WriteLine($"gpu vs cpu (padded head) rel err {err:E2}");
        Assert.True(err < 2e-2, $"{err}");
    }

    [Trait("Category", "Model")]
    [SkippableFact]
    public void KvBeyondTheBudgetFailsClearly()
    {
        GpuDevice gpu = fixture.Require();
        using GgufFile file = GgufFile.Open(TestModels.Require(TestModels.Qwen3_06B));
        ModelConfig cfg = ModelArchitectures.ReadConfig(file);
        using var backend = new GpuBackend(gpu, cfg, 4, ModelArchitectures.Of(cfg).GpuScratch(cfg), ownsDevice: false);
        (_, ulong budget, _) = gpu.VideoMemory();
        Skip.If(budget == 0, "no budget reported");
        var e = Assert.Throws<OutOfVideoMemoryException>(() => backend.CheckKvBudget(budget));
        Assert.Contains("KV cache", e.Message);
        backend.CheckKvBudget(1 << 20);
    }
}
