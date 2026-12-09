using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>GPU-side robustness: long-context attention slicing, arena simulation vs. real allocation, submit
/// timeouts, transfers, guards, padded output heads.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public unsafe class GpuDeviceTests(GpuFixture fixture, ITestOutputHelper output)
{
    private static GpuBuffer Buffer<T>(GpuDevice gpu, ReadOnlySpan<T> data, string name) where T : unmanaged
    {
        GpuBuffer b = gpu.CreateBuffer((ulong)(data.Length * sizeof(T)) + 16, GpuBufferKind.Device, name);
        gpu.Upload(b, data);
        return b;
    }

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
        kernels.AttentionWorkBudget = 1L << 21; // ~8000 keys x 4 heads x 64 tokens
        kernels.Attention(qb, kb, vb, split, pb, maxSlots, n, pos0, nHead, nKv, hd);
        int passes = kernels.LastAttentionPasses;
        output.WriteLine($"{passes} passes, {gpu.SubmissionCount - before} submissions in between");
        Assert.True(passes >= 4, $"{passes} passes");
        Assert.Equal((ulong)(passes - 1), gpu.SubmissionCount - before);
        gpu.Flush();
        float[] gotWhole = gpu.Readback<float>(whole, n * qDim);
        float[] gotSplit = gpu.Readback<float>(split, n * qDim);

        var expected = new float[n * qDim];
        float scale = 1f / MathF.Sqrt(hd);
        Parallel.For(0, n * nHead, th =>
        {
            int t = th / nHead, h = th % nHead;
            int len = pos0 + t + 1;
            int kvh = h / (nHead / nKv);
            var s = new double[len];
            double max = double.NegativeInfinity;
            for (int j = 0; j < len; j++)
            {
                double dot = 0;
                for (int d = 0; d < hd; d++)
                {
                    dot += q[t * qDim + h * hd + d] * Fp16.ToFloat(kCache[j * kvDim + kvh * hd + d]);
                }
                s[j] = dot * scale;
                max = Math.Max(max, s[j]);
            }
            double sum = 0;
            var o = new double[hd];
            for (int j = 0; j < len; j++)
            {
                double p = Math.Exp(s[j] - max);
                sum += p;
                for (int d = 0; d < hd; d++)
                {
                    o[d] += p * Fp16.ToFloat(vCache[j * kvDim + kvh * hd + d]);
                }
            }
            for (int d = 0; d < hd; d++)
            {
                expected[t * qDim + h * hd + d] = (float)(o[d] / sum);
            }
        });
        double errWhole = QuantRandom.RelError(gotWhole, expected);
        double errSplit = QuantRandom.RelError(gotSplit, expected);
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
        Assert.Throws<ArgumentException>(() => kernels.QkNormRope(x, x, x, x, x, y, y, 1, 0, 1, 1, 96, 1e-6f, false));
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
        using var head = new GpuOutputHead(gpuSmall, file);
        float[] gpuCut = new float[m * small.VocabSize];
        head.Logits(hidden, [0, 1], gpuCut);
        double err = QuantRandom.RelError(gpuCut, cut);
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
