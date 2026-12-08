using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Device-independent checks of the robustness fixes: shader binding parsing, attention slicing, arena
/// simulation, planner accounting, KV bookkeeping.</summary>
public class RobustnessTests
{
    [Fact]
    public void BindingParserPacksConstantsAndIgnoresComments()
    {
        const string source = """
            // ByteAddressBuffer Gone : register(t9);
            /* RWByteAddressBuffer Gone2 : register(u7);
               cbuffer Fake : register(b0) { uint x; }; */
            cbuffer Constants : register(b0)
            {
                uint a;      // dword 0
                float2 b;    // 1-2
                float3 c;    // would straddle: 4-6
                uint d[2];   /* arrays start a register: 8, 12 */
                uint e, f;   // 13, 14
            };
            ByteAddressBuffer A : register(t0);
            ByteAddressBuffer B : register( t2 );
            RWByteAddressBuffer C : register(u1);
            """;
        (int constants, int srvs, int uavs) = ShaderCompiler.ParseBindings(source);
        Assert.Equal(15, constants);
        Assert.Equal(3, srvs);
        Assert.Equal(2, uavs);
    }

    [Fact]
    public void BindingParserFollowsPreprocessorConditionals()
    {
        const string source = """
            cbuffer Constants : register(b0)
            {
                uint a;
            #if EXTRA
                uint4 more;
            #endif
            };
            ByteAddressBuffer A : register(t0);
            #if EXTRA
            ByteAddressBuffer E : register(t3);
            #endif
            RWByteAddressBuffer O : register(u0);
            [numthreads(1, 1, 1)] void main() { O.Store(0, A.Load(0) + a); }
            """;
        string? off = ShaderCompiler.Preprocess(source, new Dictionary<string, string> { ["EXTRA"] = "0" });
        string? on = ShaderCompiler.Preprocess(source, new Dictionary<string, string> { ["EXTRA"] = "1" });
        Assert.NotNull(off);
        Assert.NotNull(on);
        Assert.Equal((1, 1, 1), ShaderCompiler.ParseBindings(off!));
        Assert.Equal((8, 4, 1), ShaderCompiler.ParseBindings(on!));
    }

    [Fact]
    public void AttentionSlicesStayWithinBudget()
    {
        // 2048-token prefill at the end of a 32K context, 32 heads: far over one budget.
        int n = 2048, pos0 = 30720, heads = 32;
        long budget = GpuKernels.DefaultAttentionWorkBudget;
        var slices = GpuKernels.AttentionSlices(n, pos0, heads, budget).ToList();
        Assert.True(slices.Count > 1);
        int next = 0;
        foreach ((int t0, int count) in slices)
        {
            Assert.Equal(next, t0);
            long work = 0;
            for (int t = t0; t < t0 + count; t++)
            {
                work += (long)(pos0 + t + 1) * heads;
            }
            Assert.True(count == 1 || work <= budget, $"slice {t0}+{count}: {work}");
            next = t0 + count;
        }
        Assert.Equal(n, next);
        // Ordinary prefill stays one pass.
        Assert.Single(GpuKernels.AttentionSlices(256, 0, 32, budget));
        // A budget smaller than one token still makes progress.
        Assert.Equal(5, GpuKernels.AttentionSlices(5, 100, 8, 1).Count());
    }

    [Fact]
    public void ArenaSimulationCountsChunkTailsAndDedicatedBuffers()
    {
        const ulong chunk = 1UL << 20;
        // 600 KiB + 600 KiB do not share a 1 MiB chunk: the first chunk's tail is wasted.
        ulong[] requests = [600 << 10, 600 << 10, 3UL << 20, 100 << 10];
        ulong sum = requests.Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));
        ulong simulated = GpuArena.Simulate(requests, chunk);
        Assert.True(simulated > (ulong)(600 << 10) * 2 + (3UL << 20), $"{simulated}");
        // A single chunk sized for everything would have needed only the footprint sum.
        Assert.True(simulated >= sum - 4 * GpuArena.Alignment, $"{simulated} vs {sum}");
    }

    [Fact]
    public void PlannerReservesKvPerSessionAndHonoursHeadSupport()
    {
        ModelInventory inv = MoeTests.Synthetic(28, moe: false);
        var hw = new HardwareInfo { Adapter = "test", GpuAvailable = true, VramBudget = 64UL << 30, RamAvailable = 16UL << 30 };
        PlacementPlan one = PlacementSolver.Solve(inv, hw, new PlanOptions { ContextSize = 4096 });
        PlacementPlan three = PlacementSolver.Solve(inv, hw, new PlanOptions { ContextSize = 4096, Sessions = 3 });
        Assert.Equal(3 * one.KvBytes, three.KvBytes);
        Assert.True(one.HeadOnGpu);
        PlacementPlan noHead = PlacementSolver.Solve(inv with { HeadGpuSupported = false }, hw, new PlanOptions { ContextSize = 4096 });
        Assert.False(noHead.HeadOnGpu);
        Assert.Equal(28, noHead.GpuLayers);

        // With arena request lists the solver simulates chunking: 28 layers of 600 MiB + 600 MiB tensors waste most
        // of every 1 GiB chunk, which the footprint sum ignores.
        ulong t = 600UL << 20;
        ModelInventory chunky = inv with
        {
            LayerArenaRequests = Enumerable.Range(0, 28).Select(_ => new[] { 8192UL, t }).ToArray(),
            HeadArenaRequests = [8192UL, 250UL << 20],
        };
        Assert.True(chunky.ArenaBytes(28, true) >= 28UL * (1UL << 30) - (1UL << 30));
        Assert.True(inv.ArenaBytes(28, true) < chunky.ArenaBytes(28, true));
        // A budget the footprint sum fits but the simulated arena does not: fewer layers.
        var tight = hw with { VramBudget = 24UL << 30 };
        PlacementPlan p = PlacementSolver.Solve(chunky, tight, new PlanOptions { ContextSize = 4096 });
        Assert.True(p.GpuLayers < 28);
        Assert.True(p.TotalBytes <= p.AvailableBytes);
    }

    [Fact]
    public void LoadWarningsFlagOverBudgetUsage()
    {
        Assert.Empty(GpuModel.LoadWarnings(100, 100, 10, 20));
        Assert.Single(GpuModel.LoadWarnings(200, 100, 10, 20));
        Assert.Single(GpuModel.LoadWarnings(100, 100, 30, 20));
    }
}

/// <summary>GPU-side robustness: long-context attention slicing, arena simulation vs. real allocation, submit
/// timeouts, transfers, guards, padded output heads.</summary>
[Collection("gpu")]
public unsafe class RobustnessGpuTests(GpuFixture fixture, ITestOutputHelper output)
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
    [SkippableFact]
    public void OutputHeadsWithMoreRowsThanVocabulary()
    {
        GpuDevice gpu = fixture.Require();
        using GgufFile file = GgufFile.Open(TestModels.Require(TestModels.Qwen3_06B));
        ModelConfig full = ModelConfig.FromGguf(file);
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

        using var gpuSmall = new GpuBackend(gpu, small, 4, ownsDevice: false);
        using var head = new GpuOutputHead(gpuSmall, file);
        float[] gpuCut = new float[m * small.VocabSize];
        head.Logits(hidden, [0, 1], gpuCut);
        double err = QuantRandom.RelError(gpuCut, cut);
        output.WriteLine($"gpu vs cpu (padded head) rel err {err:E2}");
        Assert.True(err < 2e-2, $"{err}");
    }

    [SkippableFact]
    public void KvBeyondTheBudgetFailsClearly()
    {
        GpuDevice gpu = fixture.Require();
        using GgufFile file = GgufFile.Open(TestModels.Require(TestModels.Qwen3_06B));
        using var backend = new GpuBackend(gpu, ModelConfig.FromGguf(file), 4, ownsDevice: false);
        (_, ulong budget, _) = gpu.VideoMemory();
        Skip.If(budget == 0, "no budget reported");
        var e = Assert.Throws<OutOfVideoMemoryException>(() => backend.CheckKvBudget(budget));
        Assert.Contains("KV cache", e.Message);
        backend.CheckKvBudget(1 << 20);
    }
}

/// <summary>Long-context prefill end to end: Qwen3-0.6B with an 8K context, a ~7K-token prompt in 512-token
/// batches (several attention slices per layer at the end) on the GPU against the CPU engine.
/// Slow (CPU prefill of 7K tokens): set DLLM_SLOW_TESTS=1.</summary>
[Collection("gpu")]
public class LongContextTests(GpuFixture gpu, ITestOutputHelper output)
{
    [SkippableFact]
    public void LongPrefillAt8KMatchesCpu()
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DLLM_SLOW_TESTS") == "1", "set DLLM_SLOW_TESTS=1");
        gpu.Require();
        TestModels.Require(TestModels.Qwen3_06B);
        var options = new EngineOptions { ContextSize = 8192, BatchSize = 512, Log = _ => { } };
        using Engine gpuEngine = Engine.Load(TestModels.Qwen3_06B, options with { Backend = ComputeBackend.Gpu });
        Assert.Equal(ComputeBackend.Gpu, gpuEngine.Backend);
        string text = string.Concat(Enumerable.Range(0, 400).Select(i =>
            $"Item {i}: the {(i % 7 == 0 ? "red" : "blue")} box number {i * 37 % 1000} sits on shelf {i % 13}. "));
        List<int> prompt = gpuEngine.Tokenizer.Encode(text);
        prompt = prompt.Take(Math.Min(prompt.Count, 8000)).ToList();
        Assert.True(prompt.Count > 6000, $"{prompt.Count} tokens");
        using Session gs = gpuEngine.CreateSession();
        float[] g = gs.Sync(prompt, out _);

        using Engine cpuEngine = Engine.Load(TestModels.Qwen3_06B, options with { Backend = ComputeBackend.Cpu });
        using Session cs = cpuEngine.CreateSession();
        float[] c = cs.Sync(prompt, out _);
        float diff = g.Zip(c).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"{prompt.Count} tokens: max |logit diff| gpu vs cpu {diff}, top-1 {Array.IndexOf(g, g.Max())} vs {Array.IndexOf(c, c.Max())}");
        Assert.Equal(Array.IndexOf(c, c.Max()), Array.IndexOf(g, g.Max()));
        Assert.True(diff < 1.0f, $"{diff}");
    }
}

/// <summary>Device loss and engine lifetime on Qwen3-0.6B with every layer on the GPU. Each test loads its own
/// engine because recovery replaces the model.</summary>
[Collection("gpu")]
public class DeviceLossTests(GpuFixture gpu, ITestOutputHelper output)
{
    private static Engine Load(ComputeBackend backend = ComputeBackend.Gpu) =>
        Engine.Load(TestModels.Qwen3_06B, new EngineOptions { ContextSize = 512, BatchSize = 128, Backend = backend, Log = _ => { } });

    private void RequireGpuModel()
    {
        gpu.Require();
        TestModels.Require(TestModels.Qwen3_06B);
    }

    [SkippableFact]
    public void SimulatedLossInvalidatesSessionsAndRecovers()
    {
        RequireGpuModel();
        using Engine engine = Load();
        Assert.Equal(ComputeBackend.Gpu, engine.Backend);
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        float[] before = s.Sync(prompt, out _);

        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Sync([.. prompt, 12095], out _));
        Assert.True(engine.IsDeviceLost);
        Assert.Empty(s.Tokens);

        // The next request rebuilds the device (AutoRecoverDevice) and re-prefills everything.
        float[] after = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.False(engine.IsDeviceLost);
        Assert.Equal(1, engine.Recoveries);
        Assert.Equal(ComputeBackend.Gpu, engine.Backend);
        Assert.Equal(prompt, s.Tokens);
        Assert.Equal(prompt.Count, s.Kv.Length);
        float diff = before.Zip(after).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"max |logit diff| before/after recovery: {diff}");
        Assert.True(diff < 1e-3f, $"{diff}");

        // Sessions created before the loss keep working too.
        using Session other = engine.CreateSession();
        float[] fresh = other.Sync(prompt, out _);
        Assert.Equal(Array.IndexOf(before, before.Max()), Array.IndexOf(fresh, fresh.Max()));
    }

    [SkippableFact]
    public void RecoveryFallsBackToTheCpu()
    {
        RequireGpuModel();
        using Engine engine = Load();
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("The capital of France is");
        float[] gpuLogits = s.Sync(prompt, out _);
        engine.FailGpuBuildForTest = true;
        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Eval([12095]));
        Assert.False(engine.RecoverDevice());
        Assert.Equal(ComputeBackend.Cpu, engine.Backend);
        Assert.Null(engine.Placement);
        float[] cpuLogits = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(Array.IndexOf(gpuLogits, gpuLogits.Max()), Array.IndexOf(cpuLogits, cpuLogits.Max()));
    }

    /// <summary>Disposing the engine while another thread generates cancels the generation and waits for it, instead
    /// of freeing D3D12 objects the forward pass is using.</summary>
    [SkippableFact]
    public async Task DisposeDuringGenerationCancelsAndWaits()
    {
        RequireGpuModel();
        Engine engine = Load();
        Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode("Write a very long story about a dragon.");
        var first = new TaskCompletionSource();
        Task run = Task.Run(async () =>
        {
            await foreach (TokenPiece _ in s.GenerateAsync(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 400 }))
            {
                first.TrySetResult();
            }
        });
        await first.Task.WaitAsync(TimeSpan.FromSeconds(60));
        engine.Dispose();
        Exception? e = await Record.ExceptionAsync(() => run);
        output.WriteLine(e?.GetType().Name ?? "completed");
        Assert.True(e is OperationCanceledException or ObjectDisposedException, e?.ToString());
        Assert.Throws<ObjectDisposedException>(() => s.Eval([1]));
        s.Dispose();
    }
}
