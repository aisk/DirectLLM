using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The GPU MoE block against the CPU MoE block on the generated <see cref="SyntheticModels.Qwen3Moe"/> and
/// <see cref="SyntheticModels.Qwen35Moe"/>, in every expert mode (resident, slot cache with uploads, slot cache with CPU
/// misses, a cache too small for a prefill batch (run in passes), CPU), for decode (one matvec per pair) and prefill
/// (grouped GEMM) batches. As in GpuBlockTests, the CPU quantizes activations (Q8_K) and the GPU does not, so the blocks
/// agree to about 2e-2 on these random weights; wiring mistakes give O(1) errors. Compared is the block's update of the
/// hidden state (the residual would hide errors).</summary>
public abstract class MoeChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData(ExpertMode.Resident, ExpertMissPolicy.Upload, 0)]
    [InlineData(ExpertMode.Cache, ExpertMissPolicy.Upload, 64)]
    [InlineData(ExpertMode.Cache, ExpertMissPolicy.Cpu, 16)]
    [InlineData(ExpertMode.Cache, ExpertMissPolicy.Upload, 16)]
    [InlineData(ExpertMode.Cache, ExpertMissPolicy.Cpu, 3)] // fewer slots than GPU layers: no per-layer partitions
    [InlineData(ExpertMode.Cpu, ExpertMissPolicy.Upload, 0)]
    public void MoeBlockMatchesCpu(Enum modeArg, Enum policyArg, int slots)
    {
        ExpertMode mode = (ExpertMode)modeArg;
        ExpertMissPolicy policy = (ExpertMissPolicy)policyArg;
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        // Layer 1 has Q6_K down experts, layer 2 Q4_K (the file alternates, as Q4_K_M files do).
        using var cpu = new CpuBackend(c, 8);
        using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
        {
            Mode = mode,
            CacheSlots = slots,
            DecodeMissPolicy = policy,
            PrefillMissPolicy = policy,
        }, 4);
        foreach (int layer in new[] { 1, 2 })
        {
            using var gpuMoe = GpuPreNormBlock.Moe(gpu, shared, f, layer);
            using var cpuMoe = CpuPreNormBlock.Moe(cpu, f, layer);
            using var kv = new KvCache([], 0);
            var ctx = new BlockContext(0, kv, default);
            // Decode steps (the second and third reuse cached experts), then a prefill batch.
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
                double err = ErrorMetrics.L2Rel(dg, dc);
                output.WriteLine($"{mode}/{policy} slots {slots}, layer {layer}, n {n}: rel err of the update {err:E2}");
                Assert.True(err < 3e-2, $"layer {layer}, n {n}: rel err {err}");
            }
        }
        ExpertStatsSnapshot s = shared.Stats.Snapshot();
        output.WriteLine(s.ToString());
        if (mode == ExpertMode.Cache)
        {
            Assert.True(s.Hits > 0, "the repeated decode step must hit the cache");
            Assert.True(s.Misses > 0);
            if (policy == ExpertMissPolicy.Cpu)
            {
                Assert.True(s.CpuExperts > 0);
            }
        }
    }

    /// <summary>A prefill batch whose GEMMs run in passes interleaved with the uploads (the hits first, then every
    /// <see cref="GpuMoeOptions.PrefillPassExperts"/> uploaded experts) gives the same bits as one pass after every
    /// upload: each pair's rows go through the same kernels and tiles. Also with a cache too small for the batch, whose
    /// passes reuse slots, with batches that hit experts of the one before, and with the uploads on the copy
    /// queue. A batch misses more experts than there are staging buffers.</summary>
    [SkippableTheory]
    [InlineData(64, false)]
    [InlineData(16, false)]
    [InlineData(64, true)]
    [InlineData(16, true)]
    public void PrefillPassesAreBitExact(int slots, bool copyQueue)
    {
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        float[][]? reference = null;
        foreach (int group in new[] { 0, 1, 3 })
        {
            using var cpu = new CpuBackend(c, 8);
            using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
            using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
            {
                Mode = ExpertMode.Cache,
                CacheSlots = slots,
                PrefillMissPolicy = ExpertMissPolicy.Upload,
                PrefillPassExperts = group,
                CopyQueue = copyQueue,
            }, 4);
            var outputs = new List<float[]>();
            foreach (int layer in new[] { 1, 2 })
            {
                using var gpuMoe = GpuPreNormBlock.Moe(gpu, shared, f, layer);
                using var kv = new KvCache([], 0);
                var ctx = new BlockContext(0, kv, default);
                foreach ((int n, int seed) in new[] { (20, 3), (30, 4), (20, 3) })
                {
                    HiddenState h = RandomHidden(n, c.EmbeddingLength, 10 * layer + seed);
                    gpuMoe.Run(h, ctx);
                    outputs.Add(h.Span.ToArray());
                }
            }
            ExpertStatsSnapshot s = shared.Stats.Snapshot();
            output.WriteLine($"slots {slots}, group {group}: {s}");
            Assert.True(s.Hits > 0 && s.Misses > GpuMoeShared.StagingBuffers, s.ToString());
            if (reference is null)
            {
                reference = outputs.ToArray();
                continue;
            }
            for (int i = 0; i < reference.Length; i++)
            {
                Assert.True(reference[i].AsSpan().SequenceEqual(outputs[i]), $"group {group}, batch {i} differs");
            }
        }
    }

    /// <summary>Every way to cut the pairs into expert GEMM tiles (<see cref="ExpertTilePath"/>) gives the same bits, on
    /// the int8 GEMMs and the fp32 ones.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void ExpertTilePathsAreBitExact(bool int8)
    {
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        float[][]? reference = null;
        foreach (ExpertTilePath path in Enum.GetValues<ExpertTilePath>())
        {
            using var cpu = new CpuBackend(c, 8);
            KernelPaths paths = KernelPaths.Defaults(device.Caps) with { ExpertTiles = path };
            using var gpu = new GpuBackend(device, c, 256, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false,
                paths: int8 ? paths : paths with { Int8Classes = Int8GemmClass.None });
            using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
            {
                Mode = ExpertMode.Cache,
                CacheSlots = 32,
                PrefillMissPolicy = ExpertMissPolicy.Upload,
                PrefillPassExperts = 3,
            }, 4);
            using var gpuMoe = GpuPreNormBlock.Moe(gpu, shared, f, 1);
            using var kv = new KvCache([], 0);
            var outputs = new List<float[]>();
            foreach (int n in new[] { 256, 100, 9 })
            {
                HiddenState h = RandomHidden(n, c.EmbeddingLength, n);
                gpuMoe.Run(h, new BlockContext(0, kv, default));
                outputs.Add(h.Span.ToArray());
            }
            reference ??= [.. outputs];
            for (int i = 0; i < reference.Length; i++)
            {
                Assert.True(reference[i].AsSpan().SequenceEqual(outputs[i]), $"{path}, batch {i} differs");
            }
        }
    }

    /// <summary>A quantization scratch with room for the activations of all pairs but not for the input beside them gives
    /// the same bits: each pass then quantizes the input itself.</summary>
    [SkippableFact]
    public void ExpertGemmsWithoutRoomForTheInputCopyAreBitExact()
    {
        GpuDevice device = fixture.Require();
        Skip.IfNot(device.SupportsInt8Dot, "no int8 dot products");
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        const int n = 256;
        ulong input = GpuKernels.QuantizedActivationBytes(n, c.EmbeddingLength);
        ulong act = GpuKernels.QuantizedActivationBytes(n * c.ExpertUsedCount, c.ExpertFeedForwardLength);
        float[]? reference = null;
        foreach (ulong bytes in new[] { input + act, Math.Max(input, act) })
        {
            using var cpu = new CpuBackend(c, 8);
            using var gpu = new GpuBackend(device, c, n, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
            using GpuBuffer quant = device.CreateBuffer(bytes, GpuBufferKind.Device, "gemm-q8-test");
            gpu.Kernels.QuantScratch = quant;
            using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
            {
                Mode = ExpertMode.Cache,
                CacheSlots = 32,
                PrefillMissPolicy = ExpertMissPolicy.Upload,
                PrefillPassExperts = 3,
            }, 4);
            using var gpuMoe = GpuPreNormBlock.Moe(gpu, shared, f, 1);
            using var kv = new KvCache([], 0);
            HiddenState h = RandomHidden(n, c.EmbeddingLength, 5);
            gpuMoe.Run(h, new BlockContext(0, kv, default));
            float[] got = h.Span.ToArray();
            reference ??= got;
            Assert.Equal(reference, got);
        }
    }

    /// <summary>Qwen3.5 MoE (qwen35moe, <see cref="SyntheticModels.Qwen35Moe"/>: post_attention_norm before the router,
    /// Q5_K down experts, the gated shared expert): GpuMoeShared builds the CPU expert warmer from the model's FFN norm (it hard-coded
    /// ffn_norm.weight, so GPU init failed), and the GPU shared-expert MoE block matches the CPU one in CPU-expert mode
    /// and with the slot cache. The warmer predicts layers 1..3 in decode steps only: neither a prompt batch nor a
    /// one-token prompt batch warms, and layer 0 never does (it has no previous layer in the step).</summary>
    [SkippableTheory]
    [InlineData(ExpertMode.Cpu, 0)]
    [InlineData(ExpertMode.Cache, 64)]
    public void Qwen35MoeBlockMatchesCpuAndWarmsOnlyInDecode(Enum modeArg, int slots)
    {
        ExpertMode mode = (ExpertMode)modeArg;
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen35Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        Assert.Equal("blk.0.post_attention_norm.weight", "blk.0." + c.FfnNormName);
        const int layers = 4;
        using var cpu = new CpuBackend(c, 8);
        using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
        {
            Mode = mode,
            CacheSlots = slots,
            DecodeMissPolicy = ExpertMissPolicy.Cpu,
            PrefillMissPolicy = ExpertMissPolicy.Upload,
        }, layers, routerInput: ModelArchitectures.Of(c).CreateRouterInput(f, c));
        Assert.NotNull(shared.Warmer);
        var gpuBlocks = Enumerable.Range(0, layers)
            .Select(l => GpuPreNormBlock.Moe(gpu, shared, f, l)).ToArray();
        var cpuBlocks = Enumerable.Range(0, layers)
            .Select(l => CpuPreNormBlock.Moe(cpu, f, l)).ToArray();
        try
        {
            using var kv = new KvCache([], 0);
            long Warmed() => shared.Stats.Snapshot().Warmed;
            void Step(int n, bool decode, int seed)
            {
                var ctx = new BlockContext(0, kv, default, decode);
                for (int l = 0; l < layers; l++)
                {
                    HiddenState hc = RandomHidden(n, c.EmbeddingLength, 100 * seed + l);
                    HiddenState hg = RandomHidden(n, c.EmbeddingLength, 100 * seed + l);
                    float[] x0 = hc.Span.ToArray();
                    cpuBlocks[l].Run(hc, ctx);
                    gpuBlocks[l].Run(hg, ctx);
                    float[] dc = hc.Span.ToArray(), dg = hg.Span.ToArray();
                    for (int i = 0; i < x0.Length; i++)
                    {
                        dc[i] -= x0[i];
                        dg[i] -= x0[i];
                    }
                    double err = ErrorMetrics.L2Rel(dg, dc);
                    output.WriteLine($"{mode}: layer {l}, n {n}, decode {decode}: rel err of the update {err:E2}");
                    Assert.True(err < 3e-2, $"layer {l}, n {n}: rel err {err}");
                }
            }

            Step(20, decode: false, seed: 1);
            Step(1, decode: false, seed: 2);
            Assert.Equal(0, Warmed());
            Step(1, decode: true, seed: 3);
            long once = Warmed();
            Assert.InRange(once, 1, (layers - 1) * c.ExpertUsedCount);
            Step(1, decode: true, seed: 4);
            Assert.InRange(Warmed() - once, 1, (layers - 1) * c.ExpertUsedCount);
            output.WriteLine(shared.Stats.Snapshot().ToString());
        }
        finally
        {
            foreach (IBlockExecutor b in gpuBlocks.Concat<IBlockExecutor>(cpuBlocks))
            {
                b.Dispose();
            }
        }
    }

    /// <summary>The GPU top-k kernel against <see cref="MoeRouting"/> on random logits (well separated, so float
    /// rounding cannot reorder the selection).</summary>
    [SkippableFact]
    public unsafe void TopKMatchesCpuRouting()
    {
        GpuDevice gpu = fixture.Require();
        const int n = 19, nExp = 128, k = 8;
        var rng = new Random(11);
        var logits = new float[n * nExp];
        int[] perm = Enumerable.Range(0, n * nExp).OrderBy(_ => rng.Next()).ToArray();
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] = perm[i] * 0.01f - 5;
        }
        using GpuBuffer l = gpu.CreateBuffer((ulong)logits.Length * 4, GpuBufferKind.Device, "logits");
        using GpuBuffer ids = gpu.CreateBuffer(n * k * 4, GpuBufferKind.Device, "ids");
        using GpuBuffer w = gpu.CreateBuffer(n * k * 4, GpuBufferKind.Device, "w");
        using GpuBuffer status = gpu.CreateBuffer(16, GpuBufferKind.Device, "status");
        gpu.Upload(l, logits.AsSpan());
        gpu.Upload(status, new uint[4].AsSpan());
        new GpuKernels(gpu).MoeTopK(l, ids, w, n, nExp, k, status);
        gpu.Flush();
        int[] gIds = gpu.Readback<int>(ids, n * k);
        float[] gW = gpu.Readback<float>(w, n * k);
        var cIds = new int[n * k];
        var cW = new float[n * k];
        fixed (float* p = logits)
        {
            MoeRouting.Route(p, n, nExp, k, cIds, cW);
        }
        Assert.Equal(cIds, gIds);
        for (int i = 0; i < n * k; i++)
        {
            Assert.True(Math.Abs(cW[i] - gW[i]) < 1e-5, $"weight {i}: {gW[i]} vs {cW[i]}");
        }
    }
}

/// <summary><see cref="MoeChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class MoeGpuTests(GpuFixture fixture, ITestOutputHelper output) : MoeChecks(fixture, output);

/// <summary><see cref="MoeChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class MoeWarpTests(WarpFixture fixture, ITestOutputHelper output) : MoeChecks(fixture, output);

/// <summary>Teacher-forced parity of Qwen3-30B-A3B on the GPU against llama.cpp: the default plan (slot cache on a
/// 16 GB card), a small cache (most experts miss: uploads in prefill plus CPU fallback when the slots run out), and
/// resident experts on a GPU prefix of 20 layers. MoE routing amplifies small numeric differences (an expert near
/// the top-k boundary flips), so the bounds are looser than for dense models: the CPU path itself measures top-1
/// 97.6%, mean KL 6.9e-3, median KL 3.2e-5 on this file; the GPU path 98.4%, 7.4e-3, 2.9e-5.
/// Slow (llama-perplexity on the 30B model and an 18 GB load): set DLLM_SLOW_TESTS=1.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class GpuMoeParityTests(GpuFixture gpu, ITestOutputHelper output)
{
    [Trait("Category", "Slow")]
    [Trait("Category", "Huge")]
    [Trait(HugeModel.Trait, HugeModel.Qwen3)]
    [SkippableTheory]
    [InlineData(null, 0, -1)]
    [InlineData(ExpertMode.Cache, 200, -1)]
    [InlineData(ExpertMode.Resident, 0, 20)]
    public void Qwen3_30B_A3B_TeacherForcedLogits(Enum? modeArg, int maxSlots, int gpuLayers)
    {
        ExpertMode? mode = (ExpertMode?)modeArg;
        Slow.Require();
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen3_30B_A3B, 256, 1, ComputeDevice.Gpu, gpuLayers,
            o => o with { Debug = o.Debug with { ExpertMode = mode, MaxExpertSlots = maxSlots } });
        new ParityBounds(MinTop1: 0.96, MaxMeanKl: 1.5e-2, MaxMedianKl: 1e-4).Check(r);
    }
}
