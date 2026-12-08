using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The GPU MoE block against the CPU MoE block on real Qwen3-30B-A3B weights, in every expert mode (resident,
/// slot cache with uploads, slot cache with CPU misses, a cache too small for a prefill batch (run in passes), CPU), for decode
/// (one matvec per pair) and prefill (grouped GEMM) batches. As in GpuBlockTests, the CPU quantizes activations
/// (Q8_K) and the GPU does not, so the blocks agree to about 1e-2; wiring mistakes give O(1) errors. Compared is the
/// block's update of the hidden state (the residual would hide errors).</summary>
[Collection("gpu")]
public class GpuMoeTests(GpuFixture fixture, ITestOutputHelper output)
{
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

    [SkippableTheory]
    [InlineData(ExpertMode.Resident, ExpertMissPolicy.Upload, 0)]
    [InlineData(ExpertMode.Cache, ExpertMissPolicy.Upload, 64)]
    [InlineData(ExpertMode.Cache, ExpertMissPolicy.Cpu, 16)]
    [InlineData(ExpertMode.Cache, ExpertMissPolicy.Upload, 16)]
    [InlineData(ExpertMode.Cache, ExpertMissPolicy.Cpu, 3)] // fewer slots than GPU layers: no per-layer partitions
    [InlineData(ExpertMode.Cpu, ExpertMissPolicy.Upload, 0)]
    public void MoeBlockMatchesCpu(ExpertMode mode, ExpertMissPolicy policy, int slots)
    {
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_30B_A3B);
        ModelConfig c = ModelConfig.FromGguf(f);
        // Layer 1 has Q6_K down experts, layer 3 Q4_K (the file alternates).
        using var cpu = new CpuBackend(c, 8);
        using var gpu = new GpuBackend(device, c, 32, ownsDevice: false);
        using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
        {
            Mode = mode,
            CacheSlots = slots,
            DecodeMissPolicy = policy,
            PrefillMissPolicy = policy,
        }, 4);
        foreach (int layer in new[] { 1, 3 })
        {
            using var gpuMoe = new GpuMoeBlock(gpu, shared, f, layer);
            using var cpuMoe = new CpuMoeBlock(cpu, f, layer);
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
                double err = QuantRandom.RmsRelError(dg, dc);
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

/// <summary>Teacher-forced parity of Qwen3-30B-A3B on the GPU against llama.cpp: the default plan (slot cache on a
/// 16 GB card), a small cache (most experts miss: uploads in prefill plus CPU fallback when the slots run out), and
/// resident experts on a GPU prefix of 20 layers. MoE routing amplifies small numeric differences (an expert near
/// the top-k boundary flips), so the bounds are looser than for dense models: the CPU path itself measures top-1
/// 97.6%, mean KL 6.9e-3, median KL 3.2e-5 on this file; the GPU path 98.4%, 7.4e-3, 2.9e-5.
/// Slow (llama-perplexity on the 30B model and an 18 GB load): set DLLM_SLOW_TESTS=1.</summary>
[Collection("gpu")]
public class GpuMoeParityTests(GpuFixture gpu, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData(null, 0, -1)]
    [InlineData(ExpertMode.Cache, 200, -1)]
    [InlineData(ExpertMode.Resident, 0, 20)]
    public void Qwen3_30B_A3B_TeacherForcedLogits(ExpertMode? mode, int maxSlots, int gpuLayers)
    {
        Skip.IfNot(Environment.GetEnvironmentVariable("DLLM_SLOW_TESTS") == "1", "set DLLM_SLOW_TESTS=1");
        gpu.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen3_30B_A3B, 256, 1, ComputeBackend.Gpu, gpuLayers,
            o => o with { ExpertMode = mode, MaxExpertSlots = maxSlots });
        Assert.True(r.Top1Agreement >= 0.96, r.ToString());
        Assert.True(r.MedianKl < 1e-4, r.ToString());
        Assert.True(r.MeanKl < 1.5e-2, r.ToString());
    }
}
