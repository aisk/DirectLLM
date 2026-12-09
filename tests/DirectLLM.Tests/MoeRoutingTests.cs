using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Tests;

/// <summary>Device-independent MoE pieces: routing (softmax top-k, ties, non-finite logits), the per-expert plan,
/// and the CPU expert compute with gate/up of different quant types. It flips <c>CpuExpertCompute.UseDecodePath</c>, so
/// it runs in the non-parallel <see cref="ProcessStaticsCollection"/>.</summary>
[Collection(ProcessStaticsCollection.Name)]
public class MoeRoutingTests
{
    /// <summary>Straightforward double-precision reference of Qwen3 MoE routing.</summary>
    private static (int[] Ids, double[] Weights) ReferenceRoute(float[] logits, int nExp, int k)
    {
        double max = logits.Max();
        double[] p = logits.Select(l => Math.Exp(l - max)).ToArray();
        double sum = p.Sum();
        int[] order = Enumerable.Range(0, nExp).OrderByDescending(e => p[e] / sum).ThenBy(e => e).Take(k).ToArray();
        double sel = order.Sum(e => p[e] / sum);
        return (order, order.Select(e => p[e] / sum / sel).ToArray());
    }

    [Fact]
    public unsafe void RoutingMatchesReference()
    {
        const int n = 37, nExp = 128, k = 8;
        var rng = new Random(3);
        float[] logits = new float[n * nExp];
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] = (float)(rng.NextDouble() * 8 - 4);
        }
        // Exact ties: the lowest expert id wins.
        for (int e = 0; e < nExp; e++)
        {
            logits[e] = e is 5 or 9 or 77 ? 10 : 0;
        }
        float[] probs = (float[])logits.Clone();
        var ids = new int[n * k];
        var weights = new float[n * k];
        fixed (float* l = probs)
        {
            MoeRouting.Route(l, n, nExp, k, ids, weights);
        }
        for (int t = 0; t < n; t++)
        {
            (int[] refIds, double[] refW) = ReferenceRoute(logits.AsSpan(t * nExp, nExp).ToArray(), nExp, k);
            Assert.Equal(refIds, ids.AsSpan(t * k, k).ToArray());
            for (int j = 0; j < k; j++)
            {
                Assert.True(Math.Abs(refW[j] - weights[t * k + j]) < 1e-5, $"token {t} pair {j}: {weights[t * k + j]} vs {refW[j]}");
            }
            Assert.True(Math.Abs(weights.AsSpan(t * k, k).ToArray().Sum() - 1) < 1e-5);
        }
        Assert.Equal([5, 9, 77], ids.AsSpan(0, 3).ToArray());
    }

    [Fact]
    public unsafe void RoutingRejectsNonFiniteLogits()
    {
        foreach (float bad in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            float[] logits = Enumerable.Range(0, 2 * 16).Select(i => (float)Math.Sin(i)).ToArray();
            logits[16 + 4] = bad;
            var ids = new int[2 * 4];
            var w = new float[2 * 4];
            var e = Assert.Throws<NonFiniteRouterLogitsException>(() =>
            {
                fixed (float* p = logits)
                {
                    MoeRouting.Route(p, 2, 16, 4, ids, w, layer: 7);
                }
            });
            Assert.Equal(7, e.Layer);
            Assert.Contains("blk.7", e.Message);
            Assert.Contains("token 1", e.Message);
        }
    }

    [Fact]
    public unsafe void RoutingTiesAndAllExperts()
    {
        // All equal: the k lowest ids, equal weights.
        var logits = new float[16];
        var ids = new int[4];
        var w = new float[4];
        fixed (float* p = logits)
        {
            MoeRouting.Route(p, 1, 16, 4, ids, w);
        }
        Assert.Equal(new[] { 0, 1, 2, 3 }, ids);
        Assert.All(w, x => Assert.True(Math.Abs(x - 0.25f) < 1e-6));
        // k == n_exp: a permutation by descending logit, weights sum to 1.
        float[] all = [0.5f, -1, 3, 2, 0, 1, -2, 0.25f];
        ids = new int[8];
        w = new float[8];
        fixed (float* p = all)
        {
            MoeRouting.Route(p, 1, 8, 8, ids, w);
        }
        Assert.Equal(new[] { 2, 3, 5, 0, 7, 4, 1, 6 }, ids);
        Assert.True(Math.Abs(w.Sum() - 1) < 1e-5);
    }

    [Fact]
    public void PlanGroupsPairsPerExpert()
    {
        // 3 tokens, top-2.
        int[] ids = [4, 1, 1, 7, 4, 1];
        var plan = new MoePlan();
        plan.Build(ids, 3, 2, 8);
        Assert.Equal([1, 4, 7], plan.Experts.ToArray());
        Assert.Equal(6, plan.PlannedPairs);
        Assert.Equal([1, 2, 5, 0, 4, 3], plan.Order.ToArray());
        Assert.Equal((0, 3), plan.PairsOf(0));
        Assert.Equal((3, 2), plan.PairsOf(1));
        Assert.Equal((5, 1), plan.PairsOf(2));

        plan.Build(ids, 3, 2, 8, e => e != 1);
        Assert.Equal([4, 7], plan.Experts.ToArray());
        Assert.Equal([0, 4, 3], plan.Order.ToArray());
        Assert.False(plan.IsPlanned(1));
        Assert.True(plan.IsPlanned(0));
        Assert.Throws<InvalidDataException>(() => plan.Build([9, 0], 1, 2, 8));
    }

    /// <summary>CpuExpertCompute with a Q8_0 gate and a Q4_K up (different activation formats: Q8_0 vs Q8_K) against
    /// a double-precision reference. Reading one format as the other would give O(1) errors.</summary>
    [Fact]
    public unsafe void CpuExpertsWithMixedGateUpTypes()
    {
        const int nEmbd = 256, nff = 256, n = 3, k = 2, nExp = 3;
        var rng = new Random(9);
        MixedExpert[] experts = [MixedExpert.Create(nEmbd, nff, rng), MixedExpert.Create(nEmbd, nff, rng),
            MixedExpert.Create(nEmbd, nff, rng)];
        IExpertWeightProvider provider = MixedExpert.Provider(experts);
        var c = new ModelConfig
        {
            Architecture = "qwen3moe",
            Name = "mixed",
            LayerCount = 1,
            ContextLength = 64,
            EmbeddingLength = nEmbd,
            FeedForwardLength = nff,
            HeadCount = 2,
            HeadCountKv = 1,
            HeadDim = 128,
            ValueDim = 128,
            RmsEps = 1e-6f,
            RopeFreqBase = 1e6f,
            RopeDims = 128,
            VocabSize = 16,
            ExpertCount = nExp,
            ExpertUsedCount = k,
            ExpertFeedForwardLength = nff,
        };
        using var cpu = new CpuBackend(c, 4);
        var compute = new CpuExpertCompute(cpu);
        float[] x = Enumerable.Range(0, n * nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        int[] ids = [0, 2, 1, 0, 2, 1];
        float[] pw = [0.7f, 0.3f, 0.5f, 0.5f, 0.9f, 0.1f];
        var plan = new MoePlan();
        plan.Build(ids, n, k, nExp);
        var output = new float[n * nEmbd];
        fixed (float* xp = x)
        fixed (float* op = output)
        {
            compute.Run(xp, plan, pw, provider, op);
            // A second call reuses the buffers (and must give the same result).
            var again = new float[n * nEmbd];
            fixed (float* ap = again)
            {
                compute.Run(xp, plan, pw, provider, ap);
            }
            Assert.Equal(output, again);
        }
        for (int t = 0; t < n; t++)
        {
            var want = new double[nEmbd];
            for (int j = 0; j < k; j++)
            {
                double[] y = experts[ids[t * k + j]].Reference(x.AsSpan(t * nEmbd, nEmbd));
                for (int i = 0; i < nEmbd; i++)
                {
                    want[i] += pw[t * k + j] * y[i];
                }
            }
            double err = QuantRandom.RmsRelError(output.AsSpan(t * nEmbd, nEmbd), want.Select(v => (float)v).ToArray());
            Assert.True(err < 2e-2, $"token {t}: rel err {err}");
        }
    }

    /// <summary>The one-token decode path (one parallel region, contiguous row ranges, fused SiLU and combine) gives
    /// bit-identical results to the batched path, for any worker count, with some pairs filtered out (CPU misses
    /// of a VRAM cache) and when accumulating.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(8)]
    public unsafe void CpuExpertDecodePathMatchesBatchedPath(int threads)
    {
        const int nEmbd = 512, nff = 768, k = 4, nExp = 6;
        var rng = new Random(threads);
        MixedExpert[] experts = Enumerable.Range(0, nExp).Select(_ => MixedExpert.Create(nEmbd, nff, rng)).ToArray();
        IExpertWeightProvider provider = MixedExpert.Provider(experts);
        var c = new ModelConfig
        {
            Architecture = "qwen3moe",
            Name = "decode",
            LayerCount = 1,
            ContextLength = 64,
            EmbeddingLength = nEmbd,
            FeedForwardLength = nff,
            HeadCount = 2,
            HeadCountKv = 1,
            HeadDim = 128,
            ValueDim = 128,
            RmsEps = 1e-6f,
            RopeFreqBase = 1e6f,
            RopeDims = 128,
            VocabSize = 16,
            ExpertCount = nExp,
            ExpertUsedCount = k,
            ExpertFeedForwardLength = nff,
        };
        using var cpu = new CpuBackend(c, threads);
        var compute = new CpuExpertCompute(cpu);
        float[] x = Enumerable.Range(0, nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        int[] ids = [4, 1, 5, 2];
        float[] pw = [0.4f, 0.3f, 0.2f, 0.1f];
        var plan = new MoePlan();
        Func<int, bool>[] filters = [_ => true, e => e != 1, e => e == 5, _ => false];
        try
        {
            foreach (Func<int, bool> include in filters)
            {
                plan.Build(ids, 1, k, nExp, include);
                foreach (bool accumulate in new[] { false, true })
                {
                    float[] start = Enumerable.Range(0, nEmbd).Select(i => i * 0.01f).ToArray();
                    float[] fast = (float[])start.Clone(), slow = (float[])start.Clone();
                    fixed (float* xp = x)
                    fixed (float* fp = fast)
                    fixed (float* sp = slow)
                    {
                        CpuExpertCompute.UseDecodePath = true;
                        compute.Run(xp, plan, pw, provider, fp, accumulate);
                        CpuExpertCompute.UseDecodePath = false;
                        compute.Run(xp, plan, pw, provider, sp, accumulate);
                    }
                    Assert.Equal(slow.Select(BitConverter.SingleToInt32Bits), fast.Select(BitConverter.SingleToInt32Bits));
                }
            }
        }
        finally
        {
            CpuExpertCompute.UseDecodePath = true;
        }
    }
}
