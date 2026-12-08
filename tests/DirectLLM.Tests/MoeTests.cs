using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>Device-independent MoE pieces: routing, the per-layer plan, the slot LRU and the placement solver.</summary>
public class MoeTests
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

    [Fact]
    public void LruFillsFreeSlotsThenEvictsLeastRecentlyUsed()
    {
        var lru = new ExpertSlotLru(3, 10);
        lru.BeginBatch();
        Assert.Equal(0, lru.Allocate(0, out int ev));
        Assert.Equal(-1, ev);
        Assert.Equal(1, lru.Allocate(1, out _));
        lru.BeginBatch();
        Assert.Equal(2, lru.Allocate(2, out _));
        Assert.Equal(3, lru.Used);

        // Use 0 again: 1 becomes the least recently used.
        lru.BeginBatch();
        Assert.True(lru.TryHit(0, out int s0));
        Assert.Equal(0, s0);
        lru.BeginBatch();
        Assert.Equal(1, lru.Allocate(3, out ev));
        Assert.Equal(1, ev);
        Assert.Equal(-1, lru.Find(1));
        Assert.Equal(1, lru.Find(3));
        Assert.Equal([2, 0, 1], lru.LruOrder().ToArray());
        Assert.Equal(1, lru.Evictions);
        Assert.Equal(1, lru.Hits);
        Assert.Equal(4, lru.Misses);
    }

    [Fact]
    public void LruNeverEvictsPinnedHits()
    {
        var lru = new ExpertSlotLru(2, 10);
        lru.BeginBatch();
        lru.Allocate(0, out _);
        lru.Allocate(1, out _);
        lru.BeginBatch();
        // Key 0 is the LRU entry, but it is hit (pinned) in this batch: the miss must take key 1's slot.
        Assert.True(lru.TryHit(0, out _));
        Assert.Equal(1, lru.Allocate(5, out int ev));
        Assert.Equal(1, ev);
        // Everything pinned now: no slot for another miss.
        Assert.Equal(-1, lru.Allocate(6, out _));
        Assert.Equal(2, lru.Pinned);
        // Next batch unpins.
        lru.BeginBatch();
        Assert.Equal(0, lru.Pinned);
        Assert.Equal(0, lru.Allocate(6, out ev));
        Assert.Equal(0, ev);
        lru.Invalidate(6);
        Assert.Equal(-1, lru.Find(6));
        Assert.Equal(1, lru.Used);
        Assert.Equal(0, lru.Allocate(7, out ev));
        Assert.Equal(-1, ev);
        Assert.Throws<InvalidOperationException>(() => lru.Allocate(5, out _));
    }

    [Fact]
    public void LruScanEvictionKeepsAStableSubset()
    {
        // 4 slots, a cyclic sweep over 6 keys: LRU would miss every time, MRU eviction keeps keys 0..2.
        var lru = new ExpertSlotLru(4, 6);
        int hits = 0;
        for (int round = 0; round < 5; round++)
        {
            for (int key = 0; key < 6; key++)
            {
                lru.BeginBatch();
                if (lru.TryHit(key, out _))
                {
                    hits++;
                }
                else
                {
                    Assert.True(lru.Allocate(key, out _, scan: true) >= 0);
                }
            }
        }
        Assert.Equal(4 * 3, hits);
        Assert.True(lru.Find(0) >= 0 && lru.Find(1) >= 0 && lru.Find(2) >= 0);
    }

    internal static ModelInventory Synthetic(int layers, bool moe, ulong attn = 100 << 20, ulong ffn = 300 << 20,
        ulong expert = 3 << 20, int experts = 128)
    {
        var c = new ModelConfig
        {
            Architecture = moe ? "qwen3moe" : "qwen3",
            Name = "synthetic",
            LayerCount = layers,
            ContextLength = 32768,
            EmbeddingLength = 2048,
            FeedForwardLength = 6144,
            HeadCount = 32,
            HeadCountKv = 4,
            HeadDim = 128,
            ValueDim = 128,
            RmsEps = 1e-6f,
            RopeFreqBase = 1e6f,
            RopeDims = 128,
            VocabSize = 151936,
            ExpertCount = moe ? experts : 0,
            ExpertUsedCount = moe ? 8 : 0,
            ExpertFeedForwardLength = moe ? 768 : 0,
        };
        return new ModelInventory
        {
            Config = c,
            AttentionBytes = Enumerable.Repeat(attn, layers).ToArray(),
            FfnBytes = Enumerable.Repeat(moe ? 0 : ffn, layers).ToArray(),
            MoeSharedBytes = Enumerable.Repeat(moe ? 1UL << 20 : 0, layers).ToArray(),
            ExpertBytes = Enumerable.Repeat(moe ? expert : 0, layers).ToArray(),
            ExpertSlotBytes = Enumerable.Repeat(moe ? expert + 256 : 0, layers).ToArray(),
            ExpertGpuSupported = Enumerable.Repeat(moe, layers).ToArray(),
            HeadTensorBytes = 250 << 20,
            HeadRows = 151936,
            EmbeddingBytes = 170 << 20,
            FileBytes = 1,
        };
    }

    private static HardwareInfo Gpu(double gib) => new()
    {
        Adapter = "test",
        GpuAvailable = true,
        VramBudget = (ulong)(gib * (1L << 30)),
        RamAvailable = 16UL << 30,
    };

    private static readonly PlanOptions Ctx4K = new() { ContextSize = 4096, MaxBatch = 256 };

    [Fact]
    public void SolverPlacesDenseModels()
    {
        ModelInventory inv = Synthetic(36, moe: false);
        PlacementPlan all = PlacementSolver.Solve(inv, Gpu(16), Ctx4K);
        Assert.Equal(36, all.GpuLayers);
        Assert.True(all.HeadOnGpu);
        Assert.Equal(ExpertMode.Cpu, all.ExpertMode);
        Assert.True(all.GpuBeatsCpu);

        PlacementPlan part = PlacementSolver.Solve(inv, Gpu(4), Ctx4K);
        Assert.InRange(part.GpuLayers, 1, 35);
        Assert.False(part.HeadOnGpu);
        Assert.True(part.TotalBytes <= part.AvailableBytes);
        Assert.True(part.RamReadPerToken > 0);

        Assert.Throws<OutOfVideoMemoryException>(() => PlacementSolver.Solve(inv, Gpu(4), Ctx4K with { GpuLayers = 36 }));
        Assert.Equal(0, PlacementSolver.Solve(inv, new HardwareInfo(), Ctx4K).GpuLayers);
    }

    [Fact]
    public void SolverPicksResidentCacheOrCpuExperts()
    {
        // 48 layers x 128 experts x 3 MiB = 18 GiB of experts.
        ModelInventory inv = Synthetic(48, moe: true, attn: 10 << 20);
        PlacementPlan big = PlacementSolver.Solve(inv, Gpu(40), Ctx4K);
        Assert.Equal(ExpertMode.Resident, big.ExpertMode);
        Assert.Equal(0UL, big.PcieBytesPerToken);

        PlacementPlan card16 = PlacementSolver.Solve(inv, Gpu(15.2), Ctx4K);
        Assert.Equal(48, card16.GpuLayers);
        Assert.Equal(ExpertMode.Cache, card16.ExpertMode);
        Assert.True(card16.ExpertSlots > 3000 && card16.ExpertSlots < 48 * 128);
        Assert.True(card16.TotalBytes <= card16.AvailableBytes);
        Assert.True(card16.RamReadPerToken > 0); // misses computed on the CPU by default
        Assert.True(PlacementSolver.Solve(inv, Gpu(15.2), Ctx4K with { DecodeMissPolicy = ExpertMissPolicy.Upload })
            .PcieBytesPerToken > 0);

        // 100 slots: two per layer (a quarter of a token's experts hit at best); the CPU experts are estimated
        // faster, so the solver drops the cache unless it is forced.
        PlacementPlan capped = PlacementSolver.Solve(inv, Gpu(15.2), Ctx4K with { MaxExpertSlots = 100 });
        Assert.Equal(ExpertMode.Cpu, capped.ExpertMode);
        Assert.Equal(100, PlacementSolver.Solve(inv, Gpu(15.2),
            Ctx4K with { MaxExpertSlots = 100, ExpertMode = ExpertMode.Cache }).ExpertSlots);
        Assert.True(capped.EstimatedTokensPerSecond < card16.EstimatedTokensPerSecond);

        // Room for the non-expert weights only: experts go to the CPU.
        PlacementPlan tiny = PlacementSolver.Solve(inv, Gpu(1.76), Ctx4K);
        Assert.Equal(ExpertMode.Cpu, tiny.ExpertMode);
        Assert.True(tiny.GpuLayers > 0);
        Assert.Throws<OutOfVideoMemoryException>(() =>
            PlacementSolver.Solve(inv, Gpu(15.2), Ctx4K with { ExpertMode = ExpertMode.Resident }));
        Assert.Equal(ExpertMode.Cpu, PlacementSolver.Solve(inv, Gpu(15.2), Ctx4K with { ExpertMode = ExpertMode.Cpu }).ExpertMode);
    }
}
