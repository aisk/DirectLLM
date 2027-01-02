using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.TestSupport;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>--context auto|max|N: parsing, the solver's choice for auto, the QSA cap of the DirectML attention
/// reservation, and the engine's resolved context.</summary>
public class ContextSizeTests
{
    [Fact]
    public void ParsesAutoMaxAndCounts()
    {
        Assert.True(ContextSize.Parse("auto").IsAuto);
        Assert.True(ContextSize.Parse("MAX").IsMax);
        Assert.Equal(8192, ContextSize.Parse("8192").Value);
        Assert.Equal(32768, ContextSize.Parse("32K").Value);
        Assert.Equal(4096, ((ContextSize)4096).Value);
        Assert.True(default(ContextSize).IsAuto);
        Assert.Equal("auto", ContextSize.Auto.ToString());
        Assert.Equal("max", ContextSize.Max.ToString());
        Assert.Equal("512", ((ContextSize)512).ToString());
        foreach (string bad in new[] { "0", "-1", "big", "4096x", "" })
        {
            Assert.Throws<ArgumentException>(() => ContextSize.Parse(bad));
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => (ContextSize)0);
    }

    private static readonly PlanOptions Opts = new() { MaxBatch = 256, Debug = new DebugOptions { PrefillStream = PrefillStreamMode.Off } };

    [Fact]
    public void AutoTakesTheLargestContextThatCostsNoLayer()
    {
        // Little KV per token (8 layers of 2 KiB against 3.2 GiB of weights): only the VRAM limits the context.
        ModelInventory inv = Inventory(8, moe: false);
        // Plenty of VRAM: the ceiling.
        (int big, string why) = PlacementSolver.ChooseContext(inv, _ => Machine(24, 32), Opts, 32768);
        Assert.Equal(32768, big);
        Assert.Contains("auto", why);
        // The ceiling is the model's length when that is smaller.
        Assert.Equal(12000, PlacementSolver.ChooseContext(inv, _ => Machine(24, 32), Opts, 12000).Context);
        // Below the floor: the model's length.
        Assert.Equal(2048, PlacementSolver.ChooseContext(inv, _ => Machine(24, 32), Opts, 2048).Context);

        // Just enough VRAM for every layer at 4096: a larger context would cost layers, so 4096.
        PlacementPlan at4k = PlacementSolver.Solve(inv, Machine(24, 32), Opts with { ContextSize = 4096 });
        HardwareInfo tight = Machine(24, 32) with { VramLimit = at4k.TotalBytes + (8UL << 20) };
        Assert.Equal(8, PlacementSolver.Solve(inv, tight, Opts with { ContextSize = 4096 }).GpuLayers);
        (int small, string note) = PlacementSolver.ChooseContext(inv, _ => tight, Opts, 32768);
        Assert.Equal(4096, small);
        Assert.Contains("GPU layers", note);

        // Room for 16K but not 32K: 16K.
        PlacementPlan at16k = PlacementSolver.Solve(inv, Machine(24, 32), Opts with { ContextSize = 16384 });
        HardwareInfo mid = tight with { VramLimit = at16k.TotalBytes + (8UL << 20) };
        Assert.Equal(16384, PlacementSolver.ChooseContext(inv, _ => mid, Opts, 32768).Context);
    }

    /// <summary>Qwen3-8B reads 144 KiB of K and V per token from its 36 layers, so decode slows down as the cache
    /// fills: the estimates fall with the context, and auto stops where the next doubling would take a token with the
    /// cache full past the limit (<see cref="ContextSize.AutoFullLimit"/>), although 32K fits in VRAM.</summary>
    [Fact]
    public void AutoKeepsAFullContextsTokenWithinTheLimit()
    {
        ModelInventory inv = Dense8B();
        HardwareInfo hw = Machine(24, 32);
        PlacementPlan Plan(int ctx) => PlacementSolver.Solve(inv, hw, Opts with { ContextSize = ctx });
        double Full(int ctx) => Plan(ctx).EstimatedFullTokensPerSecond;
        Assert.True(Full(8192) < Full(4096) && Full(16384) < Full(8192) && Full(32768) < Full(16384));
        PlacementPlan at4k = Plan(4096);
        Assert.True(at4k.EstimatedEmptyTokensPerSecond > at4k.EstimatedTokensPerSecond);
        Assert.True(at4k.EstimatedTokensPerSecond > at4k.EstimatedFullTokensPerSecond);
        Assert.Equal(36, Plan(32768).GpuLayers);
        (int ctx, string why) = PlacementSolver.ChooseContext(inv, _ => hw, Opts, 32768);
        double limit = ContextSize.AutoFullLimit(1 / at4k.EstimatedTokensPerSecond);
        Assert.True(1 / Full(ctx) <= limit);
        Assert.True(1 / Full(ctx * 2) > limit);
        Assert.InRange(ctx, 8192, 16384);
        Assert.Contains("the largest that, when full, keeps 75%", why);
        Assert.Contains($"{ctx * 2} full", why); // the estimate that stopped the next doubling
    }

    /// <summary>A third of a token's time, or 7.5 ms where that is more; the two meet at 22.5 ms.</summary>
    [Fact]
    public void AFullContextMayAddAThirdOfATokenOrAFixedTime()
    {
        Assert.Equal(0.0115, ContextSize.AutoFullLimit(0.004), 9);
        Assert.Equal(0.030, ContextSize.AutoFullLimit(0.0225), 9);
        Assert.Equal(0.200, ContextSize.AutoFullLimit(0.150), 9);
        Assert.Equal(2.92, ContextSize.AutoFullLimit(1, tokens: 256), 9); // a short turn: the same for each of its tokens
    }

    /// <summary>An estimate that only takes a constant off every token (here a cheaper round trip per MoE layer) does not
    /// shorten the context: what the context costs is the same as before. The share alone did, since it is one of a
    /// shorter token.</summary>
    [Fact]
    public void AnEstimateWithLessConstantTimeKeepsTheContext()
    {
        ModelInventory inv = Moe30B();
        CostModel faster = Measured with { SyncSeconds = Measured.SyncSeconds - 21.4e-6 };
        int plans = 0;
        for (double gib = 4; gib <= 16; gib += 0.5)
        {
            int Auto(CostModel cost) => PlacementSolver.ChooseContext(inv, _ => Machine(gib, 32, cost), Opts, 32768).Context;
            PlacementPlan at4k = PlacementSolver.Solve(inv, Machine(gib, 32, Measured), Opts with { ContextSize = 4096 });
            if (at4k.ExpertMode != ExpertMode.Cache || at4k.EstimatedTokensPerSecond < 1 / 0.0225)
            {
                continue;
            }
            plans++;
            Assert.True(Auto(faster) >= Auto(Measured), $"{gib} GiB: {Auto(Measured)} became {Auto(faster)}");
        }
        Assert.True(plans > 5, $"only {plans} plans in the range");
    }

    /// <summary>KV grows on demand: with an expert cache the plan reserves the KV of 4096 positions and the cache holds
    /// the rest until the context fills, so an empty session decodes as fast as the plan for 4096 does, and with the
    /// context full the cache keeps (within a few slots) what a plan that reserved the whole KV gave it.</summary>
    [Fact]
    public void TheExpertCacheLendsTheKvItsVramUntilTheContextFills()
    {
        ModelInventory inv = Moe30B();
        HardwareInfo hw = Machine(14, 32);
        PlacementPlan at4k = PlacementSolver.Solve(inv, hw, Opts with { ContextSize = 4096 });
        PlacementPlan at16k = PlacementSolver.Solve(inv, hw, Opts with { ContextSize = 16384 });
        Assert.Equal(ExpertMode.Cache, at16k.ExpertMode);
        Assert.False(at4k.KvLendsToCache);
        Assert.True(at16k.KvLendsToCache);
        Assert.Equal(at16k.KvStartBytes, at16k.KvBytes);
        Assert.Equal(at4k.KvBytes, at16k.KvStartBytes);
        Assert.True(at16k.KvFullBytes > 3 * at16k.KvStartBytes);
        // The start: the 4096 plan's slots, less the larger scratch of a longer context.
        Assert.True(at16k.ExpertSlots >= at4k.ExpertSlots - 8, $"{at16k.ExpertSlots} slots at the start, {at4k.ExpertSlots} for 4096");
        Assert.InRange(at16k.EstimatedEmptyTokensPerSecond, 0.98 * at4k.EstimatedEmptyTokensPerSecond, double.MaxValue);
        // Full: the slots the KV leaves, to within a page boundary of a few slots, never more than the plan has.
        long fullKv = (long)(at16k.KvFullBytes - at16k.KvStartBytes);
        int left = at16k.ExpertSlots - (int)((fullKv + (long)at16k.ExpertSlotBytes - 1) / (long)at16k.ExpertSlotBytes);
        Assert.InRange(at16k.ExpertSlotsFull, left - ExpertPages.MaxPages, at16k.ExpertSlots - 1);
        Assert.True(at16k.EstimatedFullTokensPerSecond < at16k.EstimatedEmptyTokensPerSecond);
        string text = at16k.Describe();
        Assert.Contains($"at the start (4096 tokens)", text);
        Assert.Contains($"{at16k.ExpertSlots} slots at the start, {at16k.ExpertSlotsFull} with the context full", text);
    }

    [Theory]
    [InlineData(1000, 1100, 900)]
    [InlineData(3000, 1000, 2000)]
    [InlineData(5379, 1024, 4300)]
    public void LendingPagesEndWhereTheFullContextLeavesTheCache(int slots, int maxPerPage, int kept)
    {
        int page = PlacementSolver.LendingPageSlots(slots, maxPerPage, kept);
        Assert.InRange(page, 1, maxPerPage);
        Assert.True((slots + page - 1) / page <= ExpertPages.MaxPages);
        Assert.True(kept % page < ExpertPages.MaxPages, $"{kept} slots kept in pages of {page}");
    }

    /// <summary>A model that keeps little KV per token (one KV head in 8 layers, 4 KiB a token against 3.2 GiB of
    /// weights) decodes nearly as fast with a full 128K cache: auto grows to the ceiling, below the trained length,
    /// and says so. The same model with Qwen3-8B's KV per token stops far below it.</summary>
    [Fact]
    public void AutoGrowsKvCheapModelsToTheCeiling()
    {
        ModelInventory dense = Inventory(8, moe: false);
        ModelInventory cheap = dense with { Config = dense.Config with { HeadCount = 8, HeadCountKv = 1, ContextLength = 262144 } };
        (int ctx, string why) = PlacementSolver.ChooseContext(cheap, _ => Machine(24, 32), Opts, ContextSize.AutoCeiling);
        Assert.Equal(ContextSize.AutoCeiling, ctx);
        Assert.Contains("the auto ceiling (trained for 262144)", why);
        Assert.Contains("131072 full", why);
        ModelInventory heavy = dense with { Config = dense.Config with { HeadCountKv = 16, ContextLength = 262144 } };
        Assert.True(PlacementSolver.ChooseContext(heavy, _ => Machine(24, 32), Opts, ContextSize.AutoCeiling).Context <= 16384);
    }

    [Fact]
    public void AutoKeepsTheHostKvInRam()
    {
        ModelInventory inv = Inventory(8, moe: false);
        PlanOptions cpu = Opts with { Debug = Opts.Debug with { GpuLayers = 0 } };
        Assert.Equal(32768, PlacementSolver.ChooseContext(inv, _ => Machine(0, 64), cpu, 32768).Context);
        // 8 layers x 2 x 512 x 2 bytes = 16 KiB per token: 32K is 512 MiB, 16K 256 MiB; a quarter of 1.5 GiB holds 16K.
        Assert.Equal(16384, PlacementSolver.ChooseContext(inv, _ => Machine(0, 1.5), cpu, 32768).Context);
    }

    [Fact]
    public void QsaCapsTheDmlKeyCapacity()
    {
        ModelInventory inv = Inventory(8, moe: false);
        ModelConfig dense = inv.Config;
        Assert.Equal(32768, PlacementSolver.DmlKeyCapacity(dense, 32768));
        var qsa = new Qwen4Config
        {
            HcCount = 4,
            HcLowRank = 16,
            IndexerHeads = 4,
            IndexerDim = 64,
            IndexerTopK = 2048,
            CompressRatio = 4,
            CompressRatios = Enumerable.Repeat(4, 8).ToArray(),
        };
        Assert.Equal(2051, qsa.SparseFrom);
        ModelConfig q4 = dense with { Architecture = "qwen4exp", Qwen4 = qsa };
        int capped = PlacementSolver.DmlKeyCapacity(q4, 32768);
        Assert.Equal(DmlAttention.KeyBucket(2051, 32768), capped);
        Assert.InRange(capped, 2051, 4096);
        Assert.Equal(1024, PlacementSolver.DmlKeyCapacity(q4, 1024));
        Assert.True(PlacementSolver.DmlAttentionReserve(q4, Machine(16), 128, 32768) <
                    PlacementSolver.DmlAttentionReserve(dense, Machine(16), 128, 32768));
        Assert.Equal(PlacementSolver.DmlAttentionReserve(q4, Machine(16), 128, 32768),
                     PlacementSolver.DmlAttentionReserve(q4, Machine(16), 128, 8192));
        // One dense (non-QSA) attention layer: the full context.
        int[] mixed = Enumerable.Repeat(4, 8).ToArray();
        mixed[3] = 0;
        Assert.Equal(32768, PlacementSolver.DmlKeyCapacity(q4 with { Qwen4 = qsa with { CompressRatios = mixed } }, 32768));
    }

    [Fact]
    public void BatchIsTheLargestThatCostsNothing()
    {
        ModelInventory inv = Dense8B();
        PlanOptions o = Opts with { ContextSize = 4096 };
        Assert.Equal(512, PlacementSolver.ChooseBatch(inv, Machine(24, 32), o));
        // Just enough VRAM for every layer at 128: a larger batch's scratch would cost a layer.
        PlacementPlan at128 = PlacementSolver.Solve(inv, Machine(24, 32), o with { MaxBatch = 128 });
        HardwareInfo tight = Machine(24, 32) with { VramLimit = at128.TotalBytes + (1UL << 20) };
        Assert.Equal(36, PlacementSolver.Solve(inv, tight, o with { MaxBatch = 128 }).GpuLayers);
        Assert.True(PlacementSolver.Solve(inv, tight, o with { MaxBatch = 512 }).GpuLayers < 36);
        Assert.Equal(128, PlacementSolver.ChooseBatch(inv, tight, o));
    }

    /// <summary>An expert cache uploads each batch's distinct experts, so its batch is the one with the shortest
    /// estimated cold turn (prefill plus decode) within the decode tolerance, past 512; resident experts keep the
    /// plain rule.</summary>
    [Fact]
    public void UploadBoundBatchTakesTheShortestTurn()
    {
        ModelInventory inv = Moe30B();
        PlanOptions o = Opts with { ContextSize = 32768 };
        HardwareInfo cache = Machine(14, 32);
        PlacementPlan at128 = PlacementSolver.Solve(inv, cache, o with { MaxBatch = 128 });
        Assert.True(PlacementSolver.UploadBound(at128));
        int batch = PlacementSolver.ChooseBatch(inv, cache, o);
        Assert.Contains(batch, PlacementSolver.UploadBoundBatchCandidates);
        PlacementPlan chosen = PlacementSolver.Solve(inv, cache, o with { MaxBatch = batch });
        Assert.Equal(at128.GpuLayers, chosen.GpuLayers);
        Assert.Equal(at128.ExpertMode, chosen.ExpertMode);
        PlacementPlan[] same = PlacementSolver.UploadBoundBatchCandidates.Concat(PlacementSolver.BatchCandidates)
            .Select(b => PlacementSolver.Solve(inv, cache, o with { MaxBatch = b }))
            .Where(p => p.GpuLayers == at128.GpuLayers && p.ExpertMode == at128.ExpertMode)
            .ToArray();
        double floor = (1 - PlacementSolver.UploadBoundBatchTolerance) * same.Max(p => p.EstimatedTokensPerSecond);
        Assert.True(chosen.EstimatedTokensPerSecond >= floor);
        double Turn(PlacementPlan p) => p.Prefill!.Seconds(AgentTurn.ColdPromptTokens, 0) +
                                        PlacementSolver.BatchTurnDecodeTokens / p.EstimatedTokensPerSecond;
        foreach (PlacementPlan p in same.Where(p => p.EstimatedTokensPerSecond >= floor))
        {
            Assert.True(Turn(chosen) <= Turn(p), $"batch {batch}: {Turn(chosen):F1} s against {p.MaxBatch}: {Turn(p):F1} s");
        }
        // Resident experts upload nothing: the plain rule, at most 512.
        HardwareInfo big = Machine(48, 64);
        Assert.False(PlacementSolver.UploadBound(PlacementSolver.Solve(inv, big, o with { MaxBatch = 128 })));
        Assert.Equal(512, PlacementSolver.ChooseBatch(inv, big, o));
    }

    /// <summary>A GPU slow enough that a 512-token layer would run past the submission budget gets a smaller batch
    /// (SubmissionLimits); the RX 6800's rates keep 512.</summary>
    [Fact]
    public void ASlowGpuGetsABatchWhoseLayerFitsTheSubmissionBudget()
    {
        ModelInventory inv = Dense8B();
        PlanOptions o = Opts with { ContextSize = 4096 };
        HardwareInfo fast = Machine(24, 32);
        HardwareInfo Rate(double flops) => fast with { Cost = fast.Cost with { Calibrated = true, GpuGemmFlops = flops } };
        Assert.Equal(512, PlacementSolver.ChooseBatch(inv, Rate(6e12), o));
        double perToken = PlacementSolver.MaxLayerFlopsPerToken(inv);
        Assert.InRange(perToken, 0.3e9, 0.5e9); // an 8B layer: about 0.2 G weights
        // 300 tokens fit 250 ms: 256.
        Assert.Equal(256, PlacementSolver.ChooseBatch(inv, Rate(300 * perToken / 0.25), o));
        // 100 tokens: below the candidates, the power of two under it.
        Assert.Equal(64, PlacementSolver.ChooseBatch(inv, Rate(100 * perToken / 0.25), o));
        Assert.Equal(PlacementSolver.MinTimedBatch, PlacementSolver.ChooseBatch(inv, Rate(1e9), o));
        // A software adapter has no TDR; an uncalibrated model keeps the candidates.
        Assert.Equal(512, PlacementSolver.ChooseBatch(inv, Rate(1e9) with { Caps = new DeviceCaps { Software = true } }, o));
        Assert.Equal(512, PlacementSolver.ChooseBatch(inv, fast with { Cost = fast.Cost with { Calibrated = false, GpuGemmFlops = 1e9 } }, o));
    }

    [Fact]
    public void SubmissionLimitsShrinkOnlyOnSlowerGpus()
    {
        var rx6800 = new CostModel { Calibrated = true, GpuGemmFlops = 7e12, VramBandwidth = 450e9 };
        Assert.Equal(GpuKernels.DefaultAttentionWorkBudget, SubmissionLimits.AttentionPairs(rx6800));
        Assert.Equal(GpuKernels.DefaultAttentionWorkBudget, SubmissionLimits.AttentionPairs(new CostModel()));
        Assert.Equal(GpuKernels.DefaultAttentionWorkBudget / 4,
            SubmissionLimits.AttentionPairs(rx6800 with { GpuGemmFlops = SubmissionLimits.ReferenceGemmFlops / 4 }));
        Assert.Equal(SubmissionLimits.MinAttentionPairs, SubmissionLimits.AttentionPairs(rx6800 with { GpuGemmFlops = 1e6 }));
        // Qwen3-8B's ~125 MB layers: 4 per submission on the RX 6800 (0.3 ms each), 1 at 20 GB/s (6 ms each).
        Assert.Equal(4, SubmissionLimits.LayersPerSubmit(4, 125e6, rx6800));
        Assert.Equal(2, SubmissionLimits.LayersPerSubmit(4, 125e6, rx6800 with { VramBandwidth = 60e9 }));
        Assert.Equal(4, SubmissionLimits.LayersPerSubmit(4, 125e6, rx6800 with { VramBandwidth = 300e9 }));
        Assert.Equal(1, SubmissionLimits.LayersPerSubmit(4, 125e6, rx6800 with { VramBandwidth = 20e9 }));
        Assert.Equal(4, SubmissionLimits.LayersPerSubmit(4, 125e6, new CostModel { VramBandwidth = 20e9 }));
        // A partial offload of a large dense model on the RX 6800 (600 MB layers): still the table's 4.
        Assert.Equal(4, SubmissionLimits.LayersPerSubmit(4, 600e6, rx6800 with { VramBandwidth = 405e9 }));
        // Software adapters keep the defaults.
        Assert.Equal(4, SubmissionLimits.LayersPerSubmit(4, 125e6, rx6800 with { VramBandwidth = 20e9 }, software: true));
        Assert.Equal(GpuKernels.DefaultAttentionWorkBudget,
            SubmissionLimits.AttentionPairs(rx6800 with { GpuGemmFlops = 1e9 }, software: true));
        Assert.Equal(int.MaxValue, SubmissionLimits.MaxPrefillBatch(1e9, new CostModel()));
    }

    [Trait("Category", "Model")]
    [SkippableFact]
    public void EngineResolvesTheContextOnce()
    {
        string path = TestModels.Require(TestModels.Qwen3_06B);
        var logs = new List<string>();
        var options = new EngineOptions { Device = ComputeDevice.Cpu, Log = logs.Add, Debug = new DebugOptions { PrefillBatch = 32 } };
        using (Engine auto = Engine.Load(path, options))
        {
            Assert.InRange(auto.ContextSize, ContextSize.AutoFloor, ContextSize.AutoCeiling);
            using Session s = auto.CreateSession();
            Assert.Equal(auto.ContextSize, s.ContextSize);
        }
        PlacementPlan max = Engine.Plan(path, options with { Context = ContextSize.Max }).Plan;
        Assert.True(max.ContextSize > ContextSize.AutoFloor);
        Assert.Contains("max", max.ContextNote);
        PlacementPlan over = Engine.Plan(path, options with { Context = max.ContextSize * 2 }).Plan;
        Assert.Equal(max.ContextSize, over.ContextSize);
        Assert.Contains(logs, l => l.Contains("longer than the model's trained"));
        Assert.Contains("Context: 1000 tokens per session", Engine.Plan(path, options with { Context = 1000 }).Plan.Describe());
        // The CPU keeps the default prefill batch when none is forced.
        Assert.Equal(DebugOptions.DefaultPrefillBatch, Engine.Plan(path, options with { Debug = new DebugOptions() }).Plan.MaxBatch);
    }
}
