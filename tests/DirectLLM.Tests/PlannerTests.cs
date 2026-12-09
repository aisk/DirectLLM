using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The placement solver on synthetic inventories: dense and MoE placement, expert modes and slot caps, the
/// calibrated cost model, hit-rate curves, KV per session, the RAM arena and SSD tiers, and size parsing.</summary>
public class PlannerTests
{
    [Fact]
    public void SolverPlacesDenseModels()
    {
        ModelInventory inv = Inventory(36, moe: false);
        PlacementPlan all = PlacementSolver.Solve(inv, Machine(16, 16), Ctx4K);
        Assert.Equal(36, all.GpuLayers);
        Assert.True(all.HeadOnGpu);
        Assert.Equal(ExpertMode.Cpu, all.ExpertMode);
        Assert.True(all.GpuBeatsCpu);

        PlacementPlan part = PlacementSolver.Solve(inv, Machine(4, 16), Ctx4K);
        Assert.InRange(part.GpuLayers, 1, 35);
        Assert.False(part.HeadOnGpu);
        Assert.True(part.TotalBytes <= part.AvailableBytes);
        Assert.True(part.RamReadPerToken > 0);

        Assert.Throws<OutOfVideoMemoryException>(() => PlacementSolver.Solve(inv, Machine(4, 16), Ctx4K with { GpuLayers = 36 }));
        Assert.Equal(0, PlacementSolver.Solve(inv, new HardwareInfo(), Ctx4K).GpuLayers);
    }

    [Fact]
    public void SolverPicksResidentCacheOrCpuExperts()
    {
        // 48 layers x 128 experts x 3 MiB = 18 GiB of experts.
        ModelInventory inv = Inventory(48, moe: true, attn: 10 << 20);
        PlacementPlan big = PlacementSolver.Solve(inv, Machine(40, 16), Ctx4K);
        Assert.Equal(ExpertMode.Resident, big.ExpertMode);
        Assert.Equal(0UL, big.PcieBytesPerToken);

        PlacementPlan card16 = PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K);
        Assert.Equal(48, card16.GpuLayers);
        Assert.Equal(ExpertMode.Cache, card16.ExpertMode);
        Assert.True(card16.ExpertSlots > 3000 && card16.ExpertSlots < 48 * 128);
        Assert.True(card16.TotalBytes <= card16.AvailableBytes);
        Assert.True(card16.RamReadPerToken > 0); // misses computed on the CPU by default
        Assert.True(PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K with { DecodeMissPolicy = ExpertMissPolicy.Upload })
            .PcieBytesPerToken > 0);

        // 100 slots: two per layer (a quarter of a token's experts hit at best); the CPU experts are estimated
        // faster, so the solver drops the cache unless it is forced.
        PlacementPlan capped = PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K with { MaxExpertSlots = 100 });
        Assert.Equal(ExpertMode.Cpu, capped.ExpertMode);
        Assert.Equal(100, PlacementSolver.Solve(inv, Machine(15.2, 16),
            Ctx4K with { MaxExpertSlots = 100, ExpertMode = ExpertMode.Cache }).ExpertSlots);
        Assert.True(capped.EstimatedTokensPerSecond < card16.EstimatedTokensPerSecond);

        // Room for the non-expert weights only: experts go to the CPU.
        PlacementPlan tiny = PlacementSolver.Solve(inv, Machine(1.76, 16), Ctx4K);
        Assert.Equal(ExpertMode.Cpu, tiny.ExpertMode);
        Assert.True(tiny.GpuLayers > 0);
        Assert.Throws<OutOfVideoMemoryException>(() =>
            PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K with { ExpertMode = ExpertMode.Resident }));
        Assert.Equal(ExpertMode.Cpu, PlacementSolver.Solve(inv, Machine(15.2, 16), Ctx4K with { ExpertMode = ExpertMode.Cpu }).ExpertMode);
    }

    [Fact]
    public void PlannerUsesCalibratedInputs()
    {
        ModelInventory inv = Moe30B();
        PlacementPlan fitted = PlacementSolver.Solve(inv, Machine(15.2), Ctx4K);
        PlacementPlan calibrated = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured), Ctx4K);
        Assert.False(fitted.CostModel.Calibrated);
        Assert.True(calibrated.CostModel.Calibrated);
        Assert.Contains("calibrated", calibrated.Describe());
        Assert.Contains("uncalibrated", fitted.Describe());
        Assert.Equal(fitted.ExpertSlots, calibrated.ExpertSlots); // placement is about memory, not speed
        Assert.NotEqual(fitted.EstimatedTokensPerSecond, calibrated.EstimatedTokensPerSecond);
        // Faster hardware, faster estimate.
        PlacementPlan fast = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured with { VramBandwidth = 800e9 }), Ctx4K);
        Assert.True(fast.EstimatedTokensPerSecond > calibrated.EstimatedTokensPerSecond);
        PlacementPlan slowSync = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured with { SyncSeconds = 1e-3 }), Ctx4K);
        Assert.True(slowSync.EstimatedTokensPerSecond < calibrated.EstimatedTokensPerSecond);
    }

    [Fact]
    public void PlannerCountsMissBytesOnce()
    {
        ModelInventory inv = Moe30B();
        ModelConfig c = inv.Config;
        foreach (double gib in new[] { 15.2, 8.0, 4.0 })
        {
            PlacementPlan p = PlacementSolver.Solve(inv, Machine(gib, 32, Measured), Ctx4K);
            Assert.Equal(ExpertMode.Cache, p.ExpertMode);
            ulong experts = 0, dense = inv.HeadTensorBytes;
            for (int i = 0; i < c.LayerCount; i++)
            {
                experts += (ulong)c.ExpertUsedCount * inv.ExpertBytes[i];
                dense += inv.AttentionBytes[i] + inv.MoeSharedBytes[i];
            }
            // Every routed expert byte is read once: from VRAM (hit) or by the CPU (miss).
            double total = p.VramReadPerToken + (double)p.RamReadPerToken;
            Assert.InRange(total, dense + experts - 1024.0 * c.LayerCount, dense + experts + 1024.0 * c.LayerCount);
            // Cpu miss policy: one background upload per layer that missed.
            Assert.True(p.PcieBytesPerToken <= (ulong)c.LayerCount * inv.ExpertBytes[0]);
        }
    }

    [Fact]
    public void HitRateDependsOnPartitionMode()
    {
        ModelConfig c = Moe30B().Config;
        // Per-layer partitions (fewer than two tokens' worth of slots): at most slots/layer of a token's k experts.
        double perLayer = PlacementSolver.EstimateHitRate(253, 48, c);
        Assert.InRange(perLayer, 0.25, 0.5);
        Assert.True(perLayer <= 253.0 / 48 / 8);
        // The same slots as one global LRU smaller than a token's working set (48 x 8) thrash.
        Assert.Equal(0, PlacementSolver.EstimateHitRate(253, 48, c, perLayerOption: false));
        // Fewer slots than layers: global LRU, nothing survives a token.
        Assert.Equal(0, PlacementSolver.EstimateHitRate(40, 48, c));
        // Big caches: global LRU, high hit rates.
        Assert.InRange(PlacementSolver.EstimateHitRate(4207, 48, c), 0.97, 1.0);
        Assert.InRange(PlacementSolver.EstimateHitRate(1624, 48, c), 0.8, 0.95);
        Assert.True(PlacementSolver.EstimateHitRate(1624, 48, c) > PlacementSolver.EstimateHitRate(800, 48, c));
    }

    [Fact]
    public void PlannerComparesSmallCacheWithCpuExperts()
    {
        ModelInventory inv = Moe30B();
        // A cache of 16..47 slots is a thrashing global LRU: computing the experts on the CPU is cheaper.
        PlacementPlan capped = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured), Ctx4K with { MaxExpertSlots = 40 });
        Assert.Equal(ExpertMode.Cpu, capped.ExpertMode);
        Assert.Equal(0, capped.ExpertSlots);
        // Forcing the cache keeps it (and its worse estimate).
        PlacementPlan forced = PlacementSolver.Solve(inv, Machine(15.2, 32, Measured),
            Ctx4K with { MaxExpertSlots = 40, ExpertMode = ExpertMode.Cache });
        Assert.Equal(ExpertMode.Cache, forced.ExpertMode);
        Assert.True(forced.EstimatedTokensPerSecond < capped.EstimatedTokensPerSecond);
        // A useful cache stays.
        Assert.Equal(ExpertMode.Cache, PlacementSolver.Solve(inv, Machine(8, 32, Measured), Ctx4K).ExpertMode);
    }

    [Fact]
    public void ExpertSlotCapBelowMinimumIsAnError()
    {
        ModelInventory inv = Moe30B();
        for (int slots = 1; slots < PlacementSolver.MinSlots(inv.Config); slots += 7)
        {
            var e = Assert.Throws<ArgumentOutOfRangeException>(() =>
                PlacementSolver.Solve(inv, Machine(15.2), Ctx4K with { MaxExpertSlots = slots }));
            Assert.Contains("--expert-slots", e.Message);
        }
        // With the experts on the CPU anyway the cap does not matter.
        Assert.Equal(ExpertMode.Cpu, PlacementSolver.Solve(inv, Machine(15.2),
            Ctx4K with { MaxExpertSlots = 4, ExpertMode = ExpertMode.Cpu }).ExpertMode);
    }

    [Fact]
    public void PlannerReservesKvPerSessionAndHonoursHeadSupport()
    {
        ModelInventory inv = Inventory(28, moe: false);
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

    [Fact]
    public void PlannerKeepsMmapWhenExpertsFitInRam()
    {
        ModelInventory inv = Moe30B(); // 48 x 128 x 3 MiB = 18 GiB of experts
        PlacementPlan p = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd), Ctx4K);
        Assert.Equal(ExpertSource.Mmap, p.ExpertSource);
        Assert.Equal(0UL, p.SsdReadPerToken);
        Assert.Equal(1.0, p.EstimatedRamHitRate);
        // Resident experts: nothing for the host tiers.
        PlacementPlan big = PlacementSolver.Solve(inv, Machine(40, 2, SataSsd), Ctx4K);
        Assert.Equal(ExpertMode.Resident, big.ExpertMode);
        Assert.Equal(ExpertSource.Mmap, big.ExpertSource);
        Assert.Equal(0UL, big.HostExpertBytes);
    }

    [Fact]
    public void PlannerUsesAnArenaForSmallRam()
    {
        ModelInventory inv = Moe30B();
        // 16 GiB free: 18 GiB of experts do not fit comfortably -> arena of free - reserve.
        PlacementPlan auto = PlacementSolver.Solve(inv, Machine(4, 16, SataSsd), Ctx4K);
        Assert.Equal(ExpertSource.Arena, auto.ExpertSource);
        Assert.InRange(auto.ArenaBytes, 10UL << 30, 12UL << 30);
        Assert.True(auto.SsdReadPerToken > 0);
        Assert.Contains("RAM arena", auto.Describe());
        Assert.Contains("SSD", auto.Describe());

        // An explicit budget on a big machine: the arena, sized by it; smaller budgets read more from the SSD and are
        // slower.
        PlacementPlan b8 = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd), Ctx4K with { RamBudget = 8L << 30 });
        PlacementPlan b4 = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd), Ctx4K with { RamBudget = 4L << 30 });
        Assert.Equal(ExpertSource.Arena, b4.ExpertSource);
        Assert.Equal((int)((4L << 30) / (long)b4.ArenaSlotBytes), b4.ArenaSlots);
        Assert.True(b4.SsdReadPerToken > b8.SsdReadPerToken);
        Assert.True(b4.EstimatedRamHitRate < b8.EstimatedRamHitRate);
        Assert.True(b4.EstimatedTokensPerSecond < b8.EstimatedTokensPerSecond);
        // The estimate pays for the SSD reads at the calibrated random rate.
        double ssdSeconds = b4.SsdReadPerToken / b4.CostModel.SsdRandomBandwidth;
        Assert.True(1 / b4.EstimatedTokensPerSecond > ssdSeconds);

        // Below the minimum: raised, with a note.
        PlacementPlan tiny = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd), Ctx4K with { RamBudget = 64L << 20 });
        Assert.Equal(ExpertStore.MinSlots(inv.Config), tiny.ArenaSlots);
        Assert.NotEmpty(tiny.Notes);

        // Forced mmap ignores the budget.
        PlacementPlan mmap = PlacementSolver.Solve(inv, Machine(4, 32, SataSsd),
            Ctx4K with { RamBudget = 4L << 30, ExpertSource = ExpertSource.Mmap });
        Assert.Equal(ExpertSource.Mmap, mmap.ExpertSource);

        // CPU only (no GPU): every expert on the host.
        PlacementPlan cpu = PlacementSolver.Solve(inv, Machine(0, 32, SataSsd), Ctx4K with { RamBudget = 4L << 30 });
        Assert.Equal(0, cpu.GpuLayers);
        Assert.Equal(ExpertSource.Arena, cpu.ExpertSource);
        Assert.True(cpu.SsdReadPerToken > b4.SsdReadPerToken); // no VRAM tier in front of it
    }

    [Fact]
    public void TierMissRatesAreConsistent()
    {
        (double host, double ssd) = PlacementSolver.TierMissRates(0.4, 0.05, 1);
        Assert.Equal(0.6, host, 6);
        Assert.Equal(0, ssd);
        (host, ssd) = PlacementSolver.TierMissRates(0.4, 0.05, 0.2);
        Assert.InRange(ssd, 0.001, host);
        (_, double ssdMore) = PlacementSolver.TierMissRates(0.4, 0.05, 0.4);
        Assert.True(ssdMore < ssd);
        (_, double noVram) = PlacementSolver.TierMissRates(0, 0, 0.2);
        Assert.True(noVram > ssd);
    }

    [Fact]
    public void HostHitRateIsOneAtFullCoverage()
    {
        Assert.Equal(1.0, PlacementSolver.EstimateHostHitRate(1));
        Assert.Equal(0.0, PlacementSolver.EstimateHostHitRate(0));
        double prev = 0;
        for (double f = 0.05; f < 1; f += 0.05)
        {
            double h = PlacementSolver.EstimateHostHitRate(f);
            Assert.InRange(h, prev, 1);
            prev = h;
        }
        Assert.Equal(0, PlacementSolver.TierMissRates(0.3, 0.6, 0.4).Ssd, 12);
    }

    [Fact]
    public void SizesParse()
    {
        Assert.Equal(4L << 30, ByteSize.Parse("4G"));
        Assert.Equal(512L << 20, ByteSize.Parse("512M"));
        Assert.Equal(3L << 29, ByteSize.Parse("1.5GiB"));
        Assert.Equal(2L << 30, ByteSize.Parse("2"));
        Assert.Equal(0, ByteSize.Parse(null));
        Assert.Throws<ArgumentException>(() => ByteSize.Parse("lots"));
    }
}

/// <summary>The placement-forwarding properties of <see cref="EngineOptions"/> and <see cref="PlanOptions"/>.</summary>
public class PlacementForwardingTests
{
    [Fact]
    public void ForwardingPropertiesApplyToThePlacementSetBeforeThem()
    {
        var p = new PlacementOptions { RamBudget = 4L << 30 };
        var o = new EngineOptions { Placement = p, GpuLayers = 0 };
        Assert.Equal(0, o.Placement.GpuLayers);
        Assert.Equal(4L << 30, o.RamBudget);
        var plan = new PlanOptions { Placement = p, GpuLayers = 3 };
        Assert.Equal(3, plan.Placement.GpuLayers);
        Assert.Equal(4L << 30, plan.RamBudget);
    }

    [Fact]
    public void PlacementAfterAForwardingPropertyThrows()
    {
        var p = new PlacementOptions { RamBudget = 4L << 30 };
        Assert.Throws<InvalidOperationException>(() => new EngineOptions { GpuLayers = 0, Placement = p });
        Assert.Throws<InvalidOperationException>(() => new PlanOptions { GpuLayers = 0, Placement = p });
        var o = new EngineOptions { GpuLayers = 0 };
        Assert.Throws<InvalidOperationException>(() => o with { RamBudget = 1, Placement = p });
    }

    [Fact]
    public void WithCanReplaceThePlacementOfACopy()
    {
        var o = new EngineOptions { GpuLayers = 0, ContextSize = 512 };
        var p = new PlacementOptions { RamBudget = 4L << 30 };
        EngineOptions copy = o with { Placement = p };
        Assert.Same(p, copy.Placement);
        Assert.Equal(512, copy.ContextSize);
        Assert.Equal(0, o.GpuLayers);
        // The guard does not take part in equality.
        Assert.Equal(new EngineOptions { Placement = new PlacementOptions { GpuLayers = 0 } }, new EngineOptions { GpuLayers = 0 });
        Assert.Equal(new PlanOptions { Placement = new PlacementOptions { Sessions = 2 } }, new PlanOptions { Sessions = 2 });
    }
}

/// <summary><see cref="Engine.Plan"/> returns the plan <see cref="Engine.Load"/> builds (Qwen3-0.6B on the CPU).</summary>
[Trait("Category", "Model")]
public class EnginePlanTests
{
    [SkippableFact]
    public void CpuPlanMatchesTheCpuLoad()
    {
        TestModels.Require(TestModels.Qwen3_06B);
        var options = new EngineOptions { ContextSize = 512, BatchSize = 128, GpuLayers = 0, Log = _ => { } };
        PlanReport report = Engine.Plan(TestModels.Qwen3_06B, options);
        using Engine engine = Engine.Load(TestModels.Qwen3_06B, options);
        Assert.Equal(ComputeBackend.Cpu, engine.Backend);
        Assert.Null(engine.Placement);
        Assert.False(report.Hardware.GpuAvailable);
        Assert.Equal(0, report.Plan.GpuLayers);
        Assert.False(report.Plan.HeadOnGpu);
        Assert.Equal(ExpertSource.Mmap, report.Plan.ExpertSource);
    }
}

/// <summary><see cref="Engine.Plan"/> returns the GPU plan <see cref="Engine.Load"/> builds (Qwen3-0.6B).</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class GpuEnginePlanTests(GpuFixture gpu)
{
    [SkippableFact]
    public void GpuPlanMatchesTheGpuLoad()
    {
        gpu.Require();
        TestModels.Require(TestModels.Qwen3_06B);
        var options = new EngineOptions { ContextSize = 512, BatchSize = 128, Log = _ => { } };
        PlacementPlan planned = Engine.Plan(TestModels.Qwen3_06B, options).Plan;
        using Engine engine = Engine.Load(TestModels.Qwen3_06B, options);
        Assert.Equal(ComputeBackend.Gpu, engine.Backend);
        PlacementPlan built = Assert.IsType<PlacementPlan>(engine.Placement);
        // The free VRAM is probed twice (it moves with other processes); everything else must be the same.
        Assert.Equal(planned.Notes, built.Notes);
        Assert.Equal(planned with { AvailableBytes = 0, Notes = built.Notes }, built with { AvailableBytes = 0 });
        Assert.Equal(planned.LayerCount, built.GpuLayers);
    }
}
