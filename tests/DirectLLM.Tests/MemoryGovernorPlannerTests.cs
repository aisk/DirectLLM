using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.Selection;
using DirectLLM.TestSupport;
using Xunit.Abstractions;
using static DirectLLM.Tests.MemoryGovernorFakes;

namespace DirectLLM.Tests;

/// <summary>The planner's physical-free VRAM bound and the load back-off steps.</summary>
[Collection(MemoryGovernorFakes.Collection)]
public class MemoryGovernorPlannerTests(ITestOutputHelper output)
{
    [Fact]
    public void UsableVramTakesThePhysicallyFreeBound()
    {
        var hw = new HardwareInfo
        {
            GpuAvailable = true,
            VramBudget = 15 * GiB,
            VramUsage = 0,
            DedicatedVram = 16 * GiB,
        };
        Assert.Equal(VramBound.Budget, hw.VramBoundBy);
        Assert.Equal(hw.BudgetBound, hw.UsableVram);

        // Another process holds 7 GiB: 9 GiB physically free minus the 5% margin (819 MiB).
        HardwareInfo busy = hw with { AdapterDedicatedUsed = 7 * GiB };
        Assert.Equal(HardwareInfo.DefaultVramMargin(16 * GiB), busy.VramMargin);
        Assert.Equal(819UL << 20, busy.VramMargin >> 20 << 20);
        Assert.Equal(9 * GiB - busy.VramMargin, busy.UsableVram);
        Assert.Equal(VramBound.PhysicalFree, busy.VramBoundBy);

        // Idle (0.5 GiB used by the desktop): the budget bound is the smaller one, as before.
        HardwareInfo idle = hw with { AdapterDedicatedUsed = GiB / 2 };
        Assert.Equal(VramBound.Budget, idle.VramBoundBy);

        // A small card keeps at least 512 MiB; a reserve and a limit plug in.
        Assert.Equal(512UL << 20, HardwareInfo.DefaultVramMargin(4 * GiB));
        Assert.Equal(9 * GiB - 2 * GiB, (busy with { VramReserve = 2 * GiB }).UsableVram);
        HardwareInfo limited = busy with { VramLimit = 4 * GiB };
        Assert.Equal(4 * GiB, limited.UsableVram);
        Assert.Equal(VramBound.Limit, limited.VramBoundBy);

        // UMA: the dedicated figure is not what the GPU allocates from.
        Assert.Equal(VramBound.Budget, (busy with { Uma = true }).VramBoundBy);
    }

    /// <summary>The plan fills 95% of the DXGI budget where the physically free VRAM and demoted memory are known, else 92%; the debug key sets another share, and the physical bound still
    /// applies.</summary>
    [Fact]
    public void BudgetShareFollowsTheKeyOrWhatCanBeRead()
    {
        // The RX 6800 of docs/decisions.md: a 15,561 MiB budget, 15,356 MiB physically free.
        var card = new HardwareInfo
        {
            GpuAvailable = true, VramBudget = 15561 * MiB, DedicatedVram = 16 * GiB,
            AdapterDedicatedUsed = (16384 - 15356) * MiB, DemotedCritical = 0,
        };
        var options = new ModelBuilder.Options { Debug = new DebugOptions { VramBudgetShare = 0.92 } };
        foreach (HardwareInfo smaller in (HardwareInfo[])[options.Limit(card),
                     new ModelBuilder.Options().Limit(card with { DemotedCritical = null }),
                     new ModelBuilder.Options().Limit(card with { AdapterDedicatedUsed = null })])
        {
            Assert.Equal((ulong)(15561 * MiB * 0.92), smaller.UsableVram);
            Assert.Equal(VramBound.Budget, smaller.VramBoundBy);
        }
        HardwareInfo larger = new ModelBuilder.Options().Limit(card);
        Assert.Equal((ulong)(15561 * MiB * 0.95), larger.BudgetBound);
        Assert.Equal(VramBound.PhysicalFree, larger.VramBoundBy);
        Assert.Equal(15356 * MiB - card.VramMargin, larger.UsableVram);
        // Without the key the share the hardware carries stays (a layer rebuild plans with the load's).
        Assert.Equal(0.8, new ModelBuilder.Options().Limit(card with { BudgetShare = 0.8 }).EffectiveBudgetShare);
    }

    /// <summary>A load above 92% whose weights went to system memory is refused only when 92% plans less: not under
    /// 32 MiB, not for bytes demoted before the load, not where another bound rules or the model fits with room.</summary>
    [Fact]
    public void DemotedWeightsRefuseALoadOnlyWhereTheShareMatters()
    {
        ModelInventory inv = PlannerInputs.Dense8B();
        var options = new ModelBuilder.Options { Debug = new DebugOptions { PrefillBatch = 128 } };
        PlanOptions o = options.PlanOptions;
        // DmlGemmBytes takes the bound down to the model's size, where the two shares differ.
        HardwareInfo roomy = PlannerInputs.Machine(16) with
        {
            DedicatedVram = 17 * GiB, AdapterDedicatedUsed = 0, DemotedCritical = 0, BudgetShare = 0.95,
        };
        ulong need = PlacementSolver.Solve(inv, roomy, o).TotalBytes;
        HardwareInfo tight = roomy with { DmlGemmBytes = roomy.UsableVram - need - 16 * MiB };
        var report = new PlanReport(inv, tight, o);
        Assert.Equal(need, report.Plan.TotalBytes);

        static MemorySnapshot Demoted(ulong? mib) => new() { KmtDemotedCritical = mib * MiB };
        var e = Assert.Throws<OutOfVideoMemoryException>(() => ModelBuilder.CheckPlacedInVram(report, options, Demoted(64)));
        Assert.True(e.Demoted);
        Assert.Contains("64 MiB", e.Message);

        ModelBuilder.CheckPlacedInVram(report, options, Demoted(31));
        var log = new List<string>();
        ModelBuilder.CheckPlacedInVram(report, options with { Log = log.Add }, Demoted(null));
        Assert.Contains("could not be read", Assert.Single(log));
        ModelBuilder.CheckPlacedInVram(new PlanReport(inv, tight with { DemotedCritical = 64 * MiB }, o), options, Demoted(64));
        ModelBuilder.CheckPlacedInVram(new PlanReport(inv, tight with { BudgetShare = 0.92 }, o), options, Demoted(64));
        ModelBuilder.CheckPlacedInVram(new PlanReport(inv, roomy, o), options, Demoted(64));
        HardwareInfo busy = tight with { DmlGemmBytes = 0, AdapterDedicatedUsed = 12 * GiB };
        Assert.Equal(VramBound.PhysicalFree, busy.VramBoundBy);
        ModelBuilder.CheckPlacedInVram(new PlanReport(inv, busy, o), options, Demoted(64));
    }

    [Fact]
    public void SolverReportsTheBound()
    {
        ModelInventory inv = PlannerInputs.Inventory(48, moe: true);
        var hw = new HardwareInfo
        {
            Adapter = "test",
            GpuAvailable = true,
            VramBudget = 15 * GiB,
            DedicatedVram = 16 * GiB,
            AdapterDedicatedUsed = 8 * GiB,
            RamAvailable = 24 * GiB,
            RamTotal = 32 * GiB,
        };
        PlacementPlan plan = PlacementSolver.Solve(inv, hw, new PlanOptions { ContextSize = 4096 });
        Assert.Equal(VramBound.PhysicalFree, plan.VramBound);
        Assert.Equal(hw.UsableVram, plan.AvailableBytes);
        Assert.Contains("physically free", plan.Describe());
        PlacementPlan idle = PlacementSolver.Solve(inv, hw with { AdapterDedicatedUsed = GiB / 2 },
            new PlanOptions { ContextSize = 4096 });
        Assert.True(idle.ExpertSlots > plan.ExpertSlots);
    }

    /// <summary><see cref="EngineOptions.KvFirst"/> reaches the solver's inputs, with GPU layers and without.</summary>
    [Fact]
    public void KvFirstReachesThePlanOptions()
    {
        ModelConfig c = PlannerInputs.Dense8B().Config;
        Assert.True(new EngineOptions().KvFirst);
        foreach (bool on in (bool[])[true, false])
        {
            var options = ModelBuilder.Options.From(new EngineOptions { KvFirst = on }, c, null);
            Assert.Equal((on, on), (options.PlanOptions.KvFirst, options.CpuPlanOptions.KvFirst));
        }
    }

    [Fact]
    public void BackOffDropsAPageThenDirectMlThenLayers()
    {
        ModelConfig c = PlannerInputs.Inventory(48, moe: true).Config;
        var options = new ModelBuilder.Options();
        PlacementPlan Plan(ExpertMode mode, int slots, int layers, int dmlRows) => new()
        {
            GpuLayers = layers, LayerCount = 48, HeadOnGpu = layers == 48, IsMoe = true, ExpertMode = mode,
            ExpertSlots = slots, ExpertSlotBytes = 3UL << 20, WeightBytes = 0, ExpertVramBytes = 0, KvBytes = 0,
            ScratchBytes = 0, AvailableBytes = 0, RamBytes = 0, Adapter = "test", EstimatedHitRate = 0,
            VramReadPerToken = 0, PcieBytesPerToken = 0, RamReadPerToken = 0, EstimatedTokensPerSecond = 0,
            EstimatedCpuTokensPerSecond = 0, DmlAttentionRows = dmlRows,
        };
        int perPage = (int)((1UL << 30) / (3UL << 20)); // 341
        var (o1, what1) = ModelBuilder.BackOff(Plan(ExpertMode.Cache, 4000, 48, 256), options, c)!.Value;
        Assert.Equal(4000 - perPage, o1.Debug.MaxExpertSlots);
        Assert.Contains("expert slots", what1);
        var (o2, what2) = ModelBuilder.BackOff(Plan(ExpertMode.Cache, 100, 48, 256), options, c)!.Value;
        Assert.Equal(ExpertMode.Cpu, o2.Debug.ExpertMode);
        Assert.Contains("CPU", what2);
        var (o3, _) = ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 48, 256), options, c)!.Value;
        Assert.Equal(new KernelForce(AttnPrefillSelector.SelectorId, AttnPrefillSelector.Own), o3.Debug.Kernels[^1]);
        var (o4, what4) = ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 48, 0), options, c)!.Value;
        Assert.Equal(42, o4.Debug.GpuLayers);
        Assert.Contains("42 GPU layers", what4);
        Assert.Equal(1, ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 2, 0), options, c)!.Value.Options.Debug.GpuLayers);
        Assert.Null(ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 1, 0), options, c));
        // Prefill-only slots go a page at a time too, and the experts on the CPU leave none.
        var (o5, _) = ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 48, 0) with { PrefillExpertSlots = 4000 }, options, c)!.Value;
        Assert.Equal((ExpertMode.Cpu, 4000 - perPage), (o5.Debug.ExpertMode, o5.Debug.MaxExpertSlots));
        Assert.Equal(ExpertMissPolicy.Cpu, o2.Debug.PrefillMissPolicy);
    }

    /// <summary>Every build after one that ran out of video memory plans less than the failed one, down to a layer:
    /// from layers without the head (fewer layers would leave room for it), from every layer with the head on the CPU,
    /// from layers beside the head, and from expert caches.</summary>
    [SkippableTheory]
    [InlineData("Qwen3-0.6B", 1)]
    [InlineData("dense", 2)]
    [InlineData("dense", 3.6)]
    [InlineData("dense", 5.375)]
    [InlineData("every layer, head on the CPU", 0)]
    [InlineData("dense", 16)]
    [InlineData("moe", 2)]
    [InlineData("moe", 8)]
    [InlineData("moe", 24)]
    public void EveryRetryPlansLess(string model, double vramGiB)
    {
        ModelInventory inv;
        if (model == "Qwen3-0.6B")
        {
            TestModels.Require(TestModels.Qwen3_06B);
            using var f = Gguf.GgufFile.Open(TestModels.Qwen3_06B);
            inv = ModelInventory.FromGguf(f);
        }
        else
        {
            inv = model == "moe" ? PlannerInputs.Moe30B() : PlannerInputs.Dense8B();
        }
        HardwareInfo Machine(double gib) => PlannerInputs.Machine(gib, 32, PlannerInputs.Measured);
        HardwareInfo hw = Machine(vramGiB);
        if (vramGiB == 0)
        {
            hw = Enumerable.Range(32, 480).Select(i => Machine(i / 32.0)).First(h =>
                PlacementSolver.Solve(inv, h, new PlanOptions { ContextSize = 4096, MaxBatch = 256 }) is { HeadOnGpu: false } p &&
                p.GpuLayers == p.LayerCount);
        }
        PlacementPlan Solve(ModelBuilder.Options o) =>
            PlacementSolver.Solve(inv, hw, new PlanOptions { ContextSize = 4096, MaxBatch = 256, Debug = o.Debug });
        var options = new ModelBuilder.Options();
        PlacementPlan plan = Solve(options);
        output.WriteLine($"{plan.PlacedText}, {plan.TotalBytes >> 20} MiB");
        int retries = 0;
        while (ModelBuilder.BackOff(plan, options, inv.Config) is { } next)
        {
            options = next.Options with { BelowVram = plan.TotalBytes };
            PlacementPlan smaller = ModelBuilder.PlanBelow(Solve, p => p, ref options, inv.Config);
            output.WriteLine($"{next.What}: {smaller.PlacedText}, {smaller.TotalBytes >> 20} MiB");
            Assert.True(smaller.TotalBytes < plan.TotalBytes);
            Assert.True(smaller.GpuLayers <= plan.GpuLayers && (plan.HeadOnGpu || !smaller.HeadOnGpu));
            plan = smaller;
            Assert.True(++retries < 100);
        }
        Assert.Equal((1, false), (plan.GpuLayers, plan.HeadOnGpu));
        options = options with { BelowVram = plan.TotalBytes };
        Assert.Throws<OutOfVideoMemoryException>(() => ModelBuilder.PlanBelow(Solve, p => p, ref options, inv.Config));
    }
}
