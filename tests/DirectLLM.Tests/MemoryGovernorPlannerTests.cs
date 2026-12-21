using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.Selection;
using DirectLLM.TestSupport;
using static DirectLLM.Tests.MemoryGovernorFakes;

namespace DirectLLM.Tests;

/// <summary>The planner's physical-free VRAM bound and the load back-off steps.</summary>
[Collection(MemoryGovernorFakes.Collection)]
public class MemoryGovernorPlannerTests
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
        Assert.Equal(4000 - perPage, o1.Tuning.MaxExpertSlots);
        Assert.Contains("expert slots", what1);
        var (o2, what2) = ModelBuilder.BackOff(Plan(ExpertMode.Cache, 100, 48, 256), options, c)!.Value;
        Assert.Equal(ExpertMode.Cpu, o2.Tuning.ExpertMode);
        Assert.Contains("CPU", what2);
        var (o3, _) = ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 48, 256), options, c)!.Value;
        Assert.Equal(new KernelForce(AttnPrefillSelector.SelectorId, AttnPrefillSelector.Own), o3.Tuning.Kernels[^1]);
        var (o4, what4) = ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 48, 0), options, c)!.Value;
        Assert.Equal(42, o4.Tuning.GpuLayers);
        Assert.Contains("42 GPU layers", what4);
        Assert.Equal(1, ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 2, 0), options, c)!.Value.Options.Tuning.GpuLayers);
        Assert.Null(ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 1, 0), options, c));
    }
}
