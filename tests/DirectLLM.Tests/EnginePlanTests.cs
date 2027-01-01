using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;

namespace DirectLLM.Tests;

/// <summary><see cref="Engine.Plan"/> returns the plan <see cref="Engine.Load"/> builds (Qwen3-0.6B on the CPU).</summary>
[Trait("Category", "Model")]
public class EnginePlanTests
{
    [SkippableFact]
    public void CpuPlanMatchesTheCpuLoad()
    {
        TestModels.Require(TestModels.Qwen3_06B);
        var options = new EngineOptions { Context = 512, Log = _ => { }, Debug = new DebugOptions { GpuLayers = 0, PrefillBatch = 128 } };
        PlanReport report = Engine.Plan(TestModels.Qwen3_06B, options);
        using Engine engine = Engine.Load(TestModels.Qwen3_06B, options);
        Assert.Equal(ComputeDevice.Cpu, engine.Backend);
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
        var options = new EngineOptions { Context = 512, Log = _ => { }, Debug = new DebugOptions { PrefillBatch = 128 } };
        // The plan and the load probe at different moments: both see the same fixed memory figures, so what other
        // processes allocate in between cannot change the plan.
        using var vram = new FixedVram();
        PlacementPlan planned = Engine.Plan(TestModels.Qwen3_06B, options).Plan;
        using Engine engine = Engine.Load(TestModels.Qwen3_06B, options);
        Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        PlacementPlan built = Assert.IsType<PlacementPlan>(engine.Placement);
        Assert.Equal(planned.Notes, built.Notes);
        // The prefix cache's auto budget follows the free RAM, which FixedVram does not fix.
        Assert.Equal(planned with { Notes = built.Notes, PrefixCacheBytes = built.PrefixCacheBytes, PrefixCacheNote = built.PrefixCacheNote, KvFirstNote = built.KvFirstNote }, built);
        Assert.Equal(planned.LayerCount, built.GpuLayers);
    }
}
