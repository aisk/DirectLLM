using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>--context auto:N (docs/design.md, "The agent context goal"): parsing, stage A (costs paid as the
/// context fills, up to the target), stage B (costs paid up front, only to reach the minimum, the shortest agent turn
/// among the variants), the speed floors and the agent fit; and the prefill estimate the turn is built on.</summary>
public class AgentContextTests
{
    private static readonly PlanOptions Opts = new() { MaxBatch = 256, Debug = new DebugOptions { PrefillStream = PrefillStreamMode.Off } };

    [Fact]
    public void ParsesAndPrintsTheAgentGoal()
    {
        ContextSize c = ContextSize.Parse("auto:64K");
        Assert.True(c.IsAuto);
        Assert.Equal(65536, c.Target);
        Assert.Equal(c, ContextSize.Parse("AUTO:65536"));
        Assert.Equal(c, ContextSize.AutoTarget(65536));
        Assert.Equal("auto:64K", c.ToString());
        Assert.Equal(c, ContextSize.Parse(c.ToString()));
        Assert.Equal("auto:50000", ContextSize.AutoTarget(50000).ToString());
        Assert.NotEqual(ContextSize.Auto, c);
        Assert.Null(ContextSize.Auto.Target);
        Assert.Null(((ContextSize)8192).Target);
        foreach (string bad in new[] { "auto:2K", "auto:", "auto:big", "auto:-1", "auto:64Kx" })
        {
            Assert.Throws<ArgumentException>(() => ContextSize.Parse(bad));
        }
        Assert.Throws<ArgumentOutOfRangeException>(() => ContextSize.AutoTarget(2048));
    }

    /// <summary>The default goal is a value of its own, since conversations first decides what it aims at; a target the
    /// user names may go as far, but never has the reading time as a limit.</summary>
    [Fact]
    public void TheDefaultGoalFollowsConversationsFirst()
    {
        ContextSize c = ContextSize.Parse("auto:agents");
        Assert.Equal(ContextSize.Agents, c);
        Assert.Equal("auto:agents", c.ToString());
        Assert.True(c.IsAuto && c.IsAgents && !c.IsPlainAuto);
        Assert.Null(c.Target);
        ModelConfig config = Dense8B().Config with { ContextLength = 1 << 20 };
        (int Ceiling, int? Target, double? Read) Of(ContextSize context, bool kvFirst)
        {
            ModelBuilder.Options o = ModelBuilder.Options.From(new EngineOptions { Context = context, KvFirst = kvFirst }, config, null);
            Assert.True(o.AutoContext);
            return (o.ContextSize, o.AutoTarget, o.AutoReadSeconds);
        }
        Assert.Equal((262144, 262144, ContextSize.AgentReadSeconds), Of(c, true));
        Assert.Equal((131072, 65536, null), Of(c, false));
        Assert.Equal((262144, 262144, null), Of(ContextSize.AutoTarget(262144), true));
        Assert.Equal((131072, 262144, null), Of(ContextSize.AutoTarget(262144), false));
        Assert.Equal((131072, null, null), Of(ContextSize.Auto, true));
    }

    /// <summary>Past 64K the default goal stops at the last step whose full context is read from nothing in time, says
    /// so, and never gives less than without conversations first; a named target goes past it.</summary>
    [Fact]
    public void TheReadingTimeLimitsOnlyTheDefaultGoal()
    {
        ModelInventory dense = Inventory(8, moe: false);
        ModelInventory inv = dense with { Config = dense.Config with { HeadCount = 8, HeadCountKv = 1, ContextLength = 262144 } };
        HardwareInfo hw = M(24);
        PlanOptions Of(double? read) => PlacementSolver.ChooseAgentContext(inv, _ => hw, Opts, 262144, 262144, read);
        double Read(int ctx) => Plan(inv, hw, Opts with { ContextSize = ctx }).ReadSeconds;
        PlanOptions named = Of(null);
        Assert.Equal(262144, named.ContextSize);
        Assert.Contains("the target", named.ContextNote);
        Assert.Equal(262144, Of(Read(262144) + 1).ContextSize);

        double limit = Read(180000);
        PlanOptions limited = Of(limit);
        Assert.InRange(limited.ContextSize, 131072, 180000);
        Assert.True(Read(limited.ContextSize) <= limit && Read(limited.ContextSize + ContextSize.AutoFloor) > limit);
        Assert.StartsWith("auto:agents: the largest within the reading time; ", limited.ContextNote);
        Assert.Contains("min to read from nothing", limited.ContextNote);

        int off = PlacementSolver.ChooseAgentContext(inv, _ => hw, Opts, ContextSize.AutoCeiling, ContextSize.AgentTarget).ContextSize;
        Assert.True(Of(0.001).ContextSize >= off);
    }

    private static PlanOptions Agent(ModelInventory inv, HardwareInfo hw, int target = 65536, PlanOptions? o = null) =>
        PlacementSolver.ChooseAgentContext(inv, _ => hw, o ?? Opts, Math.Min(inv.Config.ContextLength, ContextSize.AutoCeiling),
            target);

    /// <summary>A machine with the dev machine's measured costs.</summary>
    private static HardwareInfo M(double vramGiB) => Machine(vramGiB, 32, Measured);

    private static PlacementPlan Plan(ModelInventory inv, HardwareInfo hw, PlanOptions o) => PlacementSolver.Solve(inv, hw, o);

    /// <summary>Qwen3-8B's shape on 24 GB: plain auto stops at 8-16K by the 75% rule, the agent goal takes the trained
    /// length (40960) with every layer and the head on the GPU, and a short chat decodes as fast.</summary>
    [Fact]
    public void StageATakesTheFillTimeCostsUpToTheTarget()
    {
        ModelInventory inv = Dense8B() with { Config = Dense8B().Config with { ContextLength = 40960 } };
        HardwareInfo hw = M(24);
        (int auto, _) = PlacementSolver.ChooseContext(inv, _ => hw, Opts, 40960);
        PlanOptions a = Agent(inv, hw);
        Assert.True(auto < 40960);
        Assert.Equal(40960, a.ContextSize);
        Assert.Equal(AgentFit.Ok, a.AgentFit);
        Assert.Null(a.AgentCost);
        Assert.Contains("auto:64K: the model's trained length", a.ContextNote);
        PlacementPlan p = Plan(inv, hw, a), floor = Plan(inv, hw, Opts with { ContextSize = 4096 });
        Assert.Equal(floor.GpuLayers, p.GpuLayers);
        Assert.Equal(floor.HeadOnGpu, p.HeadOnGpu);
        Assert.True(p.EstimatedEmptyTokensPerSecond >= ContextSize.AgentEmptyShare * floor.EstimatedEmptyTokensPerSecond);
        Assert.Equal(65536, p.AgentTarget);
    }

    /// <summary>Wherever plain auto already reaches the target, the agent goal is plain auto; it never gives less.</summary>
    [Fact]
    public void NeverLessThanAuto()
    {
        ModelInventory dense = Inventory(8, moe: false);
        ModelInventory cheap = dense with { Config = dense.Config with { HeadCount = 8, HeadCountKv = 1, ContextLength = 262144 } };
        foreach ((ModelInventory inv, double vram) in new[] { (cheap, 24.0), (cheap, 6.0), (Dense8B(), 24.0), (Dense8B(), 8.0),
                     (Dense8B(), 6.0), (Moe30B(), 14.0), (Moe30B(), 8.0) })
        {
            HardwareInfo hw = M(vram);
            int ceiling = Math.Min(inv.Config.ContextLength, ContextSize.AutoCeiling);
            (int auto, _) = PlacementSolver.ChooseContext(inv, _ => hw, Opts, ceiling);
            PlanOptions a = Agent(inv, hw);
            Assert.True(a.ContextSize >= auto, $"{vram} GB: agent {a.ContextSize} < auto {auto}");
        }
        PlanOptions past = Agent(cheap, M(24));
        Assert.Equal(ContextSize.AutoCeiling, past.ContextSize);
        Assert.Contains("past the target", past.ContextNote);
    }

    /// <summary>Stage A never pays up front: for each machine of a grid, the layers, head and expert mode of an agent
    /// plan that stops at or above the minimum without stage B equal the floor plan's.</summary>
    [Fact]
    public void StageAPaysNothingUpFront()
    {
        foreach (ModelInventory inv in new[] { Dense8B(), Moe30B(), Inventory(24, moe: true, attn: 20 << 20) })
        {
            foreach (double vram in new[] { 4.0, 6, 8, 10, 14, 24 })
            {
                HardwareInfo hw = M(vram);
                PlanOptions a = Agent(inv, hw);
                if (a.AgentCost is not null || a.AgentFit is AgentFit.Short or AgentFit.Unfit)
                {
                    continue; // stage B or the fallback
                }
                PlacementPlan floor;
                try
                {
                    floor = Plan(inv, hw, Opts with { ContextSize = 4096 });
                }
                catch (OutOfVideoMemoryException)
                {
                    continue;
                }
                PlacementPlan p = Plan(inv, hw, a);
                Assert.Equal(floor.GpuLayers, p.GpuLayers);
                Assert.Equal(floor.HeadOnGpu, p.HeadOnGpu);
                Assert.Equal(floor.ExpertMode, p.ExpertMode);
            }
        }
    }

    /// <summary>On a card where 32K of Qwen3-8B's KV costs layers, stage B pays them, stops at exactly the minimum,
    /// says what it paid, and its variant has the shortest turn of all the variants at that context.</summary>
    [Fact]
    public void StageBPaysUpFrontOnlyToTheMinimum()
    {
        ModelInventory inv = Dense8B() with { Config = Dense8B().Config with { ContextLength = 40960 } };
        HardwareInfo hw = M(8);
        PlanOptions a = Agent(inv, hw);
        Assert.Equal(ContextSize.AgentMinimum, a.ContextSize);
        Assert.Equal(AgentFit.Slow, a.AgentFit);
        Assert.NotNull(a.AgentCost);
        Assert.Contains("on the CPU", a.AgentCost.ToString());
        PlacementPlan chosen = Plan(inv, hw, a);
        Assert.True(chosen.GpuLayers < inv.Layers || !chosen.HeadOnGpu);
        Assert.False(chosen.BelowAgentFloors);
        // Brute force over the variants stage B knows.
        PlanOptions o = Opts with { ContextSize = ContextSize.AgentMinimum };
        foreach (PlanOptions v in new[] { o })
        {
            PlacementPlan p = Plan(inv, hw, v);
            if (!p.BelowAgentFloors)
            {
                Assert.True(chosen.SteadyTurnSeconds <= p.SteadyTurnSeconds + 1e-9);
            }
        }
    }

    /// <summary>Where 32K would decode under 5 tok/s, the agent goal refuses it: the plan stays below the minimum,
    /// Short or Unfit, never below plain auto. An explicit 32K on the same machine still plans, with warnings.</summary>
    [Fact]
    public void TheSpeedFloorsRefuseAContext()
    {
        ModelInventory inv = Dense8B() with { Config = Dense8B().Config with { ContextLength = 40960 } };
        HardwareInfo hw = M(3);
        PlacementPlan at32 = Plan(inv, hw, Opts with { ContextSize = 32768 });
        Assert.True(at32.BelowAgentFloors, $"{at32.EstimatedFullTokensPerSecond} tok/s full");
        Assert.NotEmpty(at32.AgentSpeedWarnings);
        PlanOptions a = Agent(inv, hw);
        Assert.True(a.ContextSize < ContextSize.AgentMinimum);
        Assert.True(a.AgentFit is AgentFit.Short or AgentFit.Unfit);
        Assert.Contains("is not reachable at a usable speed", a.ContextNote);
        (int auto, _) = PlacementSolver.ChooseContext(inv, _ => hw, Opts, 40960);
        Assert.True(a.ContextSize >= auto);
    }

    [Fact]
    public void TheMinimumIsTheTargetWhenSmaller()
    {
        ModelInventory inv = Dense8B() with { Config = Dense8B().Config with { ContextLength = 40960 } };
        PlanOptions a = Agent(inv, M(24), target: 16384);
        Assert.Equal(16384, a.ContextSize);
        Assert.Equal(AgentFit.Ok, a.AgentFit);
        Assert.Contains("the target", a.ContextNote);
    }

    /// <summary>The prefill estimate: the matmuls at the calibrated GEMM rate dominate a short prompt, the attention
    /// over the cached keys a long one; a turn later in the context prefills slower; CPU layers prefill slower.</summary>
    [Fact]
    public void ThePrefillEstimateSlowsWithTheKeysAndOnTheCpu()
    {
        ModelInventory inv = Dense8B();
        PlacementPlan p = Plan(inv, M(24), Opts with { ContextSize = 32768 });
        double early = p.EstimatedPrefillTokensPerSecond(2000, 0), late = p.EstimatedPrefillTokensPerSecond(2000, 30000);
        Assert.True(early > late && late > 0, $"{early} at 0, {late} at 30000");
        Assert.True(p.ColdTurnSeconds > 0 && p.SteadyTurnSeconds > 0);
        PlacementPlan half = Plan(inv, M(24), Opts with { ContextSize = 32768, Debug = Opts.Debug with { GpuLayers = 18 } });
        Assert.True(half.EstimatedPrefillTokensPerSecond(2000, 0) < early);
        // About Qwen3-8B on the RX 6800 at 2K: 13.9 GFLOP a token at 8.9 TFLOP/s, 600-700 tok/s.
        Assert.InRange(early, 300, 1500);
    }

    /// <summary>The estimate's upload bytes are every copy: their time where nothing hides them, and the same bytes on
    /// the copy queue, whose upload time is shorter.</summary>
    [Fact]
    public void ThePrefillEstimateCountsTheUploadedBytes()
    {
        ModelInventory inv = Moe30B();
        PrefillTerms Terms(bool copyQueue)
        {
            PlacementPlan p = Plan(inv, M(15.2), Opts with
            {
                ContextSize = 16384,
                Debug = Opts.Debug with { ExpertCopyQueue = copyQueue },
            });
            Assert.Equal(ExpertMode.Cache, p.ExpertMode);
            Assert.Equal(copyQueue, p.ExpertCopyQueue);
            return p.Prefill!.Terms(2000, 4000);
        }
        PrefillTerms inLine = Terms(false), beside = Terms(true);
        Assert.True(inLine.UploadedBytes > 0);
        Assert.Equal(1, inLine.Uploads * Measured.UploadBandwidth / inLine.UploadedBytes, 6);
        Assert.Equal(inLine.UploadedBytes, beside.UploadedBytes);
        Assert.True(beside.Uploads < inLine.Uploads);
    }
}
