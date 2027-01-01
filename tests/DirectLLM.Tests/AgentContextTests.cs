using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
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
        Assert.True(ModelBuilder.Options.From(new EngineOptions { Context = c, KvFirst = false }, config, null).PlanOptions.AgentsGoal);
        Assert.False(ModelBuilder.Options.From(new EngineOptions { Context = ContextSize.AutoTarget(65536) }, config, null).PlanOptions.AgentsGoal);
    }

    /// <summary>Past 64K the default goal stops at the last step whose full context is read from nothing in time, says
    /// so, and never gives less than without conversations first; a named target goes past it.</summary>
    [Fact]
    public void TheReadingTimeLimitsOnlyTheDefaultGoal()
    {
        ModelInventory dense = Inventory(8, moe: false);
        ModelInventory inv = dense with { Config = dense.Config with { HeadCount = 8, HeadCountKv = 1, ContextLength = 262144 } };
        HardwareInfo hw = M(24);
        PlanOptions Of(double? read) => PlacementSolver.ChooseAgentContext(inv, _ => hw,
            Opts with { AgentsGoal = read is not null }, 262144, 262144, read);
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
        PlanOptions least = Of(0.001);
        Assert.True(least.ContextSize >= off);

        // Auto goes further than the limit would: the note is about its result, not about a smaller context.
        (int auto, _) = PlacementSolver.ChooseContext(inv, _ => hw, Opts, ContextSize.AutoCeiling);
        Assert.Equal((131072, auto), (auto, least.ContextSize));
        Assert.Equal("auto:agents: auto's result, which the reading limit (0 min) does not go below", least.ContextNote);
    }

    /// <summary>The agents' context counts the rows of the KV format: q8 goes further where memory is the limit, and
    /// stops a little sooner at the reading time, as prefill attention reads its rows more slowly.</summary>
    [Fact]
    public void Q8GoesFurtherUpToTheReadingTime()
    {
        ModelInventory dense = Dense8B();
        PlanOptions Of(KvFormats kv, double vram)
        {
            ModelInventory inv = dense with { Config = dense.Config with { ContextLength = 262144, Kv = kv } };
            ModelBuilder.Options o = ModelBuilder.Options.From(new EngineOptions { Context = ContextSize.Agents }, inv.Config, null);
            return PlacementSolver.ChooseAgentContext(inv, _ => Machine(vram, 64, Measured), o.PlanOptions, o.ContextSize,
                o.AutoTarget!.Value, o.AutoReadSeconds, o.AutoBatch);
        }
        Assert.Equal((32768, 65536), (Of(KvFormats.F16, 12).ContextSize, Of(KvFormats.Q8Head, 12).ContextSize));
        PlanOptions f16 = Of(KvFormats.F16, 48), q8 = Of(KvFormats.Q8Head, 48);
        Assert.Equal((102400, 94208), (f16.ContextSize, q8.ContextSize));
        Assert.StartsWith("auto:agents: the largest within the reading time; ", q8.ContextNote);
    }

    /// <summary>The search between two doublings ends at a context within the limit whose next step is not, also when a
    /// larger context is read faster than a smaller one (another prefill batch), and when the upper bound is no whole
    /// step away.</summary>
    [Fact]
    public void TheSearchEndsAtTheLimitWithoutAMonotonicCondition()
    {
        const int Step = ContextSize.AutoFloor;
        foreach ((int good, int bad) in new[] { (65536, 131072), (131072, 262144), (65536, 73000), (65536, 73728), (65536, 69632), (65536, 100001) })
        {
            int steps = (bad - good + Step - 1) / Step;
            for (int seed = 0; seed < 50; seed++)
            {
                var rng = new Random(seed);
                bool[] within = Enumerable.Range(0, steps).Select(i => i == 0 || rng.Next(2) == 0).ToArray();
                bool Within(int ctx) => ctx < bad && within[(ctx - good) / Step];
                var asked = new List<int>();
                int got = PlacementSolver.LastWithin(good, bad, Step, ctx => { asked.Add(ctx); return Within(ctx); });
                Assert.True(Within(got) && !Within(got + Step), $"{good}-{bad}, seed {seed}: {got}");
                Assert.All(asked, ctx => Assert.True(ctx > good && ctx < bad && (ctx - good) % Step == 0));
                Assert.True(asked.Count <= 6);
            }
            int edge = good + steps / 2 * Step;
            Assert.Equal(edge, PlacementSolver.LastWithin(good, bad, Step, ctx => ctx <= edge));
        }
    }

    /// <summary>A CPU-only plan is limited by the reading time of the batch a CPU build runs, not of the one a GPU plan
    /// would choose.</summary>
    [Fact]
    public void ACpuPlanIsLimitedAtItsOwnBatch()
    {
        ModelInventory dense = Inventory(2, moe: false, attn: 2 << 20, ffn: 6 << 20);
        ModelInventory inv = dense with { Config = dense.Config with { HeadCount = 8, HeadCountKv = 1, ContextLength = 262144 } };
        HardwareInfo hw = Machine(0, 64, Measured);
        ModelBuilder.Options o = ModelBuilder.Options.From(new EngineOptions { Context = ContextSize.Agents }, inv.Config, null);
        Assert.True(o.AutoBatch);
        double Read(HardwareInfo on, int batch) =>
            Plan(inv, on, o.CpuPlanOptions with { ContextSize = 262144, MaxBatch = batch }).ReadSeconds;
        Assert.True(Read(hw, 512) < Read(hw, o.MaxBatch));
        Assert.NotEqual(o.MaxBatch, PlacementSolver.ChooseBatch(inv, hw, o.CpuPlanOptions));

        // A CPU whose speed puts the limit between the two batches' times.
        double speed = (Read(hw, 512) + Read(hw, o.MaxBatch)) / 2 / ContextSize.AgentReadSeconds;
        hw = hw with
        {
            Cost = Measured with { CpuPrefillFlops = Measured.CpuPrefillFlops * speed, CpuBandwidth = Measured.CpuBandwidth * speed },
        };
        Assert.True(Read(hw, 512) < ContextSize.AgentReadSeconds && Read(hw, o.MaxBatch) > ContextSize.AgentReadSeconds);
        PlacementPlan plan = ModelBuilder.PlanCpu(inv, o, hw).Plan;
        Assert.Equal(o.MaxBatch, plan.MaxBatch);
        Assert.Equal(262144 - ContextSize.AutoFloor, plan.ContextSize);
        Assert.True(plan.ReadSeconds <= ContextSize.AgentReadSeconds);
    }

    /// <summary>A model trained for 256K loads with the default goal at 256K with conversations first and at 64K
    /// without, and the engine's plan names the goal.</summary>
    [Fact]
    public void TheEngineLoadsTheDefaultGoalWithAndWithoutConversationsFirst()
    {
        // The RAM and the costs (the defaults: a cache folder that is not there) are the same on every PC.
        const ulong G = 1UL << 30;
        string uncalibrated = Path.Combine(Path.GetTempPath(), $"dllm-no-cache-{Guid.NewGuid():N}");
        HardwareInfo.RamForTest.Value = () => new SystemMemory.Info(20 * G, 32 * G, 20 * G, 64 * G, G, G, G);
        try
        {
            foreach ((bool kvFirst, int context) in new[] { (true, 262144), (false, 65536) })
            {
                var options = new EngineOptions
                {
                    Context = ContextSize.Agents, KvFirst = kvFirst, Device = ComputeDevice.Cpu, Threads = 2, PrefixCacheDiskBytes = 0,
                    CacheDirectory = uncalibrated,
                    Log = _ => { },
                };
                PlanReport report = Engine.Plan(SyntheticModels.Granite, options);
                PlacementPlan plan = report.Plan;
                Assert.Equal((20 * G, false), (report.Hardware.RamAvailable, report.Hardware.Cost.Calibrated));
                Assert.Equal((context, true), (plan.ContextSize, plan.AgentsGoal));
                Assert.StartsWith("auto:agents: ", plan.ContextNote);
                using Engine engine = Engine.Load(SyntheticModels.Granite, options);
                Assert.Equal(context, engine.ContextSize);
                using Session s = engine.CreateSession();
                Assert.NotEmpty(s.EvalAll([1, 2, 3]));
            }
        }
        finally
        {
            HardwareInfo.RamForTest.Value = null;
        }
        Assert.False(Directory.Exists(uncalibrated));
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
