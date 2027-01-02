using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The solver's plans for every test model (and the synthetic inventories) on a matrix of machines and
/// options, compared with the plans recorded in <c>tests/DirectLLM.Tests/Data/plans</c>: a refactoring of the solver
/// must not change any plan: its decisions and byte totals (<see cref="Decisions"/>, in <c>model.txt</c>), its estimates
/// as printed (<see cref="Estimates"/>) and the headline decode estimate down to the last bit (both in
/// <c>model.est.txt</c>, so that a change of the cost model that moves no plan leaves the first file alone). A model that
/// is not on this machine is skipped.
/// After an intended change, set DLLM_UPDATE_GOLDEN_PLANS=1 to rewrite the files.</summary>
[Trait("Category", "Model")]
public class GoldenPlanTests
{
    private const string UpdateVariable = "DLLM_UPDATE_GOLDEN_PLANS";

    public static TheoryData<string> Models() =>
    [
        "synthetic-dense8b", "synthetic-windowed8b", "synthetic-moe30b", "synthetic-moe-small",
        .. new[]
        {
            TestModels.Qwen3_06B, TestModels.Qwen35_08B, TestModels.Qwen3_8B, TestModels.Qwen35_9B,
            TestModels.Qwen3_30B_A3B, TestModels.Qwen35_35B_A3B, TestModels.Qwen4_35B_A3B,
            TestModels.Qwen4Tiny, TestModels.Qwen4TinyNoPle, TestModels.Qwen4Wide, TestModels.Qwen4WideNoPle,
            TestModels.Qwen4WideF32, TestModels.Qwen4WideMxfp4, TestModels.MuseGlimmer_30B,
        }.Select(Path.GetFileNameWithoutExtension).OfType<string>(),
    ];

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void PlansMatchTheRecordedOnes(string model)
    {
        ModelInventory inv = Load(model);
        (string decisions, string estimates) = Render(inv);
        string changed = Compare(model + ".txt", decisions) + Compare(model + ".est.txt", estimates);
        Assert.True(changed.Length == 0, changed);
    }

    /// <summary>How <paramref name="actual"/> differs from the recorded file, or "" (also after rewriting the file).</summary>
    private static string Compare(string name, string actual)
    {
        string file = Path.Combine(TestModels.RepoRoot(), "tests", "DirectLLM.Tests", "Data", "plans", name);
        if (Environment.GetEnvironmentVariable(UpdateVariable) == "1")
        {
            Directory.CreateDirectory(Path.GetDirectoryName(file)!);
            File.WriteAllText(file, actual);
            return "";
        }
        Assert.True(File.Exists(file), $"{file} not found: run with {UpdateVariable}=1 to record it");
        string[] expected = File.ReadAllLines(file), lines = actual.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        var diff = new List<string>();
        for (int i = 0; i < Math.Max(expected.Length, lines.Length); i++)
        {
            string e = i < expected.Length ? expected[i] : "<none>", a = i < lines.Length ? lines[i] : "<none>";
            if (e != a)
            {
                diff.Add($"- {e}\n+ {a}");
            }
        }
        return diff.Count == 0 ? "" : $"{name}: {diff.Count} plan(s) changed:\n{string.Join("\n", diff.Take(20))}\n";
    }

    private static ModelInventory Load(string model)
    {
        switch (model)
        {
            case "synthetic-dense8b":
                return Dense8B();
            case "synthetic-windowed8b":
                return Windowed8B();
            case "synthetic-moe30b":
                return Moe30B();
            case "synthetic-moe-small":
                return Inventory(24, moe: true, attn: 20 << 20);
        }
        string path = TestModels.All.First(p => Path.GetFileNameWithoutExtension(p) == model);
        TestModels.Require(path);
        using var f = Gguf.GgufFile.Open(path);
        return ModelInventory.FromGguf(f);
    }

    private static HardwareInfo Gpu(double vramGiB, double ramGiB = 32) =>
        Machine(vramGiB, ramGiB, Measured) with { DmlAttentionUnsupported = null };

    private static readonly (string Name, HardwareInfo Hw)[] Machines =
    [
        ("cpu", Machine(0, 32, Measured)),
        ("1G", Gpu(1)),
        ("2G", Gpu(2)),
        ("4G", Gpu(4)),
        ("6G", Gpu(6)),
        ("10G", Gpu(10)),
        ("14G", Gpu(14, 20)),
        ("24G", Gpu(24, 64)),
        ("8G-ram8", Gpu(8, 8)),
        ("14G-ramlimit6", Gpu(14, 16) with { RamLimit = 6UL << 30 }),
        ("6G-uma", Gpu(6) with { Uma = true }),
        ("14G-dml-unprobed", Machine(14, 32, Measured)),
        ("14G-dml-wins", Gpu(14).WithPrefillAttention(PrefillAttentionPath.Dml)),
        ("4G-default-cost", Machine(4) with { DmlAttentionUnsupported = null }),
        ("10G-sata", Gpu(10, 16) with { Cost = SataSsd }),
        // An idle RX 6800 as probed: the physically free VRAM and demoted memory are known, so the budget's share is 95%.
        ("16G-probed", Gpu(0.001) with
        {
            VramBudget = 15565UL << 20, DedicatedVram = 16337UL << 20, AdapterDedicatedUsed = 785UL << 20, DemotedCritical = 0,
        }),
    ];

    /// <summary>The cases of a machine: options, and what the kernel paths chose for prefill attention (null: the
    /// machine's own choice; dml as kernel=attn-prefill:dml forces it, own as kernel=attn-prefill:own).</summary>
    private static IEnumerable<(string Name, PlanOptions Options, PrefillAttentionPath? Attention)> Options(int layers)
    {
        PlanOptions o = Ctx4K;
        DebugOptions t = o.Debug;
        yield return ("ctx4k", o, null);
        yield return ("mtp", o with { Mtp = true }, null);
        yield return ("ctx32k-b512", o with { ContextSize = 32768, MaxBatch = 512 }, null);
        yield return ("ctx32k-b512-kv-first-off", o with { ContextSize = 32768, MaxBatch = 512, KvFirst = false }, null);
        yield return ("sessions3", o with { Sessions = 3 }, null);
        yield return ("half-layers", o with { Debug = t with { GpuLayers = layers / 2 } }, null);
        yield return ("all-layers", o with { Debug = t with { GpuLayers = layers } }, null);
        yield return ("experts-cache", o with { Debug = t with { ExpertMode = ExpertMode.Cache } }, null);
        yield return ("experts-cpu", o with { Debug = t with { ExpertMode = ExpertMode.Cpu } }, null);
        yield return ("experts-resident", o with { Debug = t with { ExpertMode = ExpertMode.Resident } }, null);
        yield return ("slots64", o with { Debug = t with { MaxExpertSlots = 64 } }, null);
        yield return ("slots3", o with { Debug = t with { MaxExpertSlots = 3 } }, null);
        yield return ("dml-on-16k", o with { ContextSize = 16384 }, PrefillAttentionPath.Dml);
        yield return ("dml-auto-16k", o with { ContextSize = 16384 }, null);
        yield return ("dml-off-16k", o with { ContextSize = 16384 }, PrefillAttentionPath.Own);
        yield return ("stream-on", o with { Debug = t with { PrefillStream = PrefillStreamMode.On } }, null);
        yield return ("stream-on-half", o with { Debug = t with { PrefillStream = PrefillStreamMode.On, GpuLayers = layers / 2 } }, null);
        yield return ("stream-off", o with { Debug = t with { PrefillStream = PrefillStreamMode.Off } }, null);
        yield return ("arena-2g", o with { Debug = t with { ExpertSource = ExpertSource.Arena, ExpertArena = 2L << 30 } }, null);
        yield return ("source-mmap", o with { Debug = t with { ExpertSource = ExpertSource.Mmap } }, null);
        yield return ("prefill-miss-cpu", o with { Debug = t with { PrefillMissPolicy = ExpertMissPolicy.Cpu } }, null);
        yield return ("experts-cpu-miss-cpu", o with { Debug = t with { ExpertMode = ExpertMode.Cpu, PrefillMissPolicy = ExpertMissPolicy.Cpu } }, null);
        yield return ("decode-miss-upload", o with { Debug = t with { DecodeMissPolicy = ExpertMissPolicy.Upload } }, null);
        yield return ("speculate-auto", o with { Speculation = SpeculativeMode.Auto }, null);
        yield return ("speculate-on-mtp", o with { Mtp = true, Speculation = SpeculativeMode.On }, null);
        yield return ("mtp-dml-on-16k", o with { Mtp = true, ContextSize = 16384 }, PrefillAttentionPath.Dml);
    }

    /// <summary>One line per case in each text: the plan's headline and a hash of its <see cref="Decisions"/>, and its decode
    /// estimate, a hash of its <see cref="Estimates"/> and the notes, which quote estimates.</summary>
    private static (string Decisions, string Estimates) Render(ModelInventory inv)
    {
        ModelInventory vision = inv with { VisionBytes = 300UL << 20, VisionVramBytes = 400UL << 20 };
        int ceiling = Math.Min(inv.Config.ContextLength, ContextSize.AutoCeiling);
        var decisions = new StringBuilder();
        var estimates = new StringBuilder();
        void Add(string name, Func<(string Decision, string Estimate)> f)
        {
            (string decision, string estimate) = Run(f);
            decisions.Append($"{name}: {decision}\n");
            if (estimate.Length > 0)
            {
                estimates.Append($"{name}: {estimate}\n");
            }
        }
        foreach ((string machine, HardwareInfo hw) in Machines)
        {
            foreach ((string option, PlanOptions o, PrefillAttentionPath? attention) in Options(inv.Layers))
            {
                HardwareInfo h = attention is { } path ? hw.WithPrefillAttention(path) : hw;
                Add($"{machine} {option}", () => Line(PlacementSolver.Solve(inv, h, o)));
            }
            // Without KV first: every variant of a MoE model, with an arena beside the GPU.
            if (inv.Config.IsMoe && machine is "8G-ram8")
            {
                foreach ((string option, PlanOptions o, PrefillAttentionPath? attention) in Options(inv.Layers).Where(x => x.Options.KvFirst))
                {
                    HardwareInfo h = attention is { } path ? hw.WithPrefillAttention(path) : hw;
                    Add($"{machine} {option} kv-first-off", () => Line(PlacementSolver.Solve(inv, h, o with { KvFirst = false })));
                }
            }
            if (hw.DemotedCritical is not null)
            {
                foreach (int k in (int[])[8, 16, 32, 64])
                {
                    Add($"{machine} ctx{k}k", () => Line(PlacementSolver.Solve(inv, hw, Ctx4K with { ContextSize = k << 10, MaxBatch = 128 })));
                }
            }
            Add($"{machine} vision", () => Line(PlacementSolver.Solve(vision, hw, Ctx4K)));
            Add($"{machine} vision-mtp", () => Line(PlacementSolver.Solve(vision, hw, Ctx4K with { Mtp = true })));
            Add($"{machine} batch", () => ($"{PlacementSolver.ChooseBatch(inv, hw, Ctx4K)}", ""));
            Add($"{machine} context", () =>
            {
                (int ctx, string note) = PlacementSolver.ChooseContext(inv, _ => hw, Ctx4K, ceiling);
                return ($"{ctx}", note);
            });
            Add($"{machine} context-batch", () =>
            {
                (int ctx, int batch, string note) = PlacementSolver.ChooseContextAndBatch(inv, _ => hw, Ctx4K, ceiling);
                return ($"{ctx} batch {batch}", note);
            });
            void AddAgent(string name, Func<PlanOptions> choose) => Add($"{machine} {name}", () =>
            {
                PlanOptions a = choose();
                PlacementPlan p = PlacementSolver.Solve(inv, hw, a);
                (string decision, string estimate) = Run(() => Line(p));
                return ($"{a.ContextSize} {a.AgentFit} mtp={a.Mtp} {decision}", $"{estimate} ({a.ContextNote})");
            });
            AddAgent("agent", () => PlacementSolver.ChooseAgentContext(inv, _ => hw, Ctx4K, ceiling, ContextSize.AgentTarget));
            AddAgent("agents-kv-first", () => PlacementSolver.ChooseAgentContext(inv, _ => hw,
                Ctx4K with { AgentsGoal = true }, Math.Min(inv.Config.ContextLength, ContextSize.AgentCeiling), ContextSize.AgentCeiling,
                ContextSize.AgentReadSeconds, autoBatch: hw.GpuAvailable));
        }
        return (decisions.ToString(), estimates.ToString());
    }

    private static (string Decision, string Estimate) Run(Func<(string, string)> f)
    {
        try
        {
            return f();
        }
        catch (Exception e)
        {
            return ($"throws {e.GetType().Name}: {e.Message.ReplaceLineEndings(" ")}", "throws");
        }
    }

    private static (string Decision, string Estimate) Line(PlacementPlan p) =>
        ($"{p.GpuLayers}/{p.LayerCount} head={p.HeadOnGpu} experts={p.ExpertModeText} #{Hash(p, Decisions)}",
            $"{p.Shown.EstimatedTokensPerSecond.ToString("R", CultureInfo.InvariantCulture)} #{Hash(p.Shown, Estimates)}");

    /// <summary>The fields a plan is compared by: every decision and byte total of the plan, and (<see cref="Estimates"/>) its
    /// estimates at the precision <c>dllm plan</c> prints them. Inputs (the cost model, the adapter name, the stream cost model) and
    /// texts (notes, <see cref="PlacementPlan.Describe"/>) are left out, so a new plan property or a reworded line does
    /// not rewrite every golden file. A new decision field belongs on this list (in the commit that adds it, which
    /// then rewrites the goldens it changes).</summary>
    private static readonly (string Name, Func<PlacementPlan, object?> Value)[] Decisions =
    [
        // Layers, head and experts.
        ("GpuLayers", p => p.GpuLayers),
        ("LayerCount", p => p.LayerCount),
        ("HeadOnGpu", p => p.HeadOnGpu),
        ("ExpertMode", p => p.ExpertMode),
        ("ExpertSlots", p => p.ExpertSlots),
        ("ExpertSlotsFull", p => p.ExpertSlotsFull),
        ("ExpertPageSlots", p => p.ExpertPageSlots),
        ("ExpertSlotBytes", p => p.ExpertSlotBytes),
        ("PrefillExpertSlots", p => p.PrefillExpertSlots),
        ("ExpertSource", p => p.ExpertSource),
        ("ArenaSlots", p => p.ArenaSlots),
        ("ArenaSlotBytes", p => p.ArenaSlotBytes),
        ("HostExpertBytes", p => p.HostExpertBytes),
        // Batch, super-batch, context, agent.
        ("MaxBatch", p => p.MaxBatch),
        ("SuperBatchTokens", p => p.SuperBatchTokens),
        ("ContextSize", p => p.ContextSize),
        ("KvStartContext", p => p.KvStartContext),
        ("Window", p => p.Window),
        ("WindowReserve", p => p.WindowReserve),
        ("AgentTarget", p => p.AgentTarget),
        ("AgentFit", p => p.AgentFit),
        ("BelowAgentFloors", p => p.BelowAgentFloors),
        // DirectML attention, MTP, stream, vision, prefix cache.
        ("DmlAttentionRows", p => p.DmlAttentionRows),
        ("DmlAttentionBytes", p => p.DmlAttentionBytes),
        ("DmlAttentionMinKeys", p => p.DmlAttentionMinKeys),
        ("MtpBytes", p => p.MtpBytes),
        ("MtpOnCpu", p => p.NoMtp ? "none" : p.MtpNote is not null),
        ("StreamBytes", p => p.StreamBytes),
        ("StreamHostBytes", p => p.StreamHostBytes),
        ("VisionBytes", p => p.VisionBytes),
        ("VisionVramBytes", p => p.VisionVramBytes),
        ("PrefixCacheBytes", p => p.PrefixCacheBytes),
        ("PrefixEntryBytes", p => p.PrefixEntryBytes),
        // Byte totals.
        ("WeightBytes", p => p.WeightBytes),
        ("ExpertVramBytes", p => p.ExpertVramBytes),
        ("KvBytes", p => p.KvBytes),
        ("KvStartBytes", p => p.KvStartBytes),
        ("KvFullBytes", p => p.KvFullBytes),
        ("KvSpareBytes", p => p.KvSpareBytes),
        ("ScratchBytes", p => p.ScratchBytes),
        ("AvailableBytes", p => p.AvailableBytes),
        ("VramBound", p => p.VramBound),
        ("RamBytes", p => p.RamBytes),
        ("PleTableBytes", p => p.PleTableBytes),
        ("LoraBytes", p => p.LoraBytes),
        ("LoraVramBytes", p => p.LoraVramBytes),
        ("TotalBytes", p => p.TotalBytes),
        ("VramReadPerToken", p => p.VramReadPerToken),
        ("PcieBytesPerToken", p => p.PcieBytesPerToken),
        ("RamReadPerToken", p => p.RamReadPerToken),
        ("SsdReadPerToken", p => p.SsdReadPerToken),
        // What auto does with the plan.
        ("GpuBeatsCpu", p => p.GpuBeatsCpu),
        ("CpuClearlyBeatsGpu", p => p.CpuClearlyBeatsGpu),
        ("AutoUsesGpu", p => p.AutoUsesGpu),
    ];

    private static readonly (string Name, Func<PlacementPlan, object?> Value)[] Estimates =
    [
        ("EstimatedTokensPerSecond", p => F1(p.EstimatedTokensPerSecond)),
        ("EstimatedEmptyTokensPerSecond", p => F1(p.EstimatedEmptyTokensPerSecond)),
        ("EstimatedFullTokensPerSecond", p => F1(p.EstimatedFullTokensPerSecond)),
        ("EstimatedCpuTokensPerSecond", p => F1(p.EstimatedCpuTokensPerSecond)),
        ("EstimatedHitRate", p => P0(p.EstimatedHitRate)),
        ("EstimatedFullHitRate", p => P0(p.EstimatedFullHitRate)),
        ("EstimatedRamHitRate", p => P0(p.EstimatedRamHitRate)),
        ("Speculation", p => p.Speculation is { } e
            ? $"{F1(e.TokensPerSecond)} {F1(e.LowTokensPerSecond)}-{F1(e.HighTokensPerSecond)} draft {F1(e.DraftSeconds * 1e3)} ms adaptive={e.Adaptive}"
            : null),
        ("Decode", p => p.Estimator is { } e
            ? $"{F1(e.At(0, null))} {F1(e.At(p.ContextSize / 2, null))} {F1(e.At(p.ContextSize, 0.5))}"
            : null),
        ("Prefill", p => p.Prefill is { } e && p.ContextSize > 1
            ? string.Join(" ", PlacementPlan.PrefillTextPrompts.Where(n => n < p.ContextSize).Append(p.ContextSize)
                .Select(n => F0(e.TokensPerSecond(n, 0))).Append(F0(e.TokensPerSecond(Math.Min(4096, p.ContextSize), 0, cold: true))))
            : null),
        ("SteadyPrefill", p => F0(p.EstimatedSteadyPrefillTokensPerSecond)),
        ("ColdPrefill", p => F0(p.EstimatedColdPrefillTokensPerSecond)),
        ("ColdTurnSeconds", p => F1(p.ColdTurnSeconds)),
        ("SteadyTurnSeconds", p => F1(p.SteadyTurnSeconds)),
    ];

    private static string F0(double v) => v.ToString("F0", CultureInfo.InvariantCulture);

    private static string F1(double v) => v.ToString("F1", CultureInfo.InvariantCulture);

    private static string P0(double v) => v.ToString("P0", CultureInfo.InvariantCulture);

    private static string Hash(PlacementPlan p, (string Name, Func<PlacementPlan, object?> Value)[] fields)
    {
        var s = new StringBuilder();
        foreach ((string name, Func<PlacementPlan, object?> value) in fields)
        {
            s.Append(name).Append(" = ").Append(value(p) switch
            {
                null => "",
                IFormattable f => f.ToString(null, CultureInfo.InvariantCulture),
                object o => o.ToString(),
            }).Append('\n');
        }
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(s.ToString())))[..16];
    }
}
