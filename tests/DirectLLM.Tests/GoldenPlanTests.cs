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
/// must not change any plan: its decisions, byte totals and estimates as printed (<see cref="Fields"/>),
/// and the headline decode estimate down to the last bit. A model that is not on this machine is skipped.
/// After an intended change, set DLLM_UPDATE_GOLDEN_PLANS=1 to rewrite the files.</summary>
[Trait("Category", "Model")]
public class GoldenPlanTests
{
    private const string UpdateVariable = "DLLM_UPDATE_GOLDEN_PLANS";

    public static TheoryData<string> Models() =>
    [
        "synthetic-dense8b", "synthetic-moe30b", "synthetic-moe-small",
        .. new[]
        {
            TestModels.Qwen3_06B, TestModels.Qwen35_08B, TestModels.Qwen3_8B, TestModels.Qwen35_9B,
            TestModels.Qwen3_30B_A3B, TestModels.Qwen35_35B_A3B, TestModels.Qwen4_35B_A3B,
            TestModels.Qwen4Tiny, TestModels.Qwen4TinyNoPle, TestModels.Qwen4Wide, TestModels.Qwen4WideNoPle,
            TestModels.Qwen4WideF32, TestModels.Qwen4WideMxfp4,
        }.Select(Path.GetFileNameWithoutExtension).OfType<string>(),
    ];

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void PlansMatchTheRecordedOnes(string model)
    {
        ModelInventory inv = Load(model);
        string actual = Render(inv);
        string file = Path.Combine(TestModels.RepoRoot(), "tests", "DirectLLM.Tests", "Data", "plans", model + ".txt");
        if (Environment.GetEnvironmentVariable(UpdateVariable) == "1")
        {
            Directory.CreateDirectory(Path.GetDirectoryName(file)!);
            File.WriteAllText(file, actual);
            return;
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
        Assert.True(diff.Count == 0, $"{diff.Count} plan(s) changed:\n" + string.Join("\n", diff.Take(20)));
    }

    private static ModelInventory Load(string model)
    {
        switch (model)
        {
            case "synthetic-dense8b":
                return Dense8B();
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

    /// <summary>One line per case: the plan's headline and a hash of its <see cref="Fields"/>.</summary>
    private static string Render(ModelInventory inv)
    {
        ModelInventory vision = inv with { VisionBytes = 300UL << 20, VisionVramBytes = 400UL << 20 };
        var s = new StringBuilder();
        foreach ((string machine, HardwareInfo hw) in Machines)
        {
            foreach ((string option, PlanOptions o, PrefillAttentionPath? attention) in Options(inv.Layers))
            {
                HardwareInfo h = attention is { } path ? hw.WithPrefillAttention(path) : hw;
                s.Append($"{machine} {option}: ").Append(Run(() => PlacementSolver.Solve(inv, h, o))).Append('\n');
            }
            s.Append($"{machine} vision: ").Append(Run(() => PlacementSolver.Solve(vision, hw, Ctx4K))).Append('\n');
            s.Append($"{machine} vision-mtp: ").Append(Run(() => PlacementSolver.Solve(vision, hw, Ctx4K with { Mtp = true }))).Append('\n');
            s.Append($"{machine} batch: ").Append(Run(() => PlacementSolver.ChooseBatch(inv, hw, Ctx4K).ToString(CultureInfo.InvariantCulture))).Append('\n');
            s.Append($"{machine} context: ").Append(Run(() =>
            {
                (int ctx, string note) = PlacementSolver.ChooseContext(inv, _ => hw, Ctx4K,
                    Math.Min(inv.Config.ContextLength, ContextSize.AutoCeiling));
                return $"{ctx} ({note})";
            })).Append('\n');
            s.Append($"{machine} context-batch: ").Append(Run(() =>
            {
                (int ctx, int batch, string note) = PlacementSolver.ChooseContextAndBatch(inv, _ => hw, Ctx4K,
                    Math.Min(inv.Config.ContextLength, ContextSize.AutoCeiling));
                return $"{ctx} batch {batch} ({note})";
            })).Append('\n');
            s.Append($"{machine} agent: ").Append(Run(() =>
            {
                PlanOptions a = PlacementSolver.ChooseAgentContext(inv, _ => hw, Ctx4K,
                    Math.Min(inv.Config.ContextLength, ContextSize.AutoCeiling), ContextSize.AgentTarget);
                PlacementPlan p = PlacementSolver.Solve(inv, hw, a);
                return $"{a.ContextSize} {a.AgentFit} mtp={a.Mtp} {Run(() => p)} ({a.ContextNote})";
            })).Append('\n');
        }
        return s.ToString();
    }

    private static string Run(Func<string> f)
    {
        try
        {
            return f();
        }
        catch (Exception e)
        {
            return $"throws {e.GetType().Name}: {e.Message.ReplaceLineEndings(" ")}";
        }
    }

    private static string Run(Func<PlacementPlan> f) => Run(() =>
    {
        PlacementPlan p = f();
        string full = Fingerprint(p);
        string hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(full)))[..16];
        return $"{p.GpuLayers}/{p.LayerCount} head={p.HeadOnGpu} experts={p.ExpertModeText} " +
               $"est={p.EstimatedTokensPerSecond.ToString("R", CultureInfo.InvariantCulture)} #{hash}";
    });

    /// <summary>The fields a plan is compared by: every decision and byte total of the plan, and its estimates at the
    /// precision <c>dllm plan</c> prints them. Inputs (the cost model, the adapter name, the stream cost model) and
    /// texts (notes, <see cref="PlacementPlan.Describe"/>) are left out, so a new plan property or a reworded line does
    /// not rewrite every golden file. A new decision field belongs on this list (in the commit that adds it, which
    /// then rewrites the goldens it changes).</summary>
    private static readonly (string Name, Func<PlacementPlan, object?> Value)[] Fields =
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
        ("AgentTarget", p => p.AgentTarget),
        ("AgentFit", p => p.AgentFit),
        ("BelowAgentFloors", p => p.BelowAgentFloors),
        // DirectML attention, MTP, stream, vision, prefix cache.
        ("DmlAttentionRows", p => p.DmlAttentionRows),
        ("DmlAttentionBytes", p => p.DmlAttentionBytes),
        ("DmlAttentionMinKeys", p => p.DmlAttentionMinKeys),
        ("MtpBytes", p => p.MtpBytes),
        ("MtpOnCpu", p => p.MtpNote is not null),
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
        // Estimates, as printed.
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

    private static string Fingerprint(PlacementPlan p)
    {
        var s = new StringBuilder();
        foreach ((string name, Func<PlacementPlan, object?> value) in Fields)
        {
            s.Append(name).Append(" = ").Append(value(p) switch
            {
                null => "",
                IFormattable f => f.ToString(null, CultureInfo.InvariantCulture),
                object o => o.ToString(),
            }).Append('\n');
        }
        return s.ToString();
    }
}
