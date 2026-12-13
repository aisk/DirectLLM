using System.Globalization;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>The solver's plans for every test model (and the synthetic inventories) on a matrix of machines and
/// options, compared with the plans recorded in <c>tests/DirectLLM.Tests/Data/plans</c>: a refactoring of the solver
/// must not change any plan, down to the last bit of an estimate. A model that is not on this machine is skipped.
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
        ("14G-dml-wins", Gpu(14) with { DmlAttentionBeatsGroupedKernel = true }),
        ("4G-default-cost", Machine(4) with { DmlAttentionUnsupported = null }),
        ("10G-sata", Gpu(10, 16) with { Cost = SataSsd }),
    ];

    private static IEnumerable<(string Name, PlanOptions Options)> Options(int layers)
    {
        PlanOptions o = Ctx4K;
        TuningOptions t = o.Tuning;
        yield return ("ctx4k", o);
        yield return ("mtp", o with { Mtp = true });
        yield return ("ctx32k-b512", o with { ContextSize = 32768, MaxBatch = 512 });
        yield return ("sessions3", o with { Sessions = 3 });
        yield return ("half-layers", o with { Tuning = t with { GpuLayers = layers / 2 } });
        yield return ("all-layers", o with { Tuning = t with { GpuLayers = layers } });
        yield return ("experts-cache", o with { Tuning = t with { ExpertMode = ExpertMode.Cache } });
        yield return ("experts-cpu", o with { Tuning = t with { ExpertMode = ExpertMode.Cpu } });
        yield return ("experts-resident", o with { Tuning = t with { ExpertMode = ExpertMode.Resident } });
        yield return ("slots64", o with { Tuning = t with { MaxExpertSlots = 64 } });
        yield return ("slots3", o with { Tuning = t with { MaxExpertSlots = 3 } });
        yield return ("dml-on-16k", o with { ContextSize = 16384, Tuning = t with { DmlAttention = DmlAttentionMode.On } });
        yield return ("dml-auto-16k", o with { ContextSize = 16384 });
        yield return ("dml-off-16k", o with { ContextSize = 16384, Tuning = t with { DmlAttention = DmlAttentionMode.Off } });
        yield return ("stream-on", o with { Tuning = t with { PrefillStream = PrefillStreamMode.On } });
        yield return ("stream-on-half", o with { Tuning = t with { PrefillStream = PrefillStreamMode.On, GpuLayers = layers / 2 } });
        yield return ("stream-off", o with { Tuning = t with { PrefillStream = PrefillStreamMode.Off } });
        yield return ("arena-2g", o with { Tuning = t with { ExpertSource = ExpertSource.Arena, ExpertArena = 2L << 30 } });
        yield return ("source-mmap", o with { Tuning = t with { ExpertSource = ExpertSource.Mmap } });
        yield return ("prefill-miss-cpu", o with { Tuning = t with { PrefillMissPolicy = ExpertMissPolicy.Cpu } });
        yield return ("experts-cpu-miss-cpu", o with { Tuning = t with { ExpertMode = ExpertMode.Cpu, PrefillMissPolicy = ExpertMissPolicy.Cpu } });
        yield return ("decode-miss-upload", o with { Tuning = t with { DecodeMissPolicy = ExpertMissPolicy.Upload } });
        yield return ("speculate-auto", o with { Speculation = SpeculativeMode.Auto });
        yield return ("speculate-on-mtp", o with { Mtp = true, Speculation = SpeculativeMode.On });
        yield return ("mtp-dml-on-16k", o with { Mtp = true, ContextSize = 16384, Tuning = t with { DmlAttention = DmlAttentionMode.On } });
    }

    /// <summary>One line per case: the plan's headline and a hash of every property and its description.</summary>
    private static string Render(ModelInventory inv)
    {
        ModelInventory vision = inv with { VisionBytes = 300UL << 20, VisionVramBytes = 400UL << 20 };
        var s = new StringBuilder();
        foreach ((string machine, HardwareInfo hw) in Machines)
        {
            foreach ((string option, PlanOptions o) in Options(inv.Layers))
            {
                s.Append($"{machine} {option}: ").Append(Run(() => PlacementSolver.Solve(inv, hw, o))).Append('\n');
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

    private static string Fingerprint(PlacementPlan p)
    {
        var s = new StringBuilder();
        Append(s, "", p);
        if (p.Estimator is { } e)
        {
            foreach ((int keys, double? hit) in new (int, double?)[] { (0, null), (p.ContextSize / 2, null), (p.ContextSize, 0.5) })
            {
                s.Append($"At({keys},{hit}) = {e.At(keys, hit).ToString("R", CultureInfo.InvariantCulture)}\n");
            }
        }
        s.Append(p.ToString()).Append('\n').Append(p.Describe());
        return s.ToString();
    }

    private static void Append(StringBuilder s, string prefix, object o)
    {
        foreach (PropertyInfo prop in o.GetType().GetProperties(BindingFlags.Public | BindingFlags.Instance)
                     .Where(p => p.GetIndexParameters().Length == 0 && p.PropertyType != typeof(DecodeEstimator) && p.PropertyType != typeof(PrefillEstimator))
                     .OrderBy(p => p.Name, StringComparer.Ordinal))
        {
            object? v = prop.GetValue(o);
            switch (v)
            {
                case CostModel or StreamCostModel or SpeculationEstimate:
                    Append(s, prefix + prop.Name + ".", v);
                    break;
                case IReadOnlyList<string> list:
                    s.Append($"{prefix}{prop.Name} = [{string.Join(" | ", list)}]\n");
                    break;
                case double d:
                    s.Append($"{prefix}{prop.Name} = {d.ToString("R", CultureInfo.InvariantCulture)}\n");
                    break;
                case IFormattable f:
                    s.Append($"{prefix}{prop.Name} = {f.ToString(null, CultureInfo.InvariantCulture)}\n");
                    break;
                default:
                    s.Append($"{prefix}{prop.Name} = {v}\n");
                    break;
            }
        }
    }
}
