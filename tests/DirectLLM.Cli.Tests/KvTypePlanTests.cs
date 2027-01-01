using DirectLLM.Hosting;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Server.Tests.Fakes;

namespace DirectLLM.Cli.Tests;

/// <summary>What <c>dllm plan</c>, a load and the disk cache's commands make of <c>--kv-type</c>.</summary>
public class KvTypePlanTests
{
    private static string Model => TinyModel.Qwen3.File.Path; // one layer, head dim 32

    private static EngineOptions Options(KvType type) =>
        new() { Context = 1024, Device = ComputeDevice.Cpu, KvType = type, Log = _ => { } };

    /// <summary>The plan names the type, its bytes per token and at the plan's context, and what fp16 would take.</summary>
    [Fact]
    public void ThePlanNamesTheKvType()
    {
        PlanReport report = Engine.Plan(Model, Options(KvType.F16));
        ModelConfig c = report.Inventory.Config;
        PlanSummary f16 = PlanSummary.From(report, Model);
        Assert.Equal(c.KvDim * 4L, f16.KvBytesPerToken);
        Assert.Equal((ulong)c.KvDim * 4 * 1024, f16.KvBytes);
        Assert.Equal(f16.KvBytes, f16.KvF16Bytes);
        Assert.StartsWith("f16: ", f16.KvLine);
        Assert.Contains("KV cache: " + f16.KvLine, f16.Lines("dllm calibrate"));

        string path = TinyModel.Qwen3HeadDim64.File.Path;
        ModelConfig wide = TinyModel.Qwen3HeadDim64.Config;
        PlanSummary q8 = PlanSummary.Plan(path, Options(KvType.Q8));
        Assert.Equal(PlanSummary.Plan(path, Options(KvType.F16)).KvBytes, q8.KvF16Bytes);
        Assert.Equal(wide.HeadCountKv * 2L * (64 + 4), q8.KvBytesPerToken);
        Assert.Equal(((ulong)q8.KvBytesPerToken * 1024, (ulong)wide.KvDim * 4 * 1024), (q8.KvBytes, q8.KvF16Bytes));
        Assert.StartsWith("q8 (int8 rows, a scale per head, rotated): ", q8.KvLine);
        Assert.Contains("(f16: ", q8.KvLine);
    }

    /// <summary>A head size q8 cannot hold: the plan and the load keep fp16 and say why.</summary>
    [Fact]
    public void AModelThatCannotTakeQ8KeepsFp16AndSaysSo()
    {
        const string why = "f16 (q8 asked: head dim 32 is not a multiple of 64)";
        PlanSummary plan = PlanSummary.Plan(Model, Options(KvType.Q8));
        Assert.StartsWith(why + ": ", plan.KvLine);
        Assert.Single(plan.Lines("dllm calibrate"), l => l.Contains("q8 asked", StringComparison.Ordinal));
        var log = new List<string>();
        using Engine engine = Engine.Load(Model, Options(KvType.Q8) with { Log = log.Add });
        Assert.Equal(KvFormats.F16, engine.Config.Kv);
        Assert.Contains(log, l => l.Contains("KV cache: " + why, StringComparison.Ordinal));
    }

    /// <summary>Qwen4's index keys count per token; sliding-window layers do not once their windows are full.</summary>
    [Fact]
    public void TheBytesPerTokenLeaveFullWindowsOut()
    {
        PlanReport report = Engine.Plan(Model, Options(KvType.F16));
        ModelConfig c = report.Inventory.Config;
        PlanSummary With(Func<int, int> growth) => PlanSummary.From(new PlanReport(report.Inventory with
        {
            Manifest = report.Inventory.Manifest! with
            {
                Layers = [.. report.Inventory.Manifest.Layers.Select(l => l with { SessionBytes = n => (ulong)growth(n) })],
            },
        }, report.Hardware, report.Options), Model);
        Assert.Equal(c.KvRowBytes + 6, With(n => n * c.KvRowBytes + n * 4 + n / 4 * 8).KvBytesPerToken);
        Assert.Equal(0, With(n => Math.Min(n, 4096) * c.KvRowBytes).KvBytesPerToken);
    }

    /// <summary><c>dllm cache -m</c> finds a model's files of every KV type.</summary>
    [Fact]
    public void TheCacheCommandsCoverEveryKvType()
    {
        IReadOnlySet<string> keys = PrefixDiskCache.IdentityKeys(Model);
        Assert.Equal(2, keys.Count);
        Assert.All(new[] { KvFormats.F16, KvFormats.Q8Head },
            kv => Assert.Contains(SnapshotIdentity.Of(TinyModel.Qwen3.File, [], kv, content: true).Key, keys));

        using var dir = new TempDir();
        string[] folders = [.. keys.Append("another").Select(k => Path.Combine(dir.Path, k))];
        foreach (string f in folders)
        {
            Directory.CreateDirectory(f);
            File.WriteAllText(Path.Combine(f, "identity.json"), "{}");
        }
        PrefixDiskCache.Clear(dir.Path, Model);
        Assert.Equal([false, false, true], folders.Select(Directory.Exists));
    }
}
