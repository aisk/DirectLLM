using System.Text.Json.Nodes;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;

namespace DirectLLM.Cli.Tests;

/// <summary>The commands executed in-process, end to end: <c>plan</c>, <c>run</c>, <c>list</c> and
/// <c>recommend</c> on the tiny Qwen3 the server tests write (no download), <c>run</c> on Qwen3-0.6B, and
/// <c>dev keys --markdown</c> against docs/reference.md. Every command runs on the CPU with a pre-calibrated cost
/// model, so nothing is measured.</summary>
[Collection(ProcessStaticsCollection.Name)] // swaps Console.Out and the calibration folder (CachePaths.Default)
public class CommandRunTests
{
    private const int Threads = 2;

    private static string TinyModelPath => TinyModel.Qwen3.File.Path;

    [Fact]
    public async Task PlanPrintsTheModelHardwareAndPlan()
    {
        using var cal = new CliRunner.CalibratedCpu(Threads);
        CliRunner.Result r = await CliRunner.RunAsync("plan", "-m", TinyModelPath, "--device", "cpu", "-t", $"{Threads}", "-c", "1024");
        Assert.True(r.Exit == 0, r.ToString());
        string[] lines = r.OutLines;
        Assert.StartsWith("Model: ", lines[0]);
        Assert.Contains("(qwen3), 1 layers", lines[0]);
        Assert.Contains(lines, l => l.StartsWith("Inventory: ", StringComparison.Ordinal));
        Assert.Contains(lines, l => l.StartsWith("Hardware: ", StringComparison.Ordinal));
        Assert.DoesNotContain("Calibrating", r.Err);
        Assert.DoesNotContain(lines, l => l.Contains("cost model is not calibrated", StringComparison.Ordinal));
        Assert.Contains("Context: 1024 tokens per session", lines);
    }

    /// <summary>A summary made without the options names the goal the plan was made for.</summary>
    [Fact]
    public void TheSummaryOfAPlanNamesItsGoal()
    {
        using var cal = new CliRunner.CalibratedCpu(Threads);
        foreach ((string context, bool kvFirst, string? goal) in new[]
                 {
                     ("auto:agents", true, "auto:agents"), ("auto:agents", false, "auto:agents"), ("auto:64K", true, "auto:64K"),
                     ("auto:256K", true, "auto:256K"), ("1024", true, (string?)null),
                 })
        {
            PlanReport report = Engine.Plan(TinyModelPath, new EngineOptions
            {
                Context = ContextSize.Parse(context), KvFirst = kvFirst, Device = ComputeDevice.Cpu, Threads = Threads,
            });
            Assert.Equal(goal, PlanSummary.From(report, TinyModelPath).Goal);
        }
    }

    /// <summary>q8 with its simulation is refused when the line is parsed, from the flag and from DLLM_DEBUG.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Q8WithKvSimIsAParseError(bool flag)
    {
        string? before = Environment.GetEnvironmentVariable("DLLM_DEBUG");
        try
        {
            Environment.SetEnvironmentVariable("DLLM_DEBUG", flag ? null : "kv-sim=kv-rot");
            string[] debug = flag ? ["--debug", "kv-sim=kv-rot"] : [];
            CliRunner.Result r = await CliRunner.RunAsync(["plan", "-m", TinyModelPath, "--device", "cpu", "--kv-type", "q8", .. debug]);
            Assert.NotEqual(0, r.Exit);
            Assert.Contains("--kv-type: the debug key kv-sim", r.Err);
            Assert.DoesNotContain("Unhandled", r.Err);
        }
        finally
        {
            Environment.SetEnvironmentVariable("DLLM_DEBUG", before);
        }
    }

    /// <summary><c>dev kvq</c> measures the q8 cache, and refuses a model that would keep fp16.</summary>
    [Fact]
    public async Task KvqMeasuresQ8OrSaysWhyNot()
    {
        using var cal = new CliRunner.CalibratedCpu(Threads);
        string[] Args(string model) => ["dev", "kvq", "-m", model, "--device", "cpu", "-t", $"{Threads}", "--at", "64", "--positions", "16", "--variants", "type:q8"];
        CliRunner.Result no = await CliRunner.RunAsync(Args(TinyModelPath));
        Assert.Equal(1, no.Exit);
        Assert.Contains("head dim 32 is not a multiple of 64", no.Err);
        Assert.DoesNotContain("type:q8 |", no.Out);
        CliRunner.Result yes = await CliRunner.RunAsync(Args(TinyModel.Qwen3HeadDim64.File.Path));
        Assert.True(yes.Exit == 0, yes.ToString());
        Assert.Contains("| type:q8 | 64 |", yes.Out);
    }

    [Fact]
    public async Task PlanOfAMissingFileIsAParseError()
    {
        CliRunner.Result r = await CliRunner.RunAsync("plan", "-m", Path.Combine(Path.GetTempPath(), "no-such-model-dllm.gguf"));
        Assert.NotEqual(0, r.Exit);
        Assert.Empty(r.Out);
    }

    /// <summary>Raw completion: the prompt echoed, then the greedy tokens; the statistics as one JSON object on
    /// stderr. The same command twice gives the same text.</summary>
    [Fact]
    public async Task RunRawPromptPrintsTheCompletionAndJsonStats()
    {
        using var cal = new CliRunner.CalibratedCpu(Threads);
        string[] args = ["run", "-m", TinyModelPath, "--device", "cpu", "-t", $"{Threads}", "-c", "256", "--raw", "-p", "Hello",
            "-n", "6", "--temperature", "0", "--json"];
        CliRunner.Result r = await CliRunner.RunAsync(args);
        Assert.True(r.Exit == 0, r.ToString());
        Assert.StartsWith("Hello", r.Out);
        JsonNode stats = JsonNode.Parse(r.Err.Split('\n', StringSplitOptions.RemoveEmptyEntries).Last())!;
        Assert.Equal(5, (int)stats["promptTokens"]!); // byte-level vocabulary
        int generated = (int)stats["generatedTokens"]!;
        Assert.InRange(generated, 1, 6);
        Assert.Equal(generated == 6 ? "length" : "stop", (string?)stats["finish"]);

        CliRunner.Result again = await CliRunner.RunAsync(args);
        Assert.Equal(r.Out, again.Out);
    }

    /// <summary>A chat prompt goes through the chat template; the text lines of the statistics follow on stderr.</summary>
    [Fact]
    public async Task RunChatPromptPrintsTheReplyAndStatsLines()
    {
        using var cal = new CliRunner.CalibratedCpu(Threads);
        CliRunner.Result r = await CliRunner.RunAsync("run", "-m", TinyModelPath, "--device", "cpu", "-t", $"{Threads}", "-c", "512",
            "-p", "Hi", "--system", "Be brief.", "-n", "4", "--temperature", "0", "--reasoning-effort", "off");
        Assert.True(r.Exit == 0, r.ToString());
        Assert.Contains(r.Err.Split('\n'), l => l.StartsWith("prompt: ", StringComparison.Ordinal) && l.Contains("| decode: "));
    }

    [Fact]
    public async Task RunWithASchemaThatDoesNotParseFails()
    {
        using var folder = new TempDir();
        string schema = Path.Combine(folder.Path, "bad.json");
        File.WriteAllText(schema, "{ not json");
        CliRunner.Result r = await CliRunner.RunAsync("run", "-m", TinyModelPath, "--device", "cpu", "-p", "Hi", "--json-schema", schema);
        Assert.Equal(1, r.Exit);
        Assert.StartsWith("--json-schema ", r.Err);
    }

    /// <summary>Qwen3-0.6B answers a question through <c>dllm run -p</c>.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public async Task RunAnswersOnQwen3()
    {
        string model = TestModels.Require(TestModels.Qwen3_06B);
        using var cal = new CliRunner.CalibratedCpu(Threads);
        CliRunner.Result r = await CliRunner.RunAsync("run", "-m", model, "--device", "cpu", "-t", $"{Threads}", "-c", "512",
            "-p", "What is the capital of France? Answer in one word.", "-n", "8", "--temperature", "0", "--reasoning-effort", "off");
        Assert.True(r.Exit == 0, r.ToString());
        Assert.Contains("Paris", r.Out);
    }

    /// <summary><c>dllm list</c> shows the download folder and the model in it, by architecture (not in the
    /// catalog); an empty folder says how to get one.</summary>
    [Fact]
    public async Task ListShowsTheModelsInTheDownloadFolder()
    {
        using var folder = new TempDir();
        CliRunner.Result empty = await CliRunner.RunAsync("list", "--models-dir", folder.Path);
        Assert.True(empty.Exit == 0, empty.ToString());
        Assert.Equal($"Download folder: {folder.Path}", empty.OutLines[0]);

        string dir = Path.Combine(folder.Path, "someone", "tiny-GGUF");
        Directory.CreateDirectory(dir);
        string file = Path.Combine(dir, "tiny-qwen3-F32.gguf");
        File.Copy(TinyModelPath, file);
        CliRunner.Result r = await CliRunner.RunAsync("list", "--models-dir", folder.Path);
        Assert.True(r.Exit == 0, r.ToString());
        string line = Assert.Single(r.OutLines, l => l.Contains(file, StringComparison.OrdinalIgnoreCase));
        Assert.StartsWith("tiny-qwen3-F32", line);
        Assert.Contains(" qwen3 ", line);
        Assert.DoesNotContain("not supported", line);
    }

    /// <summary><c>dllm recommend</c> surveys this PC, lists the catalog with estimates and the model outside the
    /// catalog in the download folder.</summary>
    [Fact]
    public async Task RecommendSurveysThePcAndListsTheLocalModel()
    {
        using var cal = new CliRunner.CalibratedCpu(Threads);
        using var folder = new TempDir();
        string file = Path.Combine(folder.Path, "tiny-qwen3-F32.gguf");
        File.Copy(TinyModelPath, file);
        CliRunner.Result r = await CliRunner.RunAsync("recommend", "--models-dir", folder.Path, "-t", $"{Threads}", "--all");
        Assert.True(r.Exit == 0, r.ToString());
        string[] lines = r.OutLines;
        Assert.StartsWith("This PC: ", lines[0]);
        Assert.Contains(lines, l => l.StartsWith("Id ", StringComparison.Ordinal) && l.Contains("Est. tok/s"));
        Assert.Contains("Download one with: dllm pull <id>", lines);
        Assert.Contains("Other models on this PC (not in the catalog; never recommended):", lines);
        Assert.Contains(lines, l => l.StartsWith("tiny-qwen3-F32", StringComparison.Ordinal) && l.Contains(file, StringComparison.OrdinalIgnoreCase));
    }

    /// <summary><c>dev expert-sim</c> on a small routing trace: the header, one table row per policy and slot count,
    /// the replay of today's policy with the trace's commits, and the detail lines.</summary>
    [Fact]
    public async Task DevExpertSimPrintsATableRowPerRun()
    {
        using var dir = new TempDir();
        string path = dir["trace.dlrt"];
        var config = new DirectLLM.Model.ModelConfig
        {
            Architecture = "qwen3moe", Name = "sim", LayerCount = 2, ContextLength = 64, EmbeddingLength = 64,
            FeedForwardLength = 64, HeadCount = 2, HeadCountKv = 1, HeadDim = 32, ValueDim = 32, RmsEps = 1e-6f,
            RopeFreqBase = 1e6f, RopeDims = 32, VocabSize = 16, ExpertCount = 16, ExpertUsedCount = 2,
            ExpertFeedForwardLength = 64,
        };
        var rng = new Random(5);
        using (var w = new DirectLLM.Model.RouteTraceWriter(path, config, "sim.gguf"))
        {
            w.Cache(2, 12, 0, 2, 1, 0, 1, 32, 8, 1, 0, 0, 0, 0);
            for (int step = 0; step < 40; step++)
            {
                w.Step(DirectLLM.Model.RoutePhase.Decode, 1);
                for (int l = 0; l < 2; l++)
                {
                    int a = rng.Next(16), b = (a + 1 + rng.Next(15)) % 16;
                    w.Batch(DirectLLM.Model.RoutePhase.Decode, l, 1, 0,
                        DirectLLM.Model.RouteBatchFlags.Cache | DirectLLM.Model.RouteBatchFlags.Mapped, [a, b], [0.7f, 0.3f], [], [], []);
                }
            }
        }
        CliRunner.Result r = await CliRunner.RunAsync("dev", "expert-sim", "--trace", path, "--policy", "all", "--slots", "6,12",
            "--detail");
        Assert.True(r.Exit == 0, r.ToString());
        Assert.Contains("sim (qwen3moe, sim.gguf): 2 layers x 16 experts, top-2", r.Out);
        Assert.Equal(2 * 11, r.OutLines.Count(l => l.StartsWith("| ", StringComparison.Ordinal) && !l.StartsWith("| Policy", StringComparison.Ordinal)));
        Assert.Contains("routing weight of the decode misses", r.Out);

        r = await CliRunner.RunAsync("dev", "expert-sim", "--trace", path, "--uploads", "recorded");
        Assert.True(r.Exit == 0, r.ToString());
        Assert.Contains("| lru | 12 |", r.Out);
    }

    /// <summary>The debug key table of docs/reference.md is the one <c>dllm dev keys --markdown</c> prints from the
    /// code.</summary>
    [Fact]
    public async Task DevKeysMarkdownMatchesTheReference()
    {
        CliRunner.Result r = await CliRunner.RunAsync("dev", "keys", "--markdown");
        Assert.True(r.Exit == 0, r.ToString());
        string[] printed = r.OutLines;
        Assert.Equal("| Key | Values | Default | Effect |", printed[0]);
        string reference = Path.Combine(TestModels.RepoRoot(), "docs", "reference.md");
        string[] doc = File.ReadAllLines(reference)
            .SkipWhile(l => l.Trim() != printed[0])
            .TakeWhile(l => l.StartsWith('|'))
            .Select(l => l.Trim())
            .ToArray();
        Assert.True(doc.Length > 2, "docs/reference.md has no debug key table");
        Assert.Equal(printed, doc);
    }
}
