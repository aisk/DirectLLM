using System.CommandLine;
using DirectLLM.Cli.Commands;
using DirectLLM.Runtime;
using DirectLLM.Server;

namespace DirectLLM.Cli.Tests;

/// <summary>Parsing only: no model is loaded.</summary>
public class CliParseTests
{
    private static ParseResult Parse(string line) => Program.BuildRoot().Parse(line);

    [Fact]
    public void CtxBenchParsesItsFillPoints()
    {
        ParseResult r = Parse("dev ctxbench -m model.gguf --text docs --points 32K,1K,4096 --decode 16 --debug dml-attention=off");
        Assert.Empty(r.Errors);
        Assert.Equal([1024, 4096, 32768], CtxBenchCommand.ParsePoints("32K,1K,4096,1K"));
        Assert.Throws<ArgumentException>(() => CtxBenchCommand.ParsePoints("auto"));
        Assert.Throws<ArgumentException>(() => CtxBenchCommand.ParsePoints(","));
        Assert.NotEmpty(Parse("dev ctxbench -m model.gguf").Errors); // --text is required
    }

    [Fact]
    public void RunWithoutPromptIsInteractive()
    {
        ParseResult r = Parse("run -m model.gguf --system terse");
        Assert.Empty(r.Errors);
        Assert.Equal("run", r.CommandResult.Command.Name);
        Assert.Null(r.GetValue(RunCommand.Prompt));
        Assert.Null(r.GetValue(CliOptions.MaxTokens));
    }

    [Fact]
    public void RunWithPromptIsOneShotAndTakesThePromptFlags()
    {
        ParseResult r = Parse("run -m model.gguf -p hi -n 5 --temperature 0.5 --top-k 3 --seed 7 --presence-penalty 1.5 --reasoning-effort off");
        Assert.Empty(r.Errors);
        Assert.Equal("hi", r.GetValue(RunCommand.Prompt));
        Assert.Equal(5, r.GetValue(CliOptions.MaxTokens));
        Assert.Equal(ReasoningEffort.Off, CliOptions.Effort(r));
        SamplingOverrides s = CliOptions.ToSampling(r);
        Assert.Equal(new SamplingOverrides { Temperature = 0.5f, TopK = 3, Seed = 7, PresencePenalty = 1.5f }, s);
        // Flags not given keep the preset's values.
        SamplingOptions applied = s.Apply(SamplingOptions.Qwen3NoThinking);
        Assert.Equal(SamplingOptions.Qwen3NoThinking.TopP, applied.TopP);
        Assert.Equal(0.5f, applied.Temperature);
    }

    [Fact]
    public void RunDefaultsToTheModelsThinkingAndNoTokenLimit()
    {
        ParseResult r = Parse("run -m model.gguf -p hi");
        Assert.Empty(r.Errors);
        Assert.Equal(ReasoningEffort.Default, CliOptions.Effort(r));
        Assert.Null(r.GetValue(CliOptions.MaxTokens));
        Assert.Equal(new SamplingOverrides(), CliOptions.ToSampling(r));
    }

    [Theory]
    [InlineData("run -m model.gguf --raw")]
    [InlineData("run -m model.gguf -p hi -n 0")]
    [InlineData("run -m model.gguf -p hi --reasoning-effort medium")]
    public void RunRejectsInvalidCombinations(string line) => Assert.NotEmpty(Parse(line).Errors);

    [Theory]
    [InlineData("chat -m model.gguf")]
    [InlineData("parity -m model.gguf --kl-base f")]
    [InlineData("tokenize -m model.gguf -p hi")]
    [InlineData("run -m model.gguf -p hi --no-think")]
    [InlineData("run -m model.gguf -p hi --temp 0.5")]
    [InlineData("run -m model.gguf -p hi --n-predict 5")]
    [InlineData("run -m model.gguf -p hi --min-p 0.1")]
    [InlineData("run -m model.gguf -p hi --repeat-penalty 1.1")]
    [InlineData("run -m model.gguf -p hi --frequency-penalty 0.5")]
    [InlineData("run -m model.gguf -p hi -s 1")]
    [InlineData("serve -m model.gguf -a name")]
    [InlineData("run -m model.gguf -p hi --show-top 5")]
    [InlineData("run -m model.gguf -p hi --gpu-layers 3")]
    [InlineData("run -m model.gguf -p hi --hog 4")]
    [InlineData("run -m model.gguf -p hi --experts cpu")]
    [InlineData("run -m model.gguf -p hi --expert-slots 900")]
    [InlineData("run -m model.gguf -p hi --miss upload")]
    [InlineData("run -m model.gguf -p hi --prefill-miss cpu")]
    [InlineData("run -m model.gguf -p hi --ram-budget 4G")]
    [InlineData("run -m model.gguf -p hi --expert-source arena")]
    [InlineData("run -m model.gguf -p hi --prefetch on")]
    [InlineData("run -m model.gguf -p hi --dml-attention off")]
    [InlineData("run -m model.gguf -p hi --prefill-stream on")]
    [InlineData("run -m model.gguf -p hi -b 512")]
    [InlineData("plan -m model.gguf --batch 512")]
    public void RemovedCommandsAndFlagsAreErrors(string line) => Assert.NotEmpty(Parse(line).Errors);

    [Fact]
    public void DebugKeysFillTheTuningOptions()
    {
        ParseResult r = Parse("run -m model.gguf -p hi --debug gpu-layers=3 --debug trace --debug hog-vram=2G --debug prefill-batch=128");
        Assert.Empty(r.Errors);
        TuningOptions t = CliOptions.ToEngineOptions(r).Tuning;
        Assert.Equal(3, t.GpuLayers);
        Assert.True(t.Trace);
        Assert.Equal(2L << 30, t.VramHog);
        Assert.Equal(128, t.PrefillBatch);
        Assert.Empty(Parse("serve -m model.gguf --debug experts=cpu").Errors);
        Assert.Empty(Parse("plan -m model.gguf --debug dml-attention=off").Errors);
        Assert.Empty(Parse("dev parity -m model.gguf --kl-base f --debug expert-arena=8G").Errors);
        Assert.Empty(Parse("dev keys").Errors);
    }

    [Fact]
    public void DeviceAndLimitsAreGoals()
    {
        EngineOptions gpu1 = CliOptions.ToEngineOptions(Parse("run -m model.gguf -p hi --device gpu:1 --vram-limit 6G --ram-limit 12G"));
        Assert.Equal(ComputeDevice.Gpu, gpu1.Device);
        Assert.Equal(1, gpu1.AdapterIndex);
        Assert.Equal(6L << 30, gpu1.VramLimit);
        Assert.Equal(12L << 30, gpu1.RamLimit);
        EngineOptions auto = CliOptions.ToEngineOptions(Parse("serve -m model.gguf"));
        Assert.Equal(ComputeDevice.Auto, auto.Device);
        Assert.Null(auto.AdapterIndex);
        Assert.Null(auto.VramLimit);
        Assert.Null(auto.RamLimit);
        Assert.Equal(ComputeDevice.Cpu, CliOptions.ToEngineOptions(Parse("plan -m model.gguf --device cpu")).Device);
        Assert.Equal((ComputeDevice.Gpu, (int?)null), CliOptions.ParseDevice("GPU"));
        Assert.Empty(Parse("calibrate --device gpu:0").Errors);
        Assert.Empty(Parse("dev memory --device gpu:0").Errors);
    }

    [Fact]
    public void ContextIsAutoMaxOrACount()
    {
        Assert.True(CliOptions.ToEngineOptions(Parse("run -m model.gguf -p hi")).Context.IsAuto);
        Assert.True(CliOptions.ToEngineOptions(Parse("serve -m model.gguf --context max")).Context.IsMax);
        // serve's clients are agents: auto:64K by default; run and plan stay on auto.
        Assert.Equal(65536, CliOptions.ToEngineOptions(Parse("serve -m model.gguf")).Context.Target);
        Assert.Null(CliOptions.ToEngineOptions(Parse("plan -m model.gguf")).Context.Target);
        Assert.Equal(49152, CliOptions.ToEngineOptions(Parse("plan -m model.gguf -c auto:48K")).Context.Target);
        Assert.NotEmpty(Parse("plan -m model.gguf -c auto:2K").Errors);
        Assert.Equal(32768, CliOptions.ToEngineOptions(Parse("plan -m model.gguf -c 32K")).Context.Value);
        Assert.Equal(8192, CliOptions.ToEngineOptions(Parse("run -m model.gguf -p hi --context 8192")).Context.Value);
        Assert.NotEmpty(Parse("run -m model.gguf -p hi --context lots").Errors);
        Assert.NotEmpty(Parse("run -m model.gguf -p hi --ctx 4096").Errors);
    }

    [Theory]
    [InlineData("run -m model.gguf -p hi --device npu")]
    [InlineData("run -m model.gguf -p hi --device gpu:-1")]
    [InlineData("run -m model.gguf -p hi --vram-limit 6")]
    [InlineData("run -m model.gguf -p hi --ram-limit lots")]
    [InlineData("run -m model.gguf -p hi --vram-limit 0")]
    [InlineData("run -m model.gguf -p hi -t -1")]
    [InlineData("run -m model.gguf -p hi --backend gpu")]
    [InlineData("run -m model.gguf -p hi --adapter 0")]
    public void BadDevicesAndLimitsAreParseErrors(string line) => Assert.NotEmpty(Parse(line).Errors);

    [Theory]
    [InlineData("run -m model.gguf -p hi --debug no-such-key=1")]
    [InlineData("run -m model.gguf -p hi --debug gpu-layers=lots")]
    [InlineData("run -m model.gguf -p hi --debug hog-vram=8")]
    [InlineData("run -m model.gguf -p hi --debug")]
    public void BadDebugKeysAreParseErrors(string line) => Assert.NotEmpty(Parse(line).Errors);

    [Fact]
    public void DevToolsLiveInTheHiddenDevGroup()
    {
        Assert.Empty(Parse("dev tokenize -m model.gguf -p hi --ids").Errors);
        Assert.Empty(Parse("dev parity -m model.gguf --kl-base logits.bin").Errors);
        RootCommand root = Program.BuildRoot();
        Assert.True(root.Subcommands.Single(c => c.Name == "dev").Hidden);
        Assert.Equal(["run", "serve", "plan", "inspect", "calibrate", "cache", "pull", "list", "folders", "recommend"], root.Subcommands.Where(c => !c.Hidden).Select(c => c.Name));
        Assert.Empty(Parse("dev catalog sources.json --out catalog.json").Errors);
    }

    [Fact]
    public void CacheCommandsParse()
    {
        Assert.Empty(Parse("cache stat").Errors);
        Assert.Empty(Parse("cache stat --prefix-cache-dir d:\\cache").Errors);
        Assert.Empty(Parse("cache clear -m model.gguf --prefix-cache-dir d:\\cache").Errors);
        Assert.Empty(Parse("cache bench --prefill-rate 900").Errors);
        Assert.NotEmpty(Parse("cache").Errors);
        Assert.Empty(Parse("serve -m model.gguf --prefix-cache-disk 8G --prefix-cache-dir d:\\cache").Errors);
        Assert.Equal(TimeSpan.FromSeconds(10), Program.TerminationTimeout(Parse("serve -m model.gguf")));
        Assert.Equal(TimeSpan.FromSeconds(2), Program.TerminationTimeout(Parse("plan -m model.gguf")));
    }

    [Fact]
    public void PullAndRecommendParse()
    {
        Assert.Empty(Parse("pull Qwen/Qwen3-8B-GGUF --quant Q8_0 --models-dir d:\\models").Errors);
        Assert.Empty(Parse("--models-dir d:\\models pull qwen3-8b-q4_k_m").Errors);
        Assert.NotEmpty(Parse("pull").Errors);
        Assert.NotEmpty(Parse("pull qwen3-8b-q4_k_m --dir d:\\models").Errors); // one flag: --models-dir
        Assert.Empty(Parse("recommend --all --models-dir d:\\models").Errors);
        Assert.NotEmpty(Parse("recommend --models-dir a --models-dir b").Errors);
        Assert.Empty(Parse("list").Errors);
        Assert.Empty(Parse("folders").Errors);
        Assert.Empty(Parse("folders add d:\\downloads").Errors);
        Assert.Empty(Parse("folders remove d:\\downloads").Errors);
        Assert.Empty(Parse("folders download default").Errors);
        Assert.NotEmpty(Parse("folders add").Errors);
        Assert.Empty(Parse("dev env --json --models-dir d:\\models").Errors);
    }

    [Fact]
    public void ModelTakesAPathOrNamesThePullForAKnownModel()
    {
        string empty = Path.Combine(Path.GetTempPath(), $"dllm-none-{Guid.NewGuid():N}");
        Assert.Equal("model.gguf", Parse($"plan --models-dir {empty} -m model.gguf").GetValue(CliOptions.Model));
        ParseResult r = Parse("plan -m no-such-catalog-entry-q9");
        Assert.Empty(r.Errors); // unknown: a path, the load reports it
        string id = DirectLLM.Models.Catalog.Embedded().Entries[0].Id;
        if (DirectLLM.Models.ModelResolver.Resolve(id, DirectLLM.Models.Catalog.Embedded(),
                DirectLLM.Models.ModelLocations.Load(empty)).Error is not null)
        {
            Assert.Contains(Parse($"plan --models-dir {empty} -m {id}").Errors, e => e.Message.Contains($"dllm pull {id}"));
            Assert.Contains(Parse($"plan -m {id} --models-dir {empty}").Errors, e => e.Message.Contains($"dllm pull {id}"));
        }
    }

    [Fact]
    public void ModelResolvesInTheModelsDir()
    {
        string dir = Path.Combine(Path.GetTempPath(), $"dllm-lib-{Guid.NewGuid():N}");
        try
        {
            string file = Path.Combine(dir, "owner", "repo", "Some-Model-Q8_0.gguf");
            Directory.CreateDirectory(Path.GetDirectoryName(file)!);
            File.WriteAllBytes(file, [0]);
            Assert.Equal(file, Parse($"run -p hi -m owner/repo --models-dir {dir}").GetValue(CliOptions.Model));
            Assert.Equal(file, Parse($"--models-dir {dir} serve -m Some-Model-Q8_0").GetValue(CliOptions.Model));
            Assert.Equal(file, Parse($"plan -m Some-Model-Q8_0.gguf --models-dir {dir}").GetValue(CliOptions.Model));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void ServeFlagsBecomePerFieldRequestDefaults()
    {
        ParseResult r = Parse("serve -m model.gguf --temperature 0.3 --seed 1 --reasoning-effort low --alias x");
        Assert.Empty(r.Errors);
        DirectLlmServerOptions o = ServeCommand.ToServerOptions(r);
        Assert.Equal(ReasoningEffort.Low, o.ReasoningEffort);
        Assert.Equal(new SamplingOverrides { Temperature = 0.3f, Seed = 1 }, o.Sampling);

        DirectLlmServerOptions none = ServeCommand.ToServerOptions(Parse("serve -m model.gguf"));
        Assert.Equal(ReasoningEffort.Default, none.ReasoningEffort);
        Assert.Equal(new SamplingOverrides(), none.Sampling);
    }

    [Fact]
    public void RunTakesTheThinkingDisplayAndVerbose()
    {
        ParseResult r = Parse("run -m model.gguf --show-thinking summary -v");
        Assert.Empty(r.Errors);
        Assert.Equal("summary", r.GetValue(RunCommand.ShowThinking));
        Assert.True(r.GetValue(RunCommand.Verbose));
        Assert.NotEmpty(Parse("run -m model.gguf --show-thinking loud").Errors);
    }

    [Fact]
    public void ThinkingIsShownOnATerminalAndLeftOutOfRedirectedOutput()
    {
        Assert.Equal(Chat.ThinkingDisplay.Full, RunCommand.DefaultDisplay(null, outputRedirected: false));
        Assert.Equal(Chat.ThinkingDisplay.None, RunCommand.DefaultDisplay(null, outputRedirected: true));
        Assert.Equal(Chat.ThinkingDisplay.Summary, RunCommand.DefaultDisplay("summary", outputRedirected: true));
        Assert.Equal(Chat.ThinkingDisplay.Full, RunCommand.DefaultDisplay("full", outputRedirected: true));
    }

    [Fact]
    public void OnlyTheInteractiveChatHandlesCtrlCItself()
    {
        Assert.True(Program.OwnsCtrlC(Parse("run -m model.gguf")));
        Assert.False(Program.OwnsCtrlC(Parse("run -m model.gguf -p hi")));
        Assert.False(Program.OwnsCtrlC(Parse("serve -m model.gguf")));
    }
}

/// <summary>DLLM_DEBUG is process-wide and every parse in the assembly reads it, so this class runs alone; the
/// developer's own value is cleared before any test runs, so no parse depends on it.</summary>
[Collection(ProcessStaticsCollection.Name)]
public class DebugEnvironmentTests
{
    [System.Runtime.CompilerServices.ModuleInitializer]
    internal static void ClearDeveloperDebugKeys() => Environment.SetEnvironmentVariable("DLLM_DEBUG", null);

    [Fact]
    public void TheDebugFlagWinsOverTheEnvironment()
    {
        string? old = Environment.GetEnvironmentVariable("DLLM_DEBUG");
        Environment.SetEnvironmentVariable("DLLM_DEBUG", "gpu-layers=7,trace");
        try
        {
            TuningOptions t = CliOptions.Tuning(["gpu-layers=2"]);
            Assert.Equal(2, t.GpuLayers);
            Assert.True(t.Trace);
        }
        finally
        {
            Environment.SetEnvironmentVariable("DLLM_DEBUG", old);
        }
    }
}
