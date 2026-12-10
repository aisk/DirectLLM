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
    [InlineData("run -m model.gguf --show-top 5")]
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
    public void RemovedCommandsAndFlagsAreErrors(string line) => Assert.NotEmpty(Parse(line).Errors);

    [Fact]
    public void DevToolsLiveInTheHiddenDevGroup()
    {
        Assert.Empty(Parse("dev tokenize -m model.gguf -p hi --ids").Errors);
        Assert.Empty(Parse("dev parity -m model.gguf --kl-base logits.bin").Errors);
        RootCommand root = Program.BuildRoot();
        Assert.True(root.Subcommands.Single(c => c.Name == "dev").Hidden);
        Assert.Equal(["run", "serve", "plan", "inspect", "calibrate"], root.Subcommands.Where(c => !c.Hidden).Select(c => c.Name));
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
