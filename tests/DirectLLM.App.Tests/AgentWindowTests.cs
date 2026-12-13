using System.Text;
using System.Text.RegularExpressions;
using DirectLLM.App.Agents;
using DirectLLM.Hosting;

namespace DirectLLM.App.Tests;

/// <summary>What agents are told about the server's context (docs/design-agent-context.md 5.1): the window
/// arithmetic, and every launch, configuration and snippet of the catalog against it.</summary>
public class AgentWindowTests
{
    [Theory]
    [InlineData(131_072, 4096, 126_976, 8192, 118_784)]
    [InlineData(65_536, 4096, 61_440, 8192, 53_248)]
    [InlineData(40_960, 2560, 38_400, 8192, 30_208)]
    [InlineData(32_768, 2048, 30_720, 8192, 22_528)]
    [InlineData(16_384, 1024, 15_360, 4096, 11_264)]
    [InlineData(4096, 1024, 3072, 1024, 2048)]
    [InlineData(2048, 512, 1536, 512, 1024)] // below 4096 the headroom is at most a quarter
    public void TheWindowIsTheContextLessHeadroomAndTheInputLeavesTheOutput(int context, int headroom, int advertised, int output, int input)
    {
        AgentWindow w = AgentWindow.For(context);
        Assert.Equal(context, w.Context);
        Assert.Equal(headroom, w.Headroom);
        Assert.Equal(advertised, w.Advertised);
        Assert.Equal(output, w.Output);
        Assert.Equal(input, w.Input);
        Assert.Equal(w.Advertised, w.Input + w.Output);
    }

    [Fact]
    public void AWindowNeedsAContextAndIsAValue()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => AgentWindow.For(0));
        Assert.Equal(AgentWindow.For(32_768), AgentWindow.For(32_768));
        Assert.NotEqual(AgentWindow.For(32_768), AgentWindow.For(40_960));
        Assert.Equal("window 30720 of 32768, output 8192", AgentWindow.For(32_768).ToString());
    }

    /// <summary>The contexts the invariant runs over: the doublings from 4096 to 128K and Qwen3's trained 40,960.</summary>
    public static TheoryData<int> Contexts => new(4096, 8192, 16_384, 32_768, 40_960, 65_536, 131_072);

    /// <summary>Everything the catalog writes for <paramref name="agent"/>: the launch's arguments, variables and
    /// files, the configuration patch applied to no file, and the snippet.</summary>
    private static string Everything(AgentDefinition agent, AgentEndpoint e)
    {
        using var env = new FakeAgentEnvironment();
        var c = new AgentContext(e, env, new AgentDetection(true, "x", "9.9.9"), Path.Combine(env.Root, "agents"));
        var text = new StringBuilder();
        if (agent.Launch?.Invoke(c) is { } plan)
        {
            text.AppendLine(plan.CommandLine);
            foreach ((string name, string value) in plan.Variables)
            {
                text.AppendLine($"{name}={value}");
            }
            foreach (LaunchFile f in plan.Files)
            {
                text.AppendLine(f.Content);
            }
        }
        if (agent.Patch?.Invoke(c) is { } patch)
        {
            text.AppendLine(patch.Apply(null));
        }
        if (agent.Snippet?.Invoke(c) is { } snippet)
        {
            text.AppendLine(snippet.Text);
        }
        return text.ToString();
    }

    private static bool Says(string text, int n) => Regex.IsMatch(text, $@"(?<![0-9]){n}(?![0-9])");

    /// <summary>The invariant of section 5, as far as the app writes it: no agent is told the whole context; every
    /// agent that is told a window is told <see cref="AgentWindow.Advertised"/> (or, for an input limit,
    /// <see cref="AgentWindow.Input"/>), with or without a key.</summary>
    [Theory]
    [MemberData(nameof(Contexts))]
    public void NoAgentIsToldTheWholeContext(int context)
    {
        AgentWindow w = AgentWindow.For(context);
        foreach (string? key in new[] { null, "sk-local-0123456789" })
        {
            var e = new AgentEndpoint { Port = 3556, ApiKey = key, Window = w, Tools = true };
            foreach (AgentDefinition agent in AgentCatalog.All.Where(a => a.Support == AgentSupport.Supported))
            {
                string text = Everything(agent, e);
                Assert.False(Says(text, context), $"{agent.Name} is told the whole context {context}:\n{text}");
                Assert.True(Says(text, w.Advertised) || Says(text, w.Input), $"{agent.Name} is not told the window {w.Advertised}:\n{text}");
            }
        }
    }

    [Theory]
    [MemberData(nameof(Contexts))]
    public void EachFieldGetsTheNumberItMeans(int context)
    {
        AgentWindow w = AgentWindow.For(context);
        var e = new AgentEndpoint { Port = 3556, Window = w, Tools = true };
        string Of(string id) => Everything(AgentCatalog.Find(id)!, e);
        // Total windows.
        Assert.Contains($"CLAUDE_CODE_MAX_CONTEXT_TOKENS={w.Advertised}", Of("claude-code"));
        Assert.Contains($"CLAUDE_CODE_MAX_OUTPUT_TOKENS={w.Output}", Of("claude-code"));
        Assert.Contains($"model_context_window={w.Advertised}", Of("codex"));
        Assert.Contains($"model_context_window = {w.Advertised}", Of("codex"));
        Assert.DoesNotContain("max_output_tokens", Of("codex")); // not a Codex key: it sends no output limit
        Assert.Contains($"\"context_window\": {w.Advertised}", Of("crush"));
        Assert.Contains($"\"default_max_tokens\": {w.Output}", Of("crush"));
        Assert.Contains($"\"context\":{w.Advertised},\"output\":{w.Output}", Of("opencode"));
        Assert.Contains($"context_window = {w.Advertised}", Of("grok"));
        Assert.Contains($"\"max_tokens\": {w.Advertised}", Of("zed"));
        Assert.Contains($"contextLength: {w.Advertised}", Of("continue"));
        Assert.Contains($"Context Window:  {w.Advertised}", Of("cline"));
        // An input limit.
        Assert.Contains($"\"maxInputTokens\": {w.Input}", Of("copilot"));
        Assert.Contains($"\"maxOutputTokens\": {w.Output}", Of("copilot"));
    }
}
