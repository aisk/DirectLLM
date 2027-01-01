using System.Collections.Concurrent;
using System.Text.Json.Nodes;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Server.Tests.Fakes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;
using Xunit.Abstractions;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>The prefix cache under the recorded agent traffic (docs/design-prefix-cache.md, "Measured agent requests"):
/// Crush's main request, its title request with another prompt, and the main request again; Claude Code's first turn,
/// an opencode request in between, and Claude Code's next turn. A real session on the tiny long-context model (byte
/// tokens, so the prompts are 30K to 90K tokens), generating two tokens a request. With the cache the agent's next
/// request comes back from RAM; without it only the prompts' common start is reused.</summary>
[Trait("Category", "Model")]
public sealed class PrefixCacheAgentTests(ITestOutputHelper output)
{
    /// <summary>Set, not automatic: that one is 0 on a PC short of RAM. The prompts' rows take under 10 MiB each.</summary>
    private const long Budget = 256L << 20;

    private sealed class Recorder : IRequestObserver
    {
        public ConcurrentQueue<RequestRecord> Records { get; } = new();

        void IRequestObserver.Started(RequestStart start) { }

        void IRequestObserver.Progress(long id, RequestPhase phase, int promptTokens, int cachedTokens, int outputTokens) { }

        void IRequestObserver.Finished(RequestRecord record) => Records.Enqueue(record);
    }

    private static (string Path, JsonNode Body) Fixture(string name)
    {
        JsonNode n = JsonNode.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Agents", name)))!;
        JsonNode body = n["body"]!;
        // Two tokens of the random model's output are enough; the prompt is what the cache is about.
        body.AsObject().Remove("max_completion_tokens");
        body["max_tokens"] = 2;
        return ((string)n["path"]!, body);
    }

    /// <summary>Replays <paramref name="files"/> in order on a fresh engine (prefix cache <paramref name="budget"/>:
    /// 0 off) and returns each request's statistics.</summary>
    private async Task<GenerationStats[]> Replay(long budget, params string[] files)
    {
        var log = new ConcurrentQueue<string>();
        using Engine engine = Engine.Load(TinyModel.Qwen3LongContext.File.Path, new EngineOptions
        {
            Context = TinyModel.Qwen3LongContext.ContextSize, Device = ComputeDevice.Cpu, PrefixCacheBytes = budget, Log = log.Enqueue,
            KvFirst = budget != 0, // off: nothing kept, in RAM or in VRAM
        });
        if (engine.PrefixStore is { } store)
        {
            engine.PrefixStore = new PrefixStore(store.BudgetBytes, store.Options with { CommitReserve = 0 }) { Chain = store.Chain, Identity = store.Identity };
        }
        var rec = new Recorder();
        await using var server = new DirectLlmServer(engine, new DirectLlmServerOptions { ModelAlias = "tiny", Observer = rec, Log = null });
        await using WebApplication app = server.Build(b => b.WebHost.UseTestServer());
        await app.StartAsync();
        HttpClient client = app.GetTestClient();
        client.Timeout = TimeSpan.FromMinutes(5);
        foreach (string file in files)
        {
            (string path, JsonNode body) = Fixture(file);
            List<SseEvent> events = await PostSse(client, path, body);
            Assert.DoesNotContain(events, e => e.Name == "error" || e.Data?["error"] is not null);
        }
        GenerationStats[] stats = rec.Records.Select(r => r.Stats!).ToArray();
        Assert.Equal(files.Length, stats.Length);
        for (int i = 0; i < files.Length; i++)
        {
            GenerationStats s = stats[i];
            output.WriteLine($"{(budget == 0 ? "off" : "on")} {files[i]}: prompt {s.PromptTokens}, reused {s.ReusedTokens} ({s.PrefixSource}), " +
                             $"parked {s.ParkedTokens}, restored {s.RestoredTokens}, prefill {s.PrefillSeconds:F2} s, swap {s.SwapSeconds:F3} s");
        }
        foreach (string line in log.Where(l => l.StartsWith("prefix-cache:", StringComparison.Ordinal)))
        {
            output.WriteLine(line);
        }
        return stats;
    }

    [Fact]
    public async Task CrushsTitleRequestNoLongerCostsTheSessionsPrompt()
    {
        string[] files = ["crush-0.105.0-tool-result.json", "crush-0.105.0-title.json", "crush-0.105.0-tool-result.json"];
        GenerationStats[] on = await Replay(Budget, files);
        GenerationStats main = on[0], title = on[1], again = on[2];
        Assert.Equal(PrefixSource.None, main.PrefixSource);
        // The title request parked the session's state: the whole prompt and the two tokens generated after it.
        Assert.Equal(main.PromptTokens + main.GeneratedTokens, title.ParkedTokens);
        Assert.True(title.ReusedTokens < 512, $"title reused {title.ReusedTokens}");
        // The repeated request comes back from RAM: all of the prompt but its last token.
        Assert.Equal(PrefixSource.Restored, again.PrefixSource);
        Assert.Equal(again.PromptTokens - 1, again.ReusedTokens);
        Assert.Equal(again.ReusedTokens, again.RestoredTokens);
        // The title's state is parked in turn: its 678 byte tokens are over the 512 a park needs (a real tokenizer
        // spells it in about 200, which are not parked).
        Assert.Equal(title.PromptTokens + title.GeneratedTokens, again.ParkedTokens);

        GenerationStats[] off = await Replay(0, files);
        Assert.Equal(main.PromptTokens, off[2].PromptTokens);
        Assert.True(off[2].ReusedTokens < 512, $"off reused {off[2].ReusedTokens}");
        Assert.All(off, s => Assert.Equal(0, s.ParkedTokens + s.RestoredTokens));
    }

    [Fact]
    public async Task ClaudeCodesNextTurnComesBackAfterAnotherAgentsRequest()
    {
        string[] files = ["claude-code-2.1.346-first-turn.json", "opencode-2.4.3-tool-result.json", "claude-code-2.1.346-tool-result.json"];
        GenerationStats[] on = await Replay(Budget, files);
        GenerationStats first = on[0], other = on[1], next = on[2];
        Assert.Equal(first.PromptTokens + first.GeneratedTokens, other.ParkedTokens);
        Assert.Equal(PrefixSource.Restored, next.PrefixSource);
        // The next turn continues the first one's prompt: everything up to the turn's new messages is reused.
        Assert.True(next.ReusedTokens > first.PromptTokens * 9 / 10, $"reused {next.ReusedTokens} of {first.PromptTokens}");
        // opencode's conversation was parked in turn, for its next request.
        Assert.Equal(other.PromptTokens + other.GeneratedTokens, next.ParkedTokens);
    }
}
