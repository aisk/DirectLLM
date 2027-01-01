using System.Collections.Concurrent;
using System.Net;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using DirectLLM.Hosting;
using DirectLLM.Hosting.Chat;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;
using static DirectLLM.Server.Tests.ApiTestSupport;
using static DirectLLM.Server.Tests.ServerTests;

namespace DirectLLM.Server.Tests;

/// <summary>Nothing is cut silently (docs/reference.md, "HTTP server"): a prompt that leaves less than the output floor
/// is refused on every API with the API's own error, a token limit beyond the room left is refused where the API
/// refuses it (OpenAI) and used up to the room where the API accepts it (Anthropic, Responses), a reply that fills the
/// context says so, and a KV cache that cannot grow is an error (before the stream, or an error event after the
/// partial output), never a length stop.</summary>
public class ContextLimitTests
{
    private const int Ctx = TinyModel.Context;

    /// <summary>The floor of a request without a token limit in the tiny model's context: a quarter of 2048.</summary>
    private static readonly int Floor = ChatTurnBuilder.OutputFloor(null, Ctx);

    /// <summary>Claude Code's two patterns for the Anthropic overflow error (from its binary, 2.1.346).</summary>
    private static readonly Regex ClaudeCodeExact = new(@"^prompt is too long: \d+ tokens > \d+ maximum$");
    private static readonly Regex ClaudeCodeLoose = new(@"prompt is too long[^0-9p]*(?:p(?!rompt is too long)[^0-9p]*)*(\d+)\s*tokens?\s*>\s*(\d+)");

    private static string Words(int n) => new('a', n);

    private static Dictionary<string, object?> OpenAiChat(string content, int? maxTokens = null, bool stream = false)
    {
        var body = new Dictionary<string, object?>
        {
            ["model"] = "x", ["messages"] = new[] { new { role = "user", content } }, ["enable_thinking"] = false, ["stream"] = stream,
        };
        if (maxTokens is int m)
        {
            body["max_tokens"] = m;
        }
        return body;
    }

    private static Dictionary<string, object?> Responses(string input, int? maxTokens = null, bool stream = false)
    {
        var body = new Dictionary<string, object?> { ["model"] = "x", ["input"] = input, ["reasoning"] = new { effort = "none" }, ["stream"] = stream };
        if (maxTokens is int m)
        {
            body["max_output_tokens"] = m;
        }
        return body;
    }

    private static object Messages(string content, int maxTokens, bool stream = false) => new
    {
        model = "x", max_tokens = maxTokens, stream, thinking = new { type = "disabled" },
        messages = new[] { new { role = "user", content } },
    };

    private static async Task<(HttpStatusCode Status, JsonNode Body)> Send(HttpClient client, string path, object body)
    {
        using HttpResponseMessage res = await client.PostAsync(path, Json(body));
        return (res.StatusCode, JsonNode.Parse(await res.Content.ReadAsStringAsync())!);
    }

    [Fact]
    public void TheFloorIsTheSmallerOf1024AndTheRequestsLimitAndAQuarterOfTheContext()
    {
        Assert.Equal(1024, ChatTurnBuilder.OutputFloor(null, 65536));
        Assert.Equal(1024, ChatTurnBuilder.OutputFloor(32000, 65536));
        Assert.Equal(40, ChatTurnBuilder.OutputFloor(40, 65536));
        Assert.Equal(1024, ChatTurnBuilder.OutputFloor(null, 4096));
        Assert.Equal(512, ChatTurnBuilder.OutputFloor(null, 2048));
        // The agent window's headroom covers the floor at every context, so a prompt within it never meets the error.
        foreach (int ctx in new[] { 512, 2048, 4096, 8192, 32768, 40960, 65536, 131072 })
        {
            Assert.True(AgentWindow.For(ctx).Headroom >= ChatTurnBuilder.OutputFloor(null, ctx), $"context {ctx}");
        }
    }

    /// <summary>A prompt that leaves less than the floor: 400 on every API, streaming or not (the model is loaded, so
    /// the request is refused before its stream starts), with the counts in the message and nothing generated.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task APromptThatLeavesLessThanTheFloorIsRefusedOnEveryApi(bool stream)
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        string prompt = Words(Ctx - Floor + 50);

        JsonNode chat = await AssertError(await fx.Client.PostAsync("/v1/chat/completions", Json(OpenAiChat(prompt, stream: stream))),
            HttpStatusCode.BadRequest, "messages", "context_length_exceeded");
        Assert.Matches($@"^This model's maximum context length is {Ctx} tokens\. However, the prompt has \d+ tokens and at least {Floor} must be left " +
                       $@"for the reply, so the prompt may have at most {Ctx - Floor} tokens\.", (string)chat["message"]!);

        await AssertError(await fx.Client.PostAsync("/v1/completions", Json(new { prompt, stream })),
            HttpStatusCode.BadRequest, code: "context_length_exceeded");

        JsonNode responses = await AssertError(await fx.Client.PostAsync("/v1/responses", Json(Responses(prompt, stream: stream))),
            HttpStatusCode.BadRequest, "input", "context_length_exceeded");
        Assert.Contains($"at most {Ctx - Floor} tokens", (string)responses["message"]!);

        // Anthropic: the wording Claude Code compacts on, the maximum being the context less the floor.
        (HttpStatusCode status, JsonNode body) = await Send(fx.Client, "/v1/messages", Messages(prompt, 4096, stream));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("error", (string?)body["type"]);
        Assert.Equal("invalid_request_error", (string?)body["error"]!["type"]);
        string message = (string)body["error"]!["message"]!;
        Assert.Matches(ClaudeCodeExact, message);
        Match loose = ClaudeCodeLoose.Match(message);
        Assert.True(loose.Success);
        Assert.Equal(Ctx - Floor, int.Parse(loose.Groups[2].Value));

        // count_tokens counts the prompt the error reports.
        JsonNode counted = await PostOk(fx.Client, "/v1/messages/count_tokens", new
        {
            model = "x", thinking = new { type = "disabled" }, messages = new[] { new { role = "user", content = prompt } },
        });
        Assert.Equal((int)counted["input_tokens"]!, int.Parse(loose.Groups[1].Value));
        Assert.Empty(fx.Generator.Calls);
    }

    /// <summary>A client's own small token limit is its floor: a prompt that leaves room for it is answered.</summary>
    [Fact]
    public async Task ASmallTokenLimitIsItsOwnFloor()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        string prompt = Words(Ctx - Floor + 50);
        (HttpStatusCode status, JsonNode body) = await Send(fx.Client, "/v1/messages", Messages(prompt, 20));
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.Equal("end_turn", (string?)body["stop_reason"]);
        await PostOk(fx.Client, "/v1/chat/completions", OpenAiChat(prompt, maxTokens: 20));
    }

    /// <summary>OpenAI refuses a token limit beyond the room the prompt leaves, in its own words; a limit within it is
    /// answered.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task OpenAiRefusesATokenLimitBeyondTheRoomLeft(bool stream)
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        string prompt = Words(Ctx / 2);
        JsonNode error = await AssertError(await fx.Client.PostAsync("/v1/chat/completions", Json(OpenAiChat(prompt, maxTokens: Ctx, stream: stream))),
            HttpStatusCode.BadRequest, "messages", "context_length_exceeded");
        Assert.Matches($@"^This model's maximum context length is {Ctx} tokens\. However, you requested \d+ tokens \(\d+ in the messages, {Ctx} in the " +
                       @"completion\)\. Please reduce the length of the messages or completion\.$", (string)error["message"]!);
        await AssertError(await fx.Client.PostAsync("/v1/completions", Json(new { prompt, max_tokens = Ctx, stream })),
            HttpStatusCode.BadRequest, code: "context_length_exceeded");
        Assert.Empty(fx.Generator.Calls);
        await PostOk(fx.Client, "/v1/chat/completions", OpenAiChat(prompt, maxTokens: 100));
    }

    /// <summary>Anthropic accepts a prompt plus max_tokens beyond the window and stops with
    /// model_context_window_exceeded when the reply reaches its end (a smaller limit reached stays max_tokens);
    /// Responses ends incomplete; OpenAI without a limit ends with length. The log says the context is full.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AReplyThatFillsTheContextSaysSo(bool stream)
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => Words(3 * Ctx);
        string prompt = Words(Ctx / 2);

        if (stream)
        {
            List<SseEvent> events = await PostSse(fx.Client, "/v1/messages", Messages(prompt, Ctx, stream: true));
            Assert.Equal("model_context_window_exceeded", (string?)events.Single(e => e.Name == "message_delta").Data!["delta"]!["stop_reason"]);
            Assert.Equal("message_stop", events[^1].Name);
        }
        else
        {
            JsonNode reply = await PostOk(fx.Client, "/v1/messages", Messages(prompt, Ctx));
            Assert.Equal("model_context_window_exceeded", (string?)reply["stop_reason"]);
            JsonNode usage = reply["usage"]!;
            Assert.Equal(Ctx, (int)usage["input_tokens"]! + (int)usage["cache_read_input_tokens"]! + (int)usage["output_tokens"]!);
        }
        GenerateCall call = fx.Generator.Calls.Last();
        Assert.Equal(Ctx - call.Prompt.Count, call.Options.MaxTokens);

        // A limit within the room that is reached is the client's own: max_tokens.
        JsonNode limited = await PostOk(fx.Client, "/v1/messages", Messages(prompt, 50));
        Assert.Equal("max_tokens", (string?)limited["stop_reason"]);

        if (stream)
        {
            List<SseEvent> events = await PostSse(fx.Client, "/v1/responses", Responses(prompt, Ctx, stream: true));
            Assert.Equal("response.incomplete", events[^1].Name);
            Assert.Equal("max_output_tokens", (string?)events[^1].Data!["response"]!["incomplete_details"]!["reason"]);
        }
        else
        {
            JsonNode response = await PostOk(fx.Client, "/v1/responses", Responses(prompt, Ctx));
            Assert.Equal("incomplete", (string?)response["status"]);
            Assert.Equal("max_output_tokens", (string?)response["incomplete_details"]!["reason"]);
        }

        JsonNode chat = await PostOk(fx.Client, "/v1/chat/completions", OpenAiChat(prompt));
        Assert.Equal("length", (string?)chat["choices"]![0]!["finish_reason"]);
        await fx.LogLine(l => l.StartsWith("/v1/chat/completions:") && l.Contains($"finish length (the context is full: {Ctx} tokens)"));
    }

    /// <summary>The observer (the app's request log) learns that a length stop filled the context; one at the
    /// client's own limit is not marked.</summary>
    [Fact]
    public async Task TheObserverIsToldTheContextFilled()
    {
        var records = new ConcurrentQueue<RequestRecord>();
        var observer = new Observer(records);
        await using FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions { ModelAlias = "tiny", Observer = observer });
        fx.Generator.Reply = _ => Words(3 * Ctx);
        await PostOk(fx.Client, "/v1/chat/completions", OpenAiChat(Words(Ctx / 2)));
        await PostOk(fx.Client, "/v1/chat/completions", OpenAiChat(Words(Ctx / 2), maxTokens: 30));
        await observer.WaitAsync(2);
        RequestRecord[] done = [.. records];
        Assert.True(done[0].ContextFull);
        Assert.Equal(Ctx, done[0].ContextSize);
        Assert.Equal("length", done[0].FinishReason);
        Assert.False(done[1].ContextFull);
        Assert.Equal("length", done[1].FinishReason);
    }

    private sealed class Observer(ConcurrentQueue<RequestRecord> records) : IRequestObserver
    {
        private readonly SemaphoreSlim _finished = new(0);

        public void Started(RequestStart start) { }
        public void Progress(long id, RequestPhase phase, int promptTokens, int cachedTokens, int outputTokens) { }

        public void Finished(RequestRecord record)
        {
            records.Enqueue(record);
            _finished.Release();
        }

        public async Task WaitAsync(int count)
        {
            for (int i = 0; i < count; i++)
            {
                Assert.True(await _finished.WaitAsync(TimeSpan.FromSeconds(30)));
            }
        }
    }

    private static ContextOverflowException KvFailure() =>
        new("The KV cache cannot grow past 4096 tokens (4100 needed): no video memory is left for it (injected).");

    /// <summary>A KV cache that cannot grow before anything was generated: 503 kv_cache_exhausted on every API,
    /// logged as an error.</summary>
    [Fact]
    public async Task AKvCacheThatCannotGrowIsAnErrorOnEveryApi()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Fail = KvFailure();

        JsonNode chat = await AssertError(await fx.Client.PostAsync("/v1/chat/completions", Json(OpenAiChat("hi", 50))),
            HttpStatusCode.ServiceUnavailable, code: "kv_cache_exhausted");
        Assert.Equal("server_error", (string?)chat["type"]);
        Assert.Contains("cannot grow", (string)chat["message"]!);
        await AssertError(await fx.Client.PostAsync("/v1/completions", Json(new { prompt = "hi", max_tokens = 50 })),
            HttpStatusCode.ServiceUnavailable, code: "kv_cache_exhausted");
        await AssertError(await fx.Client.PostAsync("/v1/responses", Json(Responses("hi", 50))),
            HttpStatusCode.ServiceUnavailable, code: "kv_cache_exhausted");

        (HttpStatusCode status, JsonNode body) = await Send(fx.Client, "/v1/messages", Messages("hi", 50));
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Equal("overloaded_error", (string?)body["error"]!["type"]);
        Assert.Contains("cannot grow", (string)body["error"]!["message"]!);
        Assert.DoesNotMatch(ClaudeCodeLoose, (string)body["error"]!["message"]!);

        Assert.Contains(fx.Log, l => l.StartsWith("error: /v1/messages") && l.Contains("cannot grow"));
        fx.Generator.Fail = null;
        await PostOk(fx.Client, "/v1/chat/completions", OpenAiChat("hi", 50));
    }

    /// <summary>A KV cache that cannot grow part-way through a streamed reply: the partial output, then the API's
    /// error event, and no normal finish.</summary>
    [Fact]
    public async Task AKvCacheThatCannotGrowMidStreamEndsWithAnErrorEventNotAFinish()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "one two three four";
        fx.Generator.Fail = KvFailure();
        fx.Generator.FailAfter = 5;

        List<SseEvent> chat = await PostSse(fx.Client, "/v1/chat/completions", OpenAiChat("Count.", 50, stream: true));
        Assert.DoesNotContain(chat, e => e.Data is null); // no [DONE]
        Assert.All(chat.SkipLast(1), e => Assert.Null((string?)e.Data!["choices"]![0]!["finish_reason"]));
        Assert.Equal("one t", string.Concat(chat.SkipLast(1).Select(e => (string?)e.Data!["choices"]![0]!["delta"]!["content"])));
        Assert.Equal("kv_cache_exhausted", (string?)chat[^1].Data!["error"]!["code"]);

        List<SseEvent> messages = await PostSse(fx.Client, "/v1/messages", Messages("Count.", 50, stream: true));
        Assert.Contains(messages, e => e.Name == "content_block_delta");
        Assert.DoesNotContain(messages, e => e.Name is "message_delta" or "message_stop");
        Assert.Equal("error", messages[^1].Name);
        Assert.Equal("overloaded_error", (string?)messages[^1].Data!["error"]!["type"]);

        List<SseEvent> responses = await PostSse(fx.Client, "/v1/responses", Responses("Count.", 50, stream: true));
        Assert.Contains(responses, e => e.Name == "response.output_text.delta");
        Assert.DoesNotContain(responses, e => e.Name is "response.completed" or "response.incomplete");
        Assert.Equal("error", responses[^2].Name);
        Assert.Equal("response.failed", responses[^1].Name);
        Assert.Equal("kv_cache_exhausted", (string?)responses[^1].Data!["response"]!["error"]!["code"]);
        Assert.Contains(fx.Log, l => l.StartsWith("error: /v1/responses") && l.Contains("cannot grow"));
    }

    /// <summary>The session itself: a decode step whose KV growth fails ends the reply with an error (the engine no
    /// longer passes it off as a length stop), the partial output streamed first; the next request is served.</summary>
    [Fact]
    public async Task ASessionWhoseKvCacheCannotGrowFailsTheReply()
    {
        using Engine engine = TinyModel.LoadQwen3();
        using var source = new LoadedEngineSource(engine);
        var log = new ConcurrentQueue<string>();
        await using var server = new DirectLlmServer(source, new DirectLlmServerOptions { Log = log.Enqueue });
        await using WebApplication app = server.Build(b => b.WebHost.UseTestServer());
        await app.StartAsync();
        HttpClient client = app.GetTestClient();
        Session session = source.Current!.Session;
        // Fails at the first decode step that grows the cache past the prompt and the first token.
        session.FailKvGrowthAtForTest = 1;
        var body = new Dictionary<string, object?>(OpenAiChat("hi", 50))
        {
            ["temperature"] = 0,
        };

        JsonNode error = await AssertError(await client.PostAsync("/v1/chat/completions", Json(body)), HttpStatusCode.ServiceUnavailable,
            code: "kv_cache_exhausted");
        Assert.Matches(@"^The reply stopped after 1 tokens, with the conversation at \d+ of 2048 tokens: The KV cache cannot grow", (string)error["message"]!);

        List<SseEvent> events = await PostSse(client, "/v1/messages", Messages("hi", 50, stream: true));
        Assert.Equal("error", events[^1].Name);
        Assert.DoesNotContain(events, e => e.Name is "message_delta" or "message_stop");

        session.FailKvGrowthAtForTest = null;
        await PostOk(client, "/v1/chat/completions", body);
    }

    [Fact]
    public async Task HealthReportsTheContextAndTheAgentWindow()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        JsonNode context = (await Health(fx.Client))["context"]!;
        AgentWindow w = AgentWindow.For(Ctx);
        Assert.Equal(Ctx, (int)context["size"]!);
        Assert.Equal(w.Advertised, (int)context["advertised"]!);
        Assert.Equal(w.Headroom, (int)context["headroom"]!);
        Assert.Equal(w.Output, (int)context["output"]!);
        Assert.Equal(w.Input, (int)context["input"]!);
        Assert.Equal(Floor, (int)context["output_floor"]!);
        Assert.Equal("f16", (string?)context["kv"]);
        Assert.False((bool)context["planned"]!);
    }

    /// <summary>EngineHost: no context before a load or a plan, the loaded one with its goal, and after an unload the
    /// last one marked planned (the model loads with it again).</summary>
    [Fact]
    public async Task HealthContextFollowsTheHost()
    {
        await using var host = new EngineHost(new EngineHostOptions { Load = (_, _, _) => TinyModel.LoadQwen3(), Calibrate = (_, _, _) => false });
        await host.UseAsync(TinyModel.Qwen3.File.Path);
        await using FakeServer fx = await FakeServer.StartAsync(host);
        Assert.Null((await Health(fx.Client))["context"]);

        await host.LoadAsync();
        JsonNode loaded = (await Health(fx.Client))["context"]!;
        Assert.Equal(Ctx, (int)loaded["size"]!);
        Assert.Equal("auto", (string?)loaded["goal"]);
        Assert.False((bool)loaded["planned"]!);
        Assert.Equal($"Context {Ctx} (auto); agents: window {AgentWindow.For(Ctx).Advertised}, output {AgentWindow.For(Ctx).Output}", host.Context!.Line());

        await host.UnloadAsync();
        JsonNode planned = (await Health(fx.Client))["context"]!;
        Assert.Equal(Ctx, (int)planned["size"]!);
        Assert.True((bool)planned["planned"]!);
        Assert.StartsWith($"Context {Ctx} (planned, auto)", host.Context!.Line());
    }

    /// <summary>The KV type of the loaded model; and a context planned for one type is not shown once the options ask
    /// for the other.</summary>
    [Fact]
    public async Task HealthNamesTheKvTypeAndForgetsAPlanForAnother()
    {
        EngineOptions options = new() { Context = Ctx, Device = ComputeDevice.Cpu };
        await using var host = new EngineHost(new EngineHostOptions
        {
            Load = (_, _, _) => TinyModel.LoadQwen3HeadDim64(KvType.Q8), Calibrate = (_, _, _) => false,
        });
        host.OptionsFor = _ => options;
        string path = TinyModel.Qwen3HeadDim64.File.Path;
        await host.UseAsync(path);
        await using FakeServer fx = await FakeServer.StartAsync(host);
        await host.PlanAsync(path);
        Assert.Equal("f16", (string?)(await Health(fx.Client))["context"]!["kv"]);

        options = options with { KvType = KvType.Q8 };
        Assert.Null((await Health(fx.Client))["context"]);
        await host.PlanAsync(path);
        JsonNode planned = (await Health(fx.Client))["context"]!;
        Assert.Equal(("q8", true), ((string?)planned["kv"], (bool)planned["planned"]!));

        await host.LoadAsync();
        JsonNode loaded = (await Health(fx.Client))["context"]!;
        Assert.Equal(("q8", false), ((string?)loaded["kv"], (bool)loaded["planned"]!));
    }

    /// <summary>A stream whose request could not be read once it had started (here: refused after a lazy load) ends
    /// with the Responses failure events, not a bare OpenAI error chunk.</summary>
    [Fact]
    public async Task AResponsesStreamRefusedAfterItStartedEndsWithResponseFailed()
    {
        await using var host = new EngineHost(new EngineHostOptions { Load = (_, _, _) => TinyModel.LoadQwen3(), Calibrate = (_, _, _) => false });
        await host.UseAsync(TinyModel.Qwen3.File.Path);
        await using FakeServer fx = await FakeServer.StartAsync(host);
        List<SseEvent> events = await PostSse(fx.Client, "/v1/responses", Responses(Words(Ctx), stream: true));
        Assert.Equal("error", events[^2].Name);
        Assert.Equal("context_length_exceeded", (string?)events[^2].Data!["code"]);
        Assert.Equal("response.failed", events[^1].Name);
        Assert.Equal("context_length_exceeded", (string?)events[^1].Data!["response"]!["error"]!["code"]);
    }
}
