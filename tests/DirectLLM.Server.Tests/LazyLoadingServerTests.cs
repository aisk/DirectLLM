using System.Net;
using System.Text.Json.Nodes;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Server.Tests.Fakes;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>Loading on demand (<see cref="EngineHost"/>, as <c>dllm serve --load-on-demand</c> and the app's server use
/// it): /health and /v1/models answer without loading and report each state (unloaded, loading, ready, failed, no
/// model), the first request that needs the model loads it once, and no model or a failed load is a 503 with its code.
/// The loaders are fakes, or load the tiny model behind a gate.</summary>
public class LazyLoadingServerTests
{
    /// <summary>A host whose model in use is <paramref name="model"/> (null: none), loaded by <paramref name="load"/>
    /// with the host's cancellation token, without calibrating.</summary>
    private static async Task<EngineHost> Host(string? model, Func<CancellationToken, Engine> load)
    {
        var host = new EngineHost(new EngineHostOptions { Load = (_, _, ct) => load(ct), Calibrate = (_, _, _) => false });
        await host.UseAsync(model is null ? null : Path.Combine(Path.GetTempPath(), model + ".gguf"));
        return host;
    }

    private static readonly object Chat = new
    {
        messages = new[] { new { role = "user", content = "What is the capital of France? One word." } },
        max_tokens = 10, temperature = 0, enable_thinking = false,
    };

    private static readonly Dictionary<string, object?> StreamChat = new()
    {
        ["messages"] = new[] { new { role = "user", content = "What is the capital of France? One word." } },
        ["max_tokens"] = 10, ["temperature"] = 0, ["enable_thinking"] = false, ["stream"] = true,
    };

    private static CancellationTokenSource Guard() => new(TimeSpan.FromSeconds(60));

    [Fact]
    public async Task HealthAndModelsNeverLoad()
    {
        int loads = 0;
        await using EngineHost source = await Host("my-model", _ =>
        {
            loads++;
            throw new InvalidOperationException("must not load");
        });
        await using FakeServer fx = await FakeServer.StartAsync(source);
        for (int i = 0; i < 3; i++)
        {
            JsonNode health = await Health(fx.Client);
            Assert.Equal("unloaded", (string?)health["status"]);
            Assert.Equal("my-model", (string?)health["model"]);
            Assert.Null(health["memory"]);
            Assert.Null(health["device"]);
            Assert.True(health.AsObject().ContainsKey("kv_first"));
            Assert.Null(health["kv_first"]);
            JsonNode models = JsonNode.Parse(await fx.Client.GetStringAsync("/v1/models"))!;
            Assert.Equal("my-model", (string?)models["data"]![0]!["id"]);
            Assert.Null(models["data"]![0]!["meta"]);
        }
        Assert.Equal(0, loads);
        Assert.Equal(EngineState.Unloaded, ((IEngineSource)source).State);
    }

    [Fact]
    public async Task NoModelIs503NoModel()
    {
        await using EngineHost source = await Host(null, _ => throw new InvalidOperationException("must not load"));
        await using FakeServer fx = await FakeServer.StartAsync(source);
        JsonNode health = await Health(fx.Client);
        Assert.Equal("no_model", (string?)health["status"]);
        Assert.Null(health["model"]);
        JsonNode models = JsonNode.Parse(await fx.Client.GetStringAsync("/v1/models"))!;
        Assert.Empty(models["data"]!.AsArray());
        foreach (string path in new[] { "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/tokenize", "/v1/detokenize" })
        {
            object body = path switch
            {
                "/v1/responses" => new { input = "hi" },
                "/v1/tokenize" => new { content = "hi" },
                "/v1/detokenize" => new { tokens = new[] { 1 } },
                "/v1/completions" => new { prompt = "hi" },
                _ => Chat,
            };
            (HttpStatusCode status, JsonNode error) = await Post(fx.Client, path, body);
            Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
            Assert.Equal("no_model", (string?)error["error"]!["code"]);
        }
        // Streaming too: no headers go out for a request that cannot run.
        (HttpStatusCode s1, JsonNode e1) = await Post(fx.Client, "/v1/chat/completions", StreamChat);
        Assert.Equal(HttpStatusCode.ServiceUnavailable, s1);
        Assert.Equal("no_model", (string?)e1["error"]!["code"]);
        (HttpStatusCode s2, JsonNode anthropic) = await Post(fx.Client, "/v1/messages",
            new { max_tokens = 5, messages = new[] { new { role = "user", content = "hi" } } });
        Assert.Equal(HttpStatusCode.ServiceUnavailable, s2);
        Assert.Equal("error", (string?)anthropic["type"]);
        Assert.Equal("overloaded_error", (string?)anthropic["error"]!["type"]);
        Assert.Empty(fx.Generator.Calls);
    }

    [Fact]
    public async Task FailedLoadIs503AndIsRetried()
    {
        int loads = 0;
        await using EngineHost source = await Host("broken", _ =>
        {
            if (Interlocked.Increment(ref loads) < 4)
            {
                throw new IOException("the disk is on fire");
            }
            return TinyModel.LoadQwen3();
        });
        await using FakeServer fx = await FakeServer.StartAsync(source);
        (HttpStatusCode status, JsonNode error) = await Post(fx.Client, "/v1/chat/completions", Chat);
        Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
        Assert.Equal("model_load_failed", (string?)error["error"]!["code"]);
        Assert.Contains("the disk is on fire", (string?)error["error"]!["message"]);
        JsonNode health = await Health(fx.Client);
        Assert.Equal("failed", (string?)health["status"]);
        Assert.Contains("the disk is on fire", (string?)health["error"]);

        // Streaming: the headers went out while loading, so the failure is an error event.
        List<SseEvent> events = await PostSse(fx.Client, "/v1/chat/completions", StreamChat);
        Assert.Equal("model_load_failed", (string?)events.Single().Data!["error"]!["code"]);
        // An Anthropic stream gets Anthropic's error event.
        var messages = new Dictionary<string, object?> { ["max_tokens"] = 10, ["messages"] = new[] { new { role = "user", content = "hi" } } };
        events = await PostSse(fx.Client, "/v1/messages", new Dictionary<string, object?>(messages) { ["stream"] = true });
        SseEvent failed = events.Single();
        Assert.Equal("error", failed.Name);
        Assert.Equal("overloaded_error", (string?)failed.Data!["error"]!["type"]);

        // The fourth load succeeds: the model is ready and the failure is gone.
        fx.Generator.Reply = _ => "Paris.";
        JsonNode anthropic = await PostOk(fx.Client, "/v1/messages", messages);
        Assert.Equal("Paris.", (string?)anthropic["content"]![0]!["text"]);
        health = await Health(fx.Client);
        Assert.Equal("ok", (string?)health["status"]);
        Assert.Null(health["error"]);
        Assert.Equal(4, loads);
        Assert.Equal(1, source.Loads);
    }

    /// <summary>The tiny model behind a lazy source whose load waits at a gate: while loading, /health says so and a
    /// streaming request gets its headers and keep-alives; concurrent first requests share the one load, a request
    /// that gives up does not cancel it, and then the server runs as usual.</summary>
    [Fact]
    public async Task FirstRequestsShareOneLoad()
    {
        using CancellationTokenSource guard = Guard();
        int loads = 0;
        var loading = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var gate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        await using EngineHost source = await Host("tiny-qwen3", ct =>
        {
            Interlocked.Increment(ref loads);
            loading.SetResult();
            gate.Task.Wait(ct);
            return TinyModel.LoadQwen3();
        });
        await using FakeServer fx = await FakeServer.StartAsync(source, new DirectLlmServerOptions { KeepAliveInterval = TimeSpan.FromMilliseconds(5) });
        fx.Generator.Reply = _ => "Paris.";
        Assert.Equal("unloaded", (string?)(await Health(fx.Client))["status"]);

        var (res, reader) = await StartStream(fx.Client, "/v1/chat/completions", StreamChat, guard.Token);
        await loading.Task.WaitAsync(guard.Token);
        JsonNode health = await Health(fx.Client);
        Assert.Equal("loading", (string?)health["status"]);
        Assert.Null(health["device"]);
        Assert.Equal(": keep-alive", await NextLine(reader, l => l.Length > 0, guard.Token));

        // A second request queues behind the loading one; a third gives up while waiting, which leaves the load be.
        Task<JsonNode> whole = PostOk(fx.Client, "/v1/chat/completions", Chat);
        using (var impatient = CancellationTokenSource.CreateLinkedTokenSource(guard.Token))
        {
            var (resGone, _) = await StartStream(fx.Client, "/v1/chat/completions", StreamChat, impatient.Token);
            impatient.Cancel();
            resGone.Dispose();
            await fx.LogLine(l => l.Contains("cancelled by the client")).WaitAsync(guard.Token);
        }
        Assert.Equal(EngineState.Loading, ((IEngineSource)source).State);

        gate.SetResult();
        string content = "";
        while (await reader.ReadLineAsync(guard.Token) is string line)
        {
            if (line.StartsWith("data: {"))
            {
                content += (string?)JsonNode.Parse(line[6..])!["choices"]?[0]?["delta"]?["content"];
            }
        }
        res.Dispose();
        Assert.Equal("Paris.", content);
        Assert.Equal("Paris.", (string?)(await whole.WaitAsync(guard.Token))["choices"]![0]!["message"]!["content"]);
        health = await Health(fx.Client);
        Assert.Equal("ok", (string?)health["status"]);
        Assert.StartsWith("cpu", (string?)health["device"]);
        Assert.True((bool?)health["kv_first"]);
        Assert.Equal(TinyModel.Context, (int)JsonNode.Parse(await fx.Client.GetStringAsync("/v1/models"))!["data"]![0]!["meta"]!["n_ctx"]!);
        Assert.Equal(1, loads);
        Assert.Equal(2, fx.Generator.Calls.Count);
    }
}
