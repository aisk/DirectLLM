using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>One engine (Qwen3 0.6B) and one in-memory server shared by the end-to-end tests. Skips when the model is absent.</summary>
public sealed class ServerFixture : IAsyncLifetime
{
    public static string ModelPath => TestModels.Qwen3_06B;

    public Engine? Engine { get; private set; }
    public DirectLlmServer? Server { get; private set; }
    public WebApplication? App { get; private set; }
    public HttpClient? Client { get; private set; }

    public async Task InitializeAsync()
    {
        if (!File.Exists(ModelPath))
        {
            return;
        }
        // The GPU when there is one, like the other GPU tests (Auto could pick the CPU when another process holds
        // the VRAM); DLLM_NO_GPU=1 keeps the engine on the CPU.
        Engine = Engine.Load(ModelPath, new EngineOptions
        {
            Context = 2048,
            Device = GpuGate.Available ? ComputeDevice.Gpu : ComputeDevice.Cpu,
            Log = _ => { },
        });
        Server = new DirectLlmServer(Engine, new DirectLlmServerOptions { ModelAlias = "qwen3-test", Log = null });
        App = Server.Build(b => b.WebHost.UseTestServer());
        await App.StartAsync();
        Client = App.GetTestClient();
    }

    /// <summary>The client; skips (or fails, with DLLM_REQUIRE) when the model is absent.</summary>
    public HttpClient RequireClient()
    {
        TestModels.Require(ModelPath);
        return Client!;
    }

    public async Task DisposeAsync()
    {
        if (App != null)
        {
            await App.DisposeAsync();
        }
        if (Server != null)
        {
            await Server.DisposeAsync();
        }
        Engine?.Dispose();
    }
}

[CollectionDefinition("server")]
public class ServerCollection : ICollectionFixture<ServerFixture>;

/// <summary>Each API end to end on a real model (Qwen3 0.6B, greedy): the prompt rendering, generation and reply
/// parsing together. The protocol details are tested on the tiny model with scripted replies.</summary>
[Collection("server")]
[Trait("Category", "Model")]
public class EndToEndTests(ServerFixture fx)
{
    private const string Question = "What is the capital of France? Answer in one word.";

    [SkippableFact]
    public async Task ChatCompletions()
    {
        HttpClient client = fx.RequireClient();
        var body = new Dictionary<string, object?>
        {
            ["messages"] = new[] { new { role = "user", content = Question } },
            ["temperature"] = 0, ["max_tokens"] = 300, ["enable_thinking"] = true, ["cache_prompt"] = false,
        };
        JsonNode r = await PostOk(client, "/v1/chat/completions", body);
        JsonNode message = r["choices"]![0]!["message"]!;
        Assert.Equal("stop", (string?)r["choices"]![0]!["finish_reason"]);
        Assert.Contains("Paris", (string?)message["content"]);
        Assert.False(string.IsNullOrWhiteSpace((string?)message["reasoning_content"]));
        Assert.DoesNotContain("think>", (string?)message["content"]);

        // Streamed, the same greedy reply.
        body["stream"] = true;
        List<SseEvent> events = await PostSse(client, "/v1/chat/completions", body);
        Assert.Null(events[^1].Data);
        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        foreach (SseEvent e in events.SkipLast(1))
        {
            content.Append((string?)e.Data!["choices"]![0]!["delta"]!["content"]);
            reasoning.Append((string?)e.Data!["choices"]![0]!["delta"]!["reasoning_content"]);
        }
        Assert.Equal((string?)message["content"], content.ToString());
        Assert.Equal((string?)message["reasoning_content"], reasoning.ToString());
    }

    [SkippableFact]
    public async Task TextCompletions()
    {
        JsonNode r = await PostOk(fx.RequireClient(), "/v1/completions", new { prompt = "The capital of France is", temperature = 0, max_tokens = 8 });
        Assert.Contains("Paris", (string?)r["choices"]![0]!["text"]);
    }

    [SkippableFact]
    public async Task Responses()
    {
        JsonNode r = await PostOk(fx.RequireClient(), "/v1/responses", new
        {
            input = Question, reasoning = new { effort = "none" }, temperature = 0, max_output_tokens = 20,
        });
        Assert.Equal("completed", (string?)r["status"]);
        Assert.Contains("Paris", r["output"]!.ToJsonString());
    }

    [SkippableFact]
    public async Task Messages()
    {
        JsonNode r = await PostOk(fx.RequireClient(), "/v1/messages", new
        {
            max_tokens = 20, temperature = 0, thinking = new { type = "disabled" },
            messages = new[] { new { role = "user", content = Question } },
        });
        Assert.Equal("end_turn", (string?)r["stop_reason"]);
        Assert.Contains("Paris", r["content"]!.ToJsonString());
    }

    /// <summary>GPU device loss during a request: that request gets a 503 (device_lost) or, once streaming, an SSE
    /// error event; the server rebuilds the device and the next requests succeed (re-prefilling the prompt).</summary>
    [SkippableFact]
    [Trait("Category", "Gpu")]
    public async Task DeviceLossGives503AndTheServerRecovers()
    {
        HttpClient client = fx.RequireClient();
        Engine engine = fx.Engine!;
        Skip.If(engine.Backend != ComputeDevice.Gpu, "the engine runs on the CPU");
        DirectLlmServer server = fx.Server!;
        object Body(bool stream) => new
        {
            messages = new[] { new { role = "user", content = Question } }, temperature = 0, max_tokens = 4, enable_thinking = false, stream,
        };
        await PostOk(client, "/v1/chat/completions", Body(false));

        // Non-streaming.
        Assert.True(engine.SimulateDeviceLoss());
        await AssertError(await client.PostAsync("/v1/chat/completions", Json(Body(false))), HttpStatusCode.ServiceUnavailable, code: "device_lost");
        await server.LastRecovery.WaitAsync(TimeSpan.FromSeconds(120));
        Assert.False(engine.IsDeviceLost);
        Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        Assert.Equal("ok", (string?)(await Health(client))["status"]);
        Assert.Contains("Paris", (string?)(await PostOk(client, "/v1/chat/completions", Body(false)))["choices"]![0]!["message"]!["content"]);

        // Streaming: headers are already out, so the error is an SSE event.
        Assert.True(engine.SimulateDeviceLoss());
        List<SseEvent> events = await PostSse(client, "/v1/chat/completions", Body(true));
        Assert.Equal("device_lost", (string?)events[^1].Data!["error"]!["code"]);
        await server.LastRecovery.WaitAsync(TimeSpan.FromSeconds(120));
        await PostOk(client, "/v1/chat/completions", Body(false));
        Assert.Equal(2, engine.Recoveries);
    }
}
