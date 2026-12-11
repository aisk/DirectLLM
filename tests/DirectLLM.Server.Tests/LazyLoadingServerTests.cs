using System.Net;
using System.Text.Json.Nodes;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>Loading on demand (<see cref="LazyEngineSource"/>): /health and /v1/models answer without loading, the
/// first request that needs the model loads it once, and no model or a failed load is a 503 with its code. The
/// loader is a fake except in the last test.</summary>
public class LazyLoadingServerTests
{
    private static readonly object Chat = new
    {
        messages = new[] { new { role = "user", content = "What is the capital of France? One word." } },
        max_tokens = 10, temperature = 0, enable_thinking = false,
    };

    private static async Task<T> WithServer<T>(IEngineSource source, Func<HttpClient, Task<T>> run)
    {
        var server = new DirectLlmServer(source, new DirectLlmServerOptions { Log = null, ModelAlias = null });
        WebApplication app = server.Build(b => b.WebHost.UseTestServer());
        await app.StartAsync();
        try
        {
            return await run(app.GetTestClient());
        }
        finally
        {
            await app.DisposeAsync();
            await server.DisposeAsync();
        }
    }

    [Fact]
    public async Task HealthAndModelsNeverLoad()
    {
        int loads = 0;
        using var source = new LazyEngineSource("my-model", _ =>
        {
            loads++;
            throw new InvalidOperationException("must not load");
        });
        await WithServer(source, async client =>
        {
            for (int i = 0; i < 3; i++)
            {
                JsonNode health = JsonNode.Parse(await client.GetStringAsync("/health"))!;
                Assert.Equal("unloaded", (string?)health["status"]);
                Assert.Equal("my-model", (string?)health["model"]);
                Assert.Null(health["memory"]);
                Assert.Null(health["device"]);
                JsonNode models = JsonNode.Parse(await client.GetStringAsync("/v1/models"))!;
                Assert.Equal("my-model", (string?)models["data"]![0]!["id"]);
                Assert.Null(models["data"]![0]!["meta"]);
            }
            return 0;
        });
        Assert.Equal(0, loads);
        Assert.Equal(EngineState.Unloaded, source.State);
    }

    [Fact]
    public async Task NoModelIs503NoModel()
    {
        using var source = new LazyEngineSource(null, null);
        await WithServer(source, async client =>
        {
            JsonNode health = JsonNode.Parse(await client.GetStringAsync("/health"))!;
            Assert.Equal("no_model", (string?)health["status"]);
            JsonNode models = JsonNode.Parse(await client.GetStringAsync("/v1/models"))!;
            Assert.Empty(models["data"]!.AsArray());
            foreach (string path in new[] { "/v1/chat/completions", "/v1/responses", "/v1/tokenize" })
            {
                object body = path == "/v1/responses" ? new { input = "hi" } : path == "/v1/tokenize" ? new { content = "hi" } : Chat;
                (HttpStatusCode status, JsonNode error) = await Post(client, path, body);
                Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
                Assert.Equal("no_model", (string?)error["error"]!["code"]);
            }
            (HttpStatusCode s2, JsonNode anthropic) = await Post(client, "/v1/messages",
                new { max_tokens = 5, messages = new[] { new { role = "user", content = "hi" } } });
            Assert.Equal(HttpStatusCode.ServiceUnavailable, s2);
            Assert.Equal("overloaded_error", (string?)anthropic["error"]!["type"]);
            return 0;
        });
    }

    [Fact]
    public async Task FailedLoadIs503AndIsRetried()
    {
        int loads = 0;
        using var source = new LazyEngineSource("broken", _ =>
        {
            Interlocked.Increment(ref loads);
            throw new IOException("the disk is on fire");
        });
        await WithServer(source, async client =>
        {
            (HttpStatusCode status, JsonNode error) = await Post(client, "/v1/chat/completions", Chat);
            Assert.Equal(HttpStatusCode.ServiceUnavailable, status);
            Assert.Equal("model_load_failed", (string?)error["error"]!["code"]);
            Assert.Contains("the disk is on fire", (string?)error["error"]!["message"]);
            JsonNode health = JsonNode.Parse(await client.GetStringAsync("/health"))!;
            Assert.Equal("failed", (string?)health["status"]);
            Assert.Contains("the disk is on fire", (string?)health["error"]);

            // Streaming: the headers went out while loading, so the failure is an error event.
            var stream = new Dictionary<string, object?>
            {
                ["messages"] = new[] { new { role = "user", content = "hi" } }, ["max_tokens"] = 5, ["stream"] = true,
            };
            List<SseEvent> events = await PostSse(client, "/v1/chat/completions", stream);
            Assert.Equal("model_load_failed", (string?)events.Single().Data!["error"]!["code"]);
            return 0;
        });
        Assert.Equal(2, loads);
    }

    /// <summary>A real model behind the lazy source: nothing loads until the first generation, concurrent first
    /// requests share one load, and then the server runs as usual.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public async Task FirstRequestLoadsOnce()
    {
        string path = TestModels.Require(TestModels.Qwen3_06B);
        int loads = 0;
        using var source = new LazyEngineSource(Gguf.GgufFile.ModelName(path), _ =>
        {
            Interlocked.Increment(ref loads);
            return Engine.Load(path, new EngineOptions
            {
                Context = 2048, Device = GpuGate.Available ? ComputeDevice.Gpu : ComputeDevice.Cpu, Log = _ => { },
            });
        });
        await WithServer(source, async client =>
        {
            Assert.Equal("unloaded", (string?)JsonNode.Parse(await client.GetStringAsync("/health"))!["status"]);
            var stream = new Dictionary<string, object?>
            {
                ["messages"] = new[] { new { role = "user", content = "What is the capital of France? One word." } },
                ["max_tokens"] = 10, ["temperature"] = 0, ["enable_thinking"] = false, ["stream"] = true,
            };
            Task<List<SseEvent>> streamed = PostSse(client, "/v1/chat/completions", stream);
            Task<JsonNode> whole = PostOk(client, "/v1/chat/completions", Chat);
            List<SseEvent> events = await streamed;
            JsonNode r = await whole;
            Assert.Null(events[^1].Data); // [DONE]
            Assert.Contains("Paris", string.Concat(events.SkipLast(1).Select(e => (string?)e.Data!["choices"]?[0]?["delta"]?["content"])));
            Assert.Contains("Paris", (string?)r["choices"]![0]!["message"]!["content"]);
            JsonNode health = JsonNode.Parse(await client.GetStringAsync("/health"))!;
            Assert.Equal("ok", (string?)health["status"]);
            Assert.Equal(2048, (int)JsonNode.Parse(await client.GetStringAsync("/v1/models"))!["data"]![0]!["meta"]!["n_ctx"]!);
            return 0;
        });
        Assert.Equal(1, loads);
    }
}
