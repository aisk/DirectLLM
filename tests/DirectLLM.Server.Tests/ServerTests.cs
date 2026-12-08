using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;

namespace DirectLLM.Server.Tests;

/// <summary>One engine (Qwen3 0.6B) and one in-memory server shared by the end-to-end tests. Skips when the model is absent.</summary>
public sealed class ServerFixture : IAsyncLifetime
{
    public static string ModelPath => Path.Combine(Environment.GetEnvironmentVariable("DLLM_MODELS_DIR") ?? @"d:\downloads", "Qwen3-0.6B-Q8_0.gguf");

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
        Engine = Engine.Load(ModelPath, new EngineOptions { ContextSize = 2048, Log = _ => { } });
        (Server, App, Client) = await StartAsync(new DirectLlmServerOptions { ModelAlias = "qwen3-test", Log = null });
    }

    public async Task<(DirectLlmServer, WebApplication, HttpClient)> StartAsync(DirectLlmServerOptions options)
    {
        var server = new DirectLlmServer(Engine!, options);
        WebApplication app = server.Build(b => b.WebHost.UseTestServer());
        await app.StartAsync();
        return (server, app, app.GetTestClient());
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

[Collection("server")]
public class ServerTests(ServerFixture fx)
{
    private HttpClient Client
    {
        get
        {
            Skip.If(fx.Client == null, $"{ServerFixture.ModelPath} not found");
            return fx.Client!;
        }
    }

    private static StringContent Json(object body) => new(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json");

    private async Task<JsonNode> PostOk(string path, object body)
    {
        using HttpResponseMessage res = await Client.PostAsync(path, Json(body));
        string text = await res.Content.ReadAsStringAsync();
        Assert.True(res.IsSuccessStatusCode, text);
        return JsonNode.Parse(text)!;
    }

    /// <summary>Reads an SSE stream; returns the JSON payloads and whether [DONE] arrived.</summary>
    private static async Task<(List<JsonNode> Chunks, bool Done)> ReadSse(HttpResponseMessage res)
    {
        Assert.Equal("text/event-stream", res.Content.Headers.ContentType?.MediaType);
        var chunks = new List<JsonNode>();
        using var reader = new StreamReader(await res.Content.ReadAsStreamAsync());
        while (await reader.ReadLineAsync() is string line)
        {
            if (!line.StartsWith("data: "))
            {
                Assert.Equal("", line);
                continue;
            }
            string data = line["data: ".Length..];
            if (data == "[DONE]")
            {
                Assert.Null(await reader.ReadLineAsync() is string l && l.Length > 0 ? l : null);
                return (chunks, true);
            }
            chunks.Add(JsonNode.Parse(data)!);
        }
        return (chunks, false);
    }

    private static object Chat(string user, bool think, int maxTokens, bool stream = false, object? stop = null) => new Dictionary<string, object?>
    {
        ["model"] = "anything",
        ["messages"] = new[] { new { role = "system", content = "You are a helpful assistant." }, new { role = "user", content = user } },
        ["temperature"] = 0,
        ["max_tokens"] = maxTokens,
        ["enable_thinking"] = think,
        ["stream"] = stream,
        ["stream_options"] = new { include_usage = true },
        ["stop"] = stop,
        ["cache_prompt"] = false,
    };

    [SkippableFact]
    public async Task HealthAndModels()
    {
        JsonNode health = JsonNode.Parse(await Client.GetStringAsync("/health"))!;
        Assert.Equal("ok", (string?)health["status"]);
        JsonNode models = JsonNode.Parse(await Client.GetStringAsync("/v1/models"))!;
        Assert.Equal("list", (string?)models["object"]);
        Assert.Equal("qwen3-test", (string?)models["data"]![0]!["id"]);
        Assert.Equal(2048, (int)models["data"]![0]!["meta"]!["n_ctx"]!);
    }

    [SkippableFact]
    public async Task NonStreamingChatGreedy()
    {
        JsonNode r = await PostOk("/v1/chat/completions", Chat("What is the capital of France? Answer in one word.", think: false, maxTokens: 20));
        Assert.Equal("chat.completion", (string?)r["object"]);
        Assert.Equal("qwen3-test", (string?)r["model"]);
        JsonNode choice = r["choices"]![0]!;
        Assert.Equal("assistant", (string?)choice["message"]!["role"]);
        string content = (string)choice["message"]!["content"]!;
        Assert.Contains("Paris", content);
        Assert.Null(choice["message"]!["reasoning_content"]);
        Assert.Equal("stop", (string?)choice["finish_reason"]);
        JsonNode usage = r["usage"]!;
        Assert.True((int)usage["prompt_tokens"]! > 10);
        Assert.Equal((int)usage["prompt_tokens"]! + (int)usage["completion_tokens"]!, (int)usage["total_tokens"]!);
        Assert.True((double)r["timings"]!["predicted_per_second"]! > 0);
    }

    [SkippableFact]
    public async Task StreamingAssemblesTheSameTextAsNonStreaming()
    {
        object body = Chat("What is 12 * 3?", think: true, maxTokens: 120);
        JsonNode full = await PostOk("/v1/chat/completions", body);
        string content = (string?)full["choices"]![0]!["message"]!["content"] ?? "";
        string reasoning = (string?)full["choices"]![0]!["message"]!["reasoning_content"] ?? "";
        Assert.NotEmpty(reasoning);
        Assert.DoesNotContain("<think>", reasoning + content);
        Assert.DoesNotContain("</think>", reasoning + content);

        var streamBody = (Dictionary<string, object?>)Chat("What is 12 * 3?", think: true, maxTokens: 120, stream: true);
        using var req = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions") { Content = Json(streamBody) };
        using HttpResponseMessage res = await Client.SendAsync(req, HttpCompletionOption.ResponseHeadersRead);
        var (chunks, done) = await ReadSse(res);
        Assert.True(done);
        Assert.Equal("assistant", (string?)chunks[0]["choices"]![0]!["delta"]!["role"]);
        var sc = new StringBuilder();
        var sr = new StringBuilder();
        string? finish = null;
        foreach (JsonNode c in chunks)
        {
            Assert.Equal("chat.completion.chunk", (string?)c["object"]);
            JsonArray choices = c["choices"]!.AsArray();
            if (choices.Count == 0)
            {
                continue;
            }
            JsonNode delta = choices[0]!["delta"]!;
            sc.Append((string?)delta["content"]);
            sr.Append((string?)delta["reasoning_content"]);
            finish ??= (string?)choices[0]!["finish_reason"];
        }
        Assert.Equal(reasoning, sr.ToString());
        Assert.Equal(content, sc.ToString());
        Assert.Equal((string?)full["choices"]![0]!["finish_reason"], finish);
        // include_usage: the last chunk has empty choices and the usage.
        JsonNode last = chunks[^1];
        Assert.Empty(last["choices"]!.AsArray());
        Assert.Equal((int)full["usage"]!["completion_tokens"]!, (int)last["usage"]!["completion_tokens"]!);
    }

    [SkippableFact]
    public async Task KvPrefixIsReusedAcrossTurns()
    {
        var messages = new List<object> { new { role = "user", content = "Name a color." } };
        var body = new Dictionary<string, object?> { ["messages"] = messages, ["temperature"] = 0, ["max_tokens"] = 16, ["enable_thinking"] = false };
        JsonNode first = await PostOk("/v1/chat/completions", body);
        messages.Add(new { role = "assistant", content = (string)first["choices"]![0]!["message"]!["content"]! });
        messages.Add(new { role = "user", content = "Name another one." });
        JsonNode second = await PostOk("/v1/chat/completions", body);
        int cached = (int)second["usage"]!["prompt_tokens_details"]!["cached_tokens"]!;
        Assert.True(cached >= 10, $"cached {cached}");
        Assert.Equal(cached, (int)second["timings"]!["cache_n"]!);
    }

    [SkippableFact]
    public async Task StopStringsEndGenerationAndAreNotEmitted()
    {
        object body = Chat("Count from 1 to 10, separated by commas. Output only the numbers.", think: false, maxTokens: 60, stop: new[] { "5", "never" });
        JsonNode r = await PostOk("/v1/chat/completions", body);
        string content = (string)r["choices"]![0]!["message"]!["content"]!;
        Assert.Equal("stop", (string?)r["choices"]![0]!["finish_reason"]);
        Assert.Contains("4", content);
        Assert.DoesNotContain("5", content);

        var streamBody = (Dictionary<string, object?>)Chat("Count from 1 to 10, separated by commas. Output only the numbers.", think: false, maxTokens: 60, stream: true, stop: "5");
        using HttpResponseMessage res = await Client.SendAsync(new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions") { Content = Json(streamBody) },
            HttpCompletionOption.ResponseHeadersRead);
        var (chunks, done) = await ReadSse(res);
        Assert.True(done);
        string streamed = string.Concat(chunks.Where(c => c["choices"]!.AsArray().Count > 0).Select(c => (string?)c["choices"]![0]!["delta"]!["content"]));
        Assert.Equal(content, streamed);
    }

    [SkippableFact]
    public async Task MaxTokensGivesLength()
    {
        JsonNode r = await PostOk("/v1/chat/completions", Chat("Write a long poem about the sea.", think: true, maxTokens: 5));
        Assert.Equal("length", (string?)r["choices"]![0]!["finish_reason"]);
        Assert.Equal(5, (int)r["usage"]!["completion_tokens"]!);

        // max_completion_tokens takes precedence.
        var body = (Dictionary<string, object?>)Chat("Write a long poem about the sea.", think: true, maxTokens: 50);
        body["max_completion_tokens"] = 3;
        JsonNode r2 = await PostOk("/v1/chat/completions", body);
        Assert.Equal(3, (int)r2["usage"]!["completion_tokens"]!);
    }

    [SkippableFact]
    public async Task TextCompletions()
    {
        var body = new Dictionary<string, object?> { ["prompt"] = "The capital of France is", ["temperature"] = 0, ["max_tokens"] = 8 };
        JsonNode r = await PostOk("/v1/completions", body);
        Assert.Equal("text_completion", (string?)r["object"]);
        string text = (string)r["choices"]![0]!["text"]!;
        Assert.Contains("Paris", text);

        body["stream"] = true;
        using HttpResponseMessage res = await Client.SendAsync(new HttpRequestMessage(HttpMethod.Post, "/v1/completions") { Content = Json(body) },
            HttpCompletionOption.ResponseHeadersRead);
        var (chunks, done) = await ReadSse(res);
        Assert.True(done);
        Assert.Equal(text, string.Concat(chunks.Select(c => (string?)c["choices"]![0]!["text"])));
        Assert.Equal("length", (string?)chunks[^1]["choices"]![0]!["finish_reason"]);
    }

    [SkippableFact]
    public async Task TokenizeRoundTrip()
    {
        JsonNode t = await PostOk("/v1/tokenize", new { content = "Hello world, 你好" });
        JsonArray tokens = t["tokens"]!.AsArray();
        Assert.True(tokens.Count >= 3);
        JsonNode d = await PostOk("/v1/detokenize", new { tokens = tokens.Select(x => (int)x!).ToArray() });
        Assert.Equal("Hello world, 你好", (string?)d["content"]);
    }

    [SkippableFact]
    public async Task ClientDisconnectCancelsGeneration()
    {
        using var cts = new CancellationTokenSource();
        var body = (Dictionary<string, object?>)Chat("Write a very long story about a dragon.", think: true, maxTokens: 1500, stream: true);
        var req = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions") { Content = Json(body) };
        HttpResponseMessage res = await Client.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, cts.Token);
        var reader = new StreamReader(await res.Content.ReadAsStreamAsync(cts.Token));
        for (int n = 0; n < 6;)
        {
            string? line = await reader.ReadLineAsync(cts.Token);
            Assert.NotNull(line);
            if (line.StartsWith("data: "))
            {
                n++;
            }
        }
        cts.Cancel();
        res.Dispose();

        // 1500 tokens would take ~30 s; the worker must become idle quickly.
        var deadline = DateTime.UtcNow.AddSeconds(10);
        while (true)
        {
            JsonNode health = JsonNode.Parse(await Client.GetStringAsync("/health"))!;
            if (!(bool)health["busy"]!)
            {
                break;
            }
            Assert.True(DateTime.UtcNow < deadline, "generation was not cancelled");
            await Task.Delay(50);
        }
        // And the session still works.
        JsonNode r = await PostOk("/v1/chat/completions", Chat("Say OK.", think: false, maxTokens: 4));
        Assert.NotNull(r["choices"]![0]!["message"]!["content"]);
    }

    private async Task AssertError(HttpResponseMessage res, HttpStatusCode status, string? param = null)
    {
        string text = await res.Content.ReadAsStringAsync();
        Assert.Equal(status, res.StatusCode);
        Assert.Equal("application/json", res.Content.Headers.ContentType?.MediaType);
        JsonNode error = JsonNode.Parse(text)!["error"]!;
        Assert.False(string.IsNullOrEmpty((string?)error["message"]));
        Assert.False(string.IsNullOrEmpty((string?)error["type"]));
        Assert.True(error.AsObject().ContainsKey("code"));
        if (param != null)
        {
            Assert.Equal(param, (string?)error["param"]);
        }
    }

    [SkippableFact]
    public async Task ErrorsUseTheOpenAiShape()
    {
        await AssertError(await Client.PostAsync("/v1/chat/completions", new StringContent("{not json", Encoding.UTF8, "application/json")), HttpStatusCode.BadRequest);
        await AssertError(await Client.PostAsync("/v1/chat/completions", Json(new { model = "x" })), HttpStatusCode.BadRequest, "messages");
        await AssertError(await Client.PostAsync("/v1/chat/completions", Json(new { messages = new[] { new { role = "wizard", content = "hi" } } })),
            HttpStatusCode.BadRequest, "messages[0]");
        await AssertError(await Client.PostAsync("/v1/chat/completions", Json(new { messages = new[] { new { role = "user", content = "hi" } }, temperature = 5 })),
            HttpStatusCode.BadRequest, "temperature");
        await AssertError(await Client.PostAsync("/v1/chat/completions", Json(new { messages = new[] { new { role = "user", content = "hi" } }, stop = 3 })),
            HttpStatusCode.BadRequest, "stop");
        await AssertError(await Client.PostAsync("/v1/chat/completions", Json(new { messages = new[] { new { role = "user", content = "hi" } }, max_tokens = 0 })),
            HttpStatusCode.BadRequest, "max_tokens");
        await AssertError(await Client.PostAsync("/v1/completions", Json(new { prompt = string.Concat(Enumerable.Repeat("hello ", 3000)) })),
            HttpStatusCode.BadRequest);
        await AssertError(await Client.GetAsync("/v1/nothing"), HttpStatusCode.NotFound);
    }

    [SkippableFact]
    public async Task ApiKeyIsRequiredWhenConfigured()
    {
        Skip.If(fx.Engine == null, "model not found");
        var (server, app, client) = await fx.StartAsync(new DirectLlmServerOptions { ApiKey = "secret", Log = null });
        await using (app)
        await using (server)
        {
            Assert.Equal(HttpStatusCode.OK, (await client.GetAsync("/health")).StatusCode);
            await AssertError(await client.GetAsync("/v1/models"), HttpStatusCode.Unauthorized);
            client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", "wrong");
            await AssertError(await client.GetAsync("/v1/models"), HttpStatusCode.Unauthorized);
            client.DefaultRequestHeaders.Authorization = new AuthenticationHeaderValue("Bearer", "secret");
            Assert.Equal(HttpStatusCode.OK, (await client.GetAsync("/v1/models")).StatusCode);
        }
    }
}
