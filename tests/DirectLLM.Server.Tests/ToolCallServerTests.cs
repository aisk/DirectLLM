using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Runtime;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.TestHost;

namespace DirectLLM.Server.Tests;

/// <summary>Tool calling end to end: Qwen3 0.6B (JSON calls) through the shared server, greedy, with a forced
/// tool_choice so the call does not depend on the model's judgement; and the tiny Qwen4 (XML calls, random weights)
/// on the CPU, whose forced call the random output breaks off.</summary>
[Collection("server")]
[Trait("Category", "Model")]
public class ToolCallServerTests(ServerFixture fx)
{
    internal static readonly object[] Tools =
    [
        new
        {
            type = "function",
            function = new
            {
                name = "get_weather",
                description = "Get the current weather in a city",
                parameters = new
                {
                    type = "object",
                    properties = new { city = new { type = "string" }, unit = new { type = "string", @enum = new[] { "celsius", "fahrenheit" } } },
                    required = new[] { "city" },
                },
            },
        },
    ];

    private HttpClient Client
    {
        get
        {
            Skip.If(fx.Client == null, $"{ServerFixture.ModelPath} not found");
            return fx.Client!;
        }
    }

    internal static StringContent Json(object body) => new(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json");

    internal static Dictionary<string, object?> Request(object toolChoice, bool think, int maxTokens, bool stream = false) => new()
    {
        ["messages"] = new object[] { new { role = "user", content = "What is the weather in Paris?" } },
        ["tools"] = Tools,
        ["tool_choice"] = toolChoice,
        ["temperature"] = 0,
        ["max_tokens"] = maxTokens,
        ["enable_thinking"] = think,
        ["stream"] = stream,
        ["cache_prompt"] = false,
    };

    internal static async Task<JsonNode> PostOk(HttpClient client, object body)
    {
        using HttpResponseMessage res = await client.PostAsync("/v1/chat/completions", Json(body));
        string text = await res.Content.ReadAsStringAsync();
        Assert.True(res.IsSuccessStatusCode, text);
        return JsonNode.Parse(text)!;
    }

    /// <summary>The streamed chunks folded into a message (content, reasoning, tool calls) and the finish reason.</summary>
    internal static async Task<(string Content, string Reasoning, List<(string Id, string Name, string Args)> Calls, string? Finish)> Stream(
        HttpClient client, object body)
    {
        using HttpResponseMessage res = await client.PostAsync("/v1/chat/completions", Json(body));
        Assert.Equal(HttpStatusCode.OK, res.StatusCode);
        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        var calls = new List<(string Id, string Name, string Args)>();
        string? finish = null;
        using var reader = new StreamReader(await res.Content.ReadAsStreamAsync());
        while (await reader.ReadLineAsync() is string line)
        {
            if (!line.StartsWith("data: ") || line == "data: [DONE]")
            {
                continue;
            }
            JsonNode choice = JsonNode.Parse(line[6..])!["choices"]![0]!;
            finish ??= (string?)choice["finish_reason"];
            JsonNode delta = choice["delta"]!;
            content.Append((string?)delta["content"]);
            reasoning.Append((string?)delta["reasoning_content"]);
            foreach (JsonNode? c in delta["tool_calls"]?.AsArray() ?? [])
            {
                int index = (int)c!["index"]!;
                if (c["id"] is JsonNode id)
                {
                    Assert.Equal(calls.Count, index);
                    Assert.Equal("function", (string?)c["type"]);
                    calls.Add(((string)id!, (string)c["function"]!["name"]!, (string?)c["function"]!["arguments"] ?? ""));
                }
                else
                {
                    Assert.Equal(calls.Count - 1, index);
                    calls[index] = calls[index] with { Args = calls[index].Args + (string)c["function"]!["arguments"]! };
                }
            }
        }
        return (content.ToString(), reasoning.ToString(), calls, finish);
    }

    private static void AssertWeatherCall(JsonNode message, string finish)
    {
        Assert.Equal("tool_calls", finish);
        JsonNode call = message["tool_calls"]![0]!;
        Assert.StartsWith("call_", (string)call["id"]!);
        Assert.Equal("function", (string?)call["type"]);
        Assert.Equal("get_weather", (string?)call["function"]!["name"]);
        JsonNode args = JsonNode.Parse((string)call["function"]!["arguments"]!)!;
        Assert.Contains("Paris", (string?)args["city"]);
    }

    [SkippableFact]
    public async Task NamedToolChoiceWithoutThinking()
    {
        object choice = new { type = "function", function = new { name = "get_weather" } };
        JsonNode r = await PostOk(Client, Request(choice, think: false, maxTokens: 60));
        JsonNode c = r["choices"]![0]!;
        AssertWeatherCall(c["message"]!, (string)c["finish_reason"]!);

        // Streaming gives the same call as tool_calls deltas.
        var s = await Stream(Client, Request(choice, think: false, maxTokens: 60, stream: true));
        Assert.Equal("tool_calls", s.Finish);
        JsonNode call = c["message"]!["tool_calls"]![0]!;
        Assert.Equal([((string)call["function"]!["name"]!, (string)call["function"]!["arguments"]!)], s.Calls.Select(x => (x.Name, x.Args)));
        Assert.Equal((string?)c["message"]!["content"] ?? "", s.Content);
    }

    /// <summary>With thinking on the call is forced after the think block: the reasoning stays separate.</summary>
    [SkippableFact]
    public async Task RequiredToolChoiceAfterThinking()
    {
        JsonNode r = await PostOk(Client, Request("required", think: true, maxTokens: 1200));
        JsonNode c = r["choices"]![0]!;
        Assert.False(string.IsNullOrWhiteSpace((string?)c["message"]!["reasoning_content"]));
        Assert.DoesNotContain("<tool_call>", (string?)c["message"]!["content"] ?? "");
        AssertWeatherCall(c["message"]!, (string)c["finish_reason"]!);
    }

    /// <summary>A whole round: the call and its result go back in the history, the model answers in text.</summary>
    [SkippableFact]
    public async Task ToolResultRound()
    {
        var body = new Dictionary<string, object?>
        {
            ["messages"] = new object[]
            {
                new { role = "user", content = "What is the weather in Paris?" },
                new
                {
                    role = "assistant", content = (string?)null,
                    tool_calls = new[] { new { id = "call_abc", type = "function", function = new { name = "get_weather", arguments = "{\"city\": \"Paris\"}" } } },
                },
                new { role = "tool", tool_call_id = "call_abc", content = "{\"temperature\": 21, \"sky\": \"sunny\"}" },
            },
            ["tools"] = Tools,
            ["temperature"] = 0,
            ["max_tokens"] = 60,
            ["enable_thinking"] = false,
            ["cache_prompt"] = false,
        };
        JsonNode r = await PostOk(Client, body);
        JsonNode c = r["choices"]![0]!;
        Assert.Equal("stop", (string?)c["finish_reason"]);
        Assert.Null(c["message"]!["tool_calls"]);
        Assert.Contains("21", (string)c["message"]!["content"]!);

        // tool_choice none: the tools are not offered and nothing is parsed.
        body["tool_choice"] = "none";
        r = await PostOk(Client, body);
        Assert.Equal("stop", (string?)r["choices"]![0]!["finish_reason"]);
    }
}

/// <summary>The tiny Qwen4 (random weights) behind a server on the CPU: the XML call syntax, the control-token think
/// and tool call tags rendered for the parsers, the reasoning effort, and a forced call followed by stray text.</summary>
[Trait("Category", "Model")]
public sealed class Qwen4ToolCallServerTests : IAsyncLifetime
{
    private Engine? _engine;
    private DirectLlmServer? _server;
    private WebApplication? _app;
    private HttpClient? _client;

    public async Task InitializeAsync()
    {
        if (!File.Exists(TestModels.Qwen4Tiny))
        {
            return;
        }
        _engine = Engine.Load(TestModels.Qwen4Tiny, new EngineOptions { ContextSize = 1024, Backend = ComputeBackend.Cpu, Log = _ => { }, Tuning = new TuningOptions { PrefillBatch = 64 } });
        _server = new DirectLlmServer(_engine, new DirectLlmServerOptions { Log = null });
        _app = _server.Build(b => b.WebHost.UseTestServer());
        await _app.StartAsync();
        _client = _app.GetTestClient();
    }

    public async Task DisposeAsync()
    {
        if (_app != null)
        {
            await _app.DisposeAsync();
        }
        if (_server != null)
        {
            await _server.DisposeAsync();
        }
        _engine?.Dispose();
    }

    private HttpClient Client
    {
        get
        {
            TestModels.Require(TestModels.Qwen4Tiny);
            return _client!;
        }
    }

    [SkippableFact]
    public async Task ForcedXmlCall()
    {
        object choice = new { type = "function", function = new { name = "get_weather" } };
        Dictionary<string, object?> body = ToolCallServerTests.Request(choice, think: false, maxTokens: 8);
        body.Remove("enable_thinking");
        body["reasoning_effort"] = "off";
        JsonNode r = await ToolCallServerTests.PostOk(Client, body);
        JsonNode c = r["choices"]![0]!;
        // Random weights write text where a parameter should start: the call ends there with the arguments it has
        // (none) and the text is kept as content.
        Assert.Equal("tool_calls", (string?)c["finish_reason"]);
        JsonNode call = c["message"]!["tool_calls"]![0]!;
        Assert.Equal("get_weather", (string?)call["function"]!["name"]);
        Assert.Equal("{}", (string?)call["function"]!["arguments"]);
        string content = (string)c["message"]!["content"]!;
        Assert.DoesNotContain("<function=", content);

        var s = await ToolCallServerTests.Stream(Client, WithStream(body));
        Assert.Equal("tool_calls", s.Finish);
        Assert.Equal(("get_weather", "{}"), (Assert.Single(s.Calls).Name, s.Calls[0].Args));
        Assert.Equal(content, s.Content);
    }

    private static Dictionary<string, object?> WithStream(Dictionary<string, object?> body) => new(body) { ["stream"] = true };

    [SkippableFact]
    public async Task EffortsAndBadEfforts()
    {
        var body = new Dictionary<string, object?>
        {
            ["messages"] = new object[] { new { role = "user", content = "hi" } },
            ["max_tokens"] = 4,
            ["reasoning_effort"] = "low",
            ["chat_template_kwargs"] = new { preserve_thinking = false },
        };
        await ToolCallServerTests.PostOk(Client, body);
        body["reasoning_effort"] = "medium";
        using HttpResponseMessage res = await Client.PostAsync("/v1/chat/completions", ToolCallServerTests.Json(body));
        Assert.Equal(HttpStatusCode.BadRequest, res.StatusCode);
    }
}
