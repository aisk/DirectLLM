using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>/v1/messages (Anthropic Messages API) with Qwen3-0.6B: message and block shapes, thinking, tool_use and
/// tool_result, the streaming event order, stop sequences, count_tokens, and the Anthropic error shape.</summary>
[Collection("server")]
[Trait("Category", "Model")]
public class MessagesServerTests(ServerFixture fx)
{
    private HttpClient Client
    {
        get
        {
            Skip.If(fx.Client == null, $"{ServerFixture.ModelPath} not found");
            return fx.Client!;
        }
    }

    private static readonly object[] WeatherTool =
    [
        new
        {
            name = "get_weather", description = "Current weather of a city",
            input_schema = new { type = "object", properties = new { city = new { type = "string" } }, required = new[] { "city" } },
        },
    ];

    private static string Text(JsonNode message) => string.Concat(message["content"]!.AsArray()
        .Where(b => (string?)b!["type"] == "text").Select(b => (string?)b!["text"]));

    [SkippableFact]
    public async Task TextReply()
    {
        JsonNode r = await PostOk(Client, "/v1/messages", new
        {
            model = "x", max_tokens = 20, temperature = 0, thinking = new { type = "disabled" },
            system = "Answer in one word.",
            messages = new[] { new { role = "user", content = "What is the capital of France?" } },
        });
        Assert.StartsWith("msg_", (string?)r["id"]);
        Assert.Equal("message", (string?)r["type"]);
        Assert.Equal("assistant", (string?)r["role"]);
        Assert.Equal("qwen3-test", (string?)r["model"]);
        Assert.Equal("end_turn", (string?)r["stop_reason"]);
        Assert.Null(r["stop_sequence"]);
        Assert.Contains("Paris", Text(r));
        JsonNode usage = r["usage"]!;
        Assert.True((int)usage["input_tokens"]! + (int)usage["cache_read_input_tokens"]! > 5);
        Assert.True((int)usage["output_tokens"]! > 0);
    }

    [SkippableFact]
    public async Task ThinkingBlockComesFirst()
    {
        JsonNode r = await PostOk(Client, "/v1/messages", new
        {
            model = "x", max_tokens = 600, temperature = 0, thinking = new { type = "enabled", budget_tokens = 1024 },
            messages = new[] { new { role = "user", content = new[] { new { type = "text", text = "What is 12 * 3?" } } } },
        });
        JsonArray content = r["content"]!.AsArray();
        Assert.Equal("thinking", (string?)content[0]!["type"]);
        Assert.NotEmpty((string)content[0]!["thinking"]!);
        Assert.Equal("", (string?)content[0]!["signature"]);
        Assert.Equal("text", (string?)content[1]!["type"]);
        Assert.Contains("36", Text(r));
    }

    [SkippableFact]
    public async Task StreamingEventsComeInOrder()
    {
        List<SseEvent> events = await PostSse(Client, "/v1/messages", new
        {
            model = "x", max_tokens = 400, temperature = 0, stream = true, thinking = new { type = "enabled", budget_tokens = 1024 },
            messages = new[] { new { role = "user", content = "What is 2 + 2?" } },
        });
        foreach (SseEvent e in events)
        {
            Assert.Equal(e.Name, (string?)e.Data!["type"]);
        }
        var shape = new List<string>();
        foreach (SseEvent e in events)
        {
            string t = e.Name == "content_block_delta" ? $"delta:{e.Data!["delta"]!["type"]}" : e.Name!;
            if (shape.Count == 0 || shape[^1] != t)
            {
                shape.Add(t);
            }
        }
        Assert.Equal(
        [
            "message_start", "ping",
            "content_block_start", "delta:thinking_delta", "delta:signature_delta", "content_block_stop",
            "content_block_start", "delta:text_delta", "content_block_stop",
            "message_delta", "message_stop",
        ], shape);
        JsonNode start = events[0].Data!["message"]!;
        Assert.StartsWith("msg_", (string?)start["id"]);
        Assert.Empty(start["content"]!.AsArray());
        // Block indices: 0 for the thinking, 1 for the text.
        Assert.Equal([0, 1], events.Where(e => e.Name == "content_block_start").Select(e => (int)e.Data!["index"]!));
        Assert.Equal("thinking", (string?)events.First(e => e.Name == "content_block_start").Data!["content_block"]!["type"]);
        string text = string.Concat(events.Where(e => e.Name == "content_block_delta" && (string?)e.Data!["delta"]!["type"] == "text_delta")
            .Select(e => (string?)e.Data!["delta"]!["text"]));
        Assert.Contains("4", text);
        JsonNode delta = events.Single(e => e.Name == "message_delta").Data!;
        Assert.Equal("end_turn", (string?)delta["delta"]!["stop_reason"]);
        Assert.True((int)delta["usage"]!["output_tokens"]! > 0);
    }

    [SkippableFact]
    public async Task ToolUseAndToolResult()
    {
        var first = new
        {
            model = "x", max_tokens = 100, temperature = 0, thinking = new { type = "disabled" }, tools = WeatherTool,
            tool_choice = new { type = "tool", name = "get_weather" },
            messages = new object[] { new { role = "user", content = "What is the weather in Paris?" } },
        };
        JsonNode r = await PostOk(Client, "/v1/messages", first);
        Assert.Equal("tool_use", (string?)r["stop_reason"]);
        JsonNode use = r["content"]!.AsArray().Single(b => (string?)b!["type"] == "tool_use")!;
        Assert.Equal("get_weather", (string?)use["name"]);
        string id = (string)use["id"]!;
        Assert.StartsWith("toolu_", id);
        Assert.Equal("Paris", (string?)use["input"]!["city"]);

        JsonNode answer = await PostOk(Client, "/v1/messages", new
        {
            model = "x", max_tokens = 60, temperature = 0, thinking = new { type = "disabled" }, tools = WeatherTool,
            messages = new object[]
            {
                new { role = "user", content = "What is the weather in Paris?" },
                new { role = "assistant", content = new object[] { new { type = "tool_use", id, name = "get_weather", input = new { city = "Paris" } } } },
                new
                {
                    role = "user",
                    content = new object[] { new { type = "tool_result", tool_use_id = id, content = "{\"temperature_c\": 21, \"sky\": \"sunny\"}" } },
                },
            },
        });
        Assert.Equal("end_turn", (string?)answer["stop_reason"]);
        string text = Text(answer);
        Assert.True(text.Contains("21") || text.Contains("sunny", StringComparison.OrdinalIgnoreCase), text);

        // Streamed, the call is a tool_use block whose input_json_delta fragments make the input.
        var streamed = new Dictionary<string, object?>
        {
            ["model"] = "x", ["max_tokens"] = 100, ["temperature"] = 0, ["thinking"] = new { type = "disabled" }, ["tools"] = WeatherTool,
            ["tool_choice"] = new { type = "any" }, ["stream"] = true,
            ["messages"] = new object[] { new { role = "user", content = "What is the weather in Paris?" } },
        };
        List<SseEvent> events = await PostSse(Client, "/v1/messages", streamed);
        JsonNode block = events.First(e => e.Name == "content_block_start" && (string?)e.Data!["content_block"]!["type"] == "tool_use").Data!;
        int index = (int)block["index"]!;
        string json = string.Concat(events.Where(e => e.Name == "content_block_delta" && (int)e.Data!["index"]! == index)
            .Select(e => (string?)e.Data!["delta"]!["partial_json"]));
        Assert.Equal("Paris", (string?)JsonNode.Parse(json)!["city"]);
        Assert.Equal("tool_use", (string?)events.Single(e => e.Name == "message_delta").Data!["delta"]!["stop_reason"]);
    }

    [SkippableFact]
    public async Task StopSequenceAndStructuredOutput()
    {
        JsonNode r = await PostOk(Client, "/v1/messages", new
        {
            model = "x", max_tokens = 60, temperature = 0, thinking = new { type = "disabled" }, stop_sequences = new[] { "3" },
            messages = new[] { new { role = "user", content = "Count from 1 to 5, separated by commas." } },
        });
        Assert.Equal("stop_sequence", (string?)r["stop_reason"]);
        Assert.Equal("3", (string?)r["stop_sequence"]);
        Assert.DoesNotContain("3", Text(r));

        JsonNode j = await PostOk(Client, "/v1/messages", new
        {
            model = "x", max_tokens = 300, temperature = 0, thinking = new { type = "disabled" },
            output_format = new { type = "json_schema", schema = JsonNode.Parse(StructuredOutputServerTests.City) },
            messages = new[] { new { role = "user", content = "Tell me about Paris as JSON." } },
        });
        Assert.Null(JsonSchemaCheck.Validate(Text(j), StructuredOutputServerTests.City));
    }

    [SkippableFact]
    public async Task CountTokensMatchesThePrompt()
    {
        var messages = new[] { new { role = "user", content = "Hello there, how are you?" } };
        JsonNode count = await PostOk(Client, "/v1/messages/count_tokens", new { model = "x", system = "Be nice.", thinking = new { type = "disabled" }, messages });
        JsonNode r = await PostOk(Client, "/v1/messages", new
        {
            model = "x", max_tokens = 1, system = "Be nice.", thinking = new { type = "disabled" }, messages,
        });
        JsonNode usage = r["usage"]!;
        Assert.Equal((int)usage["input_tokens"]! + (int)usage["cache_read_input_tokens"]!, (int)count["input_tokens"]!);
    }

    [SkippableFact]
    public async Task ErrorsUseTheAnthropicShapeAndXApiKeyAuthenticates()
    {
        (HttpStatusCode status, JsonNode body) = await Post(Client, "/v1/messages", new { model = "x", messages = new[] { new { role = "user", content = "hi" } } });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("error", (string?)body["type"]);
        Assert.Equal("invalid_request_error", (string?)body["error"]!["type"]);
        Assert.Contains("max_tokens", (string?)body["error"]!["message"]);
        (status, body) = await Post(Client, "/v1/messages", new
        {
            model = "x", max_tokens = 5, messages = new[] { new { role = "user", content = new[] { new { type = "image", source = new { } } } } },
        });
        Assert.Equal(HttpStatusCode.BadRequest, status);

        var (server, app, client) = await fx.StartAsync(new DirectLlmServerOptions { ApiKey = "sekret", Log = null });
        await using (app)
        await using (server)
        {
            var req = new { model = "x", max_tokens = 1, messages = new[] { new { role = "user", content = "hi" } } };
            (status, body) = await Post(client, "/v1/messages", req);
            Assert.Equal(HttpStatusCode.Unauthorized, status);
            Assert.Equal("authentication_error", (string?)body["error"]!["type"]);
            using var keyed = new HttpRequestMessage(HttpMethod.Post, "/v1/messages") { Content = Json(req) };
            keyed.Headers.Add("x-api-key", "sekret");
            keyed.Headers.Add("anthropic-version", "2023-06-01");
            using HttpResponseMessage ok = await client.SendAsync(keyed);
            Assert.Equal(HttpStatusCode.OK, ok.StatusCode);
        }
    }
}
