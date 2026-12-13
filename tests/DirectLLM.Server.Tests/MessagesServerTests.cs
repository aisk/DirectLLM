using System.Net;
using System.Text.Json.Nodes;
using DirectLLM.Server.Tests.Fakes;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>/v1/messages (Anthropic Messages API) on the tiny model with scripted replies: message and block shapes,
/// thinking, tool_use and tool_result, the streaming event order, stop sequences, structured output, count_tokens,
/// and the Anthropic error shape.</summary>
public class MessagesServerTests
{
    private static readonly object[] WeatherTool =
    [
        new
        {
            name = "get_weather", description = "Current weather of a city",
            input_schema = new { type = "object", properties = new { city = new { type = "string" } }, required = new[] { "city" } },
        },
    ];

    private const string WeatherCall = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

    private static string Text(JsonNode message) => string.Concat(message["content"]!.AsArray()
        .Where(b => (string?)b!["type"] == "text").Select(b => (string?)b!["text"]));

    [Fact]
    public async Task TextReply()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "Paris";
        JsonNode r = await PostOk(fx.Client, "/v1/messages", new
        {
            model = "x", max_tokens = 20, temperature = 0, thinking = new { type = "disabled" },
            system = "Answer in one word.",
            messages = new[] { new { role = "user", content = "What is the capital of France?" } },
        });
        Assert.StartsWith("msg_", (string?)r["id"]);
        Assert.Equal("message", (string?)r["type"]);
        Assert.Equal("assistant", (string?)r["role"]);
        Assert.Equal("tiny", (string?)r["model"]);
        Assert.Equal("end_turn", (string?)r["stop_reason"]);
        Assert.Null(r["stop_sequence"]);
        Assert.Equal("Paris", Text(r));
        JsonNode usage = r["usage"]!;
        GenerateCall call = Assert.Single(fx.Generator.Calls);
        Assert.Equal(call.Prompt.Count, (int)usage["input_tokens"]! + (int)usage["cache_read_input_tokens"]!);
        Assert.Equal(5, (int)usage["output_tokens"]!);
        Assert.StartsWith("<|im_start|>system\nAnswer in one word.<|im_end|>\n", call.PromptText);
        Assert.Equal(20, call.Options.MaxTokens);

        // max_tokens is the limit.
        fx.Generator.Reply = _ => "Paris is the capital.";
        JsonNode cut = await PostOk(fx.Client, "/v1/messages", new
        {
            model = "x", max_tokens = 3, thinking = new { type = "disabled" }, messages = new[] { new { role = "user", content = "hi" } },
        });
        Assert.Equal("max_tokens", (string?)cut["stop_reason"]);
        Assert.Equal("Par", Text(cut));
    }

    [Fact]
    public async Task ThinkingBlockComesFirst()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "<think>\n12 * 3 = 36\n</think>\n\n36";
        JsonNode r = await PostOk(fx.Client, "/v1/messages", new
        {
            model = "x", max_tokens = 600, thinking = new { type = "enabled", budget_tokens = 1024 },
            messages = new[] { new { role = "user", content = new[] { new { type = "text", text = "What is 12 * 3?" } } } },
        });
        JsonArray content = r["content"]!.AsArray();
        Assert.Equal(2, content.Count);
        Assert.Equal("thinking", (string?)content[0]!["type"]);
        Assert.Equal("12 * 3 = 36", (string?)content[0]!["thinking"]);
        Assert.Equal("", (string?)content[0]!["signature"]);
        Assert.Equal("text", (string?)content[1]!["type"]);
        Assert.Equal("36", Text(r));
        // Thinking on: the Qwen3 generation prompt leaves the think block to the model, under the thinking preset.
        GenerateCall call = Assert.Single(fx.Generator.Calls);
        Assert.EndsWith("<|im_start|>assistant\n", call.PromptText);
        Assert.Equal(Runtime.SamplingOptions.Qwen3Thinking, call.Sampling);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("adaptive")]
    public async Task NoThinkingFieldMeansNoThinkingAsOnAnthropicsApi(string? type)
    {
        // Claude Code's background requests (the session title, the auto-mode classifier) send no thinking field;
        // its main requests send adaptive, which keeps the server's default (thinking on for Qwen3).
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "Hello file";
        var body = new JsonObject
        {
            ["model"] = "x", ["max_tokens"] = 100,
            ["messages"] = new JsonArray(new JsonObject { ["role"] = "user", ["content"] = "Name this session." }),
        };
        if (type is not null)
        {
            body["thinking"] = new JsonObject { ["type"] = type };
        }
        await PostOk(fx.Client, "/v1/messages", body);
        GenerateCall call = Assert.Single(fx.Generator.Calls);
        if (type is null)
        {
            Assert.EndsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n", call.PromptText);
            Assert.Equal(Runtime.SamplingOptions.Qwen3NoThinking, call.Sampling);
        }
        else
        {
            Assert.EndsWith("<|im_start|>assistant\n", call.PromptText);
            Assert.Equal(Runtime.SamplingOptions.Qwen3Thinking, call.Sampling);
        }
    }

    [Fact]
    public async Task StreamingEventsComeInOrder()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "<think>\n2 + 2 = 4\n</think>\n\nIt is 4.";
        List<SseEvent> events = await PostSse(fx.Client, "/v1/messages", new
        {
            model = "x", max_tokens = 400, stream = true, thinking = new { type = "enabled", budget_tokens = 1024 },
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
        string Deltas(string type, string field) => string.Concat(events
            .Where(e => e.Name == "content_block_delta" && (string?)e.Data!["delta"]!["type"] == type).Select(e => (string?)e.Data!["delta"]![field]));
        Assert.Equal("2 + 2 = 4", Deltas("thinking_delta", "thinking"));
        Assert.Equal("It is 4.", Deltas("text_delta", "text"));
        JsonNode delta = events.Single(e => e.Name == "message_delta").Data!;
        Assert.Equal("end_turn", (string?)delta["delta"]!["stop_reason"]);
        Assert.Equal(fx.Generator.LastStats.GeneratedTokens, (int)delta["usage"]!["output_tokens"]!);
    }

    [Fact]
    public async Task ToolUseAndToolResult()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => WeatherCall;
        var first = new
        {
            model = "x", max_tokens = 100, thinking = new { type = "disabled" }, tools = WeatherTool,
            tool_choice = new { type = "tool", name = "get_weather" },
            messages = new object[] { new { role = "user", content = "What is the weather in Paris?" } },
        };
        JsonNode r = await PostOk(fx.Client, "/v1/messages", first);
        Assert.Equal("tool_use", (string?)r["stop_reason"]);
        JsonNode use = r["content"]!.AsArray().Single(b => (string?)b!["type"] == "tool_use")!;
        Assert.Equal("get_weather", (string?)use["name"]);
        string id = (string)use["id"]!;
        Assert.StartsWith("toolu_", id);
        Assert.Equal("Paris", (string?)use["input"]!["city"]);
        // The tool is offered in the system prompt, and the named call is forced: its opening ends the prompt.
        GenerateCall call = Assert.Single(fx.Generator.Calls);
        Assert.Contains("\"get_weather\"", call.PromptText);
        Assert.EndsWith("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": ", call.PromptText);

        fx.Generator.Reply = _ => "It is 21 degrees and sunny.";
        JsonNode answer = await PostOk(fx.Client, "/v1/messages", new
        {
            model = "x", max_tokens = 60, thinking = new { type = "disabled" }, tools = WeatherTool,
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
        Assert.Equal("It is 21 degrees and sunny.", Text(answer));
        // The call and its result are in the history.
        string history = fx.Generator.Calls.Last().PromptText;
        Assert.Contains("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>", history);
        Assert.Contains("<tool_response>\n{\"temperature_c\": 21, \"sky\": \"sunny\"}\n</tool_response>", history);

        // Streamed, the call is a tool_use block whose input_json_delta fragments make the input.
        fx.Generator.Reply = _ => WeatherCall;
        var streamed = new Dictionary<string, object?>
        {
            ["model"] = "x", ["max_tokens"] = 100, ["thinking"] = new { type = "disabled" }, ["tools"] = WeatherTool,
            ["tool_choice"] = new { type = "any" }, ["stream"] = true,
            ["messages"] = new object[] { new { role = "user", content = "What is the weather in Paris?" } },
        };
        List<SseEvent> events = await PostSse(fx.Client, "/v1/messages", streamed);
        JsonNode block = events.First(e => e.Name == "content_block_start" && (string?)e.Data!["content_block"]!["type"] == "tool_use").Data!;
        Assert.Equal("get_weather", (string?)block["content_block"]!["name"]);
        int index = (int)block["index"]!;
        string json = string.Concat(events.Where(e => e.Name == "content_block_delta" && (int)e.Data!["index"]! == index)
            .Select(e => (string?)e.Data!["delta"]!["partial_json"]));
        Assert.Equal("Paris", (string?)JsonNode.Parse(json)!["city"]);
        Assert.Equal("tool_use", (string?)events.Single(e => e.Name == "message_delta").Data!["delta"]!["stop_reason"]);
        Assert.EndsWith("<tool_call>\n", fx.Generator.Calls.Last().PromptText);
    }

    [Fact]
    public async Task StopSequenceAndStructuredOutput()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "1, 2, 3, 4, 5";
        JsonNode r = await PostOk(fx.Client, "/v1/messages", new
        {
            model = "x", max_tokens = 60, thinking = new { type = "disabled" }, stop_sequences = new[] { "3" },
            messages = new[] { new { role = "user", content = "Count from 1 to 5, separated by commas." } },
        });
        Assert.Equal("stop_sequence", (string?)r["stop_reason"]);
        Assert.Equal("3", (string?)r["stop_sequence"]);
        Assert.Equal("1, 2, ", Text(r));

        const string city = """{"city": "Paris", "country": "France", "landmarks": ["Louvre"]}""";
        fx.Generator.Reply = _ => city;
        JsonNode j = await PostOk(fx.Client, "/v1/messages", new
        {
            model = "x", max_tokens = 300, thinking = new { type = "disabled" },
            output_format = new { type = "json_schema", schema = JsonNode.Parse(StructuredOutputServerTests.City) },
            messages = new[] { new { role = "user", content = "Tell me about Paris as JSON." } },
        });
        Assert.Equal(city, Text(j));
        Runtime.Constraints.Grammar grammar = fx.Generator.Calls.Last().Options.Grammar!;
        Assert.True(grammar.Matches(city));
        Assert.False(grammar.Matches("""{"city": "Paris"}"""));
    }

    [Fact]
    public async Task CountTokensMatchesThePrompt()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        var messages = new[] { new { role = "user", content = "Hello there, how are you?" } };
        JsonNode count = await PostOk(fx.Client, "/v1/messages/count_tokens", new { model = "x", system = "Be nice.", thinking = new { type = "disabled" }, messages });
        Assert.Empty(fx.Generator.Calls);
        await PostOk(fx.Client, "/v1/messages", new { model = "x", max_tokens = 1, system = "Be nice.", thinking = new { type = "disabled" }, messages });
        Assert.Equal(Assert.Single(fx.Generator.Calls).Prompt.Count, (int)count["input_tokens"]!);
    }

    [Fact]
    public async Task ErrorsUseTheAnthropicShapeAndXApiKeyAuthenticates()
    {
        await using (FakeServer fx = await FakeServer.StartAsync())
        {
            (HttpStatusCode status, JsonNode body) = await Post(fx.Client, "/v1/messages", new { model = "x", messages = new[] { new { role = "user", content = "hi" } } });
            Assert.Equal(HttpStatusCode.BadRequest, status);
            Assert.Equal("error", (string?)body["type"]);
            Assert.Equal("invalid_request_error", (string?)body["error"]!["type"]);
            Assert.Contains("max_tokens", (string?)body["error"]!["message"]);
            (status, body) = await Post(fx.Client, "/v1/messages", new
            {
                model = "x", max_tokens = 5, messages = new[] { new { role = "user", content = new[] { new { type = "image", source = new { } } } } },
            });
            Assert.Equal(HttpStatusCode.BadRequest, status);
            Assert.Equal("invalid_request_error", (string?)body["error"]!["type"]);

            // A failure while generating: a 500 api_error, or an error event once the stream started.
            fx.Generator.Fail = new InvalidOperationException("boom");
            var req = new Dictionary<string, object?> { ["model"] = "x", ["max_tokens"] = 5, ["messages"] = new[] { new { role = "user", content = "hi" } } };
            (status, body) = await Post(fx.Client, "/v1/messages", req);
            Assert.Equal(HttpStatusCode.InternalServerError, status);
            Assert.Equal("api_error", (string?)body["error"]!["type"]);
            fx.Generator.FailAfter = 2;
            List<SseEvent> events = await PostSse(fx.Client, "/v1/messages", new Dictionary<string, object?>(req) { ["stream"] = true });
            Assert.Equal("error", events[^1].Name);
            Assert.Equal("error", (string?)events[^1].Data!["type"]);
            Assert.Equal("boom", (string?)events[^1].Data!["error"]!["message"]);
        }

        await using (FakeServer fx = await FakeServer.StartAsync(new DirectLlmServerOptions { ApiKey = "sekret" }))
        {
            var req = new { model = "x", max_tokens = 1, messages = new[] { new { role = "user", content = "hi" } } };
            (HttpStatusCode status, JsonNode body) = await Post(fx.Client, "/v1/messages", req);
            Assert.Equal(HttpStatusCode.Unauthorized, status);
            Assert.Equal("authentication_error", (string?)body["error"]!["type"]);
            using var keyed = new HttpRequestMessage(HttpMethod.Post, "/v1/messages") { Content = Json(req) };
            keyed.Headers.Add("x-api-key", "sekret");
            keyed.Headers.Add("anthropic-version", "2023-06-01");
            using HttpResponseMessage ok = await fx.Client.SendAsync(keyed);
            Assert.Equal(HttpStatusCode.OK, ok.StatusCode);
        }
    }
}
