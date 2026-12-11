using System.Net;
using System.Text.Json.Nodes;
using DirectLLM.Server.Tests.Fakes;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>/v1/responses (OpenAI Responses API) on the tiny model with scripted replies: response and item shapes,
/// the streaming event order, function calls, reasoning, structured output, stored responses and
/// previous_response_id.</summary>
public class ResponsesServerTests
{
    private static readonly object[] WeatherTool =
    [
        new
        {
            type = "function", name = "get_weather", description = "Current weather of a city",
            parameters = new { type = "object", properties = new { city = new { type = "string" } }, required = new[] { "city" } },
        },
    ];

    private static string OutputText(JsonNode response) => string.Concat(response["output"]!.AsArray()
        .Where(i => (string?)i!["type"] == "message")
        .SelectMany(i => i!["content"]!.AsArray())
        .Where(c => (string?)c!["type"] == "output_text")
        .Select(c => (string?)c!["text"]));

    [Fact]
    public async Task StringInputGivesAMessage()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "Paris";
        JsonNode r = await PostOk(fx.Client, "/v1/responses", new
        {
            model = "x", input = "What is the capital of France? Answer in one word.", reasoning = new { effort = "none" }, temperature = 0,
            max_output_tokens = 20,
        });
        Assert.StartsWith("resp_", (string?)r["id"]);
        Assert.Equal("response", (string?)r["object"]);
        Assert.Equal("completed", (string?)r["status"]);
        Assert.Equal("tiny", (string?)r["model"]);
        JsonArray output = r["output"]!.AsArray();
        Assert.Single(output);
        Assert.Equal("message", (string?)output[0]!["type"]);
        Assert.Equal("assistant", (string?)output[0]!["role"]);
        Assert.StartsWith("msg_", (string?)output[0]!["id"]);
        Assert.Equal("Paris", OutputText(r));
        JsonNode usage = r["usage"]!;
        GenerateCall call = Assert.Single(fx.Generator.Calls);
        Assert.Equal(call.Prompt.Count, (int)usage["input_tokens"]!);
        Assert.Equal(5, (int)usage["output_tokens"]!);
        Assert.Equal((int)usage["input_tokens"]! + (int)usage["output_tokens"]!, (int)usage["total_tokens"]!);
        Assert.Equal(0, (int)usage["output_tokens_details"]!["reasoning_tokens"]!);
        Assert.Equal(20, call.Options.MaxTokens);
        Assert.EndsWith("<think>\n\n</think>\n\n", call.PromptText);
    }

    [Fact]
    public async Task InstructionsMessagesAndReasoningSummary()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "<think>\n12 * 3 = 36\n</think>\n\n36";
        JsonNode r = await PostOk(fx.Client, "/v1/responses", new
        {
            model = "x",
            instructions = "You are terse.",
            input = new object[]
            {
                new { role = "user", content = new[] { new { type = "input_text", text = "What is 12 * 3?" } } },
            },
            reasoning = new { effort = "low", summary = "auto" },
            max_output_tokens = 600,
        });
        Assert.Equal("completed", (string?)r["status"]);
        JsonArray output = r["output"]!.AsArray();
        Assert.Equal("reasoning", (string?)output[0]!["type"]);
        Assert.StartsWith("rs_", (string?)output[0]!["id"]);
        Assert.Equal("12 * 3 = 36", (string?)output[0]!["summary"]![0]!["text"]);
        Assert.Equal("12 * 3 = 36", (string?)output[0]!["content"]![0]!["text"]);
        Assert.Equal("message", (string?)output[1]!["type"]);
        Assert.Equal("36", OutputText(r));
        Assert.True((int)r["usage"]!["output_tokens_details"]!["reasoning_tokens"]! > 0);
        Assert.Equal("You are terse.", (string?)r["instructions"]);
        Assert.StartsWith("<|im_start|>system\nYou are terse.<|im_end|>\n", Assert.Single(fx.Generator.Calls).PromptText);
    }

    [Fact]
    public async Task StreamingEventsComeInOrder()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "<think>\n2 + 2 = 4\n</think>\n\nIt is 4.";
        List<SseEvent> events = await PostSse(fx.Client, "/v1/responses", new
        {
            model = "x", input = "What is 2 + 2?", reasoning = new { effort = "low" }, max_output_tokens = 400, stream = true,
        });
        // Every event names its type, and the sequence numbers count up from 0.
        for (int i = 0; i < events.Count; i++)
        {
            Assert.Equal(events[i].Name, (string?)events[i].Data!["type"]);
            Assert.Equal(i, (int)events[i].Data!["sequence_number"]!);
        }
        string[] types = events.Select(e => e.Name!).ToArray();
        // Collapse runs of deltas: the order of the item lifecycle events.
        var shape = new List<string>();
        foreach (string t in types)
        {
            if (shape.Count == 0 || shape[^1] != t || !t.EndsWith(".delta"))
            {
                shape.Add(t);
            }
        }
        Assert.Equal(
        [
            "response.created", "response.in_progress",
            "response.output_item.added", "response.reasoning_text.delta", "response.reasoning_text.done", "response.output_item.done",
            "response.output_item.added", "response.content_part.added", "response.output_text.delta", "response.output_text.done",
            "response.content_part.done", "response.output_item.done",
            "response.completed",
        ], shape);
        string text = string.Concat(events.Where(e => e.Name == "response.output_text.delta").Select(e => (string?)e.Data!["delta"]));
        Assert.Equal("It is 4.", text);
        Assert.Equal("2 + 2 = 4", string.Concat(events.Where(e => e.Name == "response.reasoning_text.delta").Select(e => (string?)e.Data!["delta"])));
        JsonNode final = events[^1].Data!["response"]!;
        Assert.Equal(text, OutputText(final));
        Assert.Equal(text, (string?)events.Single(e => e.Name == "response.output_text.done").Data!["text"]);
        // The streamed items are the final response's items.
        Assert.Equal((string?)events[2].Data!["item"]!["id"], (string?)final["output"]![0]!["id"]);
    }

    [Fact]
    public async Task FunctionCallAndItsOutputContinueThroughPreviousResponseId()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        JsonNode first = await PostOk(fx.Client, "/v1/responses", new
        {
            model = "x", input = "What is the weather in Paris?", tools = WeatherTool, tool_choice = "required",
            reasoning = new { effort = "none" }, max_output_tokens = 100,
        });
        JsonNode call = first["output"]!.AsArray().Single(i => (string?)i!["type"] == "function_call")!;
        Assert.Equal("get_weather", (string?)call["name"]);
        Assert.StartsWith("fc_", (string?)call["id"]);
        string callId = (string)call["call_id"]!;
        Assert.False(string.IsNullOrEmpty(callId));
        Assert.Equal("Paris", (string?)JsonNode.Parse((string)call["arguments"]!)!["city"]);
        Assert.EndsWith("<tool_call>\n", fx.Generator.Calls.Last().PromptText);

        fx.Generator.Reply = _ => "It is 21 degrees and sunny.";
        JsonNode second = await PostOk(fx.Client, "/v1/responses", new
        {
            model = "x", previous_response_id = (string)first["id"]!, tools = WeatherTool,
            input = new object[] { new { type = "function_call_output", call_id = callId, output = "{\"temperature_c\": 21, \"sky\": \"sunny\"}" } },
            reasoning = new { effort = "none" }, max_output_tokens = 60,
        });
        Assert.Equal((string?)first["id"], (string?)second["previous_response_id"]);
        Assert.Equal("It is 21 degrees and sunny.", OutputText(second));
        // The first turn (its input and call) starts the second's prompt, before the tool's output.
        string prompt = fx.Generator.Calls.Last().PromptText;
        Assert.Contains("What is the weather in Paris?", prompt);
        Assert.Contains("<tool_response>\n{\"temperature_c\": 21, \"sky\": \"sunny\"}\n</tool_response>", prompt);
        Assert.True((int)second["usage"]!["input_tokens_details"]!["cached_tokens"]! > 0);
    }

    [Fact]
    public async Task StoredResponsesCanBeFetchedAndDeleted()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        JsonNode r = await PostOk(fx.Client, "/v1/responses", new
        {
            model = "x", input = "Say hi.", reasoning = new { effort = "none" }, max_output_tokens = 8,
        });
        string id = (string)r["id"]!;
        JsonNode fetched = JsonNode.Parse(await fx.Client.GetStringAsync($"/v1/responses/{id}"))!;
        Assert.Equal("Hello!", OutputText(fetched));
        using HttpResponseMessage del = await fx.Client.DeleteAsync($"/v1/responses/{id}");
        Assert.Equal(HttpStatusCode.OK, del.StatusCode);
        Assert.True((bool)JsonNode.Parse(await del.Content.ReadAsStringAsync())!["deleted"]!);
        await AssertError(await fx.Client.GetAsync($"/v1/responses/{id}"), HttpStatusCode.NotFound, code: "not_found");
        await AssertError(await fx.Client.DeleteAsync($"/v1/responses/{id}"), HttpStatusCode.NotFound);
        (HttpStatusCode status, JsonNode body) = await Post(fx.Client, "/v1/responses", new { input = "x", previous_response_id = id });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("previous_response_not_found", (string?)body["error"]!["code"]);
    }

    [Fact]
    public async Task JsonSchemaTextFormatAndIncompleteStatus()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        const string city = """{"city": "Paris", "country": "France", "landmarks": []}""";
        fx.Generator.Reply = _ => city;
        JsonNode r = await PostOk(fx.Client, "/v1/responses", new
        {
            model = "x", input = "Tell me about Paris as JSON.", reasoning = new { effort = "none" }, max_output_tokens = 300,
            text = new { format = new { type = "json_schema", name = "city", strict = true, schema = JsonNode.Parse(StructuredOutputServerTests.City) } },
        });
        Assert.Equal(city, OutputText(r));
        Assert.True(fx.Generator.Calls.Last().Options.Grammar!.Matches(city));

        fx.Generator.Reply = _ => "The sea, the sea, the endless sea.";
        JsonNode cut = await PostOk(fx.Client, "/v1/responses", new
        {
            model = "x", input = "Write a long poem about the sea.", reasoning = new { effort = "none" }, max_output_tokens = 5,
        });
        Assert.Equal("incomplete", (string?)cut["status"]);
        Assert.Equal("max_output_tokens", (string?)cut["incomplete_details"]!["reason"]);
        Assert.Equal("The s", OutputText(cut));
        Assert.Null(fx.Generator.Calls.Last().Options.Grammar);
    }

    [Fact]
    public async Task UnsupportedInputsAre400()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        foreach (object body in new object[]
                 {
                     new { input = new[] { new { role = "user", content = new[] { new { type = "input_image", image_url = "http://x" } } } } },
                     new { input = "x", tools = new[] { new { type = "web_search" } } },
                     new { input = "x", reasoning = new { effort = "extreme" } },
                     new { input = "x", background = true },
                     new { model = "x" },
                 })
        {
            await AssertError(await fx.Client.PostAsync("/v1/responses", Json(body)), HttpStatusCode.BadRequest);
        }
        Assert.Empty(fx.Generator.Calls);
    }
}
