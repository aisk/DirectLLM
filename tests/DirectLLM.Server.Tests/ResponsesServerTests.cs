using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>/v1/responses (OpenAI Responses API) with Qwen3-0.6B: response and item shapes, the streaming event
/// order, function calls, reasoning, structured output and previous_response_id.</summary>
[Collection("server")]
[Trait("Category", "Model")]
public class ResponsesServerTests(ServerFixture fx)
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
            type = "function", name = "get_weather", description = "Current weather of a city",
            parameters = new { type = "object", properties = new { city = new { type = "string" } }, required = new[] { "city" } },
        },
    ];

    private static string OutputText(JsonNode response) => string.Concat(response["output"]!.AsArray()
        .Where(i => (string?)i!["type"] == "message")
        .SelectMany(i => i!["content"]!.AsArray())
        .Where(c => (string?)c!["type"] == "output_text")
        .Select(c => (string?)c!["text"]));

    [SkippableFact]
    public async Task StringInputGivesAMessage()
    {
        JsonNode r = await PostOk(Client, "/v1/responses", new
        {
            model = "x", input = "What is the capital of France? Answer in one word.", reasoning = new { effort = "none" }, temperature = 0,
            max_output_tokens = 20,
        });
        Assert.StartsWith("resp_", (string?)r["id"]);
        Assert.Equal("response", (string?)r["object"]);
        Assert.Equal("completed", (string?)r["status"]);
        Assert.Equal("qwen3-test", (string?)r["model"]);
        JsonArray output = r["output"]!.AsArray();
        Assert.Single(output);
        Assert.Equal("message", (string?)output[0]!["type"]);
        Assert.Equal("assistant", (string?)output[0]!["role"]);
        Assert.StartsWith("msg_", (string?)output[0]!["id"]);
        Assert.Contains("Paris", OutputText(r));
        JsonNode usage = r["usage"]!;
        Assert.True((int)usage["input_tokens"]! > 5);
        Assert.Equal((int)usage["input_tokens"]! + (int)usage["output_tokens"]!, (int)usage["total_tokens"]!);
        Assert.Equal(0, (int)usage["output_tokens_details"]!["reasoning_tokens"]!);
    }

    [SkippableFact]
    public async Task InstructionsMessagesAndReasoningSummary()
    {
        JsonNode r = await PostOk(Client, "/v1/responses", new
        {
            model = "x",
            instructions = "You are terse.",
            input = new object[]
            {
                new { role = "user", content = new[] { new { type = "input_text", text = "What is 12 * 3?" } } },
            },
            reasoning = new { effort = "low", summary = "auto" },
            temperature = 0,
            max_output_tokens = 600,
        });
        Assert.Equal("completed", (string?)r["status"]);
        JsonArray output = r["output"]!.AsArray();
        Assert.Equal("reasoning", (string?)output[0]!["type"]);
        Assert.StartsWith("rs_", (string?)output[0]!["id"]);
        string summary = (string)output[0]!["summary"]![0]!["text"]!;
        Assert.NotEmpty(summary);
        Assert.Equal(summary, (string?)output[0]!["content"]![0]!["text"]);
        Assert.Equal("message", (string?)output[1]!["type"]);
        Assert.Contains("36", OutputText(r));
        Assert.True((int)r["usage"]!["output_tokens_details"]!["reasoning_tokens"]! > 0);
        Assert.Equal("You are terse.", (string?)r["instructions"]);
    }

    [SkippableFact]
    public async Task StreamingEventsComeInOrder()
    {
        List<SseEvent> events = await PostSse(Client, "/v1/responses", new
        {
            model = "x", input = "What is 2 + 2?", reasoning = new { effort = "low" }, temperature = 0, max_output_tokens = 400, stream = true,
        });
        // Every event names its type, and the sequence numbers count up from 0.
        for (int i = 0; i < events.Count; i++)
        {
            Assert.Equal(events[i].Name, (string?)events[i].Data!["type"]);
            Assert.Equal(i, (int)events[i].Data!["sequence_number"]!);
        }
        string[] types = events.Select(e => e.Name!).ToArray();
        Assert.Equal("response.created", types[0]);
        Assert.Equal("response.in_progress", types[1]);
        Assert.Equal("response.completed", types[^1]);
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
        JsonNode final = events[^1].Data!["response"]!;
        Assert.Equal(text, OutputText(final));
        Assert.Equal(text, (string?)events.Single(e => e.Name == "response.output_text.done").Data!["text"]);
        Assert.Contains("4", text);
        // The streamed items are the final response's items.
        Assert.Equal((string?)events[2].Data!["item"]!["id"], (string?)final["output"]![0]!["id"]);
    }

    [SkippableFact]
    public async Task FunctionCallAndItsOutputContinueThroughPreviousResponseId()
    {
        JsonNode first = await PostOk(Client, "/v1/responses", new
        {
            model = "x", input = "What is the weather in Paris?", tools = WeatherTool, tool_choice = "required",
            reasoning = new { effort = "none" }, temperature = 0, max_output_tokens = 100,
        });
        JsonNode call = first["output"]!.AsArray().Single(i => (string?)i!["type"] == "function_call")!;
        Assert.Equal("get_weather", (string?)call["name"]);
        Assert.StartsWith("fc_", (string?)call["id"]);
        string callId = (string)call["call_id"]!;
        Assert.False(string.IsNullOrEmpty(callId));
        Assert.Equal("Paris", (string?)JsonNode.Parse((string)call["arguments"]!)!["city"]);

        JsonNode second = await PostOk(Client, "/v1/responses", new
        {
            model = "x", previous_response_id = (string)first["id"]!, tools = WeatherTool,
            input = new object[] { new { type = "function_call_output", call_id = callId, output = "{\"temperature_c\": 21, \"sky\": \"sunny\"}" } },
            reasoning = new { effort = "none" }, temperature = 0, max_output_tokens = 60,
        });
        Assert.Equal((string?)first["id"], (string?)second["previous_response_id"]);
        string answer = OutputText(second);
        Assert.True(answer.Contains("21") || answer.Contains("sunny", StringComparison.OrdinalIgnoreCase), answer);
        // The first turn's prompt is the start of the second's: its KV prefix is reused.
        Assert.True((int)second["usage"]!["input_tokens_details"]!["cached_tokens"]! > 0);
    }

    [SkippableFact]
    public async Task StoredResponsesCanBeFetchedAndDeleted()
    {
        JsonNode r = await PostOk(Client, "/v1/responses", new
        {
            model = "x", input = "Say hi.", reasoning = new { effort = "none" }, temperature = 0, max_output_tokens = 8,
        });
        string id = (string)r["id"]!;
        JsonNode fetched = JsonNode.Parse(await Client.GetStringAsync($"/v1/responses/{id}"))!;
        Assert.Equal(OutputText(r), OutputText(fetched));
        using HttpResponseMessage del = await Client.DeleteAsync($"/v1/responses/{id}");
        Assert.Equal(HttpStatusCode.OK, del.StatusCode);
        using HttpResponseMessage gone = await Client.GetAsync($"/v1/responses/{id}");
        Assert.Equal(HttpStatusCode.NotFound, gone.StatusCode);
        (HttpStatusCode status, JsonNode body) = await Post(Client, "/v1/responses", new { input = "x", previous_response_id = id });
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("previous_response_not_found", (string?)body["error"]!["code"]);
    }

    [SkippableFact]
    public async Task JsonSchemaTextFormatAndIncompleteStatus()
    {
        JsonNode r = await PostOk(Client, "/v1/responses", new
        {
            model = "x", input = "Tell me about Paris as JSON.", reasoning = new { effort = "none" }, temperature = 0, max_output_tokens = 300,
            text = new { format = new { type = "json_schema", name = "city", strict = true, schema = JsonNode.Parse(StructuredOutputServerTests.City) } },
        });
        Assert.Null(JsonSchemaCheck.Validate(OutputText(r), StructuredOutputServerTests.City));

        JsonNode cut = await PostOk(Client, "/v1/responses", new
        {
            model = "x", input = "Write a long poem about the sea.", reasoning = new { effort = "none" }, temperature = 0, max_output_tokens = 5,
        });
        Assert.Equal("incomplete", (string?)cut["status"]);
        Assert.Equal("max_output_tokens", (string?)cut["incomplete_details"]!["reason"]);
    }

    [SkippableFact]
    public async Task UnsupportedInputsAre400()
    {
        foreach (object body in new object[]
                 {
                     new { input = new[] { new { role = "user", content = new[] { new { type = "input_image", image_url = "http://x" } } } } },
                     new { input = "x", tools = new[] { new { type = "web_search" } } },
                     new { input = "x", reasoning = new { effort = "extreme" } },
                     new { input = "x", background = true },
                     new { model = "x" },
                 })
        {
            (HttpStatusCode status, JsonNode error) = await Post(Client, "/v1/responses", body);
            Assert.Equal(HttpStatusCode.BadRequest, status);
            Assert.False(string.IsNullOrEmpty((string?)error["error"]!["message"]));
        }
    }
}
