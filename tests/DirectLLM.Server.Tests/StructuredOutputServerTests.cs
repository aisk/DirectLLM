using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>response_format on /v1/chat/completions with Qwen3-0.6B: the answer parses and validates against the
/// schema, streamed or not, with thinking on and off (the reasoning stays free text).</summary>
[Collection("server")]
[Trait("Category", "Model")]
public class StructuredOutputServerTests(ServerFixture fx)
{
    private HttpClient Client
    {
        get
        {
            Skip.If(fx.Client == null, $"{ServerFixture.ModelPath} not found");
            return fx.Client!;
        }
    }

    public const string City = """
        {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}, "population_millions": {"type": "number"},
         "landmarks": {"type": "array", "items": {"type": "string"}, "maxItems": 3}}, "required": ["city", "country", "landmarks"]}
        """;

    public const string Sentiment = """
        {"type": "object", "properties": {"sentiment": {"enum": ["positive", "negative", "neutral"]}, "score": {"type": "integer"},
         "reason": {"anyOf": [{"type": "string"}, {"type": "null"}]}}, "required": ["sentiment", "score", "reason"]}
        """;

    private static Dictionary<string, object?> Body(string user, bool think, object responseFormat, bool stream = false) => new()
    {
        ["messages"] = new[] { new { role = "user", content = user } },
        ["enable_thinking"] = think,
        ["max_tokens"] = think ? 1500 : 300,
        ["seed"] = 3,
        ["stream"] = stream,
        ["response_format"] = responseFormat,
        ["cache_prompt"] = false,
    };

    private static object Format(string schema) =>
        new { type = "json_schema", json_schema = new { name = "answer", strict = true, schema = JsonNode.Parse(schema) } };

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task JsonSchemaAnswerValidates(bool think)
    {
        foreach ((string schema, string user) in new[]
                 {
                     (City, "Tell me about Paris as JSON."),
                     (Sentiment, "Classify the sentiment of: 'I love this phone, the battery lasts forever.'"),
                 })
        {
            JsonNode r = await PostOk(Client, "/v1/chat/completions", Body(user, think, Format(schema)));
            JsonNode choice = r["choices"]![0]!;
            string content = (string)choice["message"]!["content"]!;
            Assert.Equal("stop", (string?)choice["finish_reason"]);
            Assert.Null(JsonSchemaCheck.Validate(content, schema));
            if (think)
            {
                Assert.False(string.IsNullOrEmpty((string?)choice["message"]!["reasoning_content"]));
            }
        }
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task StreamedJsonSchemaAnswerValidates(bool think)
    {
        List<SseEvent> events = await PostSse(Client, "/v1/chat/completions", Body("Tell me about Paris as JSON.", think, Format(City), stream: true));
        Assert.Null(events[^1].Data); // [DONE]
        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        bool contentStarted = false;
        foreach (SseEvent e in events.SkipLast(1))
        {
            JsonNode delta = e.Data!["choices"]![0]!["delta"]!;
            if ((string?)delta["reasoning_content"] is string rc)
            {
                Assert.False(contentStarted, "reasoning after the answer started");
                reasoning.Append(rc);
            }
            if ((string?)delta["content"] is { Length: > 0 } c)
            {
                contentStarted = true;
                content.Append(c);
            }
        }
        string? finish = (string?)events[^2].Data!["choices"]![0]!["finish_reason"];
        Assert.True(JsonSchemaCheck.Validate(content.ToString(), City) is null, $"{finish}: {content}");
        Assert.Equal(think, reasoning.Length > 0);
    }

    [SkippableFact]
    public async Task JsonObjectModeGivesAnObject()
    {
        JsonNode r = await PostOk(Client, "/v1/chat/completions", Body("Give me a JSON object describing a cat.", think: false, new { type = "json_object" }));
        string content = (string)r["choices"]![0]!["message"]!["content"]!;
        Assert.IsType<JsonObject>(JsonNode.Parse(content));
    }

    [SkippableFact]
    public async Task SchemaErrorsAre400()
    {
        (HttpStatusCode status, JsonNode body) = await Post(Client, "/v1/chat/completions",
            Body("x", think: false, new { type = "json_schema", json_schema = new { schema = new { type = "string", not = new { } } } }));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("unsupported_schema", (string?)body["error"]!["code"]);
        var withTools = Body("x", think: false, Format(City));
        withTools["tools"] = new[] { new { type = "function", function = new { name = "f", parameters = new { type = "object" } } } };
        (status, body) = await Post(Client, "/v1/chat/completions", withTools);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("response_format", (string?)body["error"]!["param"]);
    }
}
