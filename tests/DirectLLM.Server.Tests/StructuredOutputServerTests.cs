using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Server.Tests.Fakes;
using static DirectLLM.Server.Tests.ApiTestSupport;

namespace DirectLLM.Server.Tests;

/// <summary>response_format on /v1/chat/completions: the grammar each form compiles to reaches the generator (with
/// thinking on and off; the reasoning stays free text), and bad schemas are 400s. That the sampler keeps to the grammar
/// is the engine's (GrammarTests) and the end-to-end tests' concern; here the replies are scripted.</summary>
public class StructuredOutputServerTests
{
    public const string City = """
        {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"}, "population_millions": {"type": "number"},
         "landmarks": {"type": "array", "items": {"type": "string"}, "maxItems": 3}}, "required": ["city", "country", "landmarks"]}
        """;

    public const string Sentiment = """
        {"type": "object", "properties": {"sentiment": {"enum": ["positive", "negative", "neutral"]}, "score": {"type": "integer"},
         "reason": {"anyOf": [{"type": "string"}, {"type": "null"}]}}, "required": ["sentiment", "score", "reason"]}
        """;

    private const string ParisJson = """{"city": "Paris", "country": "France", "landmarks": ["Eiffel Tower", "Louvre"]}""";

    private static Dictionary<string, object?> Body(string user, bool think, object responseFormat, bool stream = false) => new()
    {
        ["messages"] = new[] { new { role = "user", content = user } },
        ["enable_thinking"] = think,
        ["max_tokens"] = 300,
        ["stream"] = stream,
        ["response_format"] = responseFormat,
    };

    private static object Format(string schema) =>
        new { type = "json_schema", json_schema = new { name = "answer", strict = true, schema = JsonNode.Parse(schema) } };

    private static string Reply(bool think, string json) => think ? $"<think>\nThe user wants JSON.\n</think>\n\n{json}" : json;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task JsonSchemaReachesTheGenerator(bool think)
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        foreach ((string schema, string json, string bad) in new[]
                 {
                     (City, ParisJson, """{"city": "Paris"}"""),
                     (Sentiment, """{"sentiment": "positive", "score": 9, "reason": null}""", """{"sentiment": "great", "score": 9, "reason": null}"""),
                 })
        {
            fx.Generator.Reply = _ => Reply(think, json);
            JsonNode r = await PostOk(fx.Client, "/v1/chat/completions", Body("Answer as JSON.", think, Format(schema)));
            JsonNode choice = r["choices"]![0]!;
            Assert.Equal(json, (string?)choice["message"]!["content"]);
            Assert.Null(JsonSchemaCheck.Validate(json, schema));
            Assert.Equal(think ? "The user wants JSON." : null, (string?)choice["message"]!["reasoning_content"]);
            Grammar grammar = fx.Generator.Calls.Last().Options.Grammar!;
            Assert.True(grammar.Matches(json));
            Assert.False(grammar.Matches(bad));
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task StreamedJsonSchemaReplyKeepsTheReasoningFirst(bool think)
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => Reply(think, ParisJson);
        List<SseEvent> events = await PostSse(fx.Client, "/v1/chat/completions", Body("Tell me about Paris as JSON.", think, Format(City), stream: true));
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
        Assert.Equal(ParisJson, content.ToString());
        Assert.Equal(think, reasoning.Length > 0);
        Assert.NotNull(fx.Generator.Calls.Last().Options.Grammar);
    }

    [Fact]
    public async Task JsonObjectModeAndLlamaCppsJsonSchema()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        fx.Generator.Reply = _ => """{"name": "Tom"}""";
        await PostOk(fx.Client, "/v1/chat/completions", Body("Describe a cat as JSON.", think: false, new { type = "json_object" }));
        Assert.Same(Grammar.JsonObject, fx.Generator.Calls.Last().Options.Grammar);

        // json_object with llama.cpp's "schema" beside it, and llama.cpp's top-level json_schema.
        await PostOk(fx.Client, "/v1/chat/completions", Body("x", think: false, new { type = "json_object", schema = JsonNode.Parse(City) }));
        Assert.False(fx.Generator.Calls.Last().Options.Grammar!.Matches("""{"name": "Tom"}"""));
        var top = Body("x", think: false, new { type = "text" });
        top["json_schema"] = JsonNode.Parse(City);
        await PostOk(fx.Client, "/v1/chat/completions", top);
        Assert.True(fx.Generator.Calls.Last().Options.Grammar!.Matches(ParisJson));

        // type text: no grammar.
        await PostOk(fx.Client, "/v1/chat/completions", Body("x", think: false, new { type = "text" }));
        Assert.Null(fx.Generator.Calls.Last().Options.Grammar);
    }

    [Fact]
    public async Task SchemaErrorsAre400()
    {
        await using FakeServer fx = await FakeServer.StartAsync();
        (HttpStatusCode status, JsonNode body) = await Post(fx.Client, "/v1/chat/completions",
            Body("x", think: false, new { type = "json_schema", json_schema = new { schema = new { type = "string", not = new { } } } }));
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("unsupported_schema", (string?)body["error"]!["code"]);
        var withTools = Body("x", think: false, Format(City));
        withTools["tools"] = new[] { new { type = "function", function = new { name = "f", parameters = new { type = "object" } } } };
        (status, body) = await Post(fx.Client, "/v1/chat/completions", withTools);
        Assert.Equal(HttpStatusCode.BadRequest, status);
        Assert.Equal("response_format", (string?)body["error"]!["param"]);
        Assert.Empty(fx.Generator.Calls);
    }
}
