using System.Diagnostics;
using System.Text;
using DirectLLM.Gguf;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The JSON schema grammars and the token mask, without a model (the mask tests read only a tokenizer).</summary>
public class GrammarTests(ITestOutputHelper output)
{
    public const string Person = """
        {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "email": {"type": "string"}},
         "required": ["name", "age"]}
        """;

    public const string Colors = """
        {"type": "object", "properties": {
           "colors": {"type": "array", "items": {"type": "string", "enum": ["red", "green", "blue"]}, "minItems": 1, "maxItems": 3},
           "count": {"type": "number"}},
         "required": ["colors", "count"]}
        """;

    public const string Answer = """
        {"type": "object", "properties": {"answer": {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "sure": {"type": "boolean"}},
         "required": ["answer", "sure"]}
        """;

    public const string Todos = """
        {"$defs": {"item": {"type": "object", "properties": {"title": {"type": "string"}, "done": {"type": "boolean"}}, "required": ["title", "done"]}},
         "type": "object", "properties": {"todos": {"type": "array", "items": {"$ref": "#/$defs/item"}, "maxItems": 3}}, "required": ["todos"]}
        """;

    [Theory]
    [InlineData(Person, """{"name": "Alice", "age": 30}""", true)]
    [InlineData(Person, """{"name":"Al\"iceé","age":-3,"email":"a@b.c"}""", true)]
    [InlineData(Person, "\n{\n  \"name\": \"Zoë 日本\",\n  \"age\": 0\n}\n", true)]
    [InlineData(Person, """{"age": 30, "name": "Alice"}""", false)] // declared order
    [InlineData(Person, """{"name": "Alice"}""", false)] // age is required
    [InlineData(Person, """{"name": "Alice", "age": 30.5}""", false)]
    [InlineData(Person, """{"name": "Alice", "age": 030}""", false)]
    [InlineData(Person, """{"name": "Alice", "age": 30, "x": 1}""", false)] // no additional properties
    [InlineData(Person, """{"name": "A\x", "age": 1}""", false)]
    [InlineData(Colors, """{"colors": ["red", "blue"], "count": 2.5e3}""", true)]
    [InlineData(Colors, """{"colors": [], "count": 1}""", false)]
    [InlineData(Colors, """{"colors": ["red", "red", "red", "red"], "count": 1}""", false)]
    [InlineData(Colors, """{"colors": ["pink"], "count": 1}""", false)]
    [InlineData(Answer, """{"answer": null, "sure": false}""", true)]
    [InlineData(Answer, """{"answer": 42, "sure": true}""", true)]
    [InlineData(Answer, """{"answer": "42", "sure": true}""", false)]
    [InlineData(Todos, """{"todos": [{"title": "a", "done": true}, {"title": "b", "done": false}]}""", true)]
    [InlineData(Todos, """{"todos": [{"title": "a"}]}""", false)]
    [InlineData("{}", """[1, {"a": [null, true, "x"]}, -0.5]""", true)]
    [InlineData("true", "\"anything\"", true)]
    [InlineData("""{"type": "string", "const": "x"}""", "\"x\"", true)]
    [InlineData("""{"type": ["string", "null"]}""", "null", true)]
    [InlineData("""{"type": "string", "nullable": true}""", "null", true)]
    [InlineData("""{"type": "object", "additionalProperties": {"type": "integer"}}""", """{"a": 1, "b": 2}""", true)]
    [InlineData("""{"type": "object", "additionalProperties": {"type": "integer"}}""", """{"a": "1"}""", false)]
    [InlineData("""{"type": "object", "properties": {"a": {"type": "integer"}}, "additionalProperties": true}""", """{"a": 1, "b": [2]}""", true)]
    [InlineData("""{"type": "object", "properties": {"next": {"$ref": "#"}}}""", """{"next": {"next": {}}}""", true)]
    public void SchemaGrammarAcceptsExactlyTheValidTexts(string schema, string text, bool valid)
    {
        Grammar g = Grammar.FromJsonSchema(schema);
        Assert.Equal(valid, g.Matches(text));
        if (valid)
        {
            // The independent validator agrees.
            Assert.Null(JsonSchemaCheck.Validate(text, schema));
        }
    }

    [Fact]
    public void JsonObjectModeAcceptsObjectsOnly()
    {
        Assert.True(Grammar.JsonObject.Matches("""{"a": [1, 2, {"b": null}]}"""));
        Assert.True(Grammar.JsonObject.Matches("{}"));
        Assert.False(Grammar.JsonObject.Matches("[1]"));
        Assert.False(Grammar.JsonObject.Matches("\"x\""));
    }

    [Fact]
    public void WhitespaceIsBounded()
    {
        Grammar g = Grammar.FromJsonSchema("""{"type": "integer"}""");
        Assert.True(g.Matches(new string(' ', 32) + "1"));
        Assert.False(g.Matches(new string(' ', 33) + "1"));
    }

    [Theory]
    [InlineData("""{"not": {"type": "string"}}""")]
    [InlineData("""{"allOf": [{"type": "string"}, {"minLength": 1}]}""")]
    [InlineData("""{"$ref": "https://example.com/schema"}""")]
    [InlineData("""{"$ref": "#/$defs/missing"}""")]
    [InlineData("""{"type": "strin"}""")]
    [InlineData("false")]
    [InlineData("{")]
    public void UnsupportedSchemasAreRejected(string schema)
    {
        Assert.Throws<JsonSchemaException>(() => Grammar.FromJsonSchema(schema));
    }

    private static BpeTokenizer Tokenizer(string path)
    {
        using GgufFile f = GgufFile.Open(TestModels.Require(path));
        return BpeTokenizer.FromGguf(f);
    }

    /// <summary>The trie walk allows exactly the tokens a token-by-token check allows, in states that cover the
    /// grammar's kinds of position (structure, keys, string contents, numbers, the end), and is fast enough for a
    /// 150K vocabulary.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void MaskMatchesTokenByTokenCheck()
    {
        BpeTokenizer tok = Tokenizer(TestModels.Qwen3_06B);
        Grammar g = Grammar.FromJsonSchema(Todos);
        var sw = Stopwatch.StartNew();
        TokenTrie trie = TokenTrie.For(tok);
        output.WriteLine($"trie: {trie.NodeCount} nodes for {tok.VocabSize} tokens, built in {sw.Elapsed.TotalMilliseconds:F0} ms");
        string[] prefixes = ["", "{", "{\"to", "{\"todos\": [", "{\"todos\": [{\"title\": \"bu", "{\"todos\": [{\"title\": \"buy milk\", \"done\": tr",
            "{\"todos\": []", "{\"todos\": []}"];
        foreach (string prefix in prefixes)
        {
            var c = new TokenConstraint(g, tok);
            foreach (byte b in Encoding.UTF8.GetBytes(prefix))
            {
                // Byte by byte through the byte tokens would need the byte token ids; walk the matcher instead.
                Assert.True(c.AdvanceBytes([b]), prefix);
            }
            sw.Restart();
            ulong[] mask = c.ComputeMask(c.State);
            double coldMs = sw.Elapsed.TotalMilliseconds;
            sw.Restart();
            const int reps = 5;
            for (int i = 0; i < reps; i++)
            {
                c.ComputeMask(c.State);
            }
            double warmMs = sw.Elapsed.TotalMilliseconds / reps;
            int allowed = 0;
            for (int t = 0; t < tok.VocabSize; t++)
            {
                bool inMask = (mask[t >> 6] & (1UL << (t & 63))) != 0;
                Assert.True(inMask == c.Allows(t), $"{prefix}: token {t} '{tok.TokenText(t)}' mask {inMask}");
                allowed += inMask ? 1 : 0;
            }
            output.WriteLine($"{prefix,-50} allowed {allowed,6}, mask {coldMs,6:F2} ms cold, {warmMs,6:F2} ms warm");
        }
    }
}

/// <summary>Constrained generation on real models: the answer parses and validates against the schema, with thinking
/// on and off. The random-weight Qwen4 model shows the grammar holds whatever the logits say. On the GPU when there is
/// one, so in the gpu collection.</summary>
[Collection("gpu")]
[Trait("Category", "Model")]
public class GrammarGenerationTests(ITestOutputHelper output)
{
    public static IEnumerable<object[]> Cases()
    {
        foreach (string model in new[] { "qwen3", "qwen35", "qwen4-tiny" })
        {
            foreach (bool think in new[] { false, true })
            {
                yield return [model, think];
            }
        }
    }

    private static readonly (string Schema, string Prompt)[] Schemas =
    [
        (GrammarTests.Person, "Give me a JSON object for a person called Alice who is 30 years old."),
        (GrammarTests.Colors, "List up to three primary colours of light as JSON, and their count."),
        (GrammarTests.Answer, "What is 6 times 7? Answer as JSON."),
        (GrammarTests.Todos, "Make a JSON to-do list with two items for a weekend."),
    ];

    private static string ModelPath(string model) => model switch
    {
        "qwen3" => TestModels.Qwen3_06B,
        "qwen35" => TestModels.Qwen35_08B,
        _ => TestModels.Qwen4Tiny,
    };

    [SkippableTheory]
    [MemberData(nameof(Cases))]
    public void AnswerFollowsTheSchema(string model, bool think)
    {
        string path = TestModels.Require(ModelPath(model));
        bool trained = model != "qwen4-tiny";
        Skip.If(think && trained && !GpuGate.Available, "four replies of up to 3500 tokens take many minutes on the CPU");
        using Engine engine = Engine.Load(path, new EngineOptions
        {
            Context = 4096,
            // The tiny Qwen4 cannot run on the GPU (dimensions that are not multiples of 32).
            Device = GpuGate.Available && trained ? ComputeDevice.Gpu : ComputeDevice.Cpu,
            Log = _ => { },
        });
        using Session session = engine.CreateSession();
        int overthought = 0;
        foreach ((string schema, string prompt) in Schemas)
        {
            IReadOnlyList<int> tokens = session.BuildChatPrompt(
                [ChatMessage.System("Reply with JSON only."), ChatMessage.User(prompt)], think ? ReasoningEffort.Low : ReasoningEffort.Off);
            var options = new GenerationOptions { MaxTokens = think && trained ? 3500 : 300, RenderSpecial = false, Grammar = Grammar.FromJsonSchema(schema) };
            SamplingOptions sampling = engine.Architecture.DefaultSampling(think) with { Seed = 1 };
            var answer = new StringBuilder();
            int reasoningTokens = 0;
            var sw = Stopwatch.StartNew();
            foreach (TokenPiece p in session.Generate(tokens, sampling, options))
            {
                if (p.IsReasoning)
                {
                    reasoningTokens++;
                }
                else
                {
                    answer.Append(p.Text);
                }
            }
            double seconds = sw.Elapsed.TotalSeconds;
            GenerationStats stats = session.LastStats;
            TokenConstraint c = session.LastConstraint!;
            string text = answer.ToString().Trim();
            int answerTokens = Math.Max(1, stats.GeneratedTokens - reasoningTokens);
            output.WriteLine($"{model} think={think}: {stats.GeneratedTokens} tokens ({reasoningTokens} reasoning) in {seconds:F1}s, finish {stats.FinishReason}; " +
                $"{c.Checks} checks {c.CheckTime.TotalMilliseconds:F1} ms, {c.MasksComputed} masks computed + {c.MasksCached} cached " +
                $"{c.MaskTime.TotalMilliseconds:F1} ms => {(c.CheckTime + c.MaskTime).TotalMilliseconds / answerTokens:F3} ms per answer token");
            output.WriteLine($"  {text}");
            if (!trained)
            {
                // Random weights: the thinking may never end and the strings may run to the limit, but a finished
                // answer is valid.
                if (stats.FinishReason == FinishReason.Stop && (!think || reasoningTokens > 0) && text.Length > 0)
                {
                    Assert.Null(JsonSchemaCheck.Validate(text, schema));
                }
                continue;
            }
            if (think && stats.FinishReason == FinishReason.Length && text.Length == 0)
            {
                // The small models sometimes think past the limit; the grammar never started.
                overthought++;
                continue;
            }
            Assert.Equal(FinishReason.Stop, stats.FinishReason);
            if (think)
            {
                Assert.True(reasoningTokens > 0, "the reply did not think");
            }
            Assert.Null(JsonSchemaCheck.Validate(text, schema));
        }
        // Qwen3.5-0.8B thinks past the limit in about one reply of four (9 and 8 of 32 over eight seeds, in two builds that
        // differ in rounding), so any change of the numbers can move one seed's four replies from one such reply to two.
        Assert.True(overthought <= 2, $"{overthought} of {Schemas.Length} replies never got past their thinking");
    }
}
