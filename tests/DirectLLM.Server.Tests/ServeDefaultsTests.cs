using System.Text.Json;
using DirectLLM.Runtime;

namespace DirectLLM.Server.Tests;

/// <summary>dllm serve's sampling and thinking flags are per-field defaults: each request starts from the model's preset
/// for its own thinking mode, the server's fields replace the preset's, and the request's fields replace both.
/// Parsing only (Qwen3 0.6B's tokenizer and presets); nothing is generated.</summary>
[Collection("server")]
[Trait("Category", "Model")]
public class ServeDefaultsTests(ServerFixture fx)
{
    private Engine Engine => fx.Engine ?? throw new SkipException($"{ServerFixture.ModelPath} not found");

    private static JsonElement Body(string json) => JsonDocument.Parse(json).RootElement;

    private const string Messages = """ "messages": [{"role": "user", "content": "hi"}] """;

    private GenerationRequest Chat(DirectLlmServerOptions options, string fields = "") =>
        OpenAiRequest.ParseChat(Body($$"""{ {{Messages}} {{(fields.Length > 0 ? "," + fields : "")}} }"""), Engine, options);

    [SkippableFact]
    public void ServeDefaultsReplaceOnlyTheirFieldsOfEachRequestsPreset()
    {
        var options = new DirectLlmServerOptions { Sampling = new SamplingOverrides { Seed = 1, TopK = 5 }, Log = null };
        // The preset still follows each request's thinking mode (Qwen3: 0.6 thinking, 0.7 without).
        GenerationRequest off = Chat(options, """ "enable_thinking": false """);
        Assert.False(off.Thinking);
        Assert.Equal(SamplingOptions.Qwen3NoThinking with { Seed = 1, TopK = 5 }, off.Sampling);
        GenerationRequest on = Chat(options, """ "enable_thinking": true """);
        Assert.True(on.Thinking);
        Assert.Equal(SamplingOptions.Qwen3Thinking with { Seed = 1, TopK = 5 }, on.Sampling);
        GenerationRequest effortOff = Chat(options, """ "reasoning_effort": "off" """);
        Assert.False(effortOff.Thinking);
        Assert.Equal(SamplingOptions.Qwen3NoThinking with { Seed = 1, TopK = 5 }, effortOff.Sampling);
    }

    [SkippableFact]
    public void RequestFieldsOverrideTheServeDefaults()
    {
        var options = new DirectLlmServerOptions { Sampling = new SamplingOverrides { Temperature = 0.3f, TopK = 5, Seed = 1 }, Log = null };
        GenerationRequest r = Chat(options, """ "temperature": 0.9, "top_k": 7, "enable_thinking": false """);
        Assert.Equal(SamplingOptions.Qwen3NoThinking with { Temperature = 0.9f, TopK = 7, Seed = 1 }, r.Sampling);
        GenerationRequest plain = Chat(options, """ "enable_thinking": false """);
        Assert.Equal(SamplingOptions.Qwen3NoThinking with { Temperature = 0.3f, TopK = 5, Seed = 1 }, plain.Sampling);
    }

    [SkippableFact]
    public void TheServeReasoningEffortIsADefaultEachRequestCanOverride()
    {
        var options = new DirectLlmServerOptions { ReasoningEffort = ReasoningEffort.Off, Log = null };
        GenerationRequest byDefault = Chat(options);
        Assert.False(byDefault.Thinking);
        Assert.Equal(SamplingOptions.Qwen3NoThinking, byDefault.Sampling);
        GenerationRequest on = Chat(options, """ "enable_thinking": true """);
        Assert.True(on.Thinking);
        Assert.Equal(SamplingOptions.Qwen3Thinking, on.Sampling);
        GenerationRequest high = Chat(options, """ "chat_template_kwargs": {"reasoning_effort": "high"} """);
        Assert.True(high.Thinking);
        Assert.Equal(SamplingOptions.Qwen3Thinking, high.Sampling);

        // Without a server default, a request with neither field thinks.
        Assert.True(Chat(new DirectLlmServerOptions { Log = null }).Thinking);
    }

    [SkippableFact]
    public void ConflictingOrUnknownEffortsAreBadRequests()
    {
        var options = new DirectLlmServerOptions { Log = null };
        ApiException conflict = Assert.Throws<ApiException>(() => Chat(options, """ "enable_thinking": false, "reasoning_effort": "high" """));
        Assert.Equal(400, conflict.Status);
        Assert.Equal("reasoning_effort", conflict.Param);
        Assert.Equal(400, Assert.Throws<ApiException>(() => Chat(options, """ "reasoning_effort": "medium" """)).Status);
    }

    [SkippableFact]
    public void TextCompletionsStartFromTheNonThinkingPresetUnderTheServeDefaults()
    {
        var options = new DirectLlmServerOptions { Sampling = new SamplingOverrides { Temperature = 0.3f }, Log = null };
        GenerationRequest r = OpenAiRequest.ParseCompletion(Body("""{"prompt": "Once upon a time"}"""), Engine, options);
        Assert.Equal(SamplingOptions.Qwen3NoThinking with { Temperature = 0.3f }, r.Sampling);
        GenerationRequest own = OpenAiRequest.ParseCompletion(Body("""{"prompt": "Once upon a time", "temperature": 1.1}"""), Engine, options);
        Assert.Equal(1.1f, own.Sampling.Temperature);
    }
}
