using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Tests;

/// <summary>The architecture lookup (<see cref="ModelArchitectures"/>) and the per-family choices that need no model.</summary>
public class ArchitectureTests
{
    [Fact]
    public void ResolvesEveryGgufName()
    {
        Assert.Equal(["qwen3", "qwen3moe", "qwen35", "qwen35moe", "qwen4exp", "qwen2", "llama", "granite"],
            ModelArchitectures.SupportedNames);
        Assert.IsType<LlamaArchitecture>(ModelArchitectures.For("llama"));
        Assert.IsType<Qwen3Architecture>(ModelArchitectures.For("qwen3moe"));
        Assert.IsType<Qwen35Architecture>(ModelArchitectures.For("qwen35moe"));
        Assert.IsType<Qwen4Architecture>(ModelArchitectures.For("qwen4exp"));
        var e = Assert.Throws<UnsupportedModelException>(() => ModelArchitectures.For("gemma4"));
        Assert.Equal(UnsupportedModelReason.Architecture, e.Reason);
        Assert.Equal(
            "Architecture 'gemma4' is not supported (supported: qwen3, qwen3moe, qwen35, qwen35moe, qwen4exp, qwen2, llama, granite)",
            e.Message);
    }

    [Fact]
    public void TemplatesAndSamplingDefaults()
    {
        Assert.Equal(ChatTemplateKind.Qwen3, ModelArchitectures.For("qwen3").ChatTemplate(null).Kind);
        Assert.Equal(ChatTemplateKind.Qwen35, ModelArchitectures.For("qwen35").ChatTemplate("<|im_start|>").Kind);
        Assert.Equal(ChatTemplateKind.Qwen4, ModelArchitectures.For("qwen4exp").ChatTemplate(null).Kind);
        Assert.Equal(SamplingOptions.Qwen3Thinking, ModelArchitectures.For("qwen3").DefaultSampling(thinking: true));
        Assert.Equal(SamplingOptions.Qwen3NoThinking, ModelArchitectures.For("qwen3moe").DefaultSampling(thinking: false));
        Assert.Equal(SamplingOptions.Qwen35Thinking, ModelArchitectures.For("qwen35").DefaultSampling(thinking: true));
        Assert.Equal(SamplingOptions.Qwen35NoThinking, ModelArchitectures.For("qwen35moe").DefaultSampling(thinking: false));
        // The model cards: Qwen4 thinking 1.0 / 0.95 / 20 / 0, non-thinking 0.7 / 0.8 / 20 with presence penalty 1.5.
        SamplingOptions q4 = ModelArchitectures.For("qwen4exp").DefaultSampling(thinking: true);
        Assert.Equal((1.0f, 0.95f, 20, 0f, 0f), (q4.Temperature, q4.TopP, q4.TopK, q4.MinP, q4.PresencePenalty));
        q4 = ModelArchitectures.For("qwen4exp").DefaultSampling(thinking: false);
        Assert.Equal((0.7f, 0.8f, 20, 0f, 1.5f), (q4.Temperature, q4.TopP, q4.TopK, q4.MinP, q4.PresencePenalty));
        SamplingOptions q35 = ModelArchitectures.For("qwen35").DefaultSampling(thinking: true);
        Assert.Equal((1.0f, 0.95f, 20, 0f, 1.5f), (q35.Temperature, q35.TopP, q35.TopK, q35.MinP, q35.PresencePenalty));
    }
}
