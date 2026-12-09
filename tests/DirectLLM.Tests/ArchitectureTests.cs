using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Tests;

/// <summary>The architecture lookup (<see cref="ModelArchitectures"/>) and the per-family choices that need no model.</summary>
public class ArchitectureTests
{
    [Fact]
    public void ResolvesEveryGgufName()
    {
        Assert.Equal(["qwen3", "qwen3moe", "qwen35", "qwen35moe", "qwen4exp"], ModelArchitectures.SupportedNames);
        Assert.IsType<Qwen3Architecture>(ModelArchitectures.For("qwen3moe"));
        Assert.IsType<Qwen35Architecture>(ModelArchitectures.For("qwen35moe"));
        Assert.IsType<Qwen4Architecture>(ModelArchitectures.For("qwen4exp"));
        var e = Assert.Throws<NotSupportedException>(() => ModelArchitectures.For("llama"));
        Assert.Equal("Architecture 'llama' is not supported (supported: qwen3, qwen3moe, qwen35, qwen35moe, qwen4exp)",
            e.Message);
    }

    [Fact]
    public void TemplatesAndSamplingDefaults()
    {
        Assert.Equal(ChatTemplateKind.Qwen3, ModelArchitectures.For("qwen3").ChatTemplate(null));
        Assert.Equal(ChatTemplateKind.Qwen35, ModelArchitectures.For("qwen35").ChatTemplate("<|im_start|>"));
        Assert.Equal(ChatTemplateKind.Qwen4, ModelArchitectures.For("qwen4exp").ChatTemplate(null));
        foreach (IModelArchitecture a in ModelArchitectures.All)
        {
            Assert.Equal(SamplingOptions.Qwen3Thinking, a.DefaultSampling(thinking: true));
            Assert.Equal(SamplingOptions.Qwen3NoThinking, a.DefaultSampling(thinking: false));
        }
    }
}
