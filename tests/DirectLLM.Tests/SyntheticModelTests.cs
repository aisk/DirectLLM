using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Every <see cref="SyntheticModels"/> model loads through its family, decodes on the CPU (deterministic,
/// finite logits, generation stops at the token budget) and, with a GPU, gives the CPU's logits. The weights are
/// random, so the text means nothing; what is checked is that each family's loader, blocks and kernels run together
/// and agree across devices. No model download: these run on a fresh clone and in CI.</summary>
public class SyntheticModelTests(ITestOutputHelper output)
{
    public static TheoryData<string> Models => [.. SyntheticModels.All.Keys];

    private static readonly int[] Prompt = [10, 200, 33, 77, 5, 150, 90, 250, 1, 64, 128, 17];

    [Theory]
    [InlineData("qwen3", "Qwen3", ChatTemplateKind.Qwen3)]
    [InlineData("qwen3-quantmix", "Qwen3", ChatTemplateKind.Qwen3)]
    [InlineData("qwen3-bf16", "Qwen3", ChatTemplateKind.Qwen3)]
    [InlineData("qwen2", "Qwen2", ChatTemplateKind.Qwen25)]
    [InlineData("llama", "Llama", ChatTemplateKind.Llama3)]
    [InlineData("granite", "Granite", ChatTemplateKind.Granite)]
    [InlineData("qwen3-grouped", "Qwen3", ChatTemplateKind.Qwen3)]
    [InlineData("qwen3moe", "Qwen3", ChatTemplateKind.Qwen3)]
    [InlineData("qwen35moe", "Qwen3.5", ChatTemplateKind.Qwen35)]
    public void ResolvesTheFamily(string model, string family, Enum kindArg)
    {
        ChatTemplateKind kind = (ChatTemplateKind)kindArg;
        using GgufFile f = GgufFile.Open(SyntheticModels.All[model]());
        (IModelArchitecture arch, ModelConfig c) = ModelArchitectures.Resolve(f);
        Assert.Equal(family, arch.Name);
        Assert.Equal(kind, arch.ChatTemplate(null).Kind);
        Assert.Equal(SyntheticModels.Embd, c.EmbeddingLength);
        Assert.Equal(256 + SyntheticModels.SpecialTokens.Count, c.VocabSize);
        Assert.Equal(model is "qwen3moe" or "qwen35moe", c.IsMoe);
        Assert.Equal(model == "qwen35moe", c.Linear is not null && c.HasSharedExpert);
    }

    /// <summary>The quant mix has one matrix of every type the CPU dequantizes.</summary>
    [Fact]
    public void QuantMixHasEveryType()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3QuantMix);
        var types = f.Tensors.Where(t => t.Name.StartsWith("blk.", StringComparison.Ordinal) && t.Dims.Length == 2)
            .Select(t => t.Type).ToHashSet();
        Assert.Equal(SyntheticModels.QuantMixTypes.Order(), types.Order());
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void DecodesOnTheCpu(string model)
    {
        using Engine engine = Engine.Load(SyntheticModels.All[model](),
            new EngineOptions { Context = 256, Device = ComputeDevice.Cpu, Log = _ => { } });
        int vocab = engine.Config.VocabSize;
        float[] a, b;
        using (Session s = engine.CreateSession())
        {
            a = s.EvalAll(Prompt);
        }
        using (Session s = engine.CreateSession())
        {
            b = s.EvalAll(Prompt);
        }
        Assert.Equal(Prompt.Length * vocab, a.Length);
        Assert.All(a, v => Assert.True(float.IsFinite(v)));
        Assert.Equal(a, b);
        Assert.True(a.Distinct().Count() > vocab, "the logits do not depend on the tokens");

        using Session g = engine.CreateSession();
        int[] tokens = g.Generate(Prompt.ToList(), SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 8 })
            .Select(p => p.Token).Where(t => t >= 0).ToArray(); // -1: the detokenizer's tail
        output.WriteLine($"{model}: {string.Join(" ", tokens)}");
        Assert.InRange(tokens.Length, 1, 8);
        Assert.All(tokens, t => Assert.InRange(t, 0, vocab - 1));
    }
}

/// <summary>The synthetic models on the GPU against the CPU, teacher-forced on one prompt.</summary>
public abstract class SyntheticModelDeviceChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private static readonly int[] Prompt = [10, 200, 33, 77, 5, 150, 90, 250, 1, 64, 128, 17, 3, 99, 180, 42];

    [SkippableTheory]
    [MemberData(nameof(SyntheticModelTests.Models), MemberType = typeof(SyntheticModelTests))]
    public void GpuMatchesCpu(string model)
    {
        fixture.Require();
        string path = SyntheticModels.All[model]();
        float[] Logits(ComputeDevice device)
        {
            using Engine engine = Engine.Load(path, new EngineOptions
            {
                Context = 256,
                Device = device,
                AdapterIndex = device == ComputeDevice.Gpu ? fixture.AdapterIndex : null,
                Log = _ => { },
            });
            Assert.Equal(device, engine.Backend);
            using Session s = engine.CreateSession();
            return s.EvalAll(Prompt);
        }
        float[] cpu = Logits(ComputeDevice.Cpu), gpu = Logits(ComputeDevice.Gpu);
        double err = QuantRandom.RmsRelError(gpu, cpu);
        output.WriteLine($"{model}: rms rel err of the logits {err:E2}");
        // Measured 1.8e-2 to 3.8e-2 (the CPU quantizes activations to Q8_K, the GPU does not); wiring mistakes give O(1).
        Assert.True(err < 8e-2, $"{model}: rms rel err {err}");
    }
}

/// <summary><see cref="SyntheticModelDeviceChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class SyntheticModelGpuTests(GpuFixture fixture, ITestOutputHelper output) : SyntheticModelDeviceChecks(fixture, output);

/// <summary><see cref="SyntheticModelDeviceChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class SyntheticModelWarpTests(WarpFixture fixture, ITestOutputHelper output) : SyntheticModelDeviceChecks(fixture, output);
