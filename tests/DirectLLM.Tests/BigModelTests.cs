using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using DirectLLM.Vision;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

// The 35B models, one class per model and device: each class runs every test of one shared engine
// (BigEngines.Shared): the session tests, the teacher-forced parity against llama.cpp and, for Qwen4 on the GPU, the
// vision chat. Grouped by engine, a chunk loads each engine once whatever order the gpu collection runs its classes
// in. Slow; in the gpu collection, so one big model is loaded at a time.

public sealed class Qwen35BigCpuFixture() : SessionModelFixture(TestModels.Qwen35_35B_A3B, ComputeDevice.Cpu,
    slow: true, shared: true, tolerance: 2e-2f)
{
}

public sealed class Qwen35BigGpuFixture() : SessionModelFixture(TestModels.Qwen35_35B_A3B, ComputeDevice.Gpu,
    slow: true, shared: true, maxKl: 0.05, gpuDecodeMisses: true)
{
}

public sealed class Qwen4BigCpuFixture() : SessionModelFixture(TestModels.Qwen4_35B_A3B, ComputeDevice.Cpu,
    slow: true, shared: true, tolerance: 2e-2f)
{
}

public sealed class Qwen4BigGpuFixture() : SessionModelFixture(TestModels.Qwen4_35B_A3B, ComputeDevice.Gpu,
    slow: true, shared: true, maxKl: 0.05, gpuDecodeMisses: true)
{
}

/// <summary>Qwen3.5-35B-A3B on the CPU.</summary>
[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Model")]
[Trait("Category", "Huge")]
[Trait(HugeModel.Trait, HugeModel.Qwen35)]
public class Qwen35BigCpuSessionTests(Qwen35BigCpuFixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen35BigCpuFixture>
{
    /// <summary>qwen35moe on the CPU against llama.cpp: routed experts plus the gated shared expert.</summary>
    [SkippableFact]
    public void TeacherForcedLogits()
    {
        Fixture.Require();
        ParityReport r = ParityTests.RunShared(Output, Fixture.ModelPath, 256, 1, Fixture.Backend);
        new ParityBounds(MinTop1: 0.95, MaxMedianKl: 1e-3).Check(r);
    }
}

/// <summary>Qwen3.5-35B-A3B on the GPU with the planner's placement.</summary>
[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Huge")]
[Trait(HugeModel.Trait, HugeModel.Qwen35)]
public class Qwen35BigGpuSessionTests(Qwen35BigGpuFixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen35BigGpuFixture>
{
    /// <summary>Against llama.cpp on the CPU, every layer on the GPU (the expert cache with uploads).</summary>
    [SkippableFact]
    public void TeacherForcedLogits()
    {
        Fixture.Require();
        ParityReport r = ParityTests.RunShared(Output, Fixture.ModelPath, 256, 1, Fixture.Backend);
        new ParityBounds(MinTop1: 0.95, MaxMedianKl: 1e-3).Check(r);
    }
}

/// <summary>Qwen4-35B-A3B on the CPU.</summary>
[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Model")]
[Trait("Category", "Huge")]
[Trait(HugeModel.Trait, HugeModel.Qwen4)]
public class Qwen4BigCpuSessionTests(Qwen4BigCpuFixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen4BigCpuFixture>
{
    /// <summary>Q4_K_M (bartowski) against llama.cpp on the CPU. Measured with batches of 256: KL mean 3.4e-2,
    /// median 2.7e-4, top-1 94.5%; llama.cpp against itself with another micro-batch: mean 1.6e-2, median 3.2e-4,
    /// top-1 95.3%.</summary>
    [SkippableFact]
    public void TeacherForcedLogits()
    {
        Fixture.Require();
        ParityReport r = ParityTests.RunShared(Output, Fixture.ModelPath, 256, 1, Fixture.Backend);
        new ParityBounds(MinTop1: 0.92, MaxMeanKl: 0.1, MaxMedianKl: 1e-3).Check(r);
    }
}

/// <summary>Qwen4-35B-A3B on the GPU with the default placement (every layer on the GPU, VRAM expert cache) and its
/// vision encoder.</summary>
[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Huge")]
[Trait(HugeModel.Trait, HugeModel.Qwen4)]
public class Qwen4BigGpuSessionTests(Qwen4BigGpuFixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen4BigGpuFixture>
{
    /// <summary>Against llama.cpp on the CPU.</summary>
    [SkippableFact]
    public void TeacherForcedLogits()
    {
        Fixture.Require();
        ParityReport r = ParityTests.RunShared(Output, Fixture.ModelPath, 256, 1, Fixture.Backend);
        new ParityBounds(MinTop1: 0.92, MaxMeanKl: 0.1, MaxMedianKl: 1e-3).Check(r);
    }

    /// <summary>3072 tokens: the last third with QSA's sparse selection. llama.cpp evaluates them in micro-batches
    /// of 512, the shared engine in batches of 64 (the selection does not depend on the split).</summary>
    [SkippableFact]
    public void SparseAttentionTeacherForcedLogits()
    {
        Fixture.Require();
        ParityReport r = ParityTests.RunShared(Output, Fixture.ModelPath, 3072, 1, Fixture.Backend, LongCorpusFile());
        new ParityBounds(MinTop1: 0.9, MaxMeanKl: 0.1, MaxMedianKl: 2e-3).Check(r);
    }

    /// <summary>With its Q8_0 mmproj on the GPU: the same encoder as Qwen3.5's, spliced into every hyper-connection
    /// stream at M-RoPE positions, with the QSA pooled keys and the n-gram embedding at the image positions.</summary>
    [SkippableFact]
    public void AnswersImageQuestions()
    {
        TestModels.Require(TestModels.Qwen4Mmproj);
        Engine engine = Fixture.Require();
        Output.WriteLine(engine.Placement!.Describe());
        Assert.Equal(ComputeDevice.Gpu, engine.VisionDevice);
        using Session s = engine.CreateSession();
        ImageData hello = ImageData.Load(TestModels.DataFile("vision_hello.png"));
        ImageData shapes = ImageData.Load(TestModels.DataFile("vision_shapes.png"));
        ImageData stripes = ImageData.Load(TestModels.DataFile("vision_stripes.png"));
        Assert.Contains("HELLO 123", VisionChatTests.Ask(s, hello, "What text is in the image? Answer with the text only.", Output));
        string colours = VisionChatTests.Ask(s, shapes, "Which shapes are in the image, and what colour is each? Answer briefly.", Output);
        Assert.Contains("red", colours, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("blue", colours, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("circle", colours, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("square", colours, StringComparison.OrdinalIgnoreCase);
        string top = VisionChatTests.Ask(s, stripes, "What colour is the top stripe? Answer with one word.", Output);
        Assert.Contains("red", top, StringComparison.OrdinalIgnoreCase);
        // A follow-up turn about the same image reuses its KV (the recurrent layers return to the end of the last
        // prompt, so a different question in a fresh conversation re-runs from the start).
        Prompt follow = s.BuildChatPrompt([ChatMessage.User(stripes, "What colour is the top stripe? Answer with one word."),
            ChatMessage.Assistant(top), ChatMessage.User("What colour is the diagonal line? Answer with one word.")], ReasoningEffort.Off);
        string line = string.Concat(s.Generate(follow, SamplingOptions.Greedy,
            new GenerationOptions { MaxTokens = 24, RenderSpecial = false }).Select(p => p.Text)).Trim();
        int reused = s.LastStats.ReusedTokens;
        Output.WriteLine($"follow-up: diagonal line -> {line} ({s.LastStats.PromptTokens} prompt tokens, {reused} reused)");
        Assert.Contains("green", line, StringComparison.OrdinalIgnoreCase);
        Assert.True(reused > 280, $"the second stripes question reuses the image's KV (reused {reused})");
    }
}
