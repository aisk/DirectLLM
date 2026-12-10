using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Long-context prefill end to end: Qwen3-0.6B with an 8K context, a ~7K-token prompt in 512-token
/// batches (several attention slices per layer at the end) on the GPU against the CPU engine.
/// Slow (CPU prefill of 7K tokens): set DLLM_SLOW_TESTS=1.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class LongContextTests(GpuFixture gpu, ITestOutputHelper output)
{
    [Trait("Category", "Slow")]
    [SkippableFact]
    public void LongPrefillAt8KMatchesCpu()
    {
        Slow.Require();
        gpu.Require();
        TestModels.Require(TestModels.Qwen3_06B);
        var options = new EngineOptions { ContextSize = 8192, Log = _ => { }, Tuning = new TuningOptions { PrefillBatch = 512 } };
        using Engine gpuEngine = Engine.Load(TestModels.Qwen3_06B, options with { Backend = ComputeBackend.Gpu });
        Assert.Equal(ComputeBackend.Gpu, gpuEngine.Backend);
        string text = string.Concat(Enumerable.Range(0, 400).Select(i =>
            $"Item {i}: the {(i % 7 == 0 ? "red" : "blue")} box number {i * 37 % 1000} sits on shelf {i % 13}. "));
        List<int> prompt = gpuEngine.Tokenizer.Encode(text);
        prompt = prompt.Take(Math.Min(prompt.Count, 8000)).ToList();
        Assert.True(prompt.Count > 6000, $"{prompt.Count} tokens");
        using Session gs = gpuEngine.CreateSession();
        float[] g = gs.Sync(prompt, out _);

        using Engine cpuEngine = Engine.Load(TestModels.Qwen3_06B, options with { Backend = ComputeBackend.Cpu });
        using Session cs = cpuEngine.CreateSession();
        float[] c = cs.Sync(prompt, out _);
        float diff = g.Zip(c).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"{prompt.Count} tokens: max |logit diff| gpu vs cpu {diff}, top-1 {Array.IndexOf(g, g.Max())} vs {Array.IndexOf(c, c.Max())}");
        Assert.Equal(Array.IndexOf(c, c.Max()), Array.IndexOf(g, g.Max()));
        Assert.True(diff < 1.0f, $"{diff}");
    }
}
