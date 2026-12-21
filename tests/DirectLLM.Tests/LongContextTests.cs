using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Long context end to end on Qwen3-0.6B. Prefill at 8K: a ~7K-token prompt in 512-token batches (several
/// attention slices per layer at the end) on the GPU against the CPU engine. Retrieval at 16K and 32K: a fact planted
/// at several depths of a haystack of real text (the repository's docs), asked for after it, answered greedily without
/// thinking, which exercises the KV cache, RoPE and the decode and prefill attention (own kernel and DirectML) past the
/// lengths the parity tests cover. Slow: set DLLM_SLOW_TESTS=1. The retrieval
/// tests take DLLM_DEBUG as dllm does (DLLM_DEBUG=super-batch=4096 runs them in super-batches).</summary>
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
        var options = new EngineOptions { Context = 8192, Log = _ => { }, Tuning = new TuningOptions { PrefillBatch = 512 } };
        using Engine gpuEngine = Engine.Load(TestModels.Qwen3_06B, options with { Device = ComputeDevice.Gpu });
        Assert.Equal(ComputeDevice.Gpu, gpuEngine.Backend);
        string text = string.Concat(Enumerable.Range(0, 400).Select(i =>
            $"Item {i}: the {(i % 7 == 0 ? "red" : "blue")} box number {i * 37 % 1000} sits on shelf {i % 13}. "));
        List<int> prompt = gpuEngine.Tokenizer.Encode(text);
        prompt = prompt.Take(Math.Min(prompt.Count, 8000)).ToList();
        Assert.True(prompt.Count > 6000, $"{prompt.Count} tokens");
        using Session gs = gpuEngine.CreateSession();
        float[] g = gs.Sync(prompt, out _);

        using Engine cpuEngine = Engine.Load(TestModels.Qwen3_06B, options with { Device = ComputeDevice.Cpu });
        using Session cs = cpuEngine.CreateSession();
        float[] c = cs.Sync(prompt, out _);
        float diff = g.Zip(c).Max(p => MathF.Abs(p.First - p.Second));
        output.WriteLine($"{prompt.Count} tokens: max |logit diff| gpu vs cpu {diff}, top-1 {Array.IndexOf(g, g.Max())} vs {Array.IndexOf(c, c.Max())}");
        Assert.Equal(Array.IndexOf(c, c.Max()), Array.IndexOf(g, g.Max()));
        Assert.True(diff < 1.0f, $"{diff}");
    }

    private const string Code = "73914";
    private const string Needle = "Note for the reader: the access code for the blue door is " + Code + ".";
    private const string Question = "What is the access code for the blue door? Answer with the number only.";

    /// <summary>The repository's docs in path order (real prose and tables), repeated until the text is surely longer
    /// than 128K tokens, so the docs can shrink without the needle tests running out of haystack.</summary>
    private static string Haystack()
    {
        string docs = Path.Combine(TestModels.RepoRoot(), "docs");
        string once = string.Concat(Directory.EnumerateFiles(docs, "*.md", SearchOption.AllDirectories)
            .Order(StringComparer.Ordinal).Select(f => File.ReadAllText(f) + "\n\n"));
        var text = new System.Text.StringBuilder(once);
        while (text.Length < 1_200_000)
        {
            text.Append(once);
        }
        return text.ToString();
    }

    [Trait("Category", "Slow")]
    [SkippableTheory]
    [InlineData(16384)]
    [InlineData(32768)]
    public void Qwen3FindsTheNeedle(int context) => FindsTheNeedle(TestModels.Qwen3_06B, context, [0.1, 0.5, 0.9]);

    /// <summary>Qwen4-35B-A3B at the context <c>--context auto</c> gives it on a 16 GB card (the auto ceiling), the
    /// needle in the middle: one prompt of 128K tokens (about 6 minutes of prefill on the RX 6800).</summary>
    [Trait("Category", "Slow")]
    [SkippableFact]
    public void Qwen4FindsTheNeedleAtTheAutoCeiling() =>
        FindsTheNeedle(TestModels.Qwen4_35B_A3B, ContextSize.AutoCeiling, [0.5]);

    private void FindsTheNeedle(string model, int context, double[] depths)
    {
        Slow.Require();
        gpu.Require();
        TestModels.Require(model);
        using Engine engine = Engine.Load(model,
            new EngineOptions
            {
                Context = context, Device = ComputeDevice.Gpu, Log = _ => { },
                // DLLM_DEBUG as the CLI reads it: the same needles with a mechanism forced (super-batch=4096, ...).
                Tuning = DebugKeys.Apply(DebugKeys.Split(Environment.GetEnvironmentVariable("DLLM_DEBUG"))),
            });
        Assert.Equal(context, engine.ContextSize);
        BpeTokenizer tok = engine.Tokenizer;
        List<int> hay = tok.Encode(Haystack(), parseSpecial: false);
        // Room for the template, the needle, the question and the answer.
        int budget = context - 160;
        var failures = new List<string>();
        foreach (double depth in depths)
        {
            int at = (int)(budget * depth);
            string text = tok.Decode(hay.Take(at), special: false) + "\n\n" + Needle + "\n\n" +
                          tok.Decode(hay.Skip(at).Take(budget - at), special: false) + "\n\n" + Question;
            using Session s = engine.CreateSession();
            IReadOnlyList<int> prompt = s.BuildChatPrompt([ChatMessage.User(text)], ReasoningEffort.Off);
            Assert.InRange(prompt.Count, context - 400, context - 16);
            string answer = string.Concat(s.Generate(prompt, SamplingOptions.Greedy,
                new GenerationOptions { MaxTokens = 12, RenderSpecial = false }).Select(p => p.Text));
            GenerationStats st = s.LastStats;
            output.WriteLine($"{Path.GetFileName(model)} ctx {context}, depth {depth:P0}, {prompt.Count} tokens: " +
                             $"'{answer.Trim()}' (prefill {st.PrefillTokensPerSecond:F0} tok/s, decode {st.DecodeTokensPerSecond:F1})");
            if (!answer.Contains(Code, StringComparison.Ordinal))
            {
                failures.Add($"depth {depth:P0}: '{answer.Trim()}'");
            }
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }
}
