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
        var options = new EngineOptions { Context = 8192, Log = _ => { }, Debug = new DebugOptions { PrefillBatch = 512 } };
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
    /// than 128K tokens, or than <paramref name="tokens"/>, so the docs can shrink without the needle tests running out
    /// of haystack.</summary>
    private static string Haystack(int tokens)
    {
        string docs = Path.Combine(TestModels.RepoRoot(), "docs");
        string once = string.Concat(Directory.EnumerateFiles(docs, "*.md", SearchOption.AllDirectories)
            .Order(StringComparer.Ordinal).Select(f => File.ReadAllText(f) + "\n\n"));
        var text = new System.Text.StringBuilder(once);
        while (text.Length < Math.Max(1_200_000L, 6L * tokens))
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

    /// <summary>A 35B hybrid at DLLM_NEEDLE_CONTEXT tokens (262144 to check contexts past the auto ceiling), the needle
    /// at the fractions in DLLM_NEEDLE_DEPTHS (default 0.5). Each depth prefills the whole context, 5 to 20 minutes at
    /// 256K on the RX 6800, so the test skips, in every chunk, unless the variable is set.</summary>
    [Trait("Category", "Slow")]
    [SkippableTheory]
    [InlineData("Qwen4")]
    [InlineData("Qwen3.5")]
    public void HybridMoeFindsTheNeedleAtAGivenContext(string family)
    {
        Skip.If(TestEnvironment.NeedleContext == 0, "set DLLM_NEEDLE_CONTEXT to a token count");
        FindsTheNeedle(family == "Qwen4" ? TestModels.Qwen4_35B_A3B : TestModels.Qwen35_35B_A3B,
            TestEnvironment.NeedleContext, TestEnvironment.NeedleDepths);
    }

    /// <summary>Needles of their own at 10%, 50% and 90% of one prompt of DLLM_NEEDLE_CONTEXT tokens, asked for one turn
    /// after the other, so the long prompt is read once: over fp16 and over q8 KV rows.</summary>
    [Trait("Category", "Slow")]
    [SkippableTheory]
    [InlineData("Qwen4", KvType.F16)]
    [InlineData("Qwen4", KvType.Q8)]
    [InlineData("Qwen3.5-9B", KvType.F16)]
    [InlineData("Qwen3.5-9B", KvType.Q8)]
    public void EachKvTypeFindsTheNeedles(string family, KvType kv)
    {
        Slow.Require();
        int context = TestEnvironment.NeedleContext;
        Skip.If(context == 0, "set DLLM_NEEDLE_CONTEXT to a token count");
        gpu.Require();
        string model = TestModels.Require(family == "Qwen4" ? TestModels.Qwen4_35B_A3B : TestModels.Qwen35_9B);
        using Engine engine = Engine.Load(model, new EngineOptions
        {
            Context = context, Device = ComputeDevice.Gpu, PrefixCacheDiskBytes = 0, KvType = kv,
            Log = line =>
            {
                if (line.Contains("KV rows", StringComparison.Ordinal))
                {
                    output.WriteLine(line);
                }
            },
        });
        Assert.Equal(context, engine.ContextSize);
        Assert.Equal(kv == KvType.Q8 ? Model.KvFormats.Q8Head : Model.KvFormats.F16, engine.Config.Kv);
        BpeTokenizer tok = engine.Tokenizer;
        List<int> hay = tok.Encode(Haystack(context), parseSpecial: false);
        (double Depth, string Door, string Code)[] needles = [(0.1, "blue", "73914"), (0.5, "green", "28467"), (0.9, "red", "50683")];
        int budget = context - 600, from = 0; // room for the template, the needles and three turns
        var text = new System.Text.StringBuilder();
        foreach ((double depth, string door, string code) in needles)
        {
            int at = (int)(budget * depth);
            text.Append(tok.Decode(hay.Skip(from).Take(at - from), special: false));
            text.Append($"\n\nNote for the reader: the access code for the {door} door is {code}.\n\n");
            from = at;
        }
        text.Append(tok.Decode(hay.Skip(from).Take(budget - from), special: false)).Append("\n\n");
        var messages = new List<ChatMessage>();
        var failures = new List<string>();
        using Session s = engine.CreateSession();
        foreach ((double depth, string door, string code) in needles)
        {
            messages.Add(ChatMessage.User($"{text}What is the access code for the {door} door? Answer with the number only."));
            text.Clear();
            IReadOnlyList<int> prompt = s.BuildChatPrompt(messages, ReasoningEffort.Off);
            Assert.InRange(prompt.Count, context - 800, context - 16);
            string answer = string.Concat(s.Generate(prompt, SamplingOptions.Greedy,
                new GenerationOptions { MaxTokens = 12, RenderSpecial = false }).Select(p => p.Text)).Trim();
            messages.Add(ChatMessage.Assistant(answer));
            GenerationStats st = s.LastStats;
            output.WriteLine($"{Path.GetFileName(model)} {kv} ctx {context}, depth {depth:P0}, {prompt.Count} tokens ({st.ReusedTokens} reused): " +
                             $"'{answer}' (prefill {st.PrefillSeconds:F1} s, decode {st.DecodeTokensPerSecond:F1} tok/s)");
            if (!answer.Contains(code, StringComparison.Ordinal))
            {
                failures.Add($"depth {depth:P0}: '{answer}'");
            }
        }
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    private void FindsTheNeedle(string model, int context, double[] depths)
    {
        Slow.Require();
        gpu.Require();
        TestModels.Require(model);
        using Engine engine = Engine.Load(model,
            new EngineOptions
            {
                Context = context, Device = ComputeDevice.Gpu, Log = _ => { }, PrefixCacheDiskBytes = 0,
                // DLLM_DEBUG as the CLI reads it: the same needles with a mechanism forced (super-batch=4096, ...).
                Debug = DebugKeys.Apply(DebugKeys.Split(Environment.GetEnvironmentVariable("DLLM_DEBUG"))),
            });
        Assert.Equal(context, engine.ContextSize);
        BpeTokenizer tok = engine.Tokenizer;
        List<int> hay = tok.Encode(Haystack(context), parseSpecial: false);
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
