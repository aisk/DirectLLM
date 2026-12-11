using System.Text.Json;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Gated DeltaNet kernels (Qwen3.5 linear attention) against double-precision references, on random data.</summary>
public class DeltaNetKernelTests(ITestOutputHelper output)
{
    private sealed record Inputs(float[] Q, float[] K, float[] V, float[] G, float[] Beta);

    /// <summary>Random inputs shaped like a real layer's: q and k L2-normalized, g = -softplus(..) * exp(A_log) &lt; 0,
    /// beta in (0, 1).</summary>
    private static Inputs Random(int d, int n, int seed)
    {
        var rng = new Random(seed);
        float R() => (float)(rng.NextDouble() * 2 - 1);
        float[] Unit()
        {
            var x = new float[n * d];
            for (int t = 0; t < n; t++)
            {
                double s = 0;
                for (int i = 0; i < d; i++)
                {
                    x[t * d + i] = R();
                    s += x[t * d + i] * x[t * d + i];
                }
                for (int i = 0; i < d; i++)
                {
                    x[t * d + i] /= (float)Math.Sqrt(s);
                }
            }
            return x;
        }
        float[] v = Enumerable.Range(0, n * d).Select(_ => R()).ToArray();
        float[] g = Enumerable.Range(0, n).Select(_ => -DeltaNet.Softplus(R() * 3) * 0.5f).ToArray();
        float[] beta = Enumerable.Range(0, n).Select(_ => DeltaNet.Sigmoid(R() * 3)).ToArray();
        return new Inputs(Unit(), Unit(), v, g, beta);
    }

    private static double[] RandomState(int d, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, d * d).Select(_ => rng.NextDouble() - 0.5).ToArray();
    }

    private static double MaxAbs(IEnumerable<double> a, IEnumerable<double> b) => a.Zip(b).Max(p => Math.Abs(p.First - p.Second));

    /// <summary>The fp32 recurrence (state stored transposed, in two calls to cross a batch boundary) matches the
    /// double-precision recurrence: outputs and final state.</summary>
    [Theory]
    [InlineData(128, 37)]
    [InlineData(64, 5)]
    public unsafe void RecurrenceMatchesReference(int d, int n)
    {
        Inputs x = Random(d, n, 1);
        double[] s0 = RandomState(d, 2);
        double[] refState = (double[])s0.Clone();
        var refOut = new double[n * d];
        DeltaNetReference.Sequential(refState, d, x.Q, x.K, x.V, x.G, x.Beta, n, refOut);

        var state = new float[d * d];
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                state[j * d + i] = (float)s0[i * d + j]; // row j = S[:, j]
            }
        }
        var outF = new float[n * d];
        int split = n / 3;
        fixed (float* st = state, q = x.Q, k = x.K, v = x.V, g = x.G, b = x.Beta, o = outF)
        {
            DeltaNet.Recurrence(st, d, q, k, v, d, d, g, b, 1, o, d, split);
            DeltaNet.Recurrence(st, d, q + split * d, k + split * d, v + split * d, d, d, g + split, b + split, 1,
                o + split * d, d, n - split);
        }
        double outErr = MaxAbs(outF.Select(f => (double)f), refOut);
        double stateErr = 0;
        for (int i = 0; i < d; i++)
        {
            for (int j = 0; j < d; j++)
            {
                stateErr = Math.Max(stateErr, Math.Abs(state[j * d + i] - refState[i * d + j]));
            }
        }
        output.WriteLine($"d {d} n {n}: max |out err| {outErr:E2}, max |state err| {stateErr:E2}");
        Assert.True(outErr < 1e-4, $"output error {outErr}");
        Assert.True(stateErr < 1e-4, $"state error {stateErr}");
    }

    /// <summary>The chunked form (what a GPU prefill kernel computes) equals the recurrence, across chunk boundaries
    /// and from a non-zero state.</summary>
    [Theory]
    [InlineData(16)]
    [InlineData(64)]
    [InlineData(5)]
    public void ChunkedMatchesSequential(int chunk)
    {
        const int d = 32, n = 70;
        Inputs x = Random(d, n, 3);
        double[] s0 = RandomState(d, 4);
        double[] seqState = (double[])s0.Clone(), chunkState = (double[])s0.Clone();
        var seqOut = new double[n * d];
        var chunkOut = new double[n * d];
        DeltaNetReference.Sequential(seqState, d, x.Q, x.K, x.V, x.G, x.Beta, n, seqOut);
        DeltaNetReference.Chunked(chunkState, d, x.Q, x.K, x.V, x.G, x.Beta, n, chunk, chunkOut);
        Assert.True(MaxAbs(seqOut, chunkOut) < 1e-9, $"output {MaxAbs(seqOut, chunkOut)}");
        Assert.True(MaxAbs(seqState, chunkState) < 1e-9, $"state {MaxAbs(seqState, chunkState)}");
    }

    /// <summary>The conv over a batch equals the conv token by token, and the history it leaves equals the last
    /// kernel - 1 inputs; inputs are read with a row stride (the fused projection's q|k|v|z rows).</summary>
    [Fact]
    public unsafe void ConvStateRollsAcrossBatches()
    {
        const int channels = 40, kernel = 4, n = 7, stride = 48;
        var rng = new Random(5);
        float[] x = Enumerable.Range(0, n * stride).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        float[] wT = Enumerable.Range(0, kernel * channels).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        float[] h0 = Enumerable.Range(0, (kernel - 1) * channels).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        float[] stateA = (float[])h0.Clone(), stateB = (float[])h0.Clone();
        var yA = new float[n * channels];
        var yB = new float[n * channels];
        fixed (float* px = x, pw = wT, sa = stateA, sb = stateB, ya = yA, yb = yB)
        {
            DeltaNet.ConvSilu(px, stride, n, channels, sa, pw, kernel, ya, 0, channels);
            DeltaNet.ConvShift(px, stride, n, channels, sa, kernel);
            for (int t = 0; t < n; t++)
            {
                DeltaNet.ConvSilu(px + t * stride, stride, 1, channels, sb, pw, kernel, yb + t * channels, 0, 24);
                DeltaNet.ConvSilu(px + t * stride, stride, 1, channels, sb, pw, kernel, yb + t * channels, 24, channels);
                DeltaNet.ConvShift(px + t * stride, stride, 1, channels, sb, kernel);
            }
        }
        // Token 2, channel 3 by hand: inputs h0[2], x0, x1, x2 under the taps 0..3.
        float sum = h0[2 * channels + 3] * wT[3] + x[3] * wT[channels + 3] + x[stride + 3] * wT[2 * channels + 3] +
                    x[2 * stride + 3] * wT[3 * channels + 3];
        Assert.Equal(sum / (1 + MathF.Exp(-sum)), yA[2 * channels + 3], 5);
        Assert.Equal(yA, yB);
        Assert.Equal(stateA, stateB);
        for (int r = 0; r < kernel - 1; r++)
        {
            Assert.Equal(x.AsSpan((n - kernel + 1 + r) * stride, channels).ToArray(), stateA.AsSpan(r * channels, channels).ToArray());
        }
    }

    [Fact]
    public unsafe void L2NormMatchesGgmlFormula()
    {
        float[] x = [3, 4, 0, 0, 0, 0, 0, 0];
        fixed (float* p = x)
        {
            DeltaNet.L2Norm(p, x.Length, 1e-6f);
        }
        Assert.Equal(0.6f, x[0], 5);
        Assert.Equal(0.8f, x[1], 5);
    }
}

/// <summary>Truncate/rewind semantics of the recurrent state: it can only return to 0, its position and its
/// checkpoints, and <see cref="KvCache.Truncate"/> settles on a length every layer can restore.</summary>
public class RecurrentStateTests
{
    private static readonly LinearAttentionConfig Config = new()
    {
        ConvKernel = 4, HeadDim = 8, KeyHeads = 1, ValueHeads = 2, RecurrentLayers = [true, false, true],
    };

    private sealed class FakeBlock(int layer, Func<int, IKvLayer> create) : IAttentionBlock
    {
        public int Layer => layer;
        public BlockKind Kind => BlockKind.Attention;
        public string Device => "test";
        public IKvLayer CreateKvLayer(int capacity) => create(capacity);
        public void Run(HiddenState hidden, in BlockContext ctx) => throw new NotSupportedException();
        public void Dispose()
        {
        }
    }

    private static unsafe void Fill(DeltaNetStateLayer l, float value)
    {
        new Span<float>(l.Conv, (int)l.ConvFloats).Fill(value);
        new Span<float>(l.State, (int)l.StateFloats).Fill(value);
    }

    private static unsafe float First(DeltaNetStateLayer l) => l.State[0];

    [Fact]
    public unsafe void StateLayerRestoresCheckpointsOnly()
    {
        using var l = new DeltaNetStateLayer(100, Config);
        Assert.True(((IKvLayer)l).IsRecurrent);
        Fill(l, 1);
        l.Advance(10, checkpoint: true);
        Fill(l, 2);
        l.Advance(5, checkpoint: false); // a decode-like step: no checkpoint
        Fill(l, 3);
        l.Advance(5, checkpoint: true);
        Assert.Equal([10, 20], l.CheckpointPositions);
        Assert.Equal(20, l.RestorableLength(25));
        Assert.Equal(20, l.RestorableLength(20));
        Assert.Equal(10, l.RestorableLength(19));
        Assert.Equal(0, l.RestorableLength(9));

        l.Truncate(10);
        Assert.Equal(10, l.Position);
        Assert.Equal(1, First(l));
        Assert.Equal([10], l.CheckpointPositions); // the one past the new end is gone
        Assert.Throws<InvalidOperationException>(() => l.Truncate(5));
        l.Truncate(0);
        Assert.Equal(0, First(l));
        Assert.Empty(l.CheckpointPositions);
    }

    [Fact]
    public void StateLayerKeepsTheNewestCheckpoints()
    {
        using var l = new DeltaNetStateLayer(100, Config);
        for (int i = 0; i < DeltaNetStateLayer.MaxCheckpoints + 2; i++)
        {
            l.Advance(3, checkpoint: true);
        }
        Assert.Equal(Enumerable.Range(3, DeltaNetStateLayer.MaxCheckpoints).Select(i => i * 3), l.CheckpointPositions);
        l.Clear();
        Assert.Equal(0, l.Position);
        Assert.Empty(l.CheckpointPositions);
    }

    /// <summary>Layers with different checkpoints: the cache drops to the longest length all of them hold, and a
    /// truncate to the current length rolls back layers that ran past it (a forward pass failed part-way).</summary>
    [Fact]
    public void KvCacheSettlesOnACommonLength()
    {
        var created = new List<DeltaNetStateLayer>();
        IKvLayer State(int capacity)
        {
            var l = new DeltaNetStateLayer(capacity, Config);
            created.Add(l);
            return l;
        }
        IAttentionBlock[] blocks =
        [
            new FakeBlock(0, State),
            new FakeBlock(1, c => new CpuKvLayer(c, 8)),
            new FakeBlock(2, State),
        ];
        using var kv = new KvCache(blocks, 64);
        Assert.True(kv.IsRecurrent);
        DeltaNetStateLayer a = created[0], b = created[1];
        // Batches of 8, 8 and 4 tokens; layer b has no checkpoint at 16 (say it was evicted).
        foreach (int n in new[] { 8, 8, 4 })
        {
            a.Advance(n, checkpoint: true);
            b.Advance(n, checkpoint: n != 8 || b.Position != 8);
            kv.Advance(n);
        }
        Assert.Equal([8, 16, 20], a.CheckpointPositions);
        Assert.Equal([8, 20], b.CheckpointPositions);

        kv.Truncate(18);
        Assert.Equal(8, kv.Length);
        Assert.Equal(8, a.Position);
        Assert.Equal(8, b.Position);

        // A failed forward: layer a ran a batch of 4 (with a checkpoint), layer b did not, the cache did not advance.
        a.Advance(4, checkpoint: true);
        kv.Truncate(kv.Length);
        Assert.Equal(8, kv.Length);
        Assert.Equal(8, a.Position);
        Assert.Equal([8], a.CheckpointPositions);
    }
}

public class Qwen35TemplateTests
{
    [Fact]
    public void DetectsQwen35()
    {
        Assert.Equal(ChatTemplateKind.Qwen35, ModelArchitectures.For("qwen35").ChatTemplate(null).Kind);
        Assert.Equal(ChatTemplateKind.Qwen35,
            ModelArchitectures.For("qwen3").ChatTemplate("{%- if enable_thinking is defined and enable_thinking is true %}").Kind);
        Assert.Equal(ChatTemplateKind.Qwen3, ModelArchitectures.For("qwen3").ChatTemplate("<|im_start|>").Kind);
    }

    /// <summary>Expected text from the Qwen3.5 GGUF chat template (jinja) for the same messages.</summary>
    [Fact]
    public void RendersLikeTheGgufTemplate()
    {
        ChatMessage[] messages =
        [
            ChatMessage.System("  Be brief. "),
            ChatMessage.User("Hi\n"),
            ChatMessage.Assistant("<think>\nplan\n</think>\n\nHello!"),
            ChatMessage.User("2+2?"),
        ];
        Assert.Equal(
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello!<|im_end|>\n" +
            "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n",
            ChatTemplate.Render(messages, enableThinking: true, kind: ChatTemplateKind.Qwen35));
        Assert.EndsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ChatTemplate.Render(messages, enableThinking: false, kind: ChatTemplateKind.Qwen35));
        // A reply after the last user message keeps its reasoning.
        Assert.Equal("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\nr\n</think>\n\na<|im_end|>\n",
            ChatTemplate.Render([ChatMessage.User("q"), ChatMessage.Assistant("<think>r</think>a")], addGenerationPrompt: false,
                kind: ChatTemplateKind.Qwen35));
    }

    /// <summary>Edge cases of the GGUF template (expected text rendered with its jinja): reasoning given separately is
    /// used as it is and the content is not split even if it contains &lt;/think&gt;; tool results become one user turn
    /// of &lt;tool_response&gt; blocks, and a user message that is only a tool response is not the last query.</summary>
    [Fact]
    public void RendersReasoningContentAndToolResultsLikeTheGgufTemplate()
    {
        const ChatTemplateKind kind = ChatTemplateKind.Qwen35;
        Assert.Equal(
            "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\nr\n</think>\n\nx</think>y<|im_end|>\n",
            ChatTemplate.Render([ChatMessage.User("q"), new ChatMessage("assistant", "x</think>y", " r ")],
                addGenerationPrompt: false, kind: kind));
        // Before the last query the reasoning goes, the content stays whole.
        Assert.StartsWith("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\nx</think>y<|im_end|>\n",
            ChatTemplate.Render([ChatMessage.User("q"), new ChatMessage("assistant", "x</think>y", "r"), ChatMessage.User("z")],
                kind: kind));

        ChatMessage[] tools =
        [
            ChatMessage.User("weather?"),
            new("assistant", "<think>\ncall it\n</think>\n\nLet me check."),
            new("tool", " sunny "),
            new("tool", "20C"),
            ChatMessage.User("<tool_response>\nlate\n</tool_response>"),
        ];
        Assert.Equal(
            "<|im_start|>user\nweather?<|im_end|>\n" +
            "<|im_start|>assistant\n<think>\ncall it\n</think>\n\nLet me check.<|im_end|>\n" +
            "<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<tool_response>\n20C\n</tool_response><|im_end|>\n" +
            "<|im_start|>user\n<tool_response>\nlate\n</tool_response><|im_end|>\n" +
            "<|im_start|>assistant\n<think>\n",
            ChatTemplate.Render(tools, enableThinking: true, kind: kind));
    }

    /// <summary>Where the GGUF template raises, rendering throws (the server answers 400).</summary>
    [Fact]
    public void RejectsWhatTheGgufTemplateRejects()
    {
        const ChatTemplateKind kind = ChatTemplateKind.Qwen35;
        void Throws(string message, params ChatMessage[] messages)
        {
            var e = Assert.Throws<ArgumentException>(() => ChatTemplate.Render(messages, kind: kind));
            Assert.Contains(message, e.Message);
        }
        Throws("System message must be at the beginning", ChatMessage.User("q"), ChatMessage.System("s"));
        Throws("Unexpected message role", ChatMessage.User("q"), new ChatMessage("function", "x"));
        Throws("No user query found", ChatMessage.System("s"));
        Throws("No user query found", ChatMessage.System("s"), ChatMessage.User("<tool_response>\nx\n</tool_response>"));
        // Qwen3 renders them as before; an empty conversation is only the generation prompt.
        Assert.Contains("<|im_start|>system\ns", ChatTemplate.Render([ChatMessage.User("q"), ChatMessage.System("s")]));
        Assert.Equal("<|im_start|>assistant\n<think>\n", ChatTemplate.Render([], kind: kind));
    }

    [Fact]
    public void PreTokenizerKeepsMarksInLetterRuns()
    {
        Assert.Equal(["x́y", " ́a"], Qwen2PreTokenizer.Split("x́y ́a", marks: true));
        Assert.Equal(["x", "́y", " ́", "a"], Qwen2PreTokenizer.Split("x́y ́a"));
    }
}

/// <summary>Qwen3.5-0.8B on the CPU (context 512, batch 64).</summary>
public class Qwen35Fixture() : SessionModelFixture(TestModels.Qwen35_08B, ComputeDevice.Cpu, contextSize: 512)
{
}

/// <summary>Qwen3.5-0.8B with every layer on the GPU. A resumed and a fresh session differ by up to about 1.2e-3 in
/// a logit: their KV rows come from GEMMs or matvecs, and the grouped attention splits the keys of a batch and of a
/// decode step into other chunks.</summary>
public sealed class Qwen35GpuFixture() : SessionModelFixture(TestModels.Qwen35_08B, ComputeDevice.Gpu, contextSize: 512,
    tolerance: 2e-3f)
{
}

/// <summary>Qwen3.5-0.8B (qwen35) on the CPU: tokenizer, logits against llama.cpp, and the session's handling of the
/// recurrent state (<see cref="Qwen35SessionTests"/>).</summary>
[Trait("Category", "Model")]
public class Qwen35ModelTests(Qwen35Fixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen35Fixture>
{
    [SkippableFact]
    public void ConfigAndLayerPattern()
    {
        Engine engine = Fixture.Require();
        ModelConfig c = engine.Config;
        Assert.NotNull(c.Linear);
        Assert.Equal(24, c.LayerCount); // block_count 25 minus the MTP layer
        Assert.Equal(64, c.RopeDims);
        Assert.Equal(Enumerable.Range(0, 24).Select(i => (i + 1) % 4 != 0).Append(false), c.Linear!.RecurrentLayers);
        Assert.Equal(ChatTemplateKind.Qwen35, engine.ChatTemplateKind);
        Assert.Equal("qwen35", engine.Tokenizer.PreTokenizer);
    }

    /// <summary>Expected ids from llama-tokenize (Data/gen_tokenizer_data.py ... qwen35).</summary>
    [SkippableFact]
    public void TokenizerMatchesLlamaTokenize()
    {
        Engine engine = Fixture.Require();
        using FileStream s = File.OpenRead(TestModels.DataFile("tokenizer_qwen35.json"));
        var failures = new List<string>();
        foreach (JsonElement e in JsonDocument.Parse(s).RootElement.EnumerateArray())
        {
            string text = e.GetProperty("text").GetString()!;
            int[] expected = e.GetProperty("ids").EnumerateArray().Select(i => i.GetInt32()).ToArray();
            int[] ids = engine.Tokenizer.Encode(text, parseSpecial: true).ToArray();
            if (!ids.SequenceEqual(expected))
            {
                failures.Add($"{JsonSerializer.Serialize(text)}\n  expected [{string.Join(", ", expected)}]\n  actual   [{string.Join(", ", ids)}]");
            }
        }
        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    /// <summary>Same thresholds as Qwen3-0.6B's CPU parity, except top-1 (97%): its KL is lower than Qwen3's
    /// (mean 8e-4 vs 2.4e-3), but 5 of 254 positions are near-ties.</summary>
    [SkippableFact]
    public void TeacherForcedLogits()
    {
        Fixture.Require();
        ParityReport r = ParityTests.Run(Output, TestModels.Qwen35_08B, 256, 2);
        new ParityBounds(MinTop1: 0.97, MaxMeanKl: 5e-3, MaxMedianKl: 1e-3).Check(r);
    }

}
