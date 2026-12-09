using System.Text.Json;
using DirectLLM.Cpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Qwen4's chat template (no model needed): expected text from the Qwen4-35B-A3B GGUF's Jinja template
/// rendered by transformers.</summary>
public class Qwen4TemplateTests
{
    private const ChatTemplateKind Kind = ChatTemplateKind.Qwen4;

    [Fact]
    public void DetectsTheArchitecture()
    {
        Assert.Equal(ChatTemplateKind.Qwen4, ChatTemplate.Detect(null, "qwen4exp"));
        Assert.Equal(ChatTemplateKind.Qwen4, ChatTemplate.Detect("<|im_start|>", "qwen4exp"));
    }

    [Fact]
    public void EffortLineAndGenerationPrompt()
    {
        ChatMessage[] q = [ChatMessage.User("q")];
        Assert.Equal("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>",
            ChatTemplate.Render(q, kind: Kind));
        Assert.Equal("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think></think>",
            ChatTemplate.Render(q, enableThinking: false, kind: Kind));
        Assert.Equal("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>",
            ChatTemplate.Render(q, kind: Kind, reasoningEffort: "low"));
        Assert.Equal("off", ChatTemplate.Qwen4Effort(true, "off"));
        Assert.Equal("<|im_start|>assistant\n<think></think>", ChatTemplate.GenerationPrompt(true, Kind, "off"));
    }

    [Fact]
    public void BadEffortsThrowLikeTheTemplate()
    {
        ChatMessage[] q = [ChatMessage.User("q")];
        var e = Assert.Throws<ArgumentException>(() => ChatTemplate.Render(q, enableThinking: false, kind: Kind, reasoningEffort: "high"));
        Assert.StartsWith("Conflicting thinking settings: enable_thinking=false with reasoning_effort=high.", e.Message);
        e = Assert.Throws<ArgumentException>(() => ChatTemplate.Render(q, kind: Kind, reasoningEffort: "medium"));
        Assert.StartsWith("Unexpected reasoning effort medium. Supported efforts are xhigh, high, low and off.", e.Message);
    }

    /// <summary>Compact think blocks kept in every turn, untrimmed system/user content, the tool turn, developer as
    /// system. The second reply keeps its think block in the content as generated; the template would render it as
    /// "&lt;think&gt;&lt;/think&gt;&lt;think&gt;\nadd again\n&lt;/think&gt;\n\n6" (the one deviation, see
    /// <see cref="ChatTemplateKind.Qwen4"/>).</summary>
    [Fact]
    public void Conversation()
    {
        ChatMessage[] msgs =
        [
            ChatMessage.System(" sys "), ChatMessage.User("What is 2 + 2?"), new ChatMessage("assistant", "\n4 ", "\nadd them\n"),
            ChatMessage.User("And 3 + 3?"), ChatMessage.Assistant("<think>\nadd again\n</think>\n\n6"),
            new ChatMessage("tool", "result"), new ChatMessage("developer", "dev"),
        ];
        const string Expected = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\n sys <|im_end|>\n" +
            "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>add them</think>4<|im_end|>\n" +
            "<|im_start|>user\nAnd 3 + 3?<|im_end|>\n<|im_start|>assistant\n<think>add again</think>6<|im_end|>\n" +
            "<|im_start|>tool\nresult\n<|im_end|>\n<|im_start|>system\ndev<|im_end|>\n";
        Assert.Equal(Expected, ChatTemplate.Render(msgs, addGenerationPrompt: false, kind: Kind));
        // Turn by turn (the server's per-message encoding) gives the same text.
        string turns = ChatTemplate.Preamble(true, Kind) + string.Concat(msgs.Select((_, i) => ChatTemplate.RenderTurn(msgs, i, Kind)));
        Assert.Equal(Expected, turns);
        // A reply as the session stores it (the generation prompt opened the think block).
        Assert.Equal("<|im_start|>assistant\n<think>r</think>a<|im_end|>\n",
            ChatTemplate.RenderTurn([ChatMessage.Assistant("r\n</think>\n\na")], 0, Kind));
    }

    [Fact]
    public void ThinkingOffReplies()
    {
        ChatMessage[] msgs = [ChatMessage.User("hi"), ChatMessage.Assistant("hello"), ChatMessage.User("bye")];
        Assert.Equal("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n" +
            "<|im_start|>assistant\n<think></think>hello<|im_end|>\n<|im_start|>user\nbye<|im_end|>\n<|im_start|>assistant\n<think></think>",
            ChatTemplate.Render(msgs, enableThinking: false, kind: Kind));
    }
}

/// <summary>The tiny Qwen4 model (<see cref="TestModels.Qwen4Tiny"/>) on the CPU.</summary>
public sealed class Qwen4Fixture : IDisposable
{
    private readonly Lazy<Engine?> _engine = new(() => File.Exists(TestModels.Qwen4Tiny)
        ? Engine.Load(TestModels.Qwen4Tiny, new EngineOptions { ContextSize = 4096, BatchSize = 64 })
        : null);

    public Engine Require()
    {
        Skip.If(_engine.Value == null, $"{TestModels.Qwen4Tiny} not found");
        return _engine.Value!;
    }

    public void Dispose()
    {
        if (_engine.IsValueCreated)
        {
            _engine.Value?.Dispose();
        }
    }
}

/// <summary>Qwen4 (qwen4exp) on the CPU: hyper-connections, the sigmoid-gated DeltaNet, QSA attention, MoE with a
/// shared expert and the n-gram embedding (PLE), checked against llama.cpp (tiny model without PLE, which llama.cpp
/// cannot load for the tiny config; the 35B with it) and for batch-split and rewind consistency.</summary>
[Trait("Category", "Model")]
public class Qwen4ModelTests(Qwen4Fixture fixture, ITestOutputHelper output) : IClassFixture<Qwen4Fixture>
{
    private static float MaxDiff(float[] a, float[] b) => a.Zip(b).Max(p => MathF.Abs(p.First - p.Second));

    /// <summary>A corpus long enough for 3072 tokens: the parity corpus five times.</summary>
    private static string LongCorpus()
    {
        string path = Path.Combine(Path.GetTempPath(), "dllm-parity", "parity_corpus_x5.txt");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string text = File.ReadAllText(TestModels.DataFile("parity_corpus.txt"));
        string all = string.Concat(Enumerable.Repeat(text, 5));
        if (!File.Exists(path) || File.ReadAllText(path) != all)
        {
            File.WriteAllText(path, all);
        }
        return path;
    }

    [SkippableFact]
    public void ConfigAndLayers()
    {
        Engine engine = fixture.Require();
        ModelConfig c = engine.Config;
        Assert.True(c.IsQwen4);
        Assert.Equal(ComputeBackend.Cpu, engine.Backend);
        Assert.Equal(8, c.LayerCount); // block_count 9 minus the MTP layer
        Assert.Equal(4, c.Qwen4!.HcCount);
        Assert.Equal(c.EmbeddingLength * 4, c.HiddenWidth);
        Assert.Equal(1, c.Qwen4.PleLayer);
        Assert.Equal(Enumerable.Range(0, 8).Select(i => (i + 1) % 4 == 0 ? 4 : 0), c.Qwen4.CompressRatios);
        Assert.Equal(2051, CpuQsaAttention.SparseFrom(c.Qwen4));
        Assert.Equal(ChatTemplateKind.Qwen4, engine.ChatTemplateKind);
        Assert.Equal("qwen4", engine.Tokenizer.PreTokenizer);
    }

    /// <summary>Expected ids from llama-tokenize (Data/gen_tokenizer_data.py ... qwen4): the qwen35 rules plus
    /// ignore_merges (a word that is itself in the vocabulary is one token, whatever the merges would give).</summary>
    [SkippableFact]
    public void TokenizerMatchesLlamaTokenize()
    {
        Engine engine = fixture.Require();
        using FileStream s = File.OpenRead(TestModels.DataFile("tokenizer_qwen4.json"));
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

    /// <summary>Row ids from transformers' Qwen4MoeTextNGramEmbedding for the tiny config: n-grams cut at EOS
    /// (248044), missing predecessors read as EOS.</summary>
    [SkippableFact]
    public void NgramRowsMatchTransformers()
    {
        Engine engine = fixture.Require();
        Qwen4Config q = engine.Config.Qwen4!;
        int[] tokens = [1000, 2000, 248044, 3000, 4000, 5000, 248000];
        int[][] expected =
        [
            [19, 1001, 1264, 1871, 2358, 3042, 3792, 4120, 4643, 5100, 5604, 6685, 6829, 7526, 8437, 8937],
            [27, 602, 1308, 1850, 2686, 3163, 3669, 3978, 4455, 4985, 6027, 6466, 7344, 7693, 8415, 8891],
            [279, 727, 1322, 1831, 2411, 3155, 3581, 3856, 4676, 5111, 5747, 6521, 7106, 7458, 8426, 9131],
            [228, 818, 1554, 2104, 2311, 2891, 3492, 4191, 4404, 5395, 5873, 6245, 7329, 7494, 8211, 8641],
            [447, 567, 1137, 1792, 2365, 2753, 3613, 4012, 4809, 5292, 5614, 6272, 7063, 7434, 8547, 8962],
            [100, 827, 1107, 1753, 2483, 3162, 3715, 4121, 4911, 5197, 6057, 6536, 7224, 7898, 8553, 9062],
            [154, 980, 1395, 1859, 2259, 2762, 3487, 4099, 4439, 5189, 5629, 6660, 7004, 7509, 8151, 8845],
        ];
        var rows = new int[tokens.Length * q.PleHeads];
        CpuPle.HashRows(q, tokens, [-1, -1], rows);
        Assert.Equal(expected.SelectMany(r => r), rows);
        // The same rows when the sequence arrives in two parts, the second part given the first's last tokens.
        var tail = new int[4 * q.PleHeads];
        CpuPle.HashRows(q, tokens.AsSpan(3), tokens.AsSpan(1, 2), tail);
        Assert.Equal(expected.Skip(3).SelectMany(r => r), tail);
    }

    /// <summary>Teacher-forced logits against llama.cpp on the tiny model without PLE (llama.cpp rejects the tiny PLE
    /// tensors). Measured: KL mean 5e-8, top-1 100%.</summary>
    [SkippableFact]
    public void TeacherForcedLogits()
    {
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4TinyNoPle, 256, 2);
        Assert.True(r.Top1Agreement >= 0.99, r.ToString());
        Assert.True(r.MeanKl < 1e-5, r.ToString());
    }

    /// <summary>3072 tokens: from position 2051 the QSA layers attend only to the indexer's top 512 pools. llama.cpp
    /// evaluates in micro-batches of 512 (-b 3072, default -ub 512) and so do we: llama.cpp's sparse selection depends
    /// on the batch split (ggml-org/llama.cpp#33751), ours does not (<see cref="BatchSplitDoesNotChangeTheLogits"/>).
    /// Measured: KL mean 2.7e-6, top-1 99.9%; the f16 indexer cache makes near-tied pools flip.</summary>
    [SkippableFact]
    public void SparseAttentionTeacherForcedLogits()
    {
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4TinyNoPle, 3072, 1,
            configure: o => o with { BatchSize = 512 }, corpus: LongCorpus());
        Assert.True(r.Top1Agreement >= 0.99, r.ToString());
        Assert.True(r.MeanKl < 1e-4, r.ToString());
    }

    /// <summary>The same 2560 tokens (past the dense range) in batches of 64 and of 512 give the same logits.</summary>
    [SkippableFact]
    public void BatchSplitDoesNotChangeTheLogits()
    {
        Engine small = fixture.Require();
        using Engine large = Engine.Load(TestModels.Qwen4Tiny, new EngineOptions { ContextSize = 4096, BatchSize = 512 });
        int[] tokens = small.Tokenizer.Encode(File.ReadAllText(LongCorpus())).Take(2560).ToArray();
        Assert.Equal(2560, tokens.Length);
        using Session a = small.CreateSession(), b = large.CreateSession();
        float[] la = a.EvalAll(tokens), lb = b.EvalAll(tokens);
        int vocab = small.Config.VocabSize;
        float tailDiff = MaxDiff(la[(2100 * vocab)..], lb[(2100 * vocab)..]);
        output.WriteLine($"max |dlogit| over all positions {MaxDiff(la, lb)}, from 2100 {tailDiff}");
        Assert.True(MaxDiff(la, lb) < 1e-3f, $"max diff {MaxDiff(la, lb)}");
    }

    /// <summary>Below the sparse range the QSA layers are dense attention.</summary>
    [SkippableFact]
    public void ForcedDenseMatchesBelowTheBudget()
    {
        Engine engine = fixture.Require();
        int[] tokens = engine.Tokenizer.Encode(File.ReadAllText(LongCorpus())).Take(2560).ToArray();
        using Session s = engine.CreateSession();
        float[] sparse = s.EvalAll(tokens);
        float[] dense;
        try
        {
            CpuQsaAttention.ForceDense = true;
            s.Clear();
            dense = s.EvalAll(tokens);
        }
        finally
        {
            CpuQsaAttention.ForceDense = false;
        }
        int vocab = engine.Config.VocabSize, from = CpuQsaAttention.SparseFrom(engine.Config.Qwen4!);
        Assert.Equal(0f, MaxDiff(sparse[..(from * vocab)], dense[..(from * vocab)]));
        // Past it the selection drops pools: the logits move.
        Assert.True(MaxDiff(sparse[(from * vocab)..], dense[(from * vocab)..]) > 1e-4f);
    }

    /// <summary>A prompt sharing a prefix resumes from a checkpoint of the recurrent and n-gram state (and the QSA
    /// pools past it are rebuilt), giving the logits of a fresh evaluation.</summary>
    [SkippableFact]
    public void SyncResumesFromACheckpoint()
    {
        Engine engine = fixture.Require();
        string text = File.ReadAllText(TestModels.DataFile("parity_corpus.txt"));
        List<int> a = engine.Tokenizer.Encode(text).Take(300).ToList();
        List<int> b = a.Take(201).Concat(engine.Tokenizer.Encode(" A slow green turtle walks")).ToList();
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        float[] incremental = s.Sync(b, out int reused);
        output.WriteLine($"reused {reused} of {b.Count}");
        Assert.True(reused is > 0 and <= 201, $"reused {reused}");
        using Session fresh = engine.CreateSession();
        float[] full = fresh.Sync(b, out _);
        Assert.True(MaxDiff(full, incremental) < 1e-3f, $"max diff {MaxDiff(full, incremental)}");
    }

    /// <summary>The tiny model's 8-wide residual is below the GPU kernels' row granularity: a GPU request fails
    /// with the reason, auto falls back to the CPU (<see cref="Qwen4GpuTests"/> runs a GPU-sized one).</summary>
    [SkippableFact]
    [Trait("Category", "Gpu")]
    public void TooNarrowForTheGpu()
    {
        TestModels.Require(TestModels.Qwen4Tiny);
        GpuGate.Require();
        var e = Assert.Throws<NotSupportedException>(() => Engine.Load(TestModels.Qwen4Tiny,
            new EngineOptions { ContextSize = 256, BatchSize = 64, Backend = ComputeBackend.Gpu, Log = _ => { } }));
        Assert.Contains("is not a multiple of 32", e.Message, StringComparison.Ordinal);
        using Engine auto = Engine.Load(TestModels.Qwen4Tiny,
            new EngineOptions { ContextSize = 256, BatchSize = 64, Backend = ComputeBackend.Auto, Log = _ => { } });
        Assert.Equal(ComputeBackend.Cpu, auto.Backend);
    }

    /// <summary>Qwen4-35B-A3B Q4_K_M (bartowski) on the CPU against llama.cpp on the CPU. Slow (the file is 37 GB and
    /// is read through mmap): set DLLM_SLOW_TESTS=1. Measured against llama.cpp on the CPU: KL mean 3.4e-2, median
    /// 2.7e-4, top-1 94.5%; llama.cpp against itself with another micro-batch: mean 1.6e-2, median 3.2e-4, top-1 95.3%.</summary>
    [Trait("Category", "Slow")]
    [SkippableFact]
    public void Qwen4_35B_A3B_TeacherForcedLogits()
    {
        Slow.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4_35B_A3B, 256, 1);
        Assert.True(r.Top1Agreement >= 0.92, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
        Assert.True(r.MeanKl < 0.1, r.ToString());
    }
}
