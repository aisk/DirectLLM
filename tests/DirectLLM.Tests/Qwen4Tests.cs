using System.Text.Json;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;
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
        Assert.Equal(ChatTemplateKind.Qwen4, ModelArchitectures.For("qwen4exp").ChatTemplate(null));
        Assert.Equal(ChatTemplateKind.Qwen4, ModelArchitectures.For("qwen4exp").ChatTemplate("<|im_start|>"));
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
        // A reply as the session stores it (the generation prompt opened the think block).
        Assert.EndsWith("<|im_start|>assistant\n<think>r</think>a<|im_end|>\n",
            ChatTemplate.Render([ChatMessage.Assistant("r\n</think>\n\na")], addGenerationPrompt: false, kind: Kind));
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
        TestModels.Require(TestModels.Qwen4Tiny);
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
    /// <summary>Tokens past the dense range (2050) for the long-prompt tests.</summary>
    internal const int LongPrompt = 2560;

    /// <summary>Long prompts are evaluated in chunks of this many tokens (a multiple of both batch sizes used), so
    /// only one chunk of logits per session is alive.</summary>
    internal const int Chunk = 512;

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

    /// <summary>The expert lookahead's router input: each stream of the residual RMS-normalized with the layer's FFN
    /// mixer gamma, summed over the streams.</summary>
    [SkippableFact]
    public unsafe void RouterInputSumsTheNormalizedStreams()
    {
        TestModels.Require(TestModels.Qwen4Tiny);
        using GgufFile f = GgufFile.Open(TestModels.Qwen4Tiny);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        IRouterInput input = ModelArchitectures.Of(c).CreateRouterInput(f, c)!;
        Assert.Equal(c.HiddenWidth, input.Width);
        Assert.False(input.AddsBlockOutput);
        int nEmbd = c.EmbeddingLength, hc = c.Qwen4!.HcCount;
        float[] r = TestData.RandomHidden(1, c.HiddenWidth, 7).Span.ToArray();
        float[] x = new float[nEmbd];
        for (int l = 0; l < c.LayerCount; l++)
        {
            Assert.True(input.Covers(l));
            float* gamma = (float*)f.TensorData(f.GetTensor($"blk.{l}.hc_ffn_norm.weight"));
            fixed (float* pr = r, px = x)
            {
                input.Predict(l, pr, px);
            }
            for (int i = 0; i < nEmbd; i++)
            {
                double expected = 0;
                for (int s = 0; s < hc; s++)
                {
                    double ss = 0;
                    for (int j = 0; j < nEmbd; j++)
                    {
                        ss += (double)r[s * nEmbd + j] * r[s * nEmbd + j];
                    }
                    expected += r[s * nEmbd + i] / Math.Sqrt(ss / nEmbd + c.RmsEps) * gamma[s * nEmbd + i];
                }
                Assert.Equal(expected, x[i], 1e-4);
            }
        }
        Assert.False(input.Covers(c.LayerCount));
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
    /// Measured: KL mean 2.7e-6, top-1 99.9%; the f16 indexer cache makes near-tied pools flip. Slow: the comparison
    /// holds 3072 x 248K logits (3 GB); set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [SkippableFact]
    public void SparseAttentionTeacherForcedLogits()
    {
        Slow.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4TinyNoPle, 3072, 1,
            configure: o => o with { BatchSize = 512 }, corpus: LongCorpusFile());
        Assert.True(r.Top1Agreement >= 0.99, r.ToString());
        Assert.True(r.MeanKl < 1e-4, r.ToString());
    }

    /// <summary>The same 2560 tokens (past the dense range) in batches of 64 and of 512 give the same logits.</summary>
    [SkippableFact]
    public void BatchSplitDoesNotChangeTheLogits()
    {
        Engine small = fixture.Require();
        using Engine large = Engine.Load(TestModels.Qwen4Tiny, new EngineOptions { ContextSize = 4096, BatchSize = 512 });
        int[] tokens = LongTokens(small, LongPrompt);
        using Session a = small.CreateSession(), b = large.CreateSession();
        int vocab = small.Config.VocabSize;
        LogitsDiff all = new(vocab, kl: false), tail = new(vocab, kl: false);
        PairedEval.Run(t => a.EvalAll(t), t => b.EvalAll(t), tokens, Chunk, vocab, (pos, x, y) =>
        {
            all.Add(x, y);
            if (pos >= 2100)
            {
                tail.Add(x, y);
            }
        });
        output.WriteLine($"all: {all}; from 2100: {tail}");
        Assert.True(all.MaxAbs < 1e-3f, all.ToString());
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
        float diff = LogitsDiff.MaxAbsDiff(full, incremental);
        Assert.True(diff < 1e-3f, $"max diff {diff}");
    }

    /// <summary>A CPU build reads the experts through the host expert arena when the plan picks it (the Qwen4 CPU
    /// builder used to drop the store and read the mmap), with the logits of the mmap build, prefill and decode.</summary>
    [SkippableFact]
    public void ExpertArenaMatchesMmap()
    {
        Engine engine = fixture.Require();
        Assert.Null(engine.ArenaSummary);
        using Engine arena = Engine.Load(TestModels.Qwen4Tiny, new EngineOptions
        {
            ContextSize = 4096, BatchSize = 64, Backend = ComputeBackend.Cpu, ExpertSource = ExpertSource.Arena,
        });
        Assert.NotNull(arena.ArenaSummary);
        string text = File.ReadAllText(TestModels.DataFile("parity_corpus.txt"));
        List<int> prompt = engine.Tokenizer.Encode(text).Take(40).ToList();
        using Session a = engine.CreateSession(), b = arena.CreateSession();
        for (int n = prompt.Count - 2; n <= prompt.Count; n++)
        {
            float[] x = a.Sync(prompt.Take(n).ToList(), out _), y = b.Sync(prompt.Take(n).ToList(), out _);
            Assert.Equal(0f, LogitsDiff.MaxAbsDiff(x, y));
        }
        Assert.True(arena.ExpertStats!.Value.ArenaMisses > 0);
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

/// <summary><see cref="CpuQsaAttention.ForceDense"/> is a process-wide switch that the GPU blocks read as well: this
/// class runs in the non-parallel <see cref="ProcessStaticsCollection"/>.</summary>
[Collection(ProcessStaticsCollection.Name)]
[Trait("Category", "Model")]
public class Qwen4ForceDenseTests(Qwen4Fixture fixture) : IClassFixture<Qwen4Fixture>
{
    /// <summary>Below the sparse range the QSA layers are dense attention.</summary>
    [SkippableFact]
    public void ForcedDenseMatchesBelowTheBudget()
    {
        Engine engine = fixture.Require();
        int[] tokens = LongTokens(engine, Qwen4ModelTests.LongPrompt);
        using Session sparse = engine.CreateSession(), dense = engine.CreateSession();
        int vocab = engine.Config.VocabSize, from = CpuQsaAttention.SparseFrom(engine.Config.Qwen4!);
        LogitsDiff below = new(vocab, kl: false), past = new(vocab, kl: false);
        PairedEval.Run(t => sparse.EvalAll(t), t =>
        {
            try
            {
                CpuQsaAttention.ForceDense = true;
                return dense.EvalAll(t);
            }
            finally
            {
                CpuQsaAttention.ForceDense = false;
            }
        }, tokens, Qwen4ModelTests.Chunk, vocab, (pos, x, y) => (pos < from ? below : past).Add(x, y));
        Assert.Equal(0f, below.MaxAbs);
        // Past it the selection drops pools: the logits move.
        Assert.True(past.MaxAbs > 1e-4f, past.ToString());
    }
}

/// <summary>The models of tools\gen-test-models.ps1 exist. Without them this skips (naming the script), and with
/// DLLM_REQUIRE_TEST_MODELS=1 it fails, as do the tests that need them.</summary>
[Trait("Category", "Model")]
public class GeneratedTestModelTests
{
    [SkippableFact]
    public void GeneratedModelsArePresent()
    {
        foreach (string path in TestModels.Generated)
        {
            TestModels.Require(path);
        }
    }
}
