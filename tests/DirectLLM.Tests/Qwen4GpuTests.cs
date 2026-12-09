using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The GPU-sized tiny Qwen4 (<see cref="TestModels.Qwen4Wide"/>) with every layer on the GPU.</summary>
public sealed class Qwen4GpuFixture : IDisposable
{
    private readonly Lazy<Engine?> _engine = new(() => File.Exists(TestModels.Qwen4Wide) && GpuGate.UnavailableReason is null
        ? Engine.Load(TestModels.Qwen4Wide,
            new EngineOptions { ContextSize = 4096, BatchSize = 512, Backend = ComputeBackend.Gpu, Log = _ => { } })
        : null);

    public Engine Require()
    {
        GpuGate.Require();
        TestModels.Require(TestModels.Qwen4Wide);
        Assert.Equal(ComputeBackend.Gpu, _engine.Value!.Backend);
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

/// <summary>Qwen4 (qwen4exp) on the GPU: hyper-connection mixers, the sigmoid-gated DeltaNet, QSA attention (dense to
/// position 2050, the indexer's sparse selection after), MoE with the shared expert, and the n-gram embedding with its
/// table read from the mmap. Checked against the CPU path and llama.cpp, for batch-split independence, rewinds and
/// partial offload.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class Qwen4GpuTests(Qwen4GpuFixture fixture, ITestOutputHelper output) : IClassFixture<Qwen4GpuFixture>
{
    [SkippableFact]
    public void EveryLayerAndTheHeadRunOnTheGpu()
    {
        Engine e = fixture.Require();
        Assert.True(e.Config.IsQwen4);
        Assert.Equal(e.Config.LayerCount, e.Placement!.GpuLayers);
        Assert.True(e.Placement.HeadOnGpu);
        Assert.IsType<GpuHcHeadNorm>(Assert.IsType<GpuOutputHead>(e.Model.Head).HeadNorm);
    }

    /// <summary>2560 tokens in batches of 512 (dense to 2050, sparse after) against the CPU path, on F32 weights so
    /// neither side quantizes activations (the CPU does for Q8_0 matrices, as llama.cpp; the GPU does not). Compared
    /// chunk by chunk, so the logits are never all held (2.5 GB per side).</summary>
    [SkippableFact]
    public void MatchesTheCpuPath()
    {
        fixture.Require();
        TestModels.Require(TestModels.Qwen4WideF32);
        using Engine gpu = Engine.Load(TestModels.Qwen4WideF32,
            new EngineOptions { ContextSize = 4096, BatchSize = 512, Backend = ComputeBackend.Gpu, Log = _ => { } });
        using Engine cpu = Engine.Load(TestModels.Qwen4WideF32,
            new EngineOptions { ContextSize = 4096, BatchSize = 512, Backend = ComputeBackend.Cpu });
        int[] tokens = LongTokens(gpu, Qwen4ModelTests.LongPrompt);
        using Session g = gpu.CreateSession(), c = cpu.CreateSession();
        int vocab = gpu.Config.VocabSize, from = CpuQsaAttention.SparseFrom(gpu.Config.Qwen4!);
        LogitsDiff dense = new(vocab), sparse = new(vocab);
        PairedEval.Run(t => c.EvalAll(t), t => g.EvalAll(t), tokens, Qwen4ModelTests.Chunk, vocab,
            (pos, x, y) => (pos < from ? dense : sparse).Add(x, y));
        output.WriteLine($"dense: {dense}; sparse: {sparse}");
        Assert.True(dense.MeanKl < 1e-7 && dense.Top1 >= 0.99, $"dense {dense}");
        Assert.True(sparse.MeanKl < 1e-7 && sparse.Top1 >= 0.99, $"sparse {sparse}");
    }

    /// <summary>Teacher-forced logits against llama.cpp on the CPU, with the n-gram embedding and without, on F32
    /// and Q8_0 weights. On Q8_0, llama.cpp (and DirectLLM's CPU path) quantize the activations to Q8_0, the GPU does
    /// not; the random weights amplify that into KL ~1e-3 (the CPU path: ~3e-4) where F32 agrees to ~1e-9.</summary>
    [SkippableTheory]
    [InlineData("f32", ComputeBackend.Gpu, 1e-6, 0.99)]
    [InlineData("q8", ComputeBackend.Gpu, 1e-3, 0.9)]
    [InlineData("q8-nople", ComputeBackend.Gpu, 5e-3, 0.8)]
    [InlineData("f32", ComputeBackend.Cpu, 1e-6, 0.99)]
    [InlineData("q8", ComputeBackend.Cpu, 1e-3, 0.9)]
    [InlineData("q8-nople", ComputeBackend.Cpu, 5e-3, 0.8)]
    public void TeacherForcedLogits(string model, ComputeBackend backend, double maxMeanKl, double minTop1)
    {
        fixture.Require();
        string path = model switch
        {
            "f32" => TestModels.Qwen4WideF32,
            "q8" => TestModels.Qwen4Wide,
            _ => TestModels.Qwen4WideNoPle,
        };
        ParityReport r = ParityTests.Run(output, path, 256, 2, backend);
        Assert.True(r.Top1Agreement >= minTop1, r.ToString());
        Assert.True(r.MeanKl < maxMeanKl, r.ToString());
    }

    /// <summary>3072 tokens in batches of 512, as llama.cpp evaluates them (-b 3072, -ub 512): from position 2051
    /// the QSA layers attend to the indexer's top 512 pools. Slow: the comparison holds 3072 x 248K logits (3 GB);
    /// set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [SkippableFact]
    public void SparseAttentionTeacherForcedLogits()
    {
        Slow.Require();
        fixture.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4WideF32, 3072, 1, ComputeBackend.Gpu,
            configure: o => o with { BatchSize = 512 }, corpus: LongCorpusFile());
        Assert.True(r.Top1Agreement >= 0.99, r.ToString());
        Assert.True(r.MeanKl < 1e-5, r.ToString());
    }

    /// <summary>The same 2560 tokens in batches of 64 and of 512 give the same logits: the sparse selection is per
    /// token.</summary>
    [SkippableFact]
    public void BatchSplitDoesNotChangeTheLogits()
    {
        Engine large = fixture.Require();
        using Engine small = Engine.Load(TestModels.Qwen4Wide,
            new EngineOptions { ContextSize = 4096, BatchSize = 64, Backend = ComputeBackend.Gpu, Log = _ => { } });
        int[] tokens = LongTokens(large, Qwen4ModelTests.LongPrompt);
        using Session a = small.CreateSession(), b = large.CreateSession();
        int vocab = large.Config.VocabSize;
        LogitsDiff all = new(vocab, kl: false), tail = new(vocab);
        PairedEval.Run(t => b.EvalAll(t), t => a.EvalAll(t), tokens, Qwen4ModelTests.Chunk, vocab, (pos, x, y) =>
        {
            all.Add(x, y);
            if (pos >= 2100)
            {
                tail.Add(x, y);
            }
        });
        output.WriteLine($"all: {all}; from 2100: {tail}");
        Assert.True(all.MaxAbs < 2e-2f, all.ToString());
        Assert.True(tail.Top1 >= 0.999, tail.ToString());
    }

    /// <summary>A prompt sharing a prefix resumes from a checkpoint of the recurrent state and the n-gram conv history
    /// and token ids (VRAM and host side), giving the logits of a fresh evaluation.</summary>
    [SkippableFact]
    public void SyncResumesFromACheckpoint()
    {
        fixture.Require();
        // Batches of 64: a prompt batch leaves a checkpoint behind, so the shared prefix has some.
        using Engine engine = Engine.Load(TestModels.Qwen4Wide,
            new EngineOptions { ContextSize = 4096, BatchSize = 64, Backend = ComputeBackend.Gpu, Log = _ => { } });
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
        Assert.True(diff < 1e-2f, $"max diff {diff}");
    }

    /// <summary>Decode steps one token at a time give the logits of the prompt evaluated in one batch.</summary>
    [SkippableFact]
    public void DecodeStepsMatchTheBatch()
    {
        Engine engine = fixture.Require();
        int[] tokens = LongTokens(engine, 40);
        using Session s = engine.CreateSession();
        float[] batch = s.EvalAll(tokens);
        s.Clear();
        int vocab = engine.Config.VocabSize;
        var steps = new float[batch.Length];
        for (int t = 0; t < tokens.Length; t++)
        {
            s.EvalAll(tokens.AsSpan(t, 1).ToArray()).CopyTo(steps, t * vocab);
        }
        LogitsDiff r = new LogitsDiff(vocab).AddAll(batch, steps);
        output.WriteLine(r.ToString());
        Assert.True(r.MeanKl < 1e-4 && r.Top1 >= 0.97, r.ToString());
    }

    /// <summary>The fused mixers (two dispatches, the token mixer's combine applied by the FFN mixer, the MoE combine
    /// fused with the hyper-connection combine) give the logits of the unfused dispatches, for a prompt batch and for
    /// decode steps; a hidden-state download between the blocks (a trace) applies the pending combine first.</summary>
    [SkippableFact]
    public void FusedMixersMatchTheUnfusedPath()
    {
        Engine engine = fixture.Require();
        GpuBackend gpu = engine.Model.Owned.OfType<GpuBackend>().Single();
        int[] tokens = LongTokens(engine, 48);
        int vocab = engine.Config.VocabSize;
        float[] Run(bool fused, bool trace)
        {
            gpu.FuseHyperConnections = fused;
            engine.Model.Trace = trace ? (_, h) => h.SyncToHost() : null;
            try
            {
                using Session s = engine.CreateSession();
                var all = new List<float>(s.EvalAll(tokens.AsSpan(0, 32).ToArray()));
                for (int t = 32; t < tokens.Length; t++)
                {
                    all.AddRange(s.EvalAll(tokens.AsSpan(t, 1).ToArray()));
                }
                return all.ToArray();
            }
            finally
            {
                gpu.FuseHyperConnections = true;
                engine.Model.Trace = null;
            }
        }
        float[] unfused = Run(fused: false, trace: false), fused = Run(fused: true, trace: false),
            traced = Run(fused: true, trace: true);
        LogitsDiff r = new LogitsDiff(vocab).AddAll(unfused, fused), rt = new LogitsDiff(vocab).AddAll(unfused, traced);
        output.WriteLine($"fused: {r}; fused with a trace: {rt}");
        Assert.True(r.MeanKl < 1e-7 && r.Top1 >= 0.99, r.ToString());
        Assert.True(rt.MeanKl < 1e-7 && rt.Top1 >= 0.99, rt.ToString());
    }

    /// <summary>Half the layers on the GPU, the rest (and the head) on the CPU.</summary>
    [SkippableFact]
    public void PartialOffloadMatchesTheFullOffload()
    {
        Engine full = fixture.Require();
        using Engine half = Engine.Load(TestModels.Qwen4Wide, new EngineOptions
        {
            ContextSize = 4096, BatchSize = 512, Backend = ComputeBackend.Gpu, GpuLayers = 4, Log = _ => { },
        });
        Assert.Equal(4, half.Placement!.GpuLayers);
        int[] tokens = LongTokens(full, 300);
        using Session a = full.CreateSession(), b = half.CreateSession();
        LogitsDiff r = new LogitsDiff(full.Config.VocabSize).AddAll(a.EvalAll(tokens), b.EvalAll(tokens));
        output.WriteLine(r.ToString());
        Assert.True(r.MeanKl < 1e-4 && r.Top1 >= 0.95, r.ToString());
    }

    /// <summary>The plan counts the hyper-connection and indexer weights (BF16 widened to F32), the QSA layers' K/V
    /// and indexer keys, the recurrent state (with the n-gram conv history) times its checkpoints, and leaves the n-gram
    /// table in the mmap.</summary>
    [SkippableFact]
    public void PlanCountsQwen4StateAndKeepsTheNgramTableOutOfVram()
    {
        Engine e = fixture.Require();
        PlacementPlan plan = e.Placement!;
        ModelConfig c = e.Config;
        output.WriteLine(plan.ToString());
        ulong expected = 0;
        for (int i = 0; i < c.LayerCount; i++)
        {
            expected += c.Linear!.IsRecurrent(i)
                ? GpuDeltaNetBody.SessionBytes(c, GpuQwen4Blocks.PleStateFloats(c, i))
                : GpuGatedAttention.SessionBytes(c, 4096, qsa: true);
        }
        Assert.Equal(expected, plan.KvBytes);
        using Session s = e.CreateSession();
        Assert.Equal((long)plan.KvBytes, s.Kv.Bytes);
        Assert.Contains("n-gram table", plan.Describe(), StringComparison.Ordinal);
    }

    /// <summary>The tiny CPU model's 8-wide residual is below the GPU kernels' row granularity: a GPU request fails
    /// with the reason, auto falls back to the CPU.</summary>
    [SkippableFact]
    public void TheTinyModelIsTooNarrowForTheGpu()
    {
        GpuGate.Require();
        TestModels.Require(TestModels.Qwen4Tiny);
        var e = Assert.Throws<NotSupportedException>(() => Engine.Load(TestModels.Qwen4Tiny,
            new EngineOptions { ContextSize = 256, BatchSize = 64, Backend = ComputeBackend.Gpu, Log = _ => { } }));
        Assert.Contains("is not a multiple of 32", e.Message, StringComparison.Ordinal);
        using Engine auto = Engine.Load(TestModels.Qwen4Tiny,
            new EngineOptions { ContextSize = 256, BatchSize = 64, Backend = ComputeBackend.Auto, Log = _ => { } });
        Assert.Equal(ComputeBackend.Cpu, auto.Backend);
    }

    /// <summary>Qwen4-35B-A3B Q4_K_M with the default placement (every layer on the GPU, VRAM expert cache) against
    /// llama.cpp on the CPU. Slow: set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [SkippableFact]
    public void Qwen4_35B_A3B_TeacherForcedLogits()
    {
        Slow.Require();
        GpuGate.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4_35B_A3B, 256, 1, ComputeBackend.Gpu);
        Assert.True(r.Top1Agreement >= 0.92, r.ToString());
        Assert.True(r.MedianKl < 1e-3, r.ToString());
        Assert.True(r.MeanKl < 0.1, r.ToString());
    }

    /// <summary>The 35B over 3072 tokens in batches of 512 (as llama.cpp's -ub 512): the last third with QSA's sparse
    /// selection. Slow: set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [SkippableFact]
    public void Qwen4_35B_A3B_SparseAttentionTeacherForcedLogits()
    {
        Slow.Require();
        GpuGate.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4_35B_A3B, 3072, 1, ComputeBackend.Gpu,
            configure: o => o with { BatchSize = 512 }, corpus: LongCorpusFile());
        Assert.True(r.Top1Agreement >= 0.9, r.ToString());
        Assert.True(r.MedianKl < 2e-3, r.ToString());
        Assert.True(r.MeanKl < 0.1, r.ToString());
    }
}
