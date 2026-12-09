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
        Skip.If(_engine.Value == null, $"{TestModels.Qwen4Wide} not found");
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
    private static float MaxDiff(float[] a, float[] b) => a.Zip(b).Max(p => MathF.Abs(p.First - p.Second));

    /// <summary>Mean KL(a || b) and top-1 agreement over the positions of two logits arrays.</summary>
    private static (double MeanKl, double MaxKl, double Top1) Compare(float[] a, float[] b, int vocab, int from = 0)
    {
        int n = a.Length / vocab;
        double sum = 0, max = 0;
        int same = 0;
        for (int t = from; t < n; t++)
        {
            double[] pa = LogitsParity.LogSoftmax(a.AsSpan(t * vocab, vocab));
            double[] pb = LogitsParity.LogSoftmax(b.AsSpan(t * vocab, vocab));
            double kl = 0;
            int ia = 0, ib = 0;
            for (int i = 0; i < vocab; i++)
            {
                kl += Math.Exp(pa[i]) * (pa[i] - pb[i]);
                ia = pa[i] > pa[ia] ? i : ia;
                ib = pb[i] > pb[ib] ? i : ib;
            }
            sum += kl;
            max = Math.Max(max, kl);
            same += ia == ib ? 1 : 0;
        }
        return (sum / (n - from), max, (double)same / (n - from));
    }

    private static string LongCorpus()
    {
        string path = Path.Combine(Path.GetTempPath(), "dllm-parity", "parity_corpus_x5.txt");
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string all = string.Concat(Enumerable.Repeat(File.ReadAllText(TestModels.DataFile("parity_corpus.txt")), 5));
        if (!File.Exists(path) || File.ReadAllText(path) != all)
        {
            File.WriteAllText(path, all);
        }
        return path;
    }

    private static int[] LongTokens(Engine e, int count)
    {
        int[] tokens = e.Tokenizer.Encode(File.ReadAllText(LongCorpus())).Take(count).ToArray();
        Assert.Equal(count, tokens.Length);
        return tokens;
    }

    [SkippableFact]
    public void EveryLayerAndTheHeadRunOnTheGpu()
    {
        Engine e = fixture.Require();
        Assert.True(e.Config.IsQwen4);
        Assert.Equal(e.Config.LayerCount, e.Placement!.GpuLayers);
        Assert.True(e.Placement.HeadOnGpu);
        Assert.IsType<GpuQwen4Head>(e.Model.Head);
    }

    /// <summary>2560 tokens in batches of 512 (dense to 2050, sparse after) against the CPU path, on F32 weights so
    /// neither side quantizes activations (the CPU does for Q8_0 matrices, as llama.cpp; the GPU does not).</summary>
    [SkippableFact]
    public void MatchesTheCpuPath()
    {
        fixture.Require();
        TestModels.Require(TestModels.Qwen4WideF32);
        using Engine gpu = Engine.Load(TestModels.Qwen4WideF32,
            new EngineOptions { ContextSize = 4096, BatchSize = 512, Backend = ComputeBackend.Gpu, Log = _ => { } });
        using Engine cpu = Engine.Load(TestModels.Qwen4WideF32,
            new EngineOptions { ContextSize = 4096, BatchSize = 512, Backend = ComputeBackend.Cpu });
        int[] tokens = LongTokens(gpu, 2560);
        using Session g = gpu.CreateSession(), c = cpu.CreateSession();
        float[] lg = g.EvalAll(tokens), lc = c.EvalAll(tokens);
        int vocab = gpu.Config.VocabSize, from = CpuQsaAttention.SparseFrom(gpu.Config.Qwen4!);
        var dense = Compare(lc[..(from * vocab)], lg[..(from * vocab)], vocab);
        var sparse = Compare(lc, lg, vocab, from);
        output.WriteLine($"dense: KL mean {dense.MeanKl:E2} max {dense.MaxKl:E2} top-1 {dense.Top1:P2}; " +
                         $"sparse: KL mean {sparse.MeanKl:E2} max {sparse.MaxKl:E2} top-1 {sparse.Top1:P2}");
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
    /// the QSA layers attend to the indexer's top 512 pools.</summary>
    [SkippableFact]
    public void SparseAttentionTeacherForcedLogits()
    {
        fixture.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4WideF32, 3072, 1, ComputeBackend.Gpu,
            configure: o => o with { BatchSize = 512 }, corpus: LongCorpus());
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
        int[] tokens = LongTokens(large, 2560);
        using Session a = small.CreateSession(), b = large.CreateSession();
        float[] la = a.EvalAll(tokens), lb = b.EvalAll(tokens);
        int vocab = large.Config.VocabSize;
        var tail = Compare(lb, la, vocab, 2100);
        output.WriteLine($"max |dlogit| {MaxDiff(la, lb)}; from 2100: KL mean {tail.MeanKl:E2} top-1 {tail.Top1:P2}");
        Assert.True(MaxDiff(la, lb) < 2e-2f, $"max diff {MaxDiff(la, lb)}");
        Assert.True(tail.Top1 >= 0.999, $"{tail}");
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
        Assert.True(MaxDiff(full, incremental) < 1e-2f, $"max diff {MaxDiff(full, incremental)}");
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
        var r = Compare(batch, steps, vocab);
        output.WriteLine($"KL mean {r.MeanKl:E2} max {r.MaxKl:E2} top-1 {r.Top1:P2}; max |dlogit| {MaxDiff(batch, steps)}");
        Assert.True(r.MeanKl < 1e-4 && r.Top1 >= 0.97, $"{r}");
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
        var r = Compare(a.EvalAll(tokens), b.EvalAll(tokens), full.Config.VocabSize);
        output.WriteLine($"KL mean {r.MeanKl:E2} max {r.MaxKl:E2} top-1 {r.Top1:P2}");
        Assert.True(r.MeanKl < 1e-4 && r.Top1 >= 0.95, $"{r}");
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
            expected += GpuQwen4Blocks.SessionBytes(c, i, 4096);
        }
        Assert.Equal(expected, plan.KvBytes);
        using Session s = e.CreateSession();
        Assert.Equal((long)plan.KvBytes, s.Kv.Bytes);
        Assert.Contains("n-gram table", plan.Describe(), StringComparison.Ordinal);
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
            configure: o => o with { BatchSize = 512 }, corpus: LongCorpus());
        Assert.True(r.Top1Agreement >= 0.9, r.ToString());
        Assert.True(r.MedianKl < 2e-3, r.ToString());
        Assert.True(r.MeanKl < 0.1, r.ToString());
    }
}
