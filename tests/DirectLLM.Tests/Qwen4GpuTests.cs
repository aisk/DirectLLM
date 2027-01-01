using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The GPU-sized tiny Qwen4 (<see cref="TestModels.Qwen4Wide"/>) with every layer on the GPU.</summary>
public sealed class Qwen4GpuFixture : IDisposable
{
    private readonly LazyEngine _engine = new(TestModels.Qwen4Wide,
        new EngineOptions { Context = 4096, Device = ComputeDevice.Gpu, Log = _ => { }, Debug = new DebugOptions { PrefillBatch = 512 } },
        fixedVram: true);

    public Engine Require() => _engine.Require();

    public void Dispose() => _engine.Dispose();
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
        Assert.NotNull(e.Config.Qwen4);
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
            new EngineOptions { Context = 4096, Device = ComputeDevice.Gpu, Log = _ => { }, Debug = new DebugOptions { PrefillBatch = 512 } });
        using Engine cpu = Engine.Load(TestModels.Qwen4WideF32,
            new EngineOptions { Context = 4096, Device = ComputeDevice.Cpu, Debug = new DebugOptions { PrefillBatch = 512 } });
        int[] tokens = LongTokens(gpu, Qwen4ModelTests.LongPrompt);
        using Session g = gpu.CreateSession(), c = cpu.CreateSession();
        int vocab = gpu.Config.VocabSize, from = gpu.Config.Qwen4!.SparseFrom;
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
    [InlineData("f32", ComputeDevice.Gpu, 1e-6, 0.99)]
    [InlineData("q8", ComputeDevice.Gpu, 1e-3, 0.9)]
    [InlineData("q8-nople", ComputeDevice.Gpu, 5e-3, 0.8)]
    [InlineData("f32", ComputeDevice.Cpu, 1e-6, 0.99)]
    [InlineData("q8", ComputeDevice.Cpu, 1e-3, 0.9)]
    [InlineData("q8-nople", ComputeDevice.Cpu, 5e-3, 0.8)]
    public void TeacherForcedLogits(string model, ComputeDevice backend, double maxMeanKl, double minTop1)
    {
        fixture.Require();
        string path = model switch
        {
            "f32" => TestModels.Qwen4WideF32,
            "q8" => TestModels.Qwen4Wide,
            _ => TestModels.Qwen4WideNoPle,
        };
        ParityReport r = ParityTests.Run(output, path, 256, 2, backend);
        new ParityBounds(MinTop1: minTop1, MaxMeanKl: maxMeanKl).Check(r);
    }

    /// <summary>3072 tokens in batches of 512, as llama.cpp evaluates them (-b 3072, -ub 512): from position 2051
    /// the QSA layers attend to the indexer's top 512 pools. Slow (compared 512 positions at a time);
    /// set DLLM_SLOW_TESTS=1.</summary>
    [Trait("Category", "Slow")]
    [SkippableFact]
    public void SparseAttentionTeacherForcedLogits()
    {
        Slow.Require();
        fixture.Require();
        ParityReport r = ParityTests.Run(output, TestModels.Qwen4WideF32, 3072, 1, ComputeDevice.Gpu,
            configure: o => o with { Debug = o.Debug with { PrefillBatch = 512 } }, corpus: LongCorpusFile());
        new ParityBounds(MinTop1: 0.99, MaxMeanKl: 1e-5).Check(r);
    }

    /// <summary>The same 2560 tokens in batches of 64 and of 512 give the same logits: the sparse selection is per
    /// token. On fp32 GEMMs: the int8 GEMMs' rounding turns the batches' different order of summation into logit
    /// differences of about 4e-2.</summary>
    [SkippableFact]
    public void BatchSplitDoesNotChangeTheLogits()
    {
        fixture.Require();
        using var large = new LazyEngine(TestModels.Qwen4Wide, new EngineOptions
        {
            Context = 4096, Device = ComputeDevice.Gpu, Log = _ => { },
            Debug = new DebugOptions { PrefillBatch = 512, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32") },
        }, fixedVram: true);
        CheckBatchSplit(large.Require());
    }

    private void CheckBatchSplit(Engine large)
    {
        using Engine small = Engine.Load(TestModels.Qwen4Wide,
            new EngineOptions { Context = 4096, Device = ComputeDevice.Gpu, Log = _ => { }, Debug = new DebugOptions { PrefillBatch = 64, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32") } });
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

    /// <summary>A saved QSA layer holds zeros for the pool that is not complete, whatever its row holds in VRAM, and no
    /// token reads such a row before a batch wrote it: past the dense range, with a pool half full, a session over
    /// poisoned rows and one restored from its state decode through the next pools with the logits of an untouched
    /// session, bit for bit (<see cref="QsaKvStateTests"/> checks the CPU layer).</summary>
    [SkippableFact]
    public void UnwrittenIndexerRowsAreNeitherSavedNorRead()
    {
        Engine engine = fixture.Require();
        GpuBackend gpu = engine.Model.Owned.OfType<GpuBackend>().Single();
        Qwen4Config q = engine.Config.Qwen4!;
        int dim = q.IndexerDim, length = q.SparseFrom + 50;
        Assert.NotEqual(0, length % q.CompressRatio);
        int[] tokens = LongTokens(engine, length + 3 * q.CompressRatio);
        void Poison(Session s)
        {
            engine.Model.FlushDevices();
            for (int l = 0; l < s.Kv.LayerCount; l++)
            {
                if (s.Kv[l] is GpuQsaKvLayer layer)
                {
                    PoisonIndex(gpu.Device, layer, s.Kv.Length, dim, q.CompressRatio);
                }
            }
        }
        using Session plain = engine.CreateSession(), poisoned = engine.CreateSession(), restored = engine.CreateSession();
        plain.Eval(tokens.AsSpan(0, length));
        poisoned.Eval(tokens.AsSpan(0, length));
        Poison(poisoned);
        Poison(restored);
        KvCacheState state = poisoned.Kv.Save();
        int qsa = 0;
        foreach (KvLayerState layer in state.Layers.Where(l => l.IndexPooled is not null))
        {
            qsa++;
            Assert.Equal(length / q.CompressRatio * dim, layer.IndexPooled!.Length);
            Assert.DoesNotContain(BitConverter.HalfToUInt16Bits((Half)1000f), layer.IndexPooled);
        }
        Assert.True(qsa > 0);
        restored.Kv.Restore(state);
        for (int i = length; i < tokens.Length; i++)
        {
            float[] expected = plain.Eval(tokens.AsSpan(i, 1));
            Assert.Equal(expected, poisoned.Eval(tokens.AsSpan(i, 1)));
            Assert.Equal(expected, restored.Eval(tokens.AsSpan(i, 1)));
        }
        // A layer without indexer weights: nothing ever writes its indexer keys.
        using var bare = new GpuQsaKvLayer(gpu.Device, 0, 64, engine.Config, indexed: false);
        PoisonIndex(gpu.Device, bare, 0, dim, q.CompressRatio);
        KvLayerState saved = bare.Save(22);
        Assert.Equal(new ushort[22 * dim], saved.IndexRaw!);
        Assert.Equal(new ushort[22 / q.CompressRatio * dim], saved.IndexPooled!);
    }

    /// <summary>Overwrites the indexer rows that no batch of the first <paramref name="length"/> positions
    /// wrote.</summary>
    private static void PoisonIndex(GpuDevice device, GpuQsaKvLayer layer, int length, int dim, int ratio)
    {
        void Fill(GpuBuffer buffer, int from, int to)
        {
            var rows = new ushort[(to - from) * dim];
            Array.Fill(rows, BitConverter.HalfToUInt16Bits((Half)1000f));
            device.Upload<ushort>(buffer, rows, (ulong)from * (ulong)dim * 2);
        }
        Fill(layer.Raw, length, layer.Allocated);
        Fill(layer.Pooled, length / ratio, layer.Allocated / ratio + 1);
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
        using Engine half = FixedVram.Load(TestModels.Qwen4Wide, new EngineOptions
        {
            Context = 4096,
            Device = ComputeDevice.Gpu,
            Log = _ => { },
            Debug = new DebugOptions { GpuLayers = 4, PrefillBatch = 512 },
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
        var e = Assert.Throws<UnsupportedModelException>(() => Engine.Load(TestModels.Qwen4Tiny,
            new EngineOptions { Context = 256, Device = ComputeDevice.Gpu, Log = _ => { }, Debug = new DebugOptions { PrefillBatch = 64 } }));
        Assert.Contains("is not a multiple of 32", e.Message, StringComparison.Ordinal);
        Assert.Equal((UnsupportedModelReason.Feature, ComputeDevice.Gpu), (e.Reason, e.Device));
        using Engine auto = Engine.Load(TestModels.Qwen4Tiny,
            new EngineOptions { Context = 256, Device = ComputeDevice.Auto, Log = _ => { }, Debug = new DebugOptions { PrefillBatch = 64 } });
        Assert.Equal(ComputeDevice.Cpu, auto.Backend);
    }
}

/// <summary>The GPU-sized tiny Qwen4 on WARP (4-lane waves): a prefill batch, then decode steps, which run the fused
/// mixer (hc_pre.hlsl, whose reduction assumed 16 lanes or more before it got a groupshared variant) and the grouped
/// sparse-capable attention kernel, against the CPU path on F32 weights.</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
[Trait("Category", "Model")]
public class Qwen4WarpTests(WarpFixture warp, ITestOutputHelper output)
{
    [SkippableFact]
    public void PrefillAndFusedMixerDecodeMatchTheCpuPath()
    {
        warp.Require();
        TestModels.Require(TestModels.Qwen4WideF32);
        EngineOptions Options(ComputeDevice device) => new()
        {
            Context = 256,
            Device = device,
            AdapterIndex = device == ComputeDevice.Gpu ? warp.AdapterIndex : null,
            Log = _ => { },
            Debug = new DebugOptions { PrefillBatch = 64 },
        };
        using Engine gpu = Engine.Load(TestModels.Qwen4WideF32, Options(ComputeDevice.Gpu));
        using Engine cpu = Engine.Load(TestModels.Qwen4WideF32, Options(ComputeDevice.Cpu));
        Assert.Equal(gpu.Config.LayerCount, gpu.Placement!.GpuLayers);
        var rng = new Random(4);
        int[] tokens = Enumerable.Range(0, 40).Select(_ => rng.Next(gpu.Config.VocabSize)).ToArray();
        int vocab = gpu.Config.VocabSize;
        using Session g = gpu.CreateSession(), c = cpu.CreateSession();
        var diff = new LogitsDiff(vocab);
        // One prefill batch of 32 (GEMMs, the unfused mixer), then 8 decode steps (the fused mixer).
        diff.AddAll(c.EvalAll(tokens[..32]), g.EvalAll(tokens[..32]));
        for (int i = 32; i < tokens.Length; i++)
        {
            diff.Add(c.Eval(tokens.AsSpan(i, 1)), g.Eval(tokens.AsSpan(i, 1)));
        }
        output.WriteLine($"WARP against the CPU: {diff}");
        Assert.True(diff.MeanKl < 1e-7 && diff.Top1 >= 0.99, diff.ToString());
    }
}
