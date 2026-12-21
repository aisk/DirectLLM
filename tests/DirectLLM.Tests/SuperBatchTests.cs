using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Super-batches (<see cref="Transformer.SuperBatchTokens"/>) on the CPU with the synthetic models: a long
/// prompt run layer by layer over several batches gives the logits of the batch-major run bit for bit (every batch
/// runs the same kernels on the same rows), and a cancelled super-batch rolls back to its start, which the recurrent
/// layers keep a checkpoint of however many sub-batches ran. The GPU build sets the super-batch only when every
/// layer is on the GPU; the CPU blocks need nothing of their own for it, so these tests set it directly.</summary>
public class SuperBatchTests(ITestOutputHelper output)
{
    private const int Batch = 16;

    private static Engine Load(string model) => Engine.Load(SyntheticModels.All[model](), new EngineOptions
    {
        Context = 256,
        Device = ComputeDevice.Cpu,
        Log = _ => { },
        Debug = new DebugOptions { PrefillBatch = Batch },
    });

    private static int[] Tokens(int count, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, count).Select(_ => rng.Next(0, 256)).ToArray();
    }

    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen3moe")]
    [InlineData("qwen35moe")]
    public void LayerMajorMatchesBatchMajor(string model)
    {
        using Engine engine = Load(model);
        Transformer m = engine.Model;
        Assert.Equal(Batch, m.MaxBatch);
        int[] prompt = Tokens(100, 1), more = Tokens(40, 2);
        int vocab = engine.Config.VocabSize;
        using Session a = engine.CreateSession(), b = engine.CreateSession();

        m.SuperBatchTokens = 0;
        float[] expected = a.EvalAll(prompt);
        float[] expectedMore = a.EvalAll(more);
        float[] expectedStep = a.EvalAll([7]);

        // 64 tokens: the prompt runs as a super-batch of 4 sub-batches, then one of 3 (the last shorter), and the
        // continuation as one of 3 (from a cache that holds 100 positions).
        m.SuperBatchTokens = 64;
        var order = new List<string>();
        m.Trace = (name, _) => order.Add(name);
        float[] actual;
        try
        {
            actual = b.EvalAll(prompt);
        }
        finally
        {
            m.Trace = null;
        }
        // Layer-major: every sub-batch passes layer 0 before any passes layer 1.
        int layers = engine.Config.LayerCount;
        Assert.Equal(["embd", "embd", "embd", "embd"], order.Take(4));
        Assert.All(order.Skip(4).Take(8), name => Assert.EndsWith("-0", name));
        Assert.StartsWith("ffn_inp-1", order[12]);
        Assert.Equal(prompt.Length * vocab, actual.Length);
        Assert.Equal(expected, actual);
        Assert.Equal(expectedMore, b.EvalAll(more));
        Assert.Equal(expectedStep, b.EvalAll([7]));
        Assert.Equal(a.Tokens, b.Tokens);
        output.WriteLine($"{model}: {layers} layers, {prompt.Length + more.Length + 1} tokens equal");
    }

    /// <summary>A super-batch cancelled after a recurrent layer ran more sub-batches than the checkpoint ring holds
    /// still rolls back to its start (the checkpoint there is kept), and resuming gives the logits of a run without
    /// the cancellation.</summary>
    [Fact]
    public void CancelledSuperBatchRollsBackToItsStart()
    {
        using Engine engine = Load("qwen35moe");
        Transformer m = engine.Model;
        Assert.True(engine.Config.Linear is not null, "a recurrent model");
        int[] prompt = Tokens(8 * Batch, 3);
        using Session s = engine.CreateSession();
        m.SuperBatchTokens = 7 * Batch;
        s.Eval(prompt[..Batch]); // one batch: a checkpoint at 16
        using var cts = new CancellationTokenSource();
        int seen = 0;
        m.Trace = (name, _) =>
        {
            // Layer 1 (layer 0 ran all 7 sub-batches, so 7 checkpoints passed through its ring of 4), sub-batch 5.
            if (name == "l_out-1" && ++seen == 6)
            {
                cts.Cancel();
            }
        };
        try
        {
            Assert.ThrowsAny<OperationCanceledException>(() => s.Eval(prompt[Batch..], cts.Token));
        }
        finally
        {
            m.Trace = null;
        }
        Assert.Equal(Batch, s.Kv.Length);
        Assert.Equal(prompt[..Batch], s.Tokens);

        float[] resumed = s.Eval(prompt[Batch..]);
        using Session fresh = engine.CreateSession();
        m.SuperBatchTokens = 0;
        fresh.Eval(prompt[..Batch]);
        Assert.Equal(fresh.Eval(prompt[Batch..]), resumed);
    }

    /// <summary>A super-batch after decode steps (no checkpoint at its start) cancelled late rolls back to the prompt's
    /// last checkpoint, not to 0.</summary>
    [Fact]
    public void CancelledSuperBatchAfterDecodeKeepsThePromptCheckpoint()
    {
        using Engine engine = Load("qwen35moe");
        // The model directly, as a session would: under the gate, so no background work (the memory governor's idle
        // check, the hot-expert preload) uses the device meanwhile.
        using EngineGate.Releaser held = engine.Gate.Enter();
        Transformer m = engine.Model;
        int[] prompt = Tokens(Batch + 3 + 7 * Batch, 6);
        using KvCache kv = m.CreateKvCache(256);
        m.SuperBatchTokens = 7 * Batch;
        m.Forward(prompt[..Batch], kv); // a checkpoint at 16
        float[] logits = new float[engine.Config.VocabSize];
        foreach (int t in prompt[Batch..(Batch + 3)])
        {
            m.ForwardInto([t], kv, logits, decode: true); // no checkpoint
        }
        using var cts = new CancellationTokenSource();
        int seen = 0;
        m.Trace = (name, _) =>
        {
            if (name == "l_out-1" && ++seen == 6)
            {
                cts.Cancel();
            }
        };
        try
        {
            Assert.ThrowsAny<OperationCanceledException>(() => m.Forward(prompt[(Batch + 3)..], kv, ct: cts.Token));
        }
        finally
        {
            m.Trace = null;
        }
        Assert.Equal(Batch + 3, kv.Length);
        kv.Truncate(kv.Length); // as the session does after a failed pass
        Assert.Equal(Batch, kv.Length);
    }

    /// <summary>A super-batch leaves its start and its last sub-batch ends in the checkpoint ring, so a rewind into
    /// it can go back to its start.</summary>
    [Fact]
    public void ASuperBatchKeepsTheCheckpointAtItsStart()
    {
        using Engine engine = Load("qwen35moe");
        Transformer m = engine.Model;
        int[] prompt = Tokens(8 * Batch, 4);
        using Session s = engine.CreateSession();
        m.SuperBatchTokens = 7 * Batch;
        s.Eval(prompt[..Batch]);
        s.Eval(prompt[Batch..]);
        KvCache kv = s.Kv;
        int layer = Enumerable.Range(0, kv.LayerCount).First(i => kv[i] is Cpu.DeltaNetStateLayer);
        var st = (Cpu.DeltaNetStateLayer)kv[layer];
        Assert.Equal([Batch, 6 * Batch, 7 * Batch, 8 * Batch], st.CheckpointPositions);
    }

    /// <summary>The sub-batches' hidden states: one batch of the widest hidden state per sub-batch after the first, for
    /// a super-batch rounded down to whole batches.</summary>
    [Fact]
    public void TheHiddenStatesTakeABatchPerLaterSubBatch()
    {
        ModelConfig moe = PlannerInputs.Moe30B().Config;
        ulong batch = 512UL * (ulong)moe.HiddenWidth * 4, ahead = 512UL * (ulong)moe.EmbeddingLength * 4;
        Assert.Equal(0UL, PlacementSolver.SuperBatchBytes(moe, 0, 512, true));
        Assert.Equal(7 * batch + ahead, PlacementSolver.SuperBatchBytes(moe, 4096, 512, true));
        Assert.Equal(3 * batch + ahead, PlacementSolver.SuperBatchBytes(moe, 2048, 512, true));
        Assert.Equal(0UL, PlacementSolver.SuperBatchBytes(moe, 1000, 512, true));
        Assert.Equal(7 * batch, PlacementSolver.SuperBatchBytes(moe, 4096, 512, false));
        Assert.Equal(1536, PlacementSolver.SuperBatchRound(2000, 512));
        Assert.Equal(0, PlacementSolver.SuperBatchRound(1000, 512));
    }

    /// <summary>super-batch=auto takes the sub-batches' hidden states from a large expert cache (a few slots), and
    /// leaves a small cache alone; a forced size is reserved like scratch. Partial offloads and resident experts run
    /// batch-major.</summary>
    [Fact]
    public void ThePlanTakesTheHiddenStatesFromALargeExpertCache()
    {
        ModelInventory inv = PlannerInputs.Moe30B();
        PlanOptions o = PlannerInputs.Ctx4K with { MaxBatch = 512 };
        PlanOptions With(int? tokens) => o with { Debug = o.Debug with { SuperBatchTokens = tokens } };
        ulong bytes = PlacementSolver.SuperBatchBytes(inv.Config, DebugOptions.AutoSuperBatchTokens, 512, true);

        HardwareInfo big = PlannerInputs.Machine(16);
        PlacementPlan off = PlacementSolver.Solve(inv, big, With(0));
        PlacementPlan auto = PlacementSolver.Solve(inv, big, o);
        PlacementPlan forced = PlacementSolver.Solve(inv, big, With(2048));
        Assert.Equal(ExpertMode.Cache, off.ExpertMode);
        Assert.Equal(inv.Config.LayerCount, off.GpuLayers);
        Assert.Equal(0, off.SuperBatchTokens);
        Assert.Equal(DebugOptions.AutoSuperBatchTokens, auto.SuperBatchTokens);
        Assert.Equal(off.ScratchBytes + bytes, auto.ScratchBytes);
        Assert.InRange(off.ExpertSlots - auto.ExpertSlots, (int)(bytes / off.ExpertSlotBytes),
            (int)(bytes / off.ExpertSlotBytes) + 1);
        Assert.Equal(2048, forced.SuperBatchTokens);
        Assert.Equal(off.ScratchBytes + PlacementSolver.SuperBatchBytes(inv.Config, 2048, 512, true), forced.ScratchBytes);

        // A cache the hidden states would take more than AutoSuperBatchCacheShare of keeps its slots.
        HardwareInfo small = PlannerInputs.Machine(2);
        PlacementPlan smallOff = PlacementSolver.Solve(inv, small, With(0));
        PlacementPlan smallAuto = PlacementSolver.Solve(inv, small, o);
        Assert.Equal(0, smallAuto.SuperBatchTokens);
        Assert.Equal(smallOff.ExpertSlots + smallOff.PrefillExpertSlots,
            smallAuto.ExpertSlots + smallAuto.PrefillExpertSlots);
        Assert.Equal(smallOff.ScratchBytes, smallAuto.ScratchBytes);

        PlacementPlan resident = PlacementSolver.Solve(inv, PlannerInputs.Machine(48), o);
        Assert.Equal(ExpertMode.Resident, resident.ExpertMode);
        Assert.Equal(0, resident.SuperBatchTokens);
        PlacementPlan partial = PlacementSolver.Solve(inv, big,
            o with { Debug = o.Debug with { GpuLayers = inv.Config.LayerCount - 1 } });
        Assert.Equal(0, partial.SuperBatchTokens);
    }

    /// <summary>The checkpoint ring evicts the oldest position except the one to keep.</summary>
    [Fact]
    public void TheRingKeepsTheProtectedCheckpoint()
    {
        var ring = new CheckpointRing<object>(() => new object());
        foreach (int p in new[] { 10, 20, 30, 40, 50, 60 })
        {
            ring.TakeCheckpoint(p, keep: 10);
        }
        Assert.Equal([10, 40, 50, 60], ring.CheckpointPositions);
        ring.TakeCheckpoint(70);
        Assert.Equal([40, 50, 60, 70], ring.CheckpointPositions);
        Assert.Equal(40, ring.Restorable(45));
        // No checkpoint at the start (decode steps before it): the newest one before it is kept.
        foreach (int p in new[] { 80, 90, 100, 110 })
        {
            ring.TakeCheckpoint(p, keep: 75);
        }
        Assert.Equal([70, 90, 100, 110], ring.CheckpointPositions);
    }
}

/// <summary>Super-batches on the GPU: the synthetic MoE models with a small expert cache (each sub-batch uploads
/// misses, later ones hit what the earlier ones pinned), and the planner's choice. Bit for bit against batch-major:
/// a sub-batch runs the kernels of a batch of its own on the same rows; only the cache slots differ.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class SuperBatchGpuTests(GpuFixture fixture, ITestOutputHelper output)
{
    // No WARP lane: the engines load on the default hardware adapter (no AdapterIndex), not on the fixture's device.
    /// <param name="slots">Expert cache slots (0: the experts as planned, resident): fewer than the experts of all
    /// layers but room for two sub-batches' experts of one layer, so batch-major uploads every batch's experts again
    /// and layer-major keeps them for the layer's later sub-batches.</param>
    [SkippableTheory]
    [InlineData("qwen3", 0)]
    [InlineData("qwen3moe", 0)]
    [InlineData("qwen3moe", 200)]
    [InlineData("qwen35moe", 72)]
    public void LayerMajorMatchesBatchMajor(string model, int slots)
    {
        fixture.Require();
        Engine Load(int superBatch, bool routeAhead = true, bool copyQueue = false) => Engine.Load(SyntheticModels.All[model](), new EngineOptions
        {
            Context = 512,
            Device = ComputeDevice.Gpu,
            Log = _ => { },
            Debug = new DebugOptions
            {
                PrefillBatch = 32, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32"), SuperBatchTokens = superBatch, RouteAhead = routeAhead,
                ExpertCopyQueue = copyQueue,
                ExpertMode = slots > 0 ? ExpertMode.Cache : null, MaxExpertSlots = slots,
                // A CPU miss in decode quantizes the activations, so the decode step would depend on what the cache
                // held.
                DecodeMissPolicy = ExpertMissPolicy.Upload,
            },
        });
        var rng = new Random(5);
        int[] prompt = Enumerable.Range(0, 300).Select(_ => rng.Next(0, 256)).ToArray();
        using Engine batchMajor = Load(0), layerMajor = Load(128);
        Assert.Equal(0, batchMajor.Model.SuperBatchTokens);
        Assert.Equal(128, layerMajor.Model.SuperBatchTokens);
        using Session a = batchMajor.CreateSession(), b = layerMajor.CreateSession();
        float[] expected = a.EvalAll(prompt);
        float[] actual = b.EvalAll(prompt);
        var d = new LogitsDiff(batchMajor.Config.VocabSize).AddAll(expected, actual);
        long uploadedA = batchMajor.Model.ExpertStats?.UploadedBytes ?? 0, uploadedB = layerMajor.Model.ExpertStats?.UploadedBytes ?? 0;
        output.WriteLine($"{model}, {slots} slots: {d}; uploaded {uploadedA >> 10} KiB batch-major, {uploadedB >> 10} KiB layer-major");
        Assert.True(expected.AsSpan().SequenceEqual(actual), d.ToString());
        float[] step = a.EvalAll([9]);
        Assert.Equal(step, b.EvalAll([9]));
        if (slots > 0)
        {
            Assert.True(uploadedB < uploadedA, $"layer-major uploaded {uploadedB} bytes, batch-major {uploadedA}");
            // The first sub-batch's MoE block of every layer recorded the other sub-batches' token mixers while it
            // waited for its routing; without route-ahead the logits are the same.
            ExpertStats stats = layerMajor.Model.ExpertStats!;
            Assert.True(stats.RouteAheads > 0);
            using Engine plain = Load(128, routeAhead: false);
            using Session c = plain.CreateSession();
            Assert.True(expected.AsSpan().SequenceEqual(c.EvalAll(prompt)));
            Assert.Equal(0, plain.Model.ExpertStats!.RouteAheads);
            // The uploads on the copy queue (also a pass restart's, batch-major) change only the schedule.
            foreach (int sb in new[] { 0, 128 })
            {
                using Engine copies = Load(sb, copyQueue: true);
                using Session q = copies.CreateSession();
                Assert.True(expected.AsSpan().SequenceEqual(q.EvalAll(prompt)), $"copy queue, super-batch {sb}");
                Assert.Equal(step, q.EvalAll([9]));
            }
        }
    }

    /// <summary>Route-ahead on Qwen4 without a shared expert: the routed body writes the hyper-connection block's FFN
    /// output itself (no shared expert adds into it first), so its zeroing must come after the later sub-batches'
    /// token mixers, which write the same scratch. Bit for bit against route-ahead off, through a small expert cache
    /// with the uploads on the copy queue.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void RouteAheadMatchesWithoutASharedExpert()
    {
        fixture.Require();
        string wide = TestModels.Require(TestModels.Qwen4Wide);
        string path = Path.Combine(SyntheticModels.Directory, "tiny-qwen4-wide-no-shexp.gguf");
        if (!File.Exists(path))
        {
            using Gguf.GgufFile f = Gguf.GgufFile.Open(wide);
            GgufBuilder.From(f).Without(k => k.EndsWith(".expert_shared_feed_forward_length", StringComparison.Ordinal),
                t => t.Contains("_shexp", StringComparison.Ordinal)).Write(path);
        }
        Engine Load(bool routeAhead) => Engine.Load(path, new EngineOptions
        {
            Context = 2048,
            Device = ComputeDevice.Gpu,
            Log = _ => { },
            Speculative = new SpeculativeOptions { Mode = SpeculativeMode.Off },
            Debug = new DebugOptions
            {
                PrefillBatch = 128, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32"), SuperBatchTokens = 512, RouteAhead = routeAhead,
                ExpertMode = ExpertMode.Cache, ExpertPerLayer = false,
            },
        });
        using Engine on = Load(true), off = Load(false);
        Assert.False(on.Config.HasSharedExpert);
        int[] tokens = LongPrompts.Random(on, 23, 1100);
        using Session a = off.CreateSession(), b = on.CreateSession();
        float[] expected = a.EvalAll(tokens), actual = b.EvalAll(tokens);
        var d = new LogitsDiff(on.Config.VocabSize).AddAll(expected, actual);
        output.WriteLine($"{d}; route-aheads {on.Model.ExpertStats?.RouteAheads}");
        Assert.True(on.Model.ExpertStats!.RouteAheads > 0);
        Assert.True(expected.AsSpan().SequenceEqual(actual), d.ToString());
    }

    /// <summary>auto takes <see cref="DebugOptions.AutoSuperBatchTokens"/> for a MoE model whose experts go through
    /// the VRAM cache, and nothing for a dense model or resident experts; off is the default.</summary>
    [SkippableTheory]
    [InlineData("qwen3moe", "cache", true)]
    [InlineData("qwen3moe", "resident", false)]
    [InlineData("qwen3", "auto", false)]
    public void AutoTakesTheCachedMoeModels(string model, string experts, bool expected)
    {
        fixture.Require();
        ExpertMode? mode = DebugKeys.Apply([$"experts={experts}"]).ExpertMode;
        EngineOptions Options(int? superBatch) => new()
        {
            Context = 256,
            Device = ComputeDevice.Gpu,
            Log = _ => { },
            Debug = new DebugOptions { PrefillBatch = 64, ExpertMode = mode, SuperBatchTokens = superBatch },
        };
        using (Engine auto = Engine.Load(SyntheticModels.All[model](), Options(null)))
        {
            Assert.Equal(expected ? DebugOptions.AutoSuperBatchTokens : 0, auto.Model.SuperBatchTokens);
        }
        using Engine off = Engine.Load(SyntheticModels.All[model](), Options(0));
        Assert.Equal(0, off.Model.SuperBatchTokens);
    }
}

/// <summary>Super-batches on the test models with every layer on the GPU, against batch-major order on the same
/// engine (<see cref="Transformer.SuperBatchTokens"/> switched between the two sessions' calls): 2560 tokens in
/// batches of 128, super-batches of 4 batches, compared call by call (<see cref="PairedEval"/>). Qwen4 runs past the
/// start of its sparse attention, also through a small expert cache that keeps a layer's experts across its
/// sub-batches; Qwen3.5-0.8B covers the dense hybrid, Qwen3-0.6B plain attention. On fp32 GEMMs. A sub-batch runs the
/// kernels of a batch of its own on the same rows, so the dense models must match bit for bit; the MoE runs are held
/// to the plan's KL bound (they are expected to match bit for bit as well: only the cache slots differ).</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class SuperBatchModelTests(GpuFixture fixture, ITestOutputHelper output)
{
    private const int Batch = 128, SuperBatch = 4 * Batch;

    [SkippableTheory]
    [InlineData(nameof(TestModels.Qwen4Wide), false)]
    [InlineData(nameof(TestModels.Qwen4Wide), true)]
    [InlineData(nameof(TestModels.Qwen35_08B), false)]
    [InlineData(nameof(TestModels.Qwen3_06B), false)]
    public void MatchesBatchMajor(string model, bool cache)
    {
        fixture.Require();
        string path = TestModels.Require((string)typeof(TestModels).GetProperty(model)!.GetValue(null)!);
        int slots = 0;
        if (cache)
        {
            using Gguf.GgufFile f = Gguf.GgufFile.Open(path);
            (_, ModelConfig c) = ModelArchitectures.Resolve(f);
            // Two and a half layers' experts in one LRU: room for a layer's experts across its sub-batches, far
            // fewer than all layers' (batch-major uploads every batch's misses again).
            slots = 5 * c.ExpertCount / 2;
        }
        using Engine engine = Engine.Load(path, new EngineOptions
        {
            Context = 4096,
            Device = ComputeDevice.Gpu,
            Log = _ => { },
            Speculative = new SpeculativeOptions { Mode = SpeculativeMode.Off },
            Debug = new DebugOptions
            {
                PrefillBatch = Batch, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32"), SuperBatchTokens = SuperBatch,
                ExpertMode = cache ? ExpertMode.Cache : null, MaxExpertSlots = slots, ExpertPerLayer = cache ? false : null,
            },
        });
        Transformer m = engine.Model;
        Assert.Equal(engine.Config.LayerCount, engine.Placement!.GpuLayers);
        Assert.Equal(SuperBatch, m.SuperBatchTokens);
        int[] tokens = LongPrompts.Random(engine, 21, Qwen4ModelTests.LongPrompt);
        using Session a = engine.CreateSession(), b = engine.CreateSession();
        int vocab = engine.Config.VocabSize;
        var d = new LogitsDiff(vocab);
        bool exact = true;
        PairedEval.Run(t =>
        {
            m.SuperBatchTokens = 0;
            return a.EvalAll(t);
        }, t =>
        {
            m.SuperBatchTokens = SuperBatch;
            return b.EvalAll(t);
        }, tokens, SuperBatch, vocab, (_, x, y) =>
        {
            d.Add(x, y);
            exact &= x.SequenceEqual(y);
        });
        output.WriteLine($"{model}{(cache ? $", {slots} slots" : "")}: {d}, bit for bit: {exact}; {m.ExpertStats}");
        if (engine.Config.IsMoe)
        {
            Assert.True(d.MeanKl < 1e-5 && d.Top1 >= 0.999, d.ToString());
        }
        else
        {
            Assert.True(exact, d.ToString());
        }
    }
}
