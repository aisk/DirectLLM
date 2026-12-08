using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>Device-independent pieces of the MoE fix pass: CPU routing diagnostics, gate/up of different quant types
/// on the CPU, the FIFO engine gate, and the planner with calibrated inputs.</summary>
public class MoeFixTests
{
    [Fact]
    public unsafe void RoutingRejectsNonFiniteLogits()
    {
        foreach (float bad in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            float[] logits = Enumerable.Range(0, 2 * 16).Select(i => (float)Math.Sin(i)).ToArray();
            logits[16 + 4] = bad;
            var ids = new int[2 * 4];
            var w = new float[2 * 4];
            var e = Assert.Throws<NonFiniteRouterLogitsException>(() =>
            {
                fixed (float* p = logits)
                {
                    MoeRouting.Route(p, 2, 16, 4, ids, w, layer: 7);
                }
            });
            Assert.Equal(7, e.Layer);
            Assert.Contains("blk.7", e.Message);
            Assert.Contains("token 1", e.Message);
        }
    }

    [Fact]
    public unsafe void RoutingTiesAndAllExperts()
    {
        // All equal: the k lowest ids, equal weights.
        var logits = new float[16];
        var ids = new int[4];
        var w = new float[4];
        fixed (float* p = logits)
        {
            MoeRouting.Route(p, 1, 16, 4, ids, w);
        }
        Assert.Equal(new[] { 0, 1, 2, 3 }, ids);
        Assert.All(w, x => Assert.True(Math.Abs(x - 0.25f) < 1e-6));
        // k == n_exp: a permutation by descending logit, weights sum to 1.
        float[] all = [0.5f, -1, 3, 2, 0, 1, -2, 0.25f];
        ids = new int[8];
        w = new float[8];
        fixed (float* p = all)
        {
            MoeRouting.Route(p, 1, 8, 8, ids, w);
        }
        Assert.Equal(new[] { 2, 3, 5, 0, 7, 4, 1, 6 }, ids);
        Assert.True(Math.Abs(w.Sum() - 1) < 1e-5);
    }

    /// <summary>CpuExpertCompute with a Q8_0 gate and a Q4_K up (different activation formats: Q8_0 vs Q8_K) against
    /// a double-precision reference. Reading one format as the other would give O(1) errors.</summary>
    [Fact]
    public unsafe void CpuExpertsWithMixedGateUpTypes()
    {
        const int nEmbd = 256, nff = 256, n = 3, k = 2, nExp = 3;
        var rng = new Random(9);
        MixedExpert[] experts = [MixedExpert.Create(nEmbd, nff, rng), MixedExpert.Create(nEmbd, nff, rng),
            MixedExpert.Create(nEmbd, nff, rng)];
        IExpertWeightProvider provider = MixedExpert.Provider(experts);
        var c = new ModelConfig
        {
            Architecture = "qwen3moe",
            Name = "mixed",
            LayerCount = 1,
            ContextLength = 64,
            EmbeddingLength = nEmbd,
            FeedForwardLength = nff,
            HeadCount = 2,
            HeadCountKv = 1,
            HeadDim = 128,
            ValueDim = 128,
            RmsEps = 1e-6f,
            RopeFreqBase = 1e6f,
            RopeDims = 128,
            VocabSize = 16,
            ExpertCount = nExp,
            ExpertUsedCount = k,
            ExpertFeedForwardLength = nff,
        };
        using var cpu = new CpuBackend(c, 4);
        var compute = new CpuExpertCompute(cpu);
        float[] x = Enumerable.Range(0, n * nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        int[] ids = [0, 2, 1, 0, 2, 1];
        float[] pw = [0.7f, 0.3f, 0.5f, 0.5f, 0.9f, 0.1f];
        var plan = new MoePlan();
        plan.Build(ids, n, k, nExp);
        var output = new float[n * nEmbd];
        fixed (float* xp = x)
        fixed (float* op = output)
        {
            compute.Run(xp, plan, pw, provider, op);
            // A second call reuses the buffers (and must give the same result).
            var again = new float[n * nEmbd];
            fixed (float* ap = again)
            {
                compute.Run(xp, plan, pw, provider, ap);
            }
            Assert.Equal(output, again);
        }
        for (int t = 0; t < n; t++)
        {
            var want = new double[nEmbd];
            for (int j = 0; j < k; j++)
            {
                double[] y = experts[ids[t * k + j]].Reference(x.AsSpan(t * nEmbd, nEmbd));
                for (int i = 0; i < nEmbd; i++)
                {
                    want[i] += pw[t * k + j] * y[i];
                }
            }
            double err = QuantRandom.RmsRelError(output.AsSpan(t * nEmbd, nEmbd), want.Select(v => (float)v).ToArray());
            Assert.True(err < 2e-2, $"token {t}: rel err {err}");
        }
    }

    // ------------------------------------------------------------------ engine gate

    [Fact]
    public async Task GateServesWaitersInArrivalOrder()
    {
        var gate = new EngineGate();
        var order = new List<int>();
        var holder = gate.Enter();
        var tasks = new List<Task>();
        for (int i = 0; i < 6; i++)
        {
            int id = i;
            if (i % 2 == 0)
            {
                // Blocking waiter on its own thread.
                tasks.Add(Task.Factory.StartNew(() =>
                {
                    using (gate.Enter())
                    {
                        lock (order)
                        {
                            order.Add(id);
                        }
                    }
                }, TaskCreationOptions.LongRunning));
            }
            else
            {
                // Async waiter: no thread blocked while queued.
                tasks.Add(Task.Run(async () =>
                {
                    using EngineGate.Lease lease = await gate.EnterAsync();
                    lock (order)
                    {
                        order.Add(id);
                    }
                }));
            }
            await WaitUntil(() => gate.Waiting == id + 1);
        }
        holder.Dispose();
        await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(Enumerable.Range(0, 6), order);
        Assert.False(gate.IsHeld);
    }

    [Fact]
    public async Task GateDoesNotLetAHotLoopStarveOthers()
    {
        var gate = new EngineGate();
        int hotTurns = 0;
        using var stop = new CancellationTokenSource();
        Task hot = Task.Factory.StartNew(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                using (gate.Enter())
                {
                    Interlocked.Increment(ref hotTurns);
                    Thread.SpinWait(200);
                }
            }
        }, TaskCreationOptions.LongRunning);
        await WaitUntil(() => Volatile.Read(ref hotTurns) > 10);
        // A FIFO gate hands over to a queued waiter at the hot loop's next release.
        for (int i = 0; i < 20; i++)
        {
            Task<EngineGate.Lease> turn = gate.EnterAsync();
            using EngineGate.Lease lease = await turn.WaitAsync(TimeSpan.FromSeconds(5));
        }
        stop.Cancel();
        await hot.WaitAsync(TimeSpan.FromSeconds(5));
    }

    [Fact]
    public async Task GateIsReentrantAndCancellable()
    {
        var gate = new EngineGate();
        using (gate.Enter())
        {
            Assert.True(gate.IsHeldByCurrentContext);
            using (gate.Enter())
            {
                Assert.True(gate.IsHeld);
            }
            Assert.True(gate.IsHeldByCurrentContext); // the nested release kept it
        }
        Assert.False(gate.IsHeld);

        // A lease taken asynchronously is reentrant inside Lease.Run (on another thread).
        EngineGate.Lease lease = await gate.EnterAsync();
        bool nested = await Task.Run(() => lease.Run(() =>
        {
            using (gate.Enter())
            {
                return gate.IsHeldByCurrentContext;
            }
        }));
        Assert.True(nested);
        Assert.False(gate.IsHeldByCurrentContext);

        // A cancelled waiter leaves the queue; the next one still gets its turn.
        using var cts = new CancellationTokenSource();
        Task<EngineGate.Lease> cancelled = gate.EnterAsync(cts.Token);
        Task<EngineGate.Lease> next = gate.EnterAsync();
        Assert.Equal(2, gate.Waiting);
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelled);
        Assert.Equal(1, gate.Waiting);
        lease.Dispose();
        using EngineGate.Lease second = await next.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(gate.IsHeld);
    }

    private static async Task WaitUntil(Func<bool> condition)
    {
        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(10);
        while (!condition())
        {
            Assert.True(DateTime.UtcNow < deadline, "timed out");
            await Task.Delay(5);
        }
    }

    // ------------------------------------------------------------------ planner

    internal static ModelInventory Moe30B()
    {
        const int layers = 48;
        var c = new ModelConfig
        {
            Architecture = "qwen3moe",
            Name = "synthetic",
            LayerCount = layers,
            ContextLength = 32768,
            EmbeddingLength = 2048,
            FeedForwardLength = 6144,
            HeadCount = 32,
            HeadCountKv = 4,
            HeadDim = 128,
            ValueDim = 128,
            RmsEps = 1e-6f,
            RopeFreqBase = 1e6f,
            RopeDims = 128,
            VocabSize = 151936,
            ExpertCount = 128,
            ExpertUsedCount = 8,
            ExpertFeedForwardLength = 768,
        };
        const ulong expert = 3UL << 20;
        return new ModelInventory
        {
            Config = c,
            AttentionBytes = Enumerable.Repeat(10UL << 20, layers).ToArray(),
            FfnBytes = new ulong[layers],
            MoeSharedBytes = Enumerable.Repeat(1UL << 20, layers).ToArray(),
            ExpertBytes = Enumerable.Repeat(expert, layers).ToArray(),
            ExpertSlotBytes = Enumerable.Repeat(expert + 256, layers).ToArray(),
            ExpertGpuSupported = Enumerable.Repeat(true, layers).ToArray(),
            HeadTensorBytes = 250 << 20,
            HeadRows = 151936,
            EmbeddingBytes = 170 << 20,
            FileBytes = 1,
        };
    }

    internal static readonly CostModel Measured = new()
    {
        VramBandwidth = 405e9,
        CpuBandwidth = 34e9,
        UploadBandwidth = 11e9,
        CopyBandwidth = 14e9,
        SyncSeconds = 60e-6,
        SubmitSeconds = 9e-6,
        DispatchSeconds = 3.7e-6,
        CpuCallSeconds = 65e-6,
        Calibrated = true,
        Key = "test",
    };

    private static HardwareInfo Gpu(double gib, CostModel? cost = null) => new()
    {
        Adapter = "test",
        GpuAvailable = true,
        VramBudget = (ulong)(gib * (1L << 30)),
        RamAvailable = 32UL << 30,
        Cost = cost ?? CostModel.Default,
    };

    private static readonly PlanOptions Ctx4K = new() { ContextSize = 4096, MaxBatch = 256 };

    [Fact]
    public void PlannerUsesCalibratedInputs()
    {
        ModelInventory inv = Moe30B();
        PlacementPlan fitted = PlacementSolver.Solve(inv, Gpu(15.2), Ctx4K);
        PlacementPlan calibrated = PlacementSolver.Solve(inv, Gpu(15.2, Measured), Ctx4K);
        Assert.False(fitted.CostModel.Calibrated);
        Assert.True(calibrated.CostModel.Calibrated);
        Assert.Contains("calibrated", calibrated.Describe());
        Assert.Contains("uncalibrated", fitted.Describe());
        Assert.Equal(fitted.ExpertSlots, calibrated.ExpertSlots); // placement is about memory, not speed
        Assert.NotEqual(fitted.EstimatedTokensPerSecond, calibrated.EstimatedTokensPerSecond);
        // Faster hardware, faster estimate.
        PlacementPlan fast = PlacementSolver.Solve(inv, Gpu(15.2, Measured with { VramBandwidth = 800e9 }), Ctx4K);
        Assert.True(fast.EstimatedTokensPerSecond > calibrated.EstimatedTokensPerSecond);
        PlacementPlan slowSync = PlacementSolver.Solve(inv, Gpu(15.2, Measured with { SyncSeconds = 1e-3 }), Ctx4K);
        Assert.True(slowSync.EstimatedTokensPerSecond < calibrated.EstimatedTokensPerSecond);
    }

    [Fact]
    public void PlannerCountsMissBytesOnce()
    {
        ModelInventory inv = Moe30B();
        ModelConfig c = inv.Config;
        foreach (double gib in new[] { 15.2, 8.0, 4.0 })
        {
            PlacementPlan p = PlacementSolver.Solve(inv, Gpu(gib, Measured), Ctx4K);
            Assert.Equal(ExpertMode.Cache, p.ExpertMode);
            ulong experts = 0, dense = inv.HeadTensorBytes;
            for (int i = 0; i < c.LayerCount; i++)
            {
                experts += (ulong)c.ExpertUsedCount * inv.ExpertBytes[i];
                dense += inv.AttentionBytes[i] + inv.MoeSharedBytes[i];
            }
            // Every routed expert byte is read once: from VRAM (hit) or by the CPU (miss).
            double total = p.VramReadPerToken + (double)p.RamReadPerToken;
            Assert.InRange(total, dense + experts - 1024.0 * c.LayerCount, dense + experts + 1024.0 * c.LayerCount);
            // Cpu miss policy: one background upload per layer that missed.
            Assert.True(p.PcieBytesPerToken <= (ulong)c.LayerCount * inv.ExpertBytes[0]);
        }
    }

    [Fact]
    public void HitRateDependsOnPartitionMode()
    {
        ModelConfig c = Moe30B().Config;
        // Per-layer partitions (fewer than two tokens' worth of slots): at most slots/layer of a token's k experts.
        double perLayer = PlacementSolver.EstimateHitRate(253, 48, c);
        Assert.InRange(perLayer, 0.25, 0.5);
        Assert.True(perLayer <= 253.0 / 48 / 8);
        // The same slots as one global LRU smaller than a token's working set (48 x 8) thrash.
        Assert.Equal(0, PlacementSolver.EstimateHitRate(253, 48, c, perLayerOption: false));
        // Fewer slots than layers: global LRU, nothing survives a token.
        Assert.Equal(0, PlacementSolver.EstimateHitRate(40, 48, c));
        // Big caches: global LRU, high hit rates.
        Assert.InRange(PlacementSolver.EstimateHitRate(4207, 48, c), 0.97, 1.0);
        Assert.InRange(PlacementSolver.EstimateHitRate(1624, 48, c), 0.8, 0.95);
        Assert.True(PlacementSolver.EstimateHitRate(1624, 48, c) > PlacementSolver.EstimateHitRate(800, 48, c));
    }

    [Fact]
    public void PlannerComparesSmallCacheWithCpuExperts()
    {
        ModelInventory inv = Moe30B();
        // A cache of 16..47 slots is a thrashing global LRU: computing the experts on the CPU is cheaper.
        PlacementPlan capped = PlacementSolver.Solve(inv, Gpu(15.2, Measured), Ctx4K with { MaxExpertSlots = 40 });
        Assert.Equal(ExpertMode.Cpu, capped.ExpertMode);
        Assert.Equal(0, capped.ExpertSlots);
        // Forcing the cache keeps it (and its worse estimate).
        PlacementPlan forced = PlacementSolver.Solve(inv, Gpu(15.2, Measured),
            Ctx4K with { MaxExpertSlots = 40, ExpertMode = ExpertMode.Cache });
        Assert.Equal(ExpertMode.Cache, forced.ExpertMode);
        Assert.True(forced.EstimatedTokensPerSecond < capped.EstimatedTokensPerSecond);
        // A useful cache stays.
        Assert.Equal(ExpertMode.Cache, PlacementSolver.Solve(inv, Gpu(8, Measured), Ctx4K).ExpertMode);
    }

    [Fact]
    public void ExpertSlotCapBelowMinimumIsAnError()
    {
        ModelInventory inv = Moe30B();
        for (int slots = 1; slots < PlacementSolver.MinSlots(inv.Config); slots += 7)
        {
            var e = Assert.Throws<ArgumentOutOfRangeException>(() =>
                PlacementSolver.Solve(inv, Gpu(15.2), Ctx4K with { MaxExpertSlots = slots }));
            Assert.Contains("--expert-slots", e.Message);
        }
        // With the experts on the CPU anyway the cap does not matter.
        Assert.Equal(ExpertMode.Cpu, PlacementSolver.Solve(inv, Gpu(15.2),
            Ctx4K with { MaxExpertSlots = 4, ExpertMode = ExpertMode.Cpu }).ExpertMode);
    }

    [Fact]
    public void CalibrationIsCachedPerKey()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-calib-" + Guid.NewGuid().ToString("N"));
        string? old = HardwareCalibration.Directory;
        HardwareCalibration.Directory = dir;
        try
        {
            Assert.Null(HardwareCalibration.TryLoad(null, 3));
            Assert.Same(CostModel.Default, HardwareCalibration.LoadOrDefault(null, 3));
            CostModel m = Measured with { Key = HardwareCalibration.KeyFor(null, 3), MeasuredUtc = DateTime.UtcNow };
            HardwareCalibration.Save(m);
            Assert.Equal(m, HardwareCalibration.TryLoad(null, 3));
            Assert.Null(HardwareCalibration.TryLoad(null, 4)); // another thread count is another key
            // A corrupt file falls back to the defaults.
            foreach (string f in Directory.GetFiles(dir))
            {
                File.WriteAllText(f, "{ not json");
            }
            Assert.Same(CostModel.Default, HardwareCalibration.LoadOrDefault(null, 3));
        }
        finally
        {
            HardwareCalibration.Directory = old;
            Directory.Delete(dir, true);
        }
    }

    [Fact]
    public void CpuCalibrationMeasuresSomething()
    {
        string dir = Path.Combine(Path.GetTempPath(), "dllm-calib-" + Guid.NewGuid().ToString("N"));
        string? old = HardwareCalibration.Directory;
        HardwareCalibration.Directory = dir;
        try
        {
            CostModel m = HardwareCalibration.Measure(null, 2);
            Assert.True(m.Calibrated);
            Assert.InRange(m.CpuBandwidth, 1e9, 1e12);
            Assert.Equal(m, HardwareCalibration.TryLoad(null, 2));
        }
        finally
        {
            HardwareCalibration.Directory = old;
            Directory.Delete(dir, true);
        }
    }
}
