using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The expert cache's two implementations against each other: the synthetic Qwen3 MoE runs on the device with
/// a small VRAM expert cache and records a routing trace (debug key route-trace); the simulator
/// (<see cref="ExpertCacheSim"/>), replaying it with the trace's own background uploads, must reach the decision the
/// engine took for every expert of every layer batch. The pass covers prompts in super-batches and in one batch, a
/// prompt too short for the GEMMs, mapped decode and speculative verify batches; the test fails when the trace lacks
/// one of them, or when one of them never hit or never missed. <see cref="RouteTraceTests"/> checks the simulator
/// against a reference protocol without a device.</summary>
public abstract class RouteTraceChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private const int Batch = 32, SuperBatch = 4 * Batch;

    /// <param name="slots">Expert cache slots, of the model's 512 experts: 200 in one LRU hold a layer's experts across
    /// some of its sub-batches; 96 in per-layer partitions (12 a layer) are fewer than one prompt batch routes to, so
    /// its GEMMs run in passes that reuse slots.</param>
    /// <param name="verifyUpload">Verify batches upload their misses (resolved on the host, not mapped).</param>
    /// <param name="admit">Background uploads go through the engine's admission.</param>
    [SkippableTheory]
    [InlineData(200, false, false, true)]
    [InlineData(200, false, true, false)]
    [InlineData(96, true, false, false)]
    [InlineData(96, true, true, true)]
    public void SimulatorReproducesTheEnginesDecisions(int slots, bool perLayer, bool verifyUpload, bool admit)
    {
        fixture.Require();
        using var dir = new TempDir();
        string path = dir["engine.dlrt"];
        using (Engine engine = Engine.Load(SyntheticModels.Qwen3Moe, new EngineOptions
        {
            Context = 512,
            Device = ComputeDevice.Gpu,
            AdapterIndex = fixture.AdapterIndex,
            Log = _ => { },
            PrefixCacheBytes = 0,
            PreloadHotExperts = false,
            Debug = new DebugOptions
            {
                RouteTrace = path, PrefillBatch = Batch, SuperBatchTokens = SuperBatch,
                ExpertMode = ExpertMode.Cache, MaxExpertSlots = slots, ExpertPerLayer = perLayer,
                VerifyMissPolicy = verifyUpload ? ExpertMissPolicy.Upload : ExpertMissPolicy.Cpu,
                DecodeAdmitHalfLife = admit ? ExpertAdmission.DefaultHalfLife : 0,
                // Its page drops depend on the free VRAM.
                MemoryGovernor = false,
            },
        }))
        {
            Assert.Equal(ComputeDevice.Gpu, engine.Backend);
            Assert.Equal(SuperBatch, engine.Model.SuperBatchTokens);
            RunPhases(engine);
        }
        RouteTraceReader trace = RouteTraceReader.Read(path); // complete once the engine is disposed
        AssertCoversEveryPhase(trace, slots, perLayer, verifyUpload);

        ExpertSimResult replay = ExpertCacheSim.Run(trace, new ExpertCacheSimOptions
        {
            Policy = ExpertPolicySpec.Parse("lru"),
            Uploads = SimUploads.Recorded,
        });
        output.WriteLine($"{slots} slots, {replay.Partitions} partitions: {replay.Compared} batches compared, {replay.Mismatches} differ; " +
            $"hits prefill {replay.Prefill.HitRate:P1}, decode {replay.Decode.HitRate:P1}, verify {replay.Verify.HitRate:P1}");
        Assert.Equal(trace.Events.OfType<RouteBatchEvent>().Count(), replay.Compared);
        Assert.True(replay.Mismatches == 0, $"{replay.Mismatches} of {replay.Compared} batches differ, first {replay.FirstMismatch}");
        // The trace is what the engine counted, not only what the simulator agrees with.
        Assert.NotNull(replay.EngineStats);
        Assert.Equal(replay.EngineStats.Hits, replay.TraceHits);

        // The comparison can fail: a cache of half the slots decides differently.
        ExpertSimResult half = ExpertCacheSim.Run(trace, new ExpertCacheSimOptions
        {
            Policy = ExpertPolicySpec.Parse("lru"), Slots = slots / 2, PerLayer = perLayer,
        });
        Assert.True(half.Mismatches > 0, "half the slots gave the same decisions");
    }

    /// <summary>A prompt of three super-batches, decode steps, verify batches of 2 to 4 rows, a prompt of one batch, one
    /// below the GEMMs' size, and decode steps again: random tokens, so the routing does not depend on the logits.</summary>
    private static void RunPhases(Engine engine)
    {
        // The model directly, as a session would: under the gate, so no background work uses the device meanwhile.
        using EngineGate.Releaser held = engine.Gate.Enter();
        Transformer model = engine.Model;
        using KvCache kv = model.CreateKvCache(512);
        var rng = new Random(17);
        var logits = new float[SpeculativeRows * engine.Config.VocabSize];
        void Run(int tokens, bool decode)
        {
            int[] ids = Enumerable.Range(0, tokens).Select(_ => rng.Next(0, 256)).ToArray();
            model.ForwardInto(ids, kv, logits, allLogits: decode, decode: decode);
        }
        void Decode(int steps)
        {
            for (int i = 0; i < steps; i++)
            {
                Run(1, decode: true);
            }
        }
        Run(2 * SuperBatch + Batch + 12, decode: false);
        Decode(24);
        for (int i = 0; i < 12; i++)
        {
            Run(2 + i % (SpeculativeRows - 1), decode: true);
        }
        Run(20, decode: false);
        Run(3, decode: false);
        Decode(24);
    }

    /// <summary>The most rows of a verify batch.</summary>
    private const int SpeculativeRows = SpeculativeOptions.MaxDepth + 1;

    /// <summary>The trace is whole and every phase is in it, each through the cache, with hits and misses.</summary>
    private static void AssertCoversEveryPhase(RouteTraceReader trace, int slots, bool perLayer, bool verifyUpload)
    {
        Assert.False(trace.Truncated);
        Assert.Equal((SyntheticModels.MoeLayers, SyntheticModels.MoeExperts), (trace.Header.Layers, trace.Header.Experts));
        RouteCacheEvent cache = Assert.Single(trace.Events.OfType<RouteCacheEvent>());
        Assert.True(cache.CacheMode);
        Assert.Equal((slots, perLayer ? SyntheticModels.MoeLayers : 0), (cache.Slots, cache.Partitions));
        Assert.DoesNotContain(trace.Events, e => e is RouteResetEvent or RoutePageEvent or RouteInvalidateEvent);

        List<RouteBatchEvent> batches = trace.Events.OfType<RouteBatchEvent>().ToList();
        Assert.All(batches, b =>
        {
            Assert.True(b.Has(RouteBatchFlags.Cache));
            Assert.NotNull(b.Decisions);
        });
        void Covers(string what, Func<RouteBatchEvent, bool> which, RouteDecision miss)
        {
            List<RouteBatchEvent> part = batches.Where(which).ToList();
            Assert.True(part.Select(b => b.Layer).Distinct().Count() == SyntheticModels.MoeLayers, $"{what}: not every layer is in the trace");
            Assert.True(part.Any(b => b.Decisions!.Contains(RouteDecision.Hit)), $"{what}: no hit");
            Assert.True(part.Any(b => b.Decisions!.Contains(miss)), $"{what}: no miss with decision {miss}");
        }
        Covers("super-batch", b => b.Phase == RoutePhase.Prefill && b.Has(RouteBatchFlags.KeepPins), RouteDecision.Upload);
        Covers("prefill", b => b.Phase == RoutePhase.Prefill && b.Rows == 20 && b.Has(RouteBatchFlags.Gemm), RouteDecision.Upload);
        Covers("short prefill", b => b.Phase == RoutePhase.Prefill && b.Rows == 3 && !b.Has(RouteBatchFlags.Gemm), RouteDecision.Upload);
        Covers("decode", b => b.Phase == RoutePhase.Decode && b.Has(RouteBatchFlags.Mapped), RouteDecision.Cpu);
        Covers("verify", b => b.Phase == RoutePhase.Verify && b.Has(RouteBatchFlags.Mapped) != verifyUpload,
            verifyUpload ? RouteDecision.Upload : RouteDecision.Cpu);
        Assert.Equal(Enumerable.Range(2, SpeculativeRows - 1), batches.Where(b => b.Phase == RoutePhase.Verify).Select(b => b.Rows).Distinct().Order());

        // Background uploads: started by decode, and entered into the cache.
        Assert.Contains(batches, b => b.Phase == RoutePhase.Decode && b.Uploads.Length > 0);
        Assert.Contains(trace.Events, e => e is RouteCommitEvent { Cold: false });
    }
}

/// <summary><see cref="RouteTraceChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class RouteTraceGpuTests(GpuFixture fixture, ITestOutputHelper output) : RouteTraceChecks(fixture, output);

/// <summary><see cref="RouteTraceChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class RouteTraceWarpTests(WarpFixture fixture, ITestOutputHelper output) : RouteTraceChecks(fixture, output);
