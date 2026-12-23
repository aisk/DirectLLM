using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The expert cache's two implementations against each other: the synthetic Qwen3 MoE runs on the device with
/// a small VRAM expert cache and records a routing trace (debug key route-trace); the simulator
/// (<see cref="ExpertCacheSim"/>), replaying it with the trace's own background uploads, must reach the decision the
/// engine took for every expert of every layer batch. The pass covers prompts in super-batches and in one batch, a
/// prompt too short for the GEMMs, mapped decode and speculative verify batches; the test fails when the trace lacks
/// one of them ("coverage: ..."), and when the two disagree ("protocol: ...").
/// <see cref="RouteTraceTests"/> checks the simulator against a reference protocol without a device.</summary>
public abstract class RouteTraceChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private const int Batch = 32, SuperBatch = 4 * Batch;

    /// <param name="slots">Expert cache slots, of the model's 512 experts: 200 in one LRU hold a layer's experts across
    /// some of its sub-batches; 96 in per-layer partitions (12 a layer) are fewer than one prompt batch routes to, so
    /// its GEMMs run in passes that reuse slots.</param>
    /// <param name="verifyUpload">Verify batches upload their misses (resolved on the host, not mapped).</param>
    /// <param name="admit">Background uploads go through the engine's admission.</param>
    /// <param name="readback">How mapped decode reads the routing back (selector decode-readback).</param>
    [SkippableTheory]
    [InlineData(200, false, false, true, "direct")]
    [InlineData(200, false, true, false, "copies")]
    [InlineData(96, true, false, false, "copies")]
    [InlineData(96, true, true, true, "direct")]
    public void SimulatorReproducesTheEnginesDecisions(int slots, bool perLayer, bool verifyUpload, bool admit,
        string readback)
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
                RouteTrace = path,
                // Super-batches need every layer on the GPU: an error here, not a smaller plan, where they do not fit.
                GpuLayers = SyntheticModels.MoeLayers, PrefillBatch = Batch, SuperBatchTokens = SuperBatch,
                ExpertMode = ExpertMode.Cache, MaxExpertSlots = slots, ExpertPerLayer = perLayer,
                VerifyMissPolicy = verifyUpload ? ExpertMissPolicy.Upload : ExpertMissPolicy.Cpu,
                DecodeAdmitHalfLife = admit ? ExpertAdmission.DefaultHalfLife : 0,
                Kernels = [new KernelForce(DecodeReadbackSelector.SelectorId, readback)],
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

        ExpertSimResult replay = Replay(trace);
        output.WriteLine($"{slots} slots, {replay.Partitions} partitions: {replay.Compared} batches compared, {replay.Mismatches} differ; " +
            $"hits prefill {replay.Prefill.HitRate:P1}, decode {replay.Decode.HitRate:P1}, verify {replay.Verify.HitRate:P1}");
        int batches = trace.Events.OfType<RouteBatchEvent>().Count();
        Assert.True(batches == replay.Compared, $"coverage: {replay.Compared} of {batches} batches were compared");
        Assert.True(replay.Mismatches == 0,
            $"protocol: engine and simulator differ in {replay.Mismatches} of {replay.Compared} batches, first {replay.FirstMismatch}");
        // The trace is what the engine counted, not only what the simulator agrees with.
        Assert.NotNull(replay.EngineStats);
        Assert.True(replay.EngineStats.Hits == replay.TraceHits,
            $"protocol: the engine counted {replay.EngineStats.Hits} hits, its trace has {replay.TraceHits}");

        // The comparison can fail: the same routing and the same recorded uploads through a cache with a quarter fewer
        // slots (9 a layer in the partitions, still a token's 8 experts) evict other experts. The simulator takes
        // recorded uploads at the trace's own slot count only, so the copy's Cache record says the smaller one.
        RouteTraceReader smaller = RouteTraceReader.Read(path);
        var events = (List<RouteTraceEvent>)smaller.Events;
        int at = events.FindIndex(e => e is RouteCacheEvent);
        events[at] = (RouteCacheEvent)events[at] with { Slots = slots * 3 / 4 };
        ExpertSimResult control = Replay(smaller);
        output.WriteLine($"control with {control.Slots} slots: {control.Mismatches} of {control.Compared} batches differ");
        Assert.True(control.Mismatches > 0, "control: a cache with a quarter fewer slots gave the same decisions");
    }

    /// <summary>The engine's policy with the trace's own background uploads.</summary>
    private static ExpertSimResult Replay(RouteTraceReader trace) => ExpertCacheSim.Run(trace, new ExpertCacheSimOptions
    {
        Policy = ExpertPolicySpec.Parse("lru"),
        Uploads = SimUploads.Recorded,
    });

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

    /// <summary>The trace is whole and has every kind of batch on every layer, which follows from the calls alone. Hits
    /// and misses depend on the device's routing and on when uploads finish, so they are asked of all prompt batches
    /// and of all decode and verify batches together, not of each kind.</summary>
    private static void AssertCoversEveryPhase(RouteTraceReader trace, int slots, bool perLayer, bool verifyUpload)
    {
        Assert.False(trace.Truncated, "coverage: the trace is cut short");
        Assert.Equal((SyntheticModels.MoeLayers, SyntheticModels.MoeExperts), (trace.Header.Layers, trace.Header.Experts));
        RouteCacheEvent cache = Assert.Single(trace.Events.OfType<RouteCacheEvent>());
        Assert.True(cache.CacheMode, "coverage: the experts did not go through the cache");
        Assert.Equal((slots, perLayer ? SyntheticModels.MoeLayers : 0), (cache.Slots, cache.Partitions));
        RouteTraceEvent? disturbed = trace.Events.FirstOrDefault(e => e is RouteResetEvent or RoutePageEvent or RouteInvalidateEvent);
        Assert.True(disturbed is null, $"coverage: the cache was disturbed during the run ({disturbed})");

        List<RouteBatchEvent> batches = trace.Events.OfType<RouteBatchEvent>().ToList();
        Assert.True(batches.All(b => b.Has(RouteBatchFlags.Cache) && b.Decisions is not null),
            "coverage: a batch did not go through the cache or has no decisions");
        void OnEveryLayer(string what, Func<RouteBatchEvent, bool> which)
        {
            int layers = batches.Where(which).Select(b => b.Layer).Distinct().Count();
            Assert.True(layers == SyntheticModels.MoeLayers, $"coverage: {what} batches on {layers} of {SyntheticModels.MoeLayers} layers");
        }
        OnEveryLayer("super-batch", b => b.Phase == RoutePhase.Prefill && b.SubBatch > 0 && b.Has(RouteBatchFlags.KeepPins));
        OnEveryLayer("one-batch prompt", b => b.Phase == RoutePhase.Prefill && b.Rows == 20 && b.Has(RouteBatchFlags.Gemm));
        OnEveryLayer("short prompt", b => b.Phase == RoutePhase.Prefill && b.Rows == 3 && !b.Has(RouteBatchFlags.Gemm));
        OnEveryLayer("mapped decode", b => b.Phase == RoutePhase.Decode && b.Has(RouteBatchFlags.Mapped));
        for (int rows = 2; rows <= SpeculativeRows; rows++)
        {
            OnEveryLayer($"{rows}-row verify", b => b.Phase == RoutePhase.Verify && b.Rows == rows &&
                b.Has(RouteBatchFlags.Mapped) != verifyUpload);
        }

        void Decided(string what, bool prefill, RouteDecision decision) =>
            Assert.True(batches.Any(b => b.Phase == RoutePhase.Prefill == prefill && b.Decisions!.Contains(decision)),
                $"coverage: no {what} batch has the decision {decision}");
        Decided("prompt", true, RouteDecision.Hit);
        Decided("prompt", true, RouteDecision.Upload);
        Decided("decode or verify", false, RouteDecision.Hit);
        Decided("decode or verify", false, RouteDecision.Cpu);

        // One upload over the whole run is enough. However slow the device, one started by the first decode steps enters
        // the cache: the first verify batch waits for those in flight.
        Assert.True(batches.Any(b => b.Uploads.Length > 0), "coverage: no background upload started");
        Assert.True(trace.Events.Any(e => e is RouteCommitEvent { Cold: false }), "coverage: no background upload entered the cache");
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
