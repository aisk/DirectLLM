using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The layer rebuild (docs/design-memory.md, "Layer rebuild") on small models: a session's KV, recurrent
/// state, checkpoints, token log and draft-head cache survive a rebuild bit for bit when the layers stay where they
/// were, follow layers that move to the CPU, and the memory-rebuild policy rebuilds at a turn boundary only, with
/// fewer layers under scripted pressure and with all of them once it is gone. The loads and rebuilds plan against
/// <see cref="FixedVram"/>, so the layer counts do not follow what other processes hold.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class LayerRebuildTests(GpuFixture gpu, ITestOutputHelper output)
{
    private const ulong GiB = 1UL << 30;

    private static EngineOptions Options(DebugOptions? debug = null) => new()
    {
        Context = 512,
        Device = ComputeDevice.Gpu,
        Log = _ => { },
        Debug = debug ?? new DebugOptions { PrefillBatch = 64 },
    };

    private const string Text =
        "The history of memory management in operating systems begins with fixed partitions, moves through paging " +
        "and segmentation, and arrives at virtual memory with demand paging, where the working set of a program " +
        "decides what stays resident and what is written to the backing store when memory is short.";

    /// <summary>Prefills the first <paramref name="prefill"/> tokens (Sync: the recurrent models checkpoint before
    /// the prompt's tail), runs <paramref name="between"/>, then evaluates the rest one token per step and returns
    /// those logits.</summary>
    private static float[][] Run(Engine engine, int[] tokens, int prefill, Action between)
    {
        using Session s = engine.CreateSession();
        s.Sync(tokens[..prefill], out _);
        between();
        var logits = new List<float[]>();
        for (int i = prefill; i < tokens.Length; i++)
        {
            logits.Add(s.Eval([tokens[i]]));
        }
        Assert.Equal(tokens.Length, s.Kv.Length);
        Assert.Equal(tokens, s.Tokens);
        return logits.ToArray();
    }

    public static TheoryData<string> Models => new() { "qwen3", "qwen35", "qwen4" };

    private static string PathOf(string model) => model switch
    {
        "qwen3" => TestModels.Qwen3_06B,
        "qwen35" => TestModels.Qwen35_08B,
        _ => TestModels.Qwen4Wide,
    };

    /// <summary>A rebuild with every layer where it was (on the GPU) moves each layer's state out to the host and
    /// back: the following steps must give the logits of a run without the rebuild, bit for bit (the KV, DeltaNet
    /// states with their checkpoints, the QSA indexer keys and the n-gram history all came through).</summary>
    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void RebuildInPlaceKeepsTheSessionBitForBit(string model)
    {
        gpu.Require();
        using var vram = new FixedVram();
        string path = TestModels.Require(PathOf(model));
        using Engine engine = Engine.Load(path, Options());
        int[] tokens = engine.Tokenizer.Encode(Text, parseSpecial: false, addBos: false).Take(48).ToArray();
        float[][] reference = Run(engine, tokens, 32, () => { });
        int gpuLayers = engine.Placement!.GpuLayers;
        float[][] rebuilt = Run(engine, tokens, 32, () =>
        {
            using (engine.Gate.Enter())
            {
                engine.RebuildLayers(false, 0, "test");
            }
        });
        Assert.Equal(gpuLayers, engine.Placement!.GpuLayers);
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(reference[i].AsSpan().SequenceEqual(rebuilt[i]), $"{model}: step {i} differs after the rebuild");
        }
        MemoryEvent e = Assert.Single(engine.MemoryStatus!.Events, x => x.Kind == MemoryEventKind.Rebuild);
        output.WriteLine(e.Message);
    }

    /// <summary>A rebuild with half the layers on the GPU: the states of the layers that moved go to CPU caches, and
    /// the steps after it agree with a fresh load at that layer count that prefilled the same tokens (not bit for
    /// bit: the moved layers' cached positions were computed on the GPU).</summary>
    [SkippableTheory]
    [InlineData("qwen3")]
    [InlineData("qwen35")]
    public void RebuildWithFewerLayersFollowsAFreshLoad(string model)
    {
        gpu.Require();
        using var vram = new FixedVram();
        string path = TestModels.Require(PathOf(model));
        using Engine engine = Engine.Load(path, Options());
        int[] tokens = engine.Tokenizer.Encode(Text, parseSpecial: false, addBos: false).Take(48).ToArray();
        PlacementPlan full = engine.Placement!;
        int after = 0;
        float[][] rebuilt = Run(engine, tokens, 32, () =>
        {
            using (engine.Gate.Enter())
            {
                engine.RebuildLayers(false, full.TotalBytes / 2, "test");
            }
            after = engine.Placement?.GpuLayers ?? 0;
        });
        output.WriteLine($"{model}: {full.GpuLayers} -> {after} GPU layers");
        Assert.InRange(after, 1, full.GpuLayers - 1);
        using Engine fresh = Engine.Load(path, Options(new DebugOptions { PrefillBatch = 64, GpuLayers = after, HeadOnGpu = engine.Placement!.HeadOnGpu }));
        float[][] reference = Run(fresh, tokens, 32, () => { });
        var d = new LogitsDiff(engine.Config.VocabSize);
        for (int i = 0; i < reference.Length; i++)
        {
            d.Add(reference[i], rebuilt[i]);
        }
        output.WriteLine($"top-1 {d.Top1:P0}, mean KL {d.MeanKl:E2}, max KL {d.MaxKl:E2}, max |diff| {d.MaxAbs}");
        Assert.True(d.Top1 >= 0.9, $"top-1 {d.Top1:P0}");
        Assert.True(d.MeanKl < 1e-3, $"mean KL {d.MeanKl}");
    }

    /// <summary>A model loaded without its draft head, for which the GPU had no room, has none after a rebuild that moves
    /// layers to the CPU either, where a fresh load would put the head.</summary>
    [SkippableFact]
    public void ARebuildKeepsTheDraftHeadLeftOut()
    {
        gpu.Require();
        string path = TestModels.Require(TestModels.Qwen35_08B);
        EngineOptions o = Options(new DebugOptions { PrefillBatch = 64, VramBudgetShare = 1 });
        ulong off, with;
        using (var vram = new FixedVram())
        {
            using var f = Gguf.GgufFile.Open(path);
            Skip.If(ModelArchitectures.ReadConfig(f).NextnLayers == 0, "no MTP layer");
            off = Plan(SpeculativeMode.Off).TotalBytes;
            with = Plan(SpeculativeMode.Auto).TotalBytes;
            Assert.True(with > off);
        }
        // Room for every layer, the output head and half the draft head.
        ulong limit = off + (with - off) / 2;
        using var fixedVram = new FixedVram();
        using Engine engine = Engine.Load(path, o with { VramLimit = (long)limit });
        output.WriteLine(engine.Placement!.Describe());
        Assert.True(engine.Placement is { NoMtp: true, HeadOnGpu: true });
        Assert.Equal(engine.Config.LayerCount, engine.Placement.GpuLayers);
        Assert.Null(engine.Model.Mtp);
        int[] tokens = engine.Tokenizer.Encode(Text, parseSpecial: false, addBos: false).Take(48).ToArray();
        _ = Run(engine, tokens, 32, () =>
        {
            using (engine.Gate.Enter())
            {
                engine.RebuildLayers(false, off / 2, "test");
            }
        });
        Assert.InRange(engine.Placement!.GpuLayers, 1, engine.Config.LayerCount - 1);
        Assert.True(engine.Placement.NoMtp);
        Assert.Null(engine.Model.Mtp);

        PlacementPlan Plan(SpeculativeMode mode) =>
            Engine.Plan(path, o with { Speculative = new SpeculativeOptions { Mode = mode } }).Plan;
    }

    /// <summary>A model that loses its draft head in a rebuild to a full GPU trunk without room for it does not get it back in
    /// a later rebuild with room.</summary>
    [SkippableFact]
    public void ADraftHeadARebuildLeftOutDoesNotComeBack()
    {
        gpu.Require();
        string path = TestModels.Require(TestModels.Qwen35_08B);
        using var vram = new FixedVram();
        using Engine engine = Engine.Load(path, Options());
        Skip.If(engine.Config.NextnLayers == 0, "no MTP layer");
        PlacementPlan full = engine.Placement!;
        Assert.True(full.MtpOnGpu, full.Describe());
        Assert.NotNull(engine.Model.Mtp);
        ulong tight = full.TotalBytes - full.MtpBytes / 2;
        foreach (ulong cap in (ulong[])[tight, 0])
        {
            using (engine.Gate.Enter())
            {
                engine.RebuildLayers(cap == 0, cap, "test");
            }
            output.WriteLine($"cap {cap >> 20} MiB: {engine.Placement!.PlacedText}, {engine.Placement.MtpNote}");
            Assert.Equal(engine.Config.LayerCount, engine.Placement.GpuLayers);
            Assert.True(engine.Placement.NoMtp);
            Assert.Null(engine.Model.Mtp);
        }
    }

    /// <summary>A probe whose snapshot the test sets; it asks for a sample at every step boundary.</summary>
    private sealed class ScriptedProbe(GpuDevice device) : IMemoryProbe
    {
        public static MemorySnapshot State;

        public MemorySnapshot Sample() => State with { AdapterDedicatedTotal = device.DedicatedVideoMemory };

        public bool TakeSignal() => true;

        public string Sources => "scripted";

        public void Dispose()
        {
        }
    }

    /// <summary>No more KV is granted once the session exists (as when other programs lower the budget): the conversation
    /// still reaches the planned context, on a dense model, with an MTP layer, and in each of two planned sessions. One more
    /// session, which the plan has no room for, starts small and is refused. With VRAM to spare every session starts
    /// small.</summary>
    [SkippableTheory]
    [InlineData(false, 1)]
    [InlineData(true, 1)]
    [InlineData(false, 2)]
    [InlineData(true, 2)]
    public void TheSessionReachesThePlannedContextWithoutMoreVram(bool mtp, int sessions)
    {
        gpu.Require();
        string path = TestModels.Require(mtp ? TestModels.Qwen35_08B : TestModels.Qwen3_06B);
        const int context = 6144;
        EngineOptions options = Options() with { Context = context, Sessions = sessions };
        ulong need;
        using (Engine roomy = FixedVram.Load(path, options))
        {
            need = roomy.Placement!.TotalBytes;
            Assert.False(roomy.Placement.KvHeldFromStart);
            using Session small = roomy.CreateSession();
            Assert.Equal(KvCache.InitialPositions, small.Kv.Allocated);
        }
        using Engine engine = FixedVram.Load(path, options with { VramLimit = (long)need + (64 << 20) });
        Assert.Equal((need, true), (engine.Placement!.TotalBytes, engine.Placement.KvHeldFromStart));
        GpuBackend backend = engine.Model.Owned.OfType<GpuBackend>().Single();
        Session[] planned = Enumerable.Range(0, sessions).Select(_ => engine.CreateSession()).ToArray();
        backend.KvShareBytes = backend.KvHeldBytes;
        int[] tokens = Enumerable.Range(0, context - 8).Select(i => 100 + i % 1000).ToArray();
        foreach (Session s in planned)
        {
            s.Sync(tokens, out _);
            Assert.Equal(tokens.Length, s.Kv.Length);
            s.Kv.Clear();
            Assert.Equal(context, s.Kv.Allocated);
        }

        backend.KvShareBytes = 0;
        using Session second = engine.CreateSession();
        Assert.Equal(KvCache.InitialPositions, second.Kv.Allocated);
        backend.KvShareBytes = backend.KvHeldBytes;
        Assert.Throws<ContextOverflowException>(() => second.Sync(tokens, out int _));
        foreach (Session s in planned)
        {
            s.Dispose();
        }
    }

    /// <summary>High-priority buffers in system memory after a load at 95% of the budget: one more build at 92%, which
    /// is kept although the scripted probe still reports them, and whose share a later rebuild keeps. With 1 GiB more free
    /// at the second probe (<paramref name="freed"/>) the smaller share holds the whole model too, and no layer is given
    /// up. Prints what the second probe saw in use: PDH may lag the release of the first build.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void DemotedWeightsAtLoadPlanOnceMoreWithTheSmallerShare(bool freed)
    {
        Skip.If(gpu.Require().IsUma, "the larger share needs the physically free VRAM");
        string path = TestModels.Require(TestModels.Qwen3_06B);
        // Room to spare first, for the plan's size.
        ulong need;
        using (Engine whole = FixedVram.Load(path, Options()))
        {
            need = whole.Placement!.TotalBytes;
        }
        var used = new List<ulong?>();
        ScriptedProbe.State = new MemorySnapshot
        {
            VramBudget = 14 * GiB, AdapterDedicatedUsed = 2 * GiB, KmtDemoted = 64UL << 20, KmtDemotedCritical = 64UL << 20,
            RamTotal = 32 * GiB, RamAvailable = 16 * GiB, CommitAvailable = 16 * GiB,
        };
        ModelBuilder.MemoryProbeForTest.Value = d => new ScriptedProbe(d);
        ModelBuilder.ProbeForTest.Value = live =>
        {
            used.Add(live.AdapterDedicatedUsed);
            HardwareInfo hw = live with
            {
                DedicatedVram = 17 * GiB, VramBudget = (freed && used.Count > 1 ? 15UL : 14UL) * GiB, VramUsage = 0, AdapterDedicatedUsed = 0, DemotedCritical = 0,
            };
            // Leaves the model 16 MiB to spare at 95%, so 92% takes layers off.
            return hw with { DmlGemmBytes = (ulong)(14 * GiB * 0.95) - need - (16UL << 20) };
        };
        try
        {
            var log = new List<string>();
            using Engine engine = Engine.Load(path, Options(new DebugOptions { PrefillBatch = 64, VramBudgetShare = 0.95 }) with { Log = log.Add });
            output.WriteLine(string.Join("\n", log.Where(l => l.Contains("GPU: ") || l.StartsWith("warning"))));
            output.WriteLine("in use at each probe: " + string.Join(", ", used.Select(u => $"{u >> 20} MiB")));
            Assert.Equal(2, used.Count);
            Assert.Single(log, l => l.Contains("planning again with 92% of the VRAM budget"));
            Assert.Equal(PlacementSolver.BudgetFraction, engine.Model.Hardware!.EffectiveBudgetShare);
            if (freed)
            {
                Assert.Equal(need, engine.Placement!.TotalBytes);
            }
            else
            {
                Assert.InRange(engine.Placement!.TotalBytes, 1UL, need - 1);
            }
            ulong placed = engine.Placement.TotalBytes;
            using (engine.Gate.Enter())
            {
                engine.RebuildLayers(false, 0, "test");
            }
            Assert.Equal(PlacementSolver.BudgetFraction, engine.Model.Hardware!.EffectiveBudgetShare);
            Assert.Equal(placed, engine.Placement!.TotalBytes);
            Assert.Equal(3, used.Count);
            using Session s = engine.CreateSession();
            Assert.Equal(engine.Config.VocabSize, s.Eval([1, 2, 3]).Length);
        }
        finally
        {
            ModelBuilder.MemoryProbeForTest.Value = null;
            ModelBuilder.ProbeForTest.Value = null;
        }
    }

    /// <summary>memory-rebuild=on with a scripted probe: high-priority buffers demoted during a reply ask for a rebuild
    /// that waits for the next turn (the reply keeps its placement), which then runs with fewer GPU layers and keeps
    /// the cached prompt; once the pressure is gone, a later turn rebuilds with every layer again. Each rebuild is a
    /// memory event, and the replies match a run without pressure.</summary>
    [SkippableFact]
    public void PressureRebuildsAtTheNextTurnAndMemoryBringsTheLayersBack()
    {
        Skip.If(gpu.Require().IsUma, "the scripted pressure is on dedicated video memory; a UMA re-plan follows the free RAM");
        using var vram = new FixedVram();
        string path = TestModels.Require(TestModels.Qwen3_06B);
        ulong total = 16 * GiB;
        MemorySnapshot idle = new()
        {
            VramBudget = 14 * GiB, AdapterDedicatedUsed = 2 * GiB, ProcessDedicated = GiB, ProcessShared = 0,
            KmtDemoted = 0, KmtDemotedCritical = 0, RamTotal = 32 * GiB, RamAvailable = 16 * GiB, CommitAvailable = 16 * GiB,
        };
        ScriptedProbe.State = idle;
        ModelBuilder.MemoryProbeForTest.Value = d =>
        {
            total = d.DedicatedVideoMemory;
            return new ScriptedProbe(d);
        };
        // The scripted steps decide when the governor acts, not the idle timer between them.
        ModelBuilder.MemoryPolicyForTest.Value = p => p with { IdleAfter = TimeSpan.FromHours(1) };
        try
        {
            var log = new List<string>();
            using Engine engine = Engine.Load(path, Options(new DebugOptions { PrefillBatch = 64, MemoryRebuild = true }) with
            {
                Log = l =>
                {
                    lock (log)
                    {
                        log.Add(l);
                    }
                },
            });
            LayerRebuildMonitor monitor = engine.LayerRebuild!;
            monitor.Policy = monitor.Policy with { RebuildQuiet = TimeSpan.Zero, RebuildRetry = TimeSpan.Zero };
            PlacementPlan full = engine.Placement!;
            var events = new List<MemoryEvent>();
            engine.MemoryEvent += events.Add;
            var sampling = new SamplingOptions { Temperature = 0 };
            using Session s = engine.CreateSession();
            List<int> history = engine.Tokenizer.Encode("Memory management in operating systems", parseSpecial: false, addBos: false);

            int[] Turn(string text)
            {
                history.AddRange(engine.Tokenizer.Encode(text, parseSpecial: false, addBos: false));
                int layers = -1;
                var reply = new List<int>();
                foreach (TokenPiece p in s.Generate(history.ToArray(), sampling, new GenerationOptions { MaxTokens = 8 }))
                {
                    // No rebuild inside a reply: the placement it started with stays to its end.
                    layers = layers < 0 ? engine.Placement?.GpuLayers ?? 0 : layers;
                    Assert.Equal(layers, engine.Placement?.GpuLayers ?? 0);
                    if (p.Token >= 0)
                    {
                        reply.Add(p.Token);
                    }
                }
                history.AddRange(reply);
                return reply.ToArray();
            }

            int[] first = Turn(" begins with");
            Assert.Equal(full.GpuLayers, engine.Placement!.GpuLayers);

            // 320 MiB of our dense weights sits in system memory, and others hold all but that and half the model's
            // VRAM: the re-plan leaves the demoted bytes free too, so half the model's bytes remain.
            ulong margin = HardwareInfo.DefaultVramMargin(total);
            const ulong demoted = 320UL << 20;
            ScriptedProbe.State = idle with
            {
                AdapterDedicatedUsed = total - margin - full.TotalBytes / 2 - demoted + idle.ProcessDedicated!.Value,
                KmtDemoted = demoted, KmtDemotedCritical = demoted,
            };
            int[] second = Turn(" and then");
            Assert.False(monitor.Pending?.More);
            Assert.Equal(full.GpuLayers, engine.Placement!.GpuLayers);
            Assert.Contains(events, e => e.Kind == MemoryEventKind.Warning && e.Message.Contains("rebuilt with fewer"));

            int cached = s.Kv.Length;
            float[] logits = s.Sync(history.Append(13).ToArray(), out int reused);
            Assert.Equal(cached, reused);
            int fewer = engine.Placement!.GpuLayers;
            output.WriteLine($"{full.GpuLayers} -> {fewer} GPU layers");
            Assert.InRange(fewer, 1, full.GpuLayers - 1);
            Assert.Equal(1, monitor.Fewer);
            Assert.Contains(events, e => e.Kind == MemoryEventKind.Rebuild && e.LiveUnits == fewer);

            // The pressure is gone: the next reply asks for more layers, the turn after it gets them.
            ScriptedProbe.State = idle;
            history.Add(13);
            int[] third = Turn(" so");
            Assert.True(monitor.Pending?.More);
            cached = s.Kv.Length;
            s.Sync(history.Append(13).ToArray(), out reused);
            Assert.Equal(cached, reused);
            Assert.Equal(full.GpuLayers, engine.Placement!.GpuLayers);
            Assert.Equal(1, monitor.More);
            Assert.Equal(2, engine.MemoryStatus!.Events.Count(e => e.Kind == MemoryEventKind.Rebuild));
            lock (log)
            {
                foreach (string l in log.Where(l => l.Contains("memory:")))
                {
                    output.WriteLine(l);
                }
            }

            // The replies are those of an engine that never rebuilt (greedy; the 0.6B's top logits are far apart).
            ModelBuilder.MemoryProbeForTest.Value = null;
            using Engine plain = Engine.Load(path, Options());
            using Session r = plain.CreateSession();
            var h = plain.Tokenizer.Encode("Memory management in operating systems", parseSpecial: false, addBos: false);
            foreach ((string text, int[] got) in new[] { (" begins with", first), (" and then", second), (" so", third) })
            {
                if (got == third)
                {
                    h.Add(13);
                }
                h.AddRange(plain.Tokenizer.Encode(text, parseSpecial: false, addBos: false));
                int[] want = r.Generate(h.ToArray(), sampling, new GenerationOptions { MaxTokens = 8 })
                    .Where(p => p.Token >= 0).Select(p => p.Token).ToArray();
                output.WriteLine($"{text}: {string.Join(" ", got)} / {string.Join(" ", want)}");
                Assert.Equal(want, got);
                h.AddRange(want);
            }
            Assert.Equal(plain.Config.VocabSize, logits.Length);
        }
        finally
        {
            ModelBuilder.MemoryProbeForTest.Value = null;
            ModelBuilder.MemoryPolicyForTest.Value = null;
        }
    }
}
