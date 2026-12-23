using System.Globalization;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The routing trace (debug key route-trace) and its simulator (<c>dllm dev expert-sim</c>): the format
/// round-trips, a CPU run records every MoE layer, and the simulator's replay of today's policy gives, batch for batch,
/// the decisions of the engine's cache protocol, here re-implemented on its own (a list LRU, pins, scan demotion,
/// background uploads of the highest-weight miss committed at the next layer) over the routing the CPU engine
/// recorded and over a long synthetic decode.</summary>
public class RouteTraceTests
{
    private static ModelConfig Config(int layers = 4, int experts = 32, int k = 4) => new()
    {
        Architecture = "qwen3moe",
        Name = "trace test",
        LayerCount = layers,
        ContextLength = 64,
        EmbeddingLength = 64,
        FeedForwardLength = 64,
        HeadCount = 2,
        HeadCountKv = 1,
        HeadDim = 32,
        ValueDim = 32,
        RmsEps = 1e-6f,
        RopeFreqBase = 1e6f,
        RopeDims = 32,
        VocabSize = 16,
        ExpertCount = experts,
        ExpertUsedCount = k,
        ExpertFeedForwardLength = 64,
    };

    [Fact]
    public void WriterAndReaderRoundTrip()
    {
        using var dir = new TempDir();
        string path = dir["t.dlrt"];
        ModelConfig c = Config(layers: 3, experts: 300, k: 2);
        using (var w = new RouteTraceWriter(path, c, "model.gguf"))
        {
            w.Cache(2, 1234, 3, 3, 1, 0, 1, 32, 8, 1, 128, 0, 64, 0.25);
            w.Step(RoutePhase.Prefill, 2);
            w.Batch(RoutePhase.Prefill, 0, 2, 0, RouteBatchFlags.Cache | RouteBatchFlags.Gemm, [299, 1, 2, 3], [0.5f, 0.5f, 0.75f, 0.25f],
                [RouteDecision.Hit, RouteDecision.Upload, RouteDecision.Cpu, RouteDecision.Hit], [], []);
            w.Step(RoutePhase.Decode, 1);
            w.Batch(RoutePhase.Decode, 2, 1, 0, RouteBatchFlags.Cache | RouteBatchFlags.Mapped, [7, 9], [0.625f, 0.375f],
                [RouteDecision.Cpu, RouteDecision.Hit], [7], [7, 8, 10]);
            w.Commit(2, 7, cold: false);
            w.Commit(1, 5, cold: true);
            w.Reset();
            w.Page(add: false, 100, 50);
            w.Page(add: true, 100, 50);
            w.Invalidate(1, 4);
            w.Stats(new ExpertStats { Hits = 3, Misses = 4, CpuExperts = 5, UploadedBytes = 6, Tokens = 7 });
        }
        RouteTraceReader r = RouteTraceReader.Read(path);
        Assert.False(r.Truncated);
        Assert.Equal((3, 300, 2, "qwen3moe", "trace test", "model.gguf"),
            (r.Header.Layers, r.Header.Experts, r.Header.K, r.Header.Architecture, r.Header.Name, r.Header.File));
        Assert.Equal(new RouteCacheEvent(2, 1234, 3, 3, 1, 0, 1, 32, 8, 1, 128, 0, 64, 0.25), r.Events[0]);
        Assert.Equal(new RouteStepEvent(RoutePhase.Prefill, 2), r.Events[1]);
        var prefill = (RouteBatchEvent)r.Events[2];
        Assert.Equal([299, 1, 2, 3], prefill.Ids);
        Assert.Null(prefill.Weights); // prompt rows carry no weights
        Assert.Equal([RouteDecision.Hit, RouteDecision.Upload, RouteDecision.Cpu, RouteDecision.Hit], prefill.Decisions!);
        Assert.True(prefill.Has(RouteBatchFlags.Gemm));
        var decode = (RouteBatchEvent)r.Events[4];
        Assert.Equal((RoutePhase.Decode, 2, 1), (decode.Phase, decode.Layer, decode.Rows));
        Assert.Equal([0.625f, 0.375f], decode.Weights!);
        Assert.Equal([7], decode.Uploads);
        Assert.Equal([7, 8, 10], decode.Predicted);
        Assert.Equal(new RouteCommitEvent(2, 7, false), r.Events[5]);
        Assert.Equal(new RouteCommitEvent(1, 5, true), r.Events[6]);
        Assert.IsType<RouteResetEvent>(r.Events[7]);
        Assert.Equal(new RoutePageEvent(false, 100, 50), r.Events[8]);
        Assert.Equal(new RoutePageEvent(true, 100, 50), r.Events[9]);
        Assert.Equal(new RouteInvalidateEvent(1, 4), r.Events[10]);
        Assert.Equal(new RouteStatsEvent(3, 4, 5, 6, 7), r.Events[11]);

        // A file cut inside a record ends at the last whole one.
        byte[] all = File.ReadAllBytes(path);
        RouteTraceReader cut = RouteTraceParse(all[..^3]);
        Assert.True(cut.Truncated);
        Assert.Equal(11, cut.Events.Count);

        // Only this build's version is read.
        all[4]--;
        Assert.Throws<InvalidDataException>(() => RouteTraceParse(all));
    }

    private static RouteTraceReader RouteTraceParse(byte[] data) => RouteTraceReader.Parse(data);

    /// <summary>A CPU run of the synthetic Qwen3 MoE records a step per forward pass and a batch per MoE layer, every
    /// expert on the CPU, decode rows with their weights.</summary>
    [Fact]
    public void CpuEngineRecordsEveryMoeLayer()
    {
        using var dir = new TempDir();
        string path = Path.Combine(dir.Path, "Trace.DLRT");
        (RouteTraceReader trace, int generated) = RecordCpu(path);
        Assert.Equal(SyntheticModels.MoeLayers, trace.Header.Layers);
        Assert.Equal(SyntheticModels.MoeExperts, trace.Header.Experts);
        var steps = trace.Events.OfType<RouteStepEvent>().ToList();
        var batches = trace.Events.OfType<RouteBatchEvent>().ToList();
        Assert.Equal(steps.Count * SyntheticModels.MoeLayers, batches.Count);
        Assert.Equal(RoutePhase.Prefill, steps[0].Phase);
        Assert.Equal(40, steps[0].Tokens);
        Assert.InRange(steps.Count(s => s.Phase == RoutePhase.Decode), Math.Max(1, generated - 1), generated);
        Assert.All(batches, b =>
        {
            Assert.All(b.Ids, id => Assert.InRange(id, 0, SyntheticModels.MoeExperts - 1));
            Assert.All(b.Decisions!, d => Assert.Equal(RouteDecision.CpuLayer, d));
            Assert.False(b.Has(RouteBatchFlags.Cache));
        });
        foreach (RouteBatchEvent b in batches.Where(b => b.Phase == RoutePhase.Decode))
        {
            Assert.Equal(1, b.Rows);
            Assert.InRange(b.Weights!.Sum(), 0.99f, 1.01f);
        }
        // Layers in order within each step.
        Assert.Equal(Enumerable.Range(0, SyntheticModels.MoeLayers), batches.Take(SyntheticModels.MoeLayers).Select(b => b.Layer));
    }

    /// <summary>Records the synthetic Qwen3 MoE on the CPU: a 40-token prompt and up to 24 generated tokens.</summary>
    private static (RouteTraceReader Trace, int Generated) RecordCpu(string path)
    {
        var options = new EngineOptions
        {
            Device = ComputeDevice.Cpu,
            Context = 128,
            Threads = 2,
            Log = _ => { },
            Debug = DebugKeys.Apply([$"route-trace={path}"]),
            PrefixCacheBytes = 0,
        };
        int generated;
        using (Engine engine = Engine.Load(SyntheticModels.Qwen3Moe, options))
        {
            using Session s = engine.CreateSession();
            int[] prompt = Enumerable.Range(3, 40).ToArray();
            generated = s.Generate(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 24 }).Count();
        }
        return (RouteTraceReader.Read(path), generated);
    }

    /// <summary>The fidelity check of the simulator: over the routing the CPU engine recorded, the reference protocol
    /// writes a Cache-mode trace with its decisions and commits; replaying it with today's policy gives the same
    /// decision for every batch, with the trace's commits and with modeled uploads, at a global LRU and at per-layer
    /// partitions; the simulator's generic LRU agrees with the engine's ExpertSlotLru.</summary>
    [Theory]
    [InlineData(160, false)]
    [InlineData(96, true)]
    public void ReplayOfTodaysPolicyReproducesTheEnginesDecisionsOnACpuTrace(int slots, bool perLayer)
    {
        using var dir = new TempDir();
        (RouteTraceReader cpu, _) = RecordCpu(dir["cpu.dlrt"]);
        RouteTraceReader cache = ReferenceProtocol.Write(dir["cache.dlrt"], cpu, slots, perLayer);
        AssertReplayMatches(cache, perLayer);
    }

    /// <summary>The same over 300 synthetic decode steps of skewed routing (a hot set that drifts), two prompts and a
    /// cache that churns.</summary>
    [Theory]
    [InlineData(64, false)]
    [InlineData(24, true)]
    public void ReplayOfTodaysPolicyReproducesTheEnginesDecisionsOnALongDecode(int slots, bool perLayer)
    {
        using var dir = new TempDir();
        RouteTraceReader routing = SyntheticRouting(dir["routing.dlrt"]);
        RouteTraceReader cache = ReferenceProtocol.Write(dir["cache.dlrt"], routing, slots, perLayer);
        AssertReplayMatches(cache, perLayer);

        // The bound and the other policies run on it; Belady misses no more than today's.
        ExpertSimResult lru = ExpertCacheSim.Run(cache, new ExpertCacheSimOptions { Policy = ExpertPolicySpec.Parse("lru") });
        foreach (ExpertPolicySpec spec in ExpertPolicySpec.ParseList("all"))
        {
            ExpertSimResult r = ExpertCacheSim.Run(cache, new ExpertCacheSimOptions { Policy = spec });
            Assert.Equal(lru.Decode.Distinct, r.Decode.Distinct);
            Assert.True(r.Decode.Hits > 0, spec.Text);
            if (spec.IsBelady)
            {
                Assert.True(r.Decode.Hits >= lru.Decode.Hits, $"belady {r.Decode.Hits} < lru {lru.Decode.Hits}");
            }
        }
        // A slot sweep: more slots, no fewer hits under LRU.
        long last = -1;
        foreach (int n in new[] { 16, 32, 64, 128 })
        {
            ExpertSimResult r = ExpertCacheSim.Run(cache, new ExpertCacheSimOptions { Policy = ExpertPolicySpec.Parse("lru"), Slots = n, PerLayer = false });
            Assert.True(r.Decode.Hits >= last, $"{n} slots: {r.Decode.Hits} hits < {last}");
            last = r.Decode.Hits;
        }
    }

    /// <summary>The same with admission: the reference protocol starts a background upload only when the miss's
    /// decayed use count (written out on its own here) beats its LRU victim's; the simulator's <c>lru+admit</c>, which
    /// runs the engine's <see cref="ExpertAdmission"/>, gives the same decisions and uploads, and admission starts fewer
    /// uploads than none.</summary>
    [Theory]
    [InlineData(64, false, 128, 0.25)]
    [InlineData(24, true, 32, 0)]
    [InlineData(64, false, 16, 1)]
    public void ReplayWithAdmissionReproducesTheReference(int slots, bool perLayer, double halfLife, double promptWeight)
    {
        using var dir = new TempDir();
        RouteTraceReader routing = SyntheticRouting(dir["routing.dlrt"]);
        RouteTraceReader cache = ReferenceProtocol.Write(dir["cache.dlrt"], routing, slots, perLayer, halfLife, promptWeight);
        RouteCacheEvent cfg = cache.Events.OfType<RouteCacheEvent>().Single();
        Assert.Equal((halfLife, promptWeight), (cfg.AdmitHalfLife, cfg.AdmitPromptWeight));
        string spec = string.Create(CultureInfo.InvariantCulture, $"lru+admit:{halfLife}:{promptWeight}");
        AssertReplayMatches(cache, perLayer, spec);
        RouteTraceReader plain = ReferenceProtocol.Write(dir["plain.dlrt"], routing, slots, perLayer);
        ExpertSimResult all = ExpertCacheSim.Run(plain, new ExpertCacheSimOptions { Policy = ExpertPolicySpec.Parse("lru") });
        ExpertSimResult admitted = ExpertCacheSim.Run(plain, new ExpertCacheSimOptions { Policy = ExpertPolicySpec.Parse(spec) });
        Assert.True(admitted.Decode.BackgroundUploads < all.Decode.BackgroundUploads,
            $"{admitted.Decode.BackgroundUploads} uploads with admission, {all.Decode.BackgroundUploads} without");
    }

    private static void AssertReplayMatches(RouteTraceReader cache, bool perLayer, params string[] policies)
    {
        long batches = cache.Events.OfType<RouteBatchEvent>().Count();
        ExpertSimResult recorded = ExpertCacheSim.Run(cache, new ExpertCacheSimOptions
        {
            Policy = ExpertPolicySpec.Parse("lru"),
            Uploads = SimUploads.Recorded,
        });
        Assert.Equal(perLayer ? cache.Header.Layers : 0, recorded.Partitions);
        Assert.Equal(batches, recorded.Compared);
        Assert.True(recorded.Mismatches == 0, $"recorded uploads: {recorded.Mismatches} batches differ, first {recorded.FirstMismatch}");
        Assert.Equal(recorded.Decode.RecordedHits, recorded.Decode.Hits);
        Assert.Equal(recorded.Prefill.RecordedHits, recorded.Prefill.Hits);
        // A cache that churns: the check covers hits, misses and uploads.
        Assert.InRange(recorded.Decode.HitRate, 0.05, 0.98);
        Assert.True(recorded.Decode.BackgroundUploads > 0);
        Assert.True(recorded.Prefill.Uploaded > 0);
        foreach (string policy in policies.Length > 0 ? policies : ["lru", "lru-generic"])
        {
            ExpertSimResult modeled = ExpertCacheSim.Run(cache, new ExpertCacheSimOptions { Policy = ExpertPolicySpec.Parse(policy) });
            Assert.True(modeled.Mismatches == 0, $"{policy}, modeled uploads: {modeled.Mismatches} batches differ, first {modeled.FirstMismatch}");
            Assert.Equal(recorded.Decode.Hits, modeled.Decode.Hits);
            Assert.Equal(recorded.Decode.BackgroundUploads, modeled.Decode.BackgroundUploads);
        }
    }

    /// <summary>Routing of 4 layers x 32 experts, top-4: a 48-token prompt, 150 decode steps, a 20-token prompt, 150
    /// more; each layer draws from a hot set of 10 experts (80%) that shifts by one every 25 steps, else uniformly.</summary>
    private static RouteTraceReader SyntheticRouting(string path)
    {
        ModelConfig c = Config();
        var rng = new Random(11);
        using (var w = new RouteTraceWriter(path, c, "synthetic"))
        {
            int step = 0;
            void Pass(RoutePhase phase, int rows)
            {
                w.Step(phase, rows);
                for (int l = 0; l < c.LayerCount; l++)
                {
                    var ids = new int[rows * c.ExpertUsedCount];
                    var weights = new float[ids.Length];
                    for (int r = 0; r < rows; r++)
                    {
                        var row = new HashSet<int>();
                        while (row.Count < c.ExpertUsedCount)
                        {
                            row.Add(rng.NextDouble() < 0.8
                                ? (l * 7 + step / 25 + rng.Next(10)) % c.ExpertCount
                                : rng.Next(c.ExpertCount));
                        }
                        int j = 0;
                        foreach (int e in row)
                        {
                            ids[r * c.ExpertUsedCount + j] = e;
                            weights[r * c.ExpertUsedCount + j] = (float)rng.NextDouble();
                            j++;
                        }
                    }
                    w.Batch(phase, l, rows, 0, RouteBatchFlags.None, ids, weights, [], [], []);
                }
            }
            Pass(RoutePhase.Prefill, 48);
            for (int i = 0; i < 150; i++, step++)
            {
                Pass(RoutePhase.Decode, 1);
            }
            Pass(RoutePhase.Prefill, 20);
            for (int i = 0; i < 150; i++, step++)
            {
                Pass(RoutePhase.Decode, 1);
            }
        }
        return RouteTraceReader.Read(path);
    }

    [Fact]
    public void ClassLruEvictsByAgeOverTwoToTheClass()
    {
        // Two slots, one layer. Key 0 used 4 times (class 2), then key 1 once; 3 more tokens pass.
        var p = new ScoredSlotPolicy(2, 8, SlotScore.Crf, halfLife: 128, experts: 8);
        for (int t = 0; t < 4; t++)
        {
            p.BeginBatch();
            if (!p.TryHit(0, SlotUse.Decode))
            {
                p.Allocate(0, SlotUse.Decode);
            }
            p.Advance(0, 1, SlotUse.Decode);
        }
        p.BeginBatch();
        Assert.False(p.TryHit(1, SlotUse.Decode));
        p.Allocate(1, SlotUse.Decode);
        p.Advance(0, 1, SlotUse.Decode);
        p.Advance(0, 3, SlotUse.Decode);
        p.BeginBatch();
        // At token 8: key 0 (CRF 3.97, class 1) age 5 -> 5 / 2 = 2.5; key 1 (CRF 1, class 0) age 4 -> 4.
        Assert.Equal(1, p.Victim());
        // A prompt use at weight 0 neither counts nor ages anything.
        p.TryHit(1, SlotUse.Scan);
        p.Advance(0, 1000, SlotUse.Scan);
        p.BeginBatch();
        Assert.Equal(1, p.Victim());
        Assert.InRange(p.Count(0), 3.85, 3.87);
        // Two more decode uses of key 1 lift it to class 1 at age 0: key 0 is the victim.
        p.TryHit(1, SlotUse.Decode);
        p.Advance(0, 1, SlotUse.Decode);
        p.BeginBatch();
        p.TryHit(1, SlotUse.Decode);
        p.Advance(0, 1, SlotUse.Decode);
        p.BeginBatch();
        Assert.Equal(0, p.Victim());
    }

    [Fact]
    public void PolicySpecsParse()
    {
        ExpertPolicySpec s = ExpertPolicySpec.Parse("crf:32:0.25+admit:64");
        Assert.Equal(("crf", 32d, 0.25d, (double?)64d), (s.Name, s.HalfLife, s.PrefillWeight, s.AdmitHalfLife));
        Assert.Equal(ExpertAdmission.DefaultPromptWeight, s.AdmitPromptWeight);
        ExpertPolicySpec a = ExpertPolicySpec.Parse("lru+admit");
        Assert.Equal((ExpertAdmission.DefaultHalfLife, ExpertAdmission.DefaultPromptWeight), (a.AdmitHalfLife!.Value, a.AdmitPromptWeight));
        Assert.Equal(1d, ExpertPolicySpec.Parse("lru+admit:64:1").AdmitPromptWeight);
        Assert.Throws<FormatException>(() => ExpertPolicySpec.Parse("lru+admit:0"));
        Assert.Equal((16d, 1d), (ExpertPolicySpec.Parse("hot").HalfLife, ExpertPolicySpec.Parse("hot").PrefillWeight));
        Assert.Equal(11, ExpertPolicySpec.ParseList("all").Count);
        Assert.Throws<FormatException>(() => ExpertPolicySpec.Parse("mru"));
        Assert.Throws<FormatException>(() => ExpertPolicySpec.Parse("lru:3"));
        Assert.Throws<FormatException>(() => ExpertPolicySpec.Parse("lru+prefetch"));
    }

    /// <summary>The engine's expert cache protocol written out on its own, for decode (mapped: hits from the cache,
    /// misses on the CPU, a background upload of the highest-weight miss not in flight while fewer than two are,
    /// committed at the next MoE layer in a batch of its own) and prompt batches (the Upload policy: hits, then every
    /// miss uploaded in expert order, a scan insert at 32 tokens and more, the batch restarted when every slot is
    /// pinned). The cache is a list, most recently used first; a batch pins what it uses; scan inserts go to the cold
    /// end when the next batch starts.</summary>
    private sealed class ReferenceProtocol
    {
        private sealed class ListLru(int capacity)
        {
            private readonly List<int> _order = new();
            private readonly HashSet<int> _pinned = new();
            private readonly List<int> _scanned = new();

            public bool Has(int key) => _order.Contains(key);

            public bool Full => _order.Count >= capacity;

            /// <summary>The key an insert would evict (null: it is pinned).</summary>
            public int? Victim => _pinned.Contains(_order[^1]) ? null : _order[^1];

            public void Begin()
            {
                foreach (int k in _scanned)
                {
                    if (_order.Remove(k))
                    {
                        _order.Add(k);
                    }
                }
                _scanned.Clear();
                _pinned.Clear();
            }

            public bool Hit(int key)
            {
                if (!_order.Remove(key))
                {
                    return false;
                }
                _order.Insert(0, key);
                _pinned.Add(key);
                return true;
            }

            public bool Insert(int key, bool scan)
            {
                if (_order.Count >= capacity)
                {
                    int victim = _order[^1];
                    if (_pinned.Contains(victim))
                    {
                        return false;
                    }
                    _order.RemoveAt(_order.Count - 1);
                }
                _order.Insert(0, key);
                _pinned.Add(key);
                if (scan)
                {
                    _scanned.Add(key);
                }
                return true;
            }
        }

        public static RouteTraceReader Write(string path, RouteTraceReader routing, int slots, bool perLayer,
            double admitHalfLife = 0, double promptWeight = 0)
        {
            RouteTraceHeader h = routing.Header;
            int layers = h.Layers, nExp = h.Experts, k = h.K;
            ModelConfig c = Config(layers, nExp, k);
            ListLru[] lrus = perLayer
                ? Enumerable.Range(0, layers).Select(i => new ListLru(slots / layers + (i < slots % layers ? 1 : 0))).ToArray()
                : [new ListLru(slots)];
            var pending = new List<(int Layer, int Expert)>();
            // Admission: per (layer, expert) a use count and the layer clock at its last use; a clock per layer that a
            // decode row advances by 1 and a prompt row by the prompt weight; the count halves every half-life.
            var count = new Dictionary<(int, int), (double Count, double At)>();
            var clock = new double[layers];
            double Decayed(int l, int x) => count.TryGetValue((l, x), out var v)
                ? v.Count * Math.Pow(2, -(clock[l] - v.At) / admitHalfLife)
                : 0;
            using (var w = new RouteTraceWriter(path, c, "reference"))
            {
                w.Cache(2, slots, perLayer ? layers : 0, layers, (byte)ExpertMissPolicy.Cpu, (byte)ExpertMissPolicy.Upload,
                    (byte)ExpertMissPolicy.Cpu, 32, 8, 1, 0, 0, admitHalfLife, admitHalfLife > 0 ? promptWeight : 0);
                foreach (RouteTraceEvent e in routing.Events)
                {
                    if (e is RouteStepEvent s)
                    {
                        w.Step(s.Phase, s.Tokens);
                        continue;
                    }
                    if (e is not RouteBatchEvent b)
                    {
                        continue;
                    }
                    ListLru Lru(int layer) => perLayer ? lrus[layer] : lrus[0];
                    int Key(int layer, int expert) => perLayer ? expert : layer * nExp + expert;

                    // Finished background uploads enter the cache, each in a batch of its own.
                    foreach ((int l, int x) in pending)
                    {
                        ListLru lru = Lru(l);
                        if (!lru.Has(Key(l, x)))
                        {
                            lru.Begin();
                            Assert.True(lru.Insert(Key(l, x), scan: false));
                            w.Commit(l, x, cold: false);
                        }
                    }
                    pending.Clear();

                    ListLru cur = Lru(b.Layer);
                    int pairs = b.Rows * k;
                    int[] ids = b.Ids.Select(x => (int)x).ToArray();
                    int[] distinct = ids.Distinct().Order().ToArray();
                    var decision = new Dictionary<int, RouteDecision>();
                    cur.Begin();
                    double weight = b.Phase == RoutePhase.Decode ? 1 : promptWeight;
                    if (admitHalfLife > 0 && weight > 0)
                    {
                        foreach (int x in distinct)
                        {
                            count[(b.Layer, x)] = (Decayed(b.Layer, x) + weight, clock[b.Layer]);
                        }
                    }
                    int hits = 0;
                    foreach (int x in distinct)
                    {
                        if (cur.Hit(Key(b.Layer, x)))
                        {
                            decision[x] = RouteDecision.Hit;
                            hits++;
                        }
                    }
                    var begun = new List<int>();
                    RouteBatchFlags flags;
                    if (b.Phase == RoutePhase.Decode)
                    {
                        flags = RouteBatchFlags.Cache | RouteBatchFlags.Mapped;
                        foreach (int x in distinct.Where(x => !decision.ContainsKey(x)))
                        {
                            decision[x] = RouteDecision.Cpu;
                        }
                        // The highest-weight miss whose count beats the victim's (any, without admission).
                        var refused = new HashSet<int>();
                        while (true)
                        {
                            int best = -1;
                            float bestW = -1;
                            for (int p = 0; p < pairs; p++)
                            {
                                if (decision[ids[p]] == RouteDecision.Cpu && !refused.Contains(ids[p]) && b.Weights![p] > bestW)
                                {
                                    best = ids[p];
                                    bestW = b.Weights[p];
                                }
                            }
                            if (best < 0)
                            {
                                break;
                            }
                            if (admitHalfLife > 0 && cur.Full)
                            {
                                int? victim = cur.Victim;
                                (int vl, int vx) = victim is not { } v ? (-1, -1)
                                    : perLayer ? (b.Layer, v) : (v / nExp, v % nExp);
                                if (victim is null || Decayed(b.Layer, best) <= Decayed(vl, vx))
                                {
                                    refused.Add(best);
                                    continue;
                                }
                            }
                            pending.Add((b.Layer, best));
                            begun.Add(best);
                            break;
                        }
                    }
                    else
                    {
                        flags = RouteBatchFlags.Cache | RouteBatchFlags.UploadPolicy | RouteBatchFlags.Gemm;
                        bool scan = b.Rows >= 32;
                        int inPass = hits;
                        foreach (int x in distinct.Where(x => !decision.ContainsKey(x)))
                        {
                            bool ok = cur.Insert(Key(b.Layer, x), scan);
                            if (!ok && inPass > 0)
                            {
                                inPass = 0;
                                cur.Begin();
                                ok = cur.Insert(Key(b.Layer, x), scan);
                            }
                            decision[x] = ok ? RouteDecision.Upload : RouteDecision.Cpu;
                            inPass += ok ? 1 : 0;
                        }
                    }
                    w.Batch(b.Phase, b.Layer, b.Rows, 0, flags, ids, b.Weights ?? new float[pairs],
                        ids.Select(x => decision[x]).ToArray(), begun.ToArray(), []);
                    clock[b.Layer] += b.Rows * weight;
                }
            }
            return RouteTraceReader.Read(path);
        }
    }
}
