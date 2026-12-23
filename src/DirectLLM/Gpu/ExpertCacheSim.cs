using System.Globalization;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>A policy of <c>dllm dev expert-sim</c>, parsed from <c>name[:a[:b]][+admit[:halflife[:prompt weight]]]</c>:
/// <c>lru</c> (the engine's own <see cref="ExpertSlotLru"/>; the engine runs <c>lru+admit</c>), <c>lru-np</c> (scan hits not promoted),
/// <c>crf[:halflife[:prefill weight]]</c> (llama.cpp's ClassLRU, default 128 and 0), <c>hot[:halflife[:prefill
/// weight]]</c> (ds4's hotness, default 16 and 1), <c>belady</c> (the bound); <c>+admit[:halflife[:prompt weight]]</c>
/// starts a background upload only when the miss's decayed use count exceeds its victim's: the engine's own admission
/// (<see cref="ExpertAdmission"/>, with its defaults).</summary>
internal sealed record ExpertPolicySpec(string Text, string Name, double HalfLife, double PrefillWeight, double? AdmitHalfLife,
    double AdmitPromptWeight = ExpertAdmission.DefaultPromptWeight)
{
    /// <summary>The policies <c>--policy all</c> runs.</summary>
    public const string All = "lru,lru-np,crf:32,crf:128,crf:512,crf:128:0.25,crf:128:1,hot,lru+admit,crf:128+admit,belady";

    public static IReadOnlyList<ExpertPolicySpec> ParseList(string list) =>
        (list == "all" ? All : list).Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
        .Select(Parse).ToArray();

    public static ExpertPolicySpec Parse(string text)
    {
        string t = text.Trim().ToLowerInvariant();
        double? admit = null;
        double admitPrompt = ExpertAdmission.DefaultPromptWeight;
        int plus = t.IndexOf('+');
        if (plus >= 0)
        {
            string[] a = t[(plus + 1)..].Split(':');
            if (a[0] != "admit")
            {
                throw new FormatException($"policy '{text}': unknown suffix '+{a[0]}' (only +admit)");
            }
            admit = a.Length > 1 ? Number(a[1], text) : ExpertAdmission.DefaultHalfLife;
            if (admit <= 0)
            {
                throw new FormatException($"policy '{text}': the admission half-life must be positive");
            }
            if (a.Length > 2)
            {
                admitPrompt = Number(a[2], text);
            }
            t = t[..plus];
        }
        string[] p = t.Split(':');
        (double h, double w) = p[0] switch
        {
            "lru" or "lru-np" or "lru-generic" or "belady" => (0d, 0d),
            "crf" => (128d, 0d),
            "hot" => (16d, 1d),
            _ => throw new FormatException($"unknown policy '{p[0]}' (lru, lru-np, crf, hot, belady)"),
        };
        if (p.Length > 1 && p[0] is "crf" or "hot")
        {
            h = Number(p[1], text);
            if (p.Length > 2)
            {
                w = Number(p[2], text);
            }
        }
        else if (p.Length > 1)
        {
            throw new FormatException($"policy '{text}': {p[0]} takes no parameters");
        }
        return new ExpertPolicySpec(text.Trim(), p[0], h, w, admit, admitPrompt);
    }

    private static double Number(string s, string text) =>
        double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) && v >= 0
            ? v
            : throw new FormatException($"policy '{text}': '{s}' is not a number");

    /// <summary>One partition's policy over <paramref name="slots"/> slots and <paramref name="keys"/> keys
    /// (<paramref name="experts"/> per layer of a global key space, else 0 and the partition's
    /// <paramref name="layer"/>).</summary>
    public IExpertSlotPolicy Create(int slots, int keys, int experts, int layer) => Name switch
    {
        "lru" => new LruSlotPolicy(slots, keys),
        "lru-generic" => new ScoredSlotPolicy(slots, keys, SlotScore.Lru, experts: experts, layer: layer),
        "lru-np" => new ScoredSlotPolicy(slots, keys, SlotScore.Lru, promoteScanHits: false, experts: experts, layer: layer),
        "crf" => new ScoredSlotPolicy(slots, keys, SlotScore.Crf, HalfLife, PrefillWeight, experts: experts, layer: layer),
        "hot" => new ScoredSlotPolicy(slots, keys, SlotScore.Hot, HalfLife, PrefillWeight, experts: experts, layer: layer),
        _ => new ScoredSlotPolicy(slots, keys, SlotScore.Belady, experts: experts, layer: layer),
    };

    public bool IsBelady => Name == "belady";
}

/// <summary>Where the simulator's background uploads come from.</summary>
internal enum SimUploads
{
    /// <summary>Started as the engine starts them (the highest-weight misses, two staging buffers) and committed at
    /// the next MoE layer (<see cref="ExpertCacheSimOptions.UploadLag"/>).</summary>
    Modeled,

    /// <summary>The trace's own commits: with today's policy and slot count the replay must give the engine's
    /// decisions exactly.</summary>
    Recorded,
}

internal sealed record ExpertCacheSimOptions
{
    public required ExpertPolicySpec Policy { get; init; }

    /// <summary>Cache slots (null: the trace's, with its page drops and adds).</summary>
    public int? Slots { get; init; }

    /// <summary>Per-layer partitions with <see cref="Slots"/> (null: the engine's rule).</summary>
    public bool? PerLayer { get; init; }

    public SimUploads Uploads { get; init; } = SimUploads.Modeled;

    /// <summary>MoE layers after which a modeled background upload is committed (1: the next layer's).</summary>
    public int UploadLag { get; init; } = 1;

    /// <summary>Background uploads per layer and row (null: the trace's).</summary>
    public int? UploadsPerLayer { get; init; }

    /// <summary>Decode steps after a prompt after which no upload starts (null: the trace's; 0: no stop).</summary>
    public int? UploadsStop { get; init; }

    /// <summary>Decode steps after each prompt that are measured: [first, last], 1-based (null: all).</summary>
    public (int First, int Last)? Window { get; init; }

    /// <summary>Cost constants of the step estimate: ms per CPU miss, per CPU-path layer, per background upload.</summary>
    public double MsPerMiss { get; init; } = 0.18;
    public double MsPerCpuLayer { get; init; }
    public double MsPerUpload { get; init; }
}

/// <summary>Counts of one phase.</summary>
internal sealed class SimPhaseStats
{
    public long Steps, Batches, Distinct, Hits, CpuMisses, Uploaded, CpuLayers, BackgroundUploads;

    /// <summary>The trace's own decisions over the same batches (distinct experts).</summary>
    public long RecordedHits, RecordedDistinct, RecordedCpuLayers, RecordedUploads;

    public double HitRate => Distinct > 0 ? (double)Hits / Distinct : 0;
    public double RecordedHitRate => RecordedDistinct > 0 ? (double)RecordedHits / RecordedDistinct : double.NaN;
}

/// <summary>What one replay found.</summary>
internal sealed class ExpertSimResult
{
    public required ExpertPolicySpec Policy { get; init; }
    public int Slots { get; set; }
    public int Partitions { get; set; }
    public SimPhaseStats Prefill { get; } = new();
    public SimPhaseStats Decode { get; } = new();
    public SimPhaseStats Verify { get; } = new();

    /// <summary>Decode-phase CPU misses per layer.</summary>
    public long[] LayerMisses { get; set; } = [];
    public long[] LayerDistinct { get; set; } = [];

    /// <summary>Decode CPU misses by routing weight: [0, .02), [.02, .05), [.05, .1), [.1, .2), [.2, .3), [.3, .5),
    /// [.5, 1].</summary>
    public long[] MissWeights { get; } = new long[MissWeightBounds.Length + 1];
    public static double[] MissWeightBounds { get; } = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5];

    /// <summary>Decode CPU-path layers whose misses all weigh under 0.02, 0.05, 0.1 (they would run on the GPU alone
    /// if such misses were skipped: option E).</summary>
    public long[] SkippableLayers { get; } = new long[3];
    public static double[] SkipThresholds { get; } = [0.02, 0.05, 0.1];

    /// <summary>Decode layer batches with the warmer's prediction recorded: the experts predicted, the distinct
    /// routed experts, those of them predicted, the replay's CPU misses and those of them predicted (the warmer's
    /// recall over the misses).</summary>
    public long PredictedBatches, Predicted, PredictedRouted, PredictedRoutedHits, PredictedMisses, PredictedMissHits;

    /// <summary>Batches with recorded decisions whose replayed decisions differ, and the first of them.</summary>
    public long Mismatches { get; set; }
    public long Compared { get; set; }
    public string? FirstMismatch { get; set; }

    /// <summary>Replies (decode runs after a prompt of at least 32 steps) and their mean cold phase in steps.</summary>
    public int Replies { get; set; }
    public double ColdSteps { get; set; }

    /// <summary>The engine's statistics in the trace (null: none), and the hits the trace's decisions count.</summary>
    public RouteStatsEvent? EngineStats { get; set; }
    public long TraceHits { get; set; }

    public long DecodeSteps => Decode.Steps + Verify.Steps;

    /// <summary>Decode and verify, per step: CPU misses, CPU-path layers, background uploads.</summary>
    public double MissesPerStep => DecodeSteps > 0 ? (double)(Decode.CpuMisses + Verify.CpuMisses) / DecodeSteps : 0;
    public double CpuLayersPerStep => DecodeSteps > 0 ? (double)(Decode.CpuLayers + Verify.CpuLayers) / DecodeSteps : 0;
    public double UploadsPerStep => DecodeSteps > 0
        ? (double)(Decode.BackgroundUploads + Verify.BackgroundUploads) / DecodeSteps
        : 0;

    /// <summary>The miss cost per decode step from the option's constants.</summary>
    public double EstimatedMs(ExpertCacheSimOptions o) =>
        MissesPerStep * o.MsPerMiss + CpuLayersPerStep * o.MsPerCpuLayer + UploadsPerStep * o.MsPerUpload;
}

/// <summary>Replays a routing trace (<see cref="RouteTrace"/>) through an expert cache policy
/// (<see cref="IExpertSlotPolicy"/>) with the engine's protocol, as <see cref="GpuMoeBody"/> and
/// <see cref="GpuMoeShared.CommitUploads"/> run it: at a cache batch not continuing a super-batch's pins, finished
/// background uploads are committed (each in a batch of its own, evicting the victim); mapped decode starts a batch,
/// hits the cached experts and runs the rest on the CPU, starting background uploads of the highest-weight misses
/// (two staging buffers); a batch resolved on the host starts a batch unless it keeps a super-batch's pins and has
/// room, hits, then uploads its misses in expert order (scan inserts when the batch has at least the scan-min tokens),
/// restarting the batch in passes when every slot is pinned, or runs them on the CPU.</summary>
internal sealed class ExpertCacheSim
{
    private const int AsyncSlots = ExpertUploader.AsyncSlots;
    private readonly RouteTraceReader _trace;
    private readonly ExpertCacheSimOptions _o;
    private readonly ExpertSimResult _r;
    private readonly int _k, _nExp, _layers;

    // The cache as configured by the last Cache record.
    private RouteCacheEvent? _cfg;
    private IExpertSlotPolicy[] _parts = [];
    private int[] _slotBase = [];
    private bool _perLayer;
    private int _uploadsPerLayer, _uploadsStop;

    // Modeled background uploads in flight: (layer, expert, commit points seen).
    private readonly List<(int Layer, int Expert, int Points)> _pending = new();

    // Admission's use counts (+admit): the engine's.
    private ExpertAdmission? _admit;

    // Belady's oracle: per cache batch, the next use of each distinct expert.
    private long[][]? _future;
    private long _batchIndex;

    private int _decodeStep;
    private bool _inWindow = true;
    private readonly List<List<(long Hits, long Distinct)>> _replies = new();
    private List<(long Hits, long Distinct)>? _reply;
    private (long Hits, long Distinct) _stepHits;

    private readonly int[] _mark, _firstPair;
    private int _markStamp;
    private readonly List<int> _distinct = new();
    private readonly bool[] _hit, _cpu, _up;

    public ExpertCacheSim(RouteTraceReader trace, ExpertCacheSimOptions options)
    {
        _trace = trace;
        _o = options;
        _k = trace.Header.K;
        _nExp = trace.Header.Experts;
        _layers = trace.Header.Layers;
        _r = new ExpertSimResult
        {
            Policy = options.Policy,
            LayerMisses = new long[_layers],
            LayerDistinct = new long[_layers],
        };
        _mark = new int[_nExp];
        _firstPair = new int[_nExp];
        _hit = new bool[_nExp];
        _cpu = new bool[_nExp];
        _up = new bool[_nExp];
        if (options.Uploads == SimUploads.Recorded && (options.Slots is not null || options.Policy.Name != "lru"))
        {
            throw new ArgumentException("recorded uploads replay today's policy (lru) at the trace's slot count only");
        }
    }

    /// <summary>Replays <paramref name="trace"/> with <paramref name="options"/>.</summary>
    public static ExpertSimResult Run(RouteTraceReader trace, ExpertCacheSimOptions options) =>
        new ExpertCacheSim(trace, options).Run();

    private ExpertSimResult Run()
    {
        if (_o.Policy.IsBelady)
        {
            _future = Futures();
        }
        foreach (RouteTraceEvent e in _trace.Events)
        {
            switch (e)
            {
                case RouteCacheEvent c:
                    Configure(c);
                    break;
                case RouteStepEvent s:
                    Step(s);
                    break;
                case RouteBatchEvent b:
                    Batch(b);
                    break;
                case RouteCommitEvent c:
                    if (c.Cold || _o.Uploads == SimUploads.Recorded)
                    {
                        Commit(c.Layer, c.Expert, c.Cold);
                    }
                    break;
                case RouteResetEvent when _o.Slots is null:
                    foreach (IExpertSlotPolicy p in _parts)
                    {
                        for (int key = 0; key < p.KeyCount; key++)
                        {
                            p.Invalidate(key);
                        }
                    }
                    break;
                case RoutePageEvent page when _o.Slots is null && _parts.Length > 0:
                    for (int g = page.First; g < page.First + page.Count; g++)
                    {
                        int part = _perLayer ? Array.FindLastIndex(_slotBase, x => x <= g) : 0;
                        part = Math.Min(part, _parts.Length - 1);
                        if (page.Add)
                        {
                            _parts[part].Restore(g - _slotBase[part]);
                        }
                        else
                        {
                            _parts[part].Retire(g - _slotBase[part]);
                        }
                    }
                    break;
                case RouteInvalidateEvent inv when _o.Slots is null && _parts.Length > 0:
                    (IExpertSlotPolicy ip, int ik) = Key(inv.Layer, inv.Expert);
                    ip.Invalidate(ik);
                    break;
                case RouteStatsEvent st:
                    _r.EngineStats = st;
                    break;
            }
        }
        EndReply();
        Summarize();
        return _r;
    }

    private void Configure(RouteCacheEvent c)
    {
        _cfg = c;
        _pending.Clear();
        _uploadsPerLayer = _o.UploadsPerLayer ?? c.UploadsPerLayer;
        _uploadsStop = _o.UploadsStop ?? c.UploadsStop;
        int slots = _o.Slots ?? c.Slots;
        _r.Slots = slots;
        if (slots <= 0 || c.Mode == 1)
        {
            _parts = [];
            return;
        }
        // A prefill-only cache (Cpu mode) is one global LRU; Cache mode splits as the engine does.
        _perLayer = c.CacheMode && (_o.Slots is null
            ? c.Partitions > 0
            : GpuMoeShared.UsesPerLayerPartitions(slots, c.GpuLayers, _k, _o.PerLayer));
        int partitions = _perLayer ? c.GpuLayers : 0;
        _r.Partitions = partitions;
        if (_perLayer)
        {
            _parts = new IExpertSlotPolicy[partitions];
            _slotBase = new int[partitions + 1];
            for (int i = 0; i < partitions; i++)
            {
                int n = slots / partitions + (i < slots % partitions ? 1 : 0);
                _slotBase[i + 1] = _slotBase[i] + n;
                _parts[i] = _o.Policy.Create(n, _nExp, 0, i);
            }
        }
        else
        {
            _parts = [_o.Policy.Create(slots, _layers * _nExp, _nExp, 0)];
            _slotBase = [0, slots];
        }
        _admit = _o.Policy.AdmitHalfLife is { } h
            ? new ExpertAdmission(_layers, _nExp, h, _o.Policy.AdmitPromptWeight)
            : null;
    }

    private (IExpertSlotPolicy Policy, int Key) Key(int layer, int expert) =>
        _perLayer ? (_parts[Math.Min(layer, _parts.Length - 1)], expert) : (_parts[0], layer * _nExp + expert);

    private void Step(RouteStepEvent s)
    {
        if (s.Phase == RoutePhase.Prefill)
        {
            EndReply();
            _decodeStep = 0;
            _inWindow = true;
            _r.Prefill.Steps++;
            return;
        }
        if (_decodeStep > 0 || _reply is not null)
        {
            FlushStepHits();
        }
        _decodeStep++;
        _reply ??= new List<(long, long)>();
        _inWindow = _o.Window is not { } w || (_decodeStep >= w.First && _decodeStep <= w.Last);
        if (_inWindow)
        {
            Phase(s.Phase).Steps++;
        }
    }

    private void FlushStepHits()
    {
        if (_reply is not null && _stepHits.Distinct > 0)
        {
            _reply.Add(_stepHits);
        }
        _stepHits = default;
    }

    private void EndReply()
    {
        FlushStepHits();
        if (_reply is { Count: > 0 })
        {
            _replies.Add(_reply);
        }
        _reply = null;
    }

    private SimPhaseStats Phase(RoutePhase p) => p switch
    {
        RoutePhase.Prefill => _r.Prefill,
        RoutePhase.Decode => _r.Decode,
        _ => _r.Verify,
    };

    private void Batch(RouteBatchEvent b)
    {
        int pairs = b.Rows * _k;
        // Distinct experts in ascending order (MoePlan.Build).
        _markStamp++;
        _distinct.Clear();
        for (int p = 0; p < pairs; p++)
        {
            int e = b.Ids[p];
            if (_mark[e] != _markStamp)
            {
                _mark[e] = _markStamp;
                _firstPair[e] = p;
                _distinct.Add(e);
            }
        }
        _distinct.Sort();
        foreach (int e in _distinct)
        {
            _hit[e] = _cpu[e] = _up[e] = false;
        }
        bool measured = b.Phase == RoutePhase.Prefill || _inWindow;
        SimPhaseStats st = Phase(b.Phase);
        bool cached = b.Has(RouteBatchFlags.Cache) && _parts.Length > 0;
        long[]? future = b.Has(RouteBatchFlags.Cache) ? _future?[_batchIndex++] : null;
        int began = 0;
        if (cached)
        {
            began = CacheBatch(b, future);
        }
        else
        {
            foreach (int e in _distinct)
            {
                bool resident = b.Decisions is { } d && d[_firstPair[e]] == RouteDecision.Resident;
                _hit[e] = resident;
                _cpu[e] = !resident;
            }
        }

        // The trace's own decisions: the hits the engine counted, and whether the replay gave the same.
        if (b.Decisions is { } rec)
        {
            int recHits = 0, recCpu = 0, recUp = 0;
            bool same = true;
            foreach (int e in _distinct)
            {
                RouteDecision d = rec[_firstPair[e]];
                recHits += d is RouteDecision.Hit or RouteDecision.Resident ? 1 : 0;
                recCpu += d is RouteDecision.Cpu or RouteDecision.CpuLayer ? 1 : 0;
                recUp += d == RouteDecision.Upload ? 1 : 0;
                if (cached)
                {
                    same &= d switch
                    {
                        RouteDecision.Hit => _hit[e],
                        RouteDecision.Upload => _up[e],
                        RouteDecision.Cpu => _cpu[e],
                        // Resident and CpuLayer belong to batches without a cache: the replay cannot give them.
                        _ => false,
                    };
                }
            }
            _r.TraceHits += recHits;
            if (cached)
            {
                _r.Compared++;
                if (!same)
                {
                    _r.Mismatches++;
                    _r.FirstMismatch ??= $"batch {_r.Compared} ({b.Phase}, layer {b.Layer}, {b.Rows} rows" +
                                         (b.Phase == RoutePhase.Prefill ? ")" : $", decode step {_decodeStep})");
                }
            }
            if (measured)
            {
                st.RecordedHits += recHits;
                st.RecordedDistinct += _distinct.Count;
                st.RecordedUploads += recUp;
                st.RecordedCpuLayers += recCpu > 0 ? 1 : 0;
            }
        }
        int hits = 0, cpu = 0, up = 0;
        foreach (int e in _distinct)
        {
            hits += _hit[e] ? 1 : 0;
            cpu += _cpu[e] ? 1 : 0;
            up += _up[e] ? 1 : 0;
        }
        if (b.Phase != RoutePhase.Prefill && cached)
        {
            _stepHits = (_stepHits.Hits + hits, _stepHits.Distinct + _distinct.Count);
        }
        if (!measured)
        {
            return;
        }
        st.Batches++;
        st.Distinct += _distinct.Count;
        st.Hits += hits;
        st.CpuMisses += cpu;
        st.Uploaded += up;
        st.CpuLayers += cpu > 0 ? 1 : 0;
        st.BackgroundUploads += began;
        if (b.Phase != RoutePhase.Prefill)
        {
            if (b.Layer < _layers && cached)
            {
                _r.LayerMisses[b.Layer] += cpu;
                _r.LayerDistinct[b.Layer] += _distinct.Count;
            }
            if (b.Predicted.Length > 0)
            {
                _r.PredictedBatches++;
                _r.Predicted += b.Predicted.Length;
                _r.PredictedRouted += _distinct.Count;
                foreach (int e in _distinct)
                {
                    bool predicted = Array.IndexOf(b.Predicted, (ushort)e) >= 0;
                    _r.PredictedRoutedHits += predicted ? 1 : 0;
                    if (_cpu[e])
                    {
                        _r.PredictedMisses++;
                        _r.PredictedMissHits += predicted ? 1 : 0;
                    }
                }
            }
            if (cpu > 0 && b.Weights is { } w)
            {
                double maxMiss = 0;
                foreach (int e in _distinct)
                {
                    if (!_cpu[e])
                    {
                        continue;
                    }
                    double we = 0;
                    for (int p = 0; p < pairs; p++)
                    {
                        if (b.Ids[p] == e)
                        {
                            we = Math.Max(we, w[p]);
                        }
                    }
                    int bucket = 0;
                    while (bucket < ExpertSimResult.MissWeightBounds.Length && we >= ExpertSimResult.MissWeightBounds[bucket])
                    {
                        bucket++;
                    }
                    _r.MissWeights[bucket]++;
                    maxMiss = Math.Max(maxMiss, we);
                }
                for (int t = 0; t < ExpertSimResult.SkipThresholds.Length; t++)
                {
                    if (maxMiss < ExpertSimResult.SkipThresholds[t])
                    {
                        _r.SkippableLayers[t]++;
                    }
                }
            }
        }
    }

    /// <summary>One batch through the cache, as the engine runs it. Returns the background uploads it started.</summary>
    private int CacheBatch(RouteBatchEvent b, long[]? future)
    {
        RouteCacheEvent c = _cfg!;
        if (!b.Has(RouteBatchFlags.KeepPins) && _o.Uploads == SimUploads.Modeled)
        {
            CommitPoint(wait: b.Rows > 1);
        }
        (IExpertSlotPolicy policy, int keyBase) = _perLayer ? (_parts[Math.Min(b.Layer, _parts.Length - 1)], 0)
            : (_parts[0], b.Layer * _nExp);
        bool scan = b.Rows >= c.ScanMinTokens;
        SlotUse use = b.Phase != RoutePhase.Prefill ? SlotUse.Decode : scan ? SlotUse.Scan : SlotUse.Prefill;
        bool mapped = b.Has(RouteBatchFlags.Mapped);
        if (mapped || !b.Has(RouteBatchFlags.KeepPins) ||
            policy.Capacity - policy.Retired - policy.Pinned < _distinct.Count)
        {
            policy.BeginBatch();
        }
        int hits = 0, misses = 0;
        for (int i = 0; i < _distinct.Count; i++)
        {
            int e = _distinct[i];
            if (future is not null)
            {
                policy.Future(keyBase + e, future[i]);
            }
            _admit?.Use(b.Layer, e, use);
            if (policy.TryHit(keyBase + e, use))
            {
                _hit[e] = true;
                hits++;
            }
            else
            {
                misses++;
            }
        }
        int began = 0;
        bool uploadPolicy = !mapped && b.Has(RouteBatchFlags.UploadPolicy);
        if (misses > 0 && !uploadPolicy)
        {
            began = StartUploads(b, policy, keyBase);
        }
        bool passes = b.Has(RouteBatchFlags.Gemm) && uploadPolicy;
        int inPass = hits;
        foreach (int e in _distinct)
        {
            if (_hit[e])
            {
                continue;
            }
            int slot = uploadPolicy ? policy.Allocate(keyBase + e, use) : -1;
            if (slot < 0 && uploadPolicy && passes && inPass > 0)
            {
                inPass = 0;
                policy.BeginBatch();
                slot = policy.Allocate(keyBase + e, use);
            }
            if (slot < 0)
            {
                _cpu[e] = true;
                continue;
            }
            _up[e] = true;
            inPass++;
        }
        policy.Advance(b.Layer, b.Rows, use);
        _admit?.Advance(b.Layer, b.Rows, use);
        return began;
    }

    /// <summary>The engine's RequestBackgroundUploads: up to the uploads per layer and row, the highest-weight misses
    /// not in flight while a staging buffer is free (Belady: the soonest used; with admission, those it admits).</summary>
    private int StartUploads(RouteBatchEvent b, IExpertSlotPolicy policy, int keyBase)
    {
        if (_o.Uploads == SimUploads.Recorded)
        {
            return b.Uploads.Length;
        }
        if (_uploadsStop > 0 && b.Phase != RoutePhase.Prefill && _decodeStep > _uploadsStop)
        {
            return 0;
        }
        int pairs = b.Rows * _k;
        var tried = new HashSet<int>();
        int began = 0;
        for (int u = 0; u < _uploadsPerLayer * b.Rows; u++)
        {
            int best = -1;
            double bestScore = double.NegativeInfinity;
            for (int p = 0; p < pairs; p++)
            {
                int e = b.Ids[p];
                if (_hit[e] || tried.Contains(e) || Pending(b.Layer, e))
                {
                    continue;
                }
                double score = _o.Policy.IsBelady ? -NextUse(b, e)
                    : b.Weights is { } w ? w[p] : -p; // prefill rows carry no weights: first routed first
                if (best < 0 || score > bestScore)
                {
                    best = e;
                    bestScore = score;
                }
            }
            if (best < 0 || _pending.Count >= AsyncSlots)
            {
                break;
            }
            tried.Add(best);
            if (!policy.Admit(keyBase + best) || !AdmitByCount(policy, keyBase, b.Layer, best))
            {
                u--; // a rejected miss stays on the CPU and costs no upload
                continue;
            }
            _pending.Add((b.Layer, best, 0));
            began++;
        }
        return began;
    }

    private long NextUse(RouteBatchEvent b, int e)
    {
        long[]? f = _future?[_batchIndex - 1];
        int i = _distinct.BinarySearch(e);
        return f is not null && i >= 0 ? f[i] : long.MaxValue;
    }

    /// <summary>+admit: the miss's decayed use count must exceed its victim's (a free slot admits).</summary>
    private bool AdmitByCount(IExpertSlotPolicy policy, int keyBase, int layer, int expert)
    {
        if (_admit is null)
        {
            return true;
        }
        int victim = policy.Victim();
        if (victim < 0)
        {
            return _admit.Admits(layer, expert, victim, 0);
        }
        (int vl, int ve) = _perLayer ? (layer, victim) : (victim / _nExp, victim % _nExp);
        return _admit.Admits(layer, expert, vl, ve);
    }

    private bool Pending(int layer, int expert)
    {
        foreach ((int l, int e, _) in _pending)
        {
            if (l == layer && e == expert)
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>GpuMoeShared.CommitUploads: the finished background uploads enter the cache.</summary>
    private void CommitPoint(bool wait)
    {
        for (int i = 0; i < _pending.Count; i++)
        {
            (int l, int e, int points) = _pending[i];
            _pending[i] = (l, e, points + 1);
        }
        for (int i = 0; i < _pending.Count;)
        {
            (int l, int e, int points) = _pending[i];
            if (!wait && points < _o.UploadLag)
            {
                i++;
                continue;
            }
            _pending.RemoveAt(i);
            Commit(l, e, cold: false);
        }
    }

    private void Commit(int layer, int expert, bool cold)
    {
        if (_parts.Length == 0)
        {
            return;
        }
        (IExpertSlotPolicy p, int key) = Key(layer, expert);
        if (p.Find(key) >= 0)
        {
            return;
        }
        if (cold)
        {
            p.AllocateCold(key);
            return;
        }
        p.BeginBatch();
        p.Allocate(key, SlotUse.Commit);
    }

    /// <summary>Belady's oracle: for each cache batch in trace order, the batch index of each distinct expert's next
    /// use (long.MaxValue: never).</summary>
    private long[][] Futures()
    {
        var batches = _trace.Events.OfType<RouteBatchEvent>()
            .Where(b => b.Has(RouteBatchFlags.Cache)).ToList();
        var keys = new int[batches.Count][];
        var mark = new int[_nExp];
        int stamp = 0;
        for (int i = 0; i < batches.Count; i++)
        {
            RouteBatchEvent b = batches[i];
            stamp++;
            var list = new List<int>();
            foreach (ushort e in b.Ids)
            {
                if (mark[e] != stamp)
                {
                    mark[e] = stamp;
                    list.Add(e);
                }
            }
            list.Sort();
            keys[i] = list.Select(e => b.Layer * _nExp + e).ToArray();
        }
        var next = new Dictionary<int, long>();
        var futures = new long[batches.Count][];
        for (int i = batches.Count - 1; i >= 0; i--)
        {
            futures[i] = new long[keys[i].Length];
            for (int j = 0; j < keys[i].Length; j++)
            {
                futures[i][j] = next.TryGetValue(keys[i][j], out long n) ? n : long.MaxValue;
            }
            foreach (int key in keys[i])
            {
                next[key] = i;
            }
        }
        return futures;
    }

    private void Summarize()
    {
        // Cold phase: the first step from which the hit rate over 8 steps reaches the reply's second-half rate
        // less a point.
        const int window = 8;
        double total = 0;
        int replies = 0;
        foreach (List<(long Hits, long Distinct)> reply in _replies)
        {
            if (reply.Count < 32)
            {
                continue;
            }
            var half = reply.Skip(reply.Count / 2).ToList();
            double steady = (double)half.Sum(x => x.Hits) / Math.Max(1, half.Sum(x => x.Distinct));
            int cold = reply.Count - window;
            for (int s = 0; s + window <= reply.Count; s++)
            {
                var w = reply.Skip(s).Take(window).ToList();
                double rate = (double)w.Sum(x => x.Hits) / Math.Max(1, w.Sum(x => x.Distinct));
                if (rate >= steady - 0.01)
                {
                    cold = s;
                    break;
                }
            }
            total += cold;
            replies++;
        }
        _r.Replies = replies;
        _r.ColdSteps = replies > 0 ? total / replies : 0;
    }
}
