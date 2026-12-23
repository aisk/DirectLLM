using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

// GpuMoeBody: reading the routing back, the batches planned on the CPU from it, and the routing trace.
internal sealed unsafe partial class GpuMoeBody
{
    /// <summary>Records the copies of this layer's routing into the readback buffer (see <see cref="MoeReadbackLayout"/>):
    /// the routed ids and weights, optionally the normalized input (CPU experts), the GPU slot table and the residual
    /// (lookahead prefetch), then the layer's status word; and submits them. Returns the route fence.</summary>
    private ulong SubmitRouteReadback(int n, bool norm, GpuBuffer? table, bool hidden)
    {
        _m.Copied.RecordCopies(_b.Device, RouteSources(n, norm, table, hidden));
        return SubmitRoute(_m.Copied);
    }

    /// <summary>What a batch of <paramref name="n"/> rows reads back: see <see cref="SubmitRouteReadback"/>.</summary>
    private MoeRouteSources RouteSources(int n, bool norm, GpuBuffer? table, bool hidden)
    {
        ModelConfig c = _b.Config;
        int pairs = n * c.ExpertUsedCount;
        ulong idBytes = (ulong)pairs * 4;
        return new MoeRouteSources(pairs, _m.Ids.Slice(0, idBytes), _m.Weights.Slice(0, idBytes), _m.Status, Layer)
        {
            Norm = norm ? _input.Slice(0, (ulong)n * (ulong)c.EmbeddingLength * 4) : default,
            Table = table?.Slice(0, idBytes) ?? default,
            // One decode token's residual, as wide as the router-input predictor reads it (the hc streams on Qwen4).
            Hidden = hidden ? _b.Hidden.Slice(0, (ulong)_m.RouterInput!.Width * 4) : default,
        };
    }

    /// <summary>Submits the readback recorded into <paramref name="readback"/>, which <see cref="ReadRoute"/> and the
    /// rest of the batch then read. Returns the route fence.</summary>
    private ulong SubmitRoute(MoeReadback readback)
    {
        _readback = readback;
        long ts = CpuProfiler.Start();
        ulong routeFence = _b.Submit("moe route");
        CpuProfiler.Stop("moe.submit-route", ts);
        return routeFence;
    }

    /// <summary>Waits for <paramref name="routeFence"/> (see <see cref="SubmitRoute"/>), checks the layer's
    /// status word, copies the routed ids and weights into <c>_ids</c> / <c>_weights</c> and plans the batch.
    /// Returns the profiler timestamp taken right after the wait.</summary>
    private long ReadRoute(ulong routeFence, int n)
    {
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount, nExp = c.ExpertCount;
        int pairs = n * k;
        long t0 = CpuProfiler.Start();
        _b.WaitSpin(routeFence);
        if (_readback != _m.Copied && !_readback.Arrived())
        {
            ReadAgainThroughCopies();
        }
        CpuProfiler.Stop("gpu.wait-route", t0);
        long waited = CpuProfiler.Start();
        _m.Stats.Syncs++;
        _m.CheckStatus(Layer, 1, _readback);
        if (_ids.Length < pairs)
        {
            _ids = new int[pairs];
            _weights = new float[pairs];
        }
        new ReadOnlySpan<int>(_readback.Ids, pairs).CopyTo(_ids);
        new ReadOnlySpan<float>(_readback.Weights, pairs).CopyTo(_weights);
        _plan.Build(_ids, n, k, nExp);
        return waited;
    }

    /// <summary>The direct readback did not arrive. What did is not used, nor waited for: a late sequence word would say
    /// nothing about the lines between. The sources are still on the device (the experts submitted meanwhile only read
    /// them, and nothing is recorded yet), so this batch reads them through copies, and the session stays with copies.
    /// </summary>
    private void ReadAgainThroughCopies()
    {
        _m.StopDirect(Layer);
        _m.Copied.RecordCopies(_b.Device, _directSources);
        _b.WaitSpin(SubmitRoute(_m.Copied));
    }

    /// <summary>The routing is read back, the batch planned on the CPU (every mode except mapped decode).
    /// <paramref name="mode"/>: the layer's mode, or Cache for a prefill batch over a prefill-only cache.
    /// <paramref name="warmer"/>: the CPU expert warmer in a decode step, else null. <paramref name="decode"/>: a decode
    /// step (one token, or the few rows of a speculative verify), whose misses follow the decode policy.</summary>
    private void RunReadBack(int n, bool gemm, ExpertMode mode, ExpertWarmer? warmer, bool decode,
        Action? afterRoute = null)
    {
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount, nExp = c.ExpertCount, nEmbd = c.EmbeddingLength;
        int pairs = n * k;
        GpuKernels kr = _b.Kernels;

        // Read back the routing (and the normalized input when misses may run on the CPU).
        // A decode step, also a speculative verify batch of a few tokens, takes the decode policy.
        // A speculative verify (a decode batch of a few rows) takes the verify policy over the CPU one.
        ExpertMissPolicy policy = n == 1 || decode ? _m.Options.DecodeMissPolicy : _m.Options.PrefillMissPolicy;
        if (n > 1 && decode && _m.Options.VerifyMissPolicy == ExpertMissPolicy.Upload)
        {
            policy = ExpertMissPolicy.Upload;
        }
        bool needNorm = mode == ExpertMode.Cpu || (mode == ExpertMode.Cache && policy == ExpertMissPolicy.Cpu);
        ulong normBytes = (ulong)n * (ulong)nEmbd * 4;
        // Decode with CPU experts: the idle workers warm the caches with this layer's predicted experts while the
        // GPU runs, and this layer leaves the next one its input for the same.
        if (n != 1 || mode != ExpertMode.Cpu)
        {
            warmer = null;
        }
        bool remember = warmer is not null && Layer + 1 < _m.GpuLayers;
        ulong routeFence = SubmitRouteReadback(n, needNorm, table: null, hidden: remember);
        if (afterRoute is not null)
        {
            long ta = CpuProfiler.Start();
            afterRoute();
            _b.Submit("moe route-ahead");
            _m.Stats.RouteAheads++;
            CpuProfiler.Stop("moe.route-ahead", ta);
        }
        warmer?.Start(Layer, _experts);
        long tp = ReadRoute(routeFence, n);
        if (_m.Trace is not null && warmer is not null)
        {
            KeepPrediction(warmer.PredictedFor(Layer));
        }
        warmer?.Score(Layer, _plan.Experts);

        // Resolve every distinct expert to a slot, or to the CPU.
        int cpuExperts = 0;
        ReadOnlySpan<int> distinct = _plan.Experts;
        if (mode == ExpertMode.Cpu)
        {
            foreach (int e in distinct)
            {
                _onCpu[e] = true;
            }
            cpuExperts = distinct.Length;
        }
        else if (mode == ExpertMode.Resident)
        {
            foreach (int e in distinct)
            {
                _slotOf[e] = e;
                _onCpu[e] = false;
            }
            if (!_mtp)
            {
                _m.Stats.Hits += distinct.Length;
            }
        }
        ExpertPages pagesUsed = mode == ExpertMode.Resident
            ? _residentPages
            : _m.Cache?.Pages ?? default;
        _tilesUsed = 0;
        _pass = 0;
        if (gemm)
        {
            // The order list covers every planned pair.
            _uniformRows = ExpertTiles.UniformRows((double)_plan.PlannedPairs / Math.Max(1, distinct.Length));
            _inputQuantized = false;
            uint* order = (uint*)(_m.Table.MappedPointer + _m.OrderOffset);
            ReadOnlySpan<int> ord = _plan.Order;
            for (int i = 0; i < ord.Length; i++)
            {
                order[i] = (uint)ord[i];
            }
        }
        if (mode == ExpertMode.Cache)
        {
            cpuExperts = ResolveCache(distinct, policy, pagesUsed, gemm && policy == ExpertMissPolicy.Upload);
        }
        // Slot table per pair (Skip for CPU pairs): the matvec path reads it, the combine skips CPU pairs.
        uint* table = (uint*)_m.Table.MappedPointer;
        for (int p = 0; p < pairs; p++)
        {
            int e = _ids[p];
            table[p] = _onCpu[e] ? ExpertPages.Skip : (uint)_slotOf[e];
        }
        bool anyGpu = cpuExperts < distinct.Length;
        if (anyGpu)
        {
            if (gemm)
            {
                RecordPass(pagesUsed);
            }
            else
            {
                RecordMatVecs(pagesUsed, _m.Table, n);
            }
        }

        CpuProfiler.Stop("moe.resolve", tp);
        GpuBufferRange? extra = null;
        if (cpuExperts > 0)
        {
            // The GPU works on the hits while the CPU computes the rest.
            if (anyGpu)
            {
                _b.Submit("moe experts");
            }
            extra = RunCpuExperts(n, k, nExp, nEmbd, normBytes, cpuExperts, scan: n >= _m.Options.ScanMinTokens,
                requestUploads: false, warmer, out float* o);
            if (remember)
            {
                // Every routed expert ran on the CPU: in a pre-norm residual, residual + o is the next layer's input
                // (without a shared expert, exactly).
                warmer!.Remember(Layer, _readback.Hidden, o);
            }
        }
        if (anyGpu)
        {
            AddDownLora(n, _m.Table);
        }
        _output!.AddExperts(kr, _m.Down, _m.Weights, _m.Table, extra, n, nEmbd, k);
        if (_m.Trace is { } trace && !_mtp)
        {
            Span<RouteDecision> decisions = Decisions(pairs);
            for (int p = 0; p < pairs; p++)
            {
                int e = _ids[p];
                decisions[p] = mode switch
                {
                    ExpertMode.Cpu => RouteDecision.CpuLayer,
                    ExpertMode.Resident => RouteDecision.Resident,
                    _ => _onCpu[e] ? RouteDecision.Cpu : _hitNow[e] ? RouteDecision.Hit : RouteDecision.Upload,
                };
            }
            RouteBatchFlags flags = mode != ExpertMode.Cache ? RouteBatchFlags.None
                : RouteBatchFlags.Cache | (_keepPins ? RouteBatchFlags.KeepPins : 0)
                  | (policy == ExpertMissPolicy.Upload ? RouteBatchFlags.UploadPolicy : 0)
                  | (gemm ? RouteBatchFlags.Gemm : 0);
            WriteTrace(trace, n, flags, decisions);
        }
    }

    /// <summary>The per-pair decision buffer of the trace.</summary>
    private Span<RouteDecision> Decisions(int pairs)
    {
        if (_decisions.Length < pairs)
        {
            _decisions = new RouteDecision[pairs];
        }
        return _decisions.AsSpan(0, pairs);
    }

    /// <summary>Writes this batch to the routing trace (the ids and weights read back, the decisions, the uploads it
    /// started and the warmer's prediction).</summary>
    private void WriteTrace(RouteTraceWriter trace, int n, RouteBatchFlags flags, ReadOnlySpan<RouteDecision> decisions)
    {
        int pairs = n * _b.Config.ExpertUsedCount;
        trace.Batch(_phase, Layer, n, _subBatch, flags, _ids.AsSpan(0, pairs), _weights.AsSpan(0, pairs),
            decisions, _begun.AsSpan(0, _begunCount), _predicted.AsSpan(0, _predictedCount));
    }
}
