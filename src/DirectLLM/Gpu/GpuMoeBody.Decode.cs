using DirectLLM.Cpu;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Gpu;

// GpuMoeBody: decode over the slot cache (mapped on the GPU, and the bound measurement), the experts the CPU computes,
// and the background uploads with their admission.
internal sealed unsafe partial class GpuMoeBody
{
    /// <summary>Copies the warmer's prediction for this layer (it is cleared when scored).</summary>
    private void KeepPrediction(ReadOnlySpan<int> predicted)
    {
        if (_predicted.Length < predicted.Length)
        {
            _predicted = new int[predicted.Length];
        }
        predicted.CopyTo(_predicted);
        _predictedCount = predicted.Length;
    }

    /// <summary>A decode measurement (<see cref="GpuMoeOptions.DecodeBound"/>): the routed ids read as slots of one
    /// cache page per layer, as if every expert were cached there (wrong experts, the same reads per token). With
    /// <see cref="DecodeBound.Hit"/> the routing is still read back and waited for, without the status check (the
    /// activations of wrong experts diverge).</summary>
    private void RecordDecodeBound(GpuExpertCache cache, int n, GpuBodyOutput output)
    {
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount;
        bool wait = _m.Options.DecodeBound == DecodeBound.Hit;
        bool readback = wait || _m.Options.DecodeBound == DecodeBound.HitNoWait;
        ulong routeFence = readback ? SubmitRouteReadback(n, norm: false, table: null, hidden: false) : 0;
        ExpertPages all = cache.Pages;
        RecordMatVecs(ExpertPages.Single(all.Page(Layer % all.Count), all.SlotStride), _m.Ids, n);
        if (readback)
        {
            _b.Submit("moe experts");
        }
        if (wait)
        {
            _b.WaitSpin(routeFence);
            _m.Stats.Syncs++;
        }
        output.AddExperts(_b.Kernels, _m.Down, _m.Weights, _m.Ids, null, n, c.EmbeddingLength, k);
    }

    /// <summary>Decode (one token, or the few rows of a speculative verify) with the slot cache and CPU misses: the GPU
    /// maps the routed ids to slots itself (moe_map over the slot map) and computes the cached experts while the host
    /// reads the routing back, so the per-layer host round trip overlaps the expert kernels instead of stalling the GPU.
    /// The routing reaches the host through copies, or written by moe_map itself (<see cref="DecodeReadbackPath"/>). The
    /// host then computes the experts the GPU skipped (not cached), adds them through the combine, and queues background
    /// uploads for some of them.</summary>
    private void RunDecodeMapped(int n, ExpertWarmer? warmer)
    {
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount, nExp = c.ExpertCount, nEmbd = c.EmbeddingLength;
        int pairs = n * k;
        GpuKernels kr = _b.Kernels;
        GpuBuffer table = _m.GpuTable!;
        ulong normBytes = (ulong)n * (ulong)nEmbd * 4;
        ExpertStore? store = _m.Store;
        bool lookahead = store?.RouterInput is not null && store.PrefetchActive && Layer + 1 < c.LayerCount;
        bool remember = warmer is not null && Layer + 1 < _m.GpuLayers;
        bool hidden = lookahead || remember;
        ulong routeFence;
        if (_m.Direct is { } direct)
        {
            _directSources = RouteSources(n, norm: true, table, hidden);
            kr.MoeMapReadback(_directSources, _m.SlotMap!, Layer * nExp, nExp, table, direct);
            routeFence = SubmitRoute(direct);
        }
        else
        {
            kr.MoeMap(_m.Ids, _m.SlotMap!, Layer * nExp, nExp, table, pairs);
            routeFence = SubmitRouteReadback(n, norm: true, table, hidden);
        }
        long ts = CpuProfiler.Start();
        RecordMatVecs(_m.Cache!.Pages, table, n);
        CpuProfiler.Stop("moe.record-experts", ts);
        ts = CpuProfiler.Start();
        _b.Submit("moe experts");
        CpuProfiler.Stop("moe.submit-experts", ts);
        warmer?.Start(Layer, _experts, _m.InVram);
        ReadRoute(routeFence, n);
        if (_m.Trace is not null && warmer is not null)
        {
            KeepPrediction(warmer.PredictedFor(Layer));
        }
        warmer?.Score(Layer, _plan.Experts);
        if (remember)
        {
            // Only the misses run on the CPU, so the residual alone predicts the next layer.
            warmer!.Remember(Layer, _readback.Hidden, null);
        }
        uint* gpuTable = _readback.Table;

        // The GPU's table decides what it computed; the LRU only learns the uses (recency).
        ExpertSlotLru lru = _m.Cache.LruFor(Layer, out int slotBase, out int keyBase);
        lru.BeginBatch();
        ReadOnlySpan<int> distinct = _plan.Experts;
        foreach (int e in distinct)
        {
            _slotOf[e] = -1;
            _onCpu[e] = true;
        }
        for (int p = 0; p < pairs; p++)
        {
            if (gpuTable[p] != ExpertPages.Skip)
            {
                _slotOf[_ids[p]] = (int)gpuTable[p];
                _onCpu[_ids[p]] = false;
            }
        }
        int misses = 0;
        foreach (int e in distinct)
        {
            if (_onCpu[e])
            {
                misses++;
            }
            else if (!lru.TryHit(keyBase + e, out int slot) || slotBase + slot != _slotOf[e])
            {
                // The GPU computed this expert from a slot the LRU does not give it: the map and the LRU diverged
                // (a bug). The output is wrong, so fail the forward and reset the cache.
                _m.ResetCache();
                throw new InvalidOperationException(
                    $"blk.{Layer}: expert {e} was computed from slot {_slotOf[e]} but the cache has it in " +
                    $"{(slot < 0 ? "no slot" : (slotBase + slot).ToString())}; the expert cache was reset");
            }
        }
        _m.Stats.Hits += distinct.Length - misses;
        _m.Stats.Misses += misses;
        ExpertAdmission? admission = _m.Admission;
        if (admission is not null)
        {
            foreach (int e in distinct)
            {
                admission.Use(Layer, e, SlotUse.Decode);
            }
        }
        if (lookahead)
        {
            // The next layer's likely experts that are in neither VRAM nor RAM start loading now, behind this
            // layer's own misses.
            store!.Lookahead(Layer, _readback.Hidden, _m.InVram);
        }

        GpuBufferRange? extra = null;
        if (misses > 0)
        {
            // The previous layer's combine, the last reader of Extra, ran before the route fence.
            extra = RunCpuExperts(n, k, nExp, nEmbd, normBytes, misses, scan: false, requestUploads: true, warmer, out _);
        }
        admission?.Advance(Layer, n, SlotUse.Decode);
        if (_m.Trace is { } trace)
        {
            Span<RouteDecision> decisions = Decisions(pairs);
            for (int p = 0; p < pairs; p++)
            {
                decisions[p] = gpuTable[p] != ExpertPages.Skip ? RouteDecision.Hit : RouteDecision.Cpu;
            }
            WriteTrace(trace, n, RouteBatchFlags.Cache | RouteBatchFlags.Mapped, decisions);
        }
        store?.IssuePrefetch();
        AddDownLora(n, table);
        _output!.AddExperts(kr, _m.Down, _m.Weights, table, extra, n, nEmbd, k);
    }

    /// <summary>Computes the routed experts that run on the CPU (<paramref name="count"/> distinct ones, marked in
    /// <c>_isOnCpu</c>) from the read-back norm: builds their plan, acquires them, runs them (then, with
    /// <paramref name="requestUploads"/>, queues the background uploads), stops the <paramref name="warmer"/> and
    /// copies the result <paramref name="o"/> into Extra, whose slice it returns.</summary>
    private GpuBufferRange RunCpuExperts(int n, int k, int nExp, int nEmbd, ulong normBytes, int count, bool scan,
        bool requestUploads, ExpertWarmer? warmer, out float* o)
    {
        _cpuPlan.Build(_ids, n, k, nExp, _isOnCpu);
        AcquireExperts(_cpuPlan.Experts, scan);
        float* x = _readback.Norm;
        o = _m.Cpu.Scratch("moe_extra", (long)n * nEmbd);
        long t1 = CpuProfiler.Start();
        _m.Compute.Run(x, _cpuPlan, _weights, _experts, o, lora: _hostLora);
        CpuProfiler.Stop("moe.cpu-experts", t1);
        if (requestUploads)
        {
            // After the compute, not beside it: the upload's memcpy reads an expert the compute just read (from the
            // CPU caches, not DRAM again) and does not take memory bandwidth from the layer's critical path.
            RequestBackgroundUploads();
        }
        warmer?.Stop();
        Buffer.MemoryCopy(o, _m.Extra.MappedPointer, (long)_m.Extra.Size, (long)normBytes);
        _m.Stats.CpuExperts += count;
        _m.Stats.CpuLayers++;
        return _m.Extra.Slice(0, normBytes);
    }

    /// <summary>Starts background uploads for the misses of this layer (slot -1 in <see cref="_slotOf"/>) with the
    /// largest routing weight, at most <see cref="GpuMoeOptions.CpuPolicyUploadsPerLayer"/>, each only if the
    /// admission (<see cref="GpuMoeShared.Admission"/>) lets it evict its victim; a refused miss costs no upload and
    /// the next one is tried. With the arena the misses are acquired already; each upload holds its expert until the
    /// copy is done.</summary>
    private void RequestBackgroundUploads()
    {
        ExpertUploader uploader = _m.Uploader!;
        int k = _b.Config.ExpertUsedCount;
        int pairs = _plan.Tokens * k;
        if (_m.Options.DecodeUploadsStop > 0 && _m.DecodeSteps > _m.Options.DecodeUploadsStop)
        {
            return; // a measurement: the cache stops changing in decode
        }
        ExpertAdmission? admission = _m.Admission;
        Span<int> refused = stackalloc int[Math.Min(pairs, 256)];
        int refusedCount = 0;
        // Per token: a speculative verify step stands for several decode steps.
        for (int u = 0; u < _m.Options.CpuPolicyUploadsPerLayer * _plan.Tokens; u++)
        {
            int best = -1;
            float bestW = -1;
            for (int p = 0; p < pairs; p++)
            {
                int e = _ids[p];
                if (_slotOf[e] < 0 && _weights[p] > bestW && !uploader.AsyncPending(Layer, e) &&
                    !refused[..refusedCount].Contains(e))
                {
                    best = e;
                    bestW = _weights[p];
                }
            }
            if (best < 0 || !uploader.CanBeginAsync)
            {
                return;
            }
            if (admission is not null && !Admits(admission, best))
            {
                if (refusedCount == refused.Length)
                {
                    return;
                }
                refused[refusedCount++] = best;
                u--; // a refused miss stays on the CPU and uses none of the budget
                continue;
            }
            IDisposable? hold = _experts.Hold(best);
            if (!uploader.TryBeginAsync(Layer, best, _experts.Get(best), hold))
            {
                hold?.Dispose();
                return;
            }
            if (_m.Trace is not null)
            {
                if (_begun.Length == _begunCount)
                {
                    Array.Resize(ref _begun, Math.Max(4, 2 * _begunCount));
                }
                _begun[_begunCount++] = best;
            }
        }
    }

    /// <summary>Whether <paramref name="admission"/> lets the uncached <paramref name="expert"/> of this layer evict the
    /// expert its slot would take now (the LRU victim).</summary>
    private bool Admits(ExpertAdmission admission, int expert)
    {
        GpuExpertCache cache = _m.Cache!;
        int victim = cache.LruFor(Layer, out _, out _).Victim();
        if (victim < 0)
        {
            return admission.Admits(Layer, expert, victim, 0);
        }
        (int layer, int e) = cache.KeyOwner(Layer, victim);
        return admission.Admits(Layer, expert, layer, e);
    }
}
