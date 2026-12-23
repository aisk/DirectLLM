using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

// GpuMoeBody: resolving a batch's experts to cache slots (hits, uploads, passes) and the grouped GEMMs of a pass.
internal sealed unsafe partial class GpuMoeBody
{
    /// <summary>Hits, then misses: upload (policy and free slots permitting) or CPU. Returns the CPU expert count.
    /// With <paramref name="passes"/> (prefill, Upload policy), a cache too small for the layer's experts runs the
    /// layer in passes: when every slot is pinned, the experts resolved so far are recorded, the batch restarts
    /// (unpinning them) and the next misses reuse their slots (the copies are ordered after the GEMMs that read them).
    ///
    /// A later sub-batch of a super-batch keeps the pins of the earlier ones of the layer (their GEMMs are recorded,
    /// the experts stay valid for this one) while the unpinned slots can take every expert of this sub-batch, so the
    /// layer uploads each expert about once per super-batch; otherwise it starts a new batch as a batch of its own
    /// does.</summary>
    private int ResolveCache(ReadOnlySpan<int> distinct, ExpertMissPolicy policy, ExpertPages pages, bool passes)
    {
        GpuExpertCache cache = _m.Cache!;
        ExpertSlotLru lru = cache.LruFor(Layer, out int slotBase, out int keyBase);
        if (!_keepPins || lru.Capacity - lru.Retired - lru.Pinned < distinct.Length)
        {
            lru.BeginBatch();
        }
        int misses = 0;
        bool scan = _plan.Tokens >= _m.Options.ScanMinTokens;
        ExpertAdmission? admission = _m.Admission;
        SlotUse use = _phase != RoutePhase.Prefill ? SlotUse.Decode : scan ? SlotUse.Scan : SlotUse.Prefill;
        foreach (int e in distinct)
        {
            admission?.Use(Layer, e, use);
            _passOf[e] = 0;
            if (lru.TryHit(keyBase + e, out int slot))
            {
                _slotOf[e] = slotBase + slot;
                _onCpu[e] = false;
                _hitNow[e] = true;
            }
            else
            {
                _slotOf[e] = -1;
                _hitNow[e] = false;
                misses++;
            }
        }
        _m.Stats.Hits += distinct.Length - misses;
        _m.Stats.Misses += misses;
        // Cpu policy: every miss runs on the CPU now; up to CpuPolicyUploadsPerLayer of them (the highest routing
        // weight first) are copied into the cache in the background for later tokens (CommitUploads), so the
        // memcpy never blocks the layer.
        int uploads = policy == ExpertMissPolicy.Upload ? int.MaxValue : 0;
        if (policy == ExpertMissPolicy.Cpu && misses > 0)
        {
            // Every miss runs on the CPU: read them all (in parallel) before the background uploads copy some.
            AcquireMisses(distinct, 0, int.MaxValue, scan);
            RequestBackgroundUploads();
        }
        admission?.Advance(Layer, _plan.Tokens, use);
        int cpu = 0;
        // The copy queue takes a pipelined layer's uploads. Every earlier reader of a slot this layer evicts ran
        // before the routing the CPU waited for; only a pass restart below makes slots this layer's own GEMMs read
        // evictable, and it submits them and orders the next copies after them.
        bool copyQueue = passes && _m.Options.CopyQueue;
        if (_upE.Length < distinct.Length)
        {
            _upDst = new GpuBufferRange[_b.Config.ExpertCount];
            _upW = new ExpertWeights[_b.Config.ExpertCount];
            _upE = new int[_b.Config.ExpertCount];
        }
        _assigned = _uploaded = 0;
        // inPass: experts pinned since the last BeginBatch; _pending: those of the current pass not recorded yet.
        int inPass = distinct.Length - misses;
        _pending = inPass;
        if (passes && _m.Options.PrefillPassExperts > 0 && misses > 0 && _pending > 0)
        {
            // The hits' GEMMs run while the CPU fills the staging buffers with the misses.
            FlushPass(pages);
            _pending = 0;
        }
        // A GEMM batch assigns slots to its misses first, as many as fit, and uploads them in one stream, always before
        // the slots of a pass are handed out again and before the experts' arena pins are released. A speculative
        // verify's few misses go one by one, so the GPU copies the first while the CPU fills the next (batching them
        // cost Qwen4-35B-A3B 3% of its speculative decode).
        try
        {
            for (int di = 0; di < distinct.Length; di++)
            {
                int e = distinct[di];
                if (_slotOf[e] >= 0)
                {
                    continue;
                }
                int slot = uploads > 0 ? _m.AllocateSlot(Layer, e, scan) : -1;
                if (slot < 0 && uploads > 0 && passes && inPass > 0)
                {
                    UploadAssigned(pages, passes, copyQueue);
                    RecordPass(pages);
                    _pass++;
                    inPass = 0;
                    _pending = 0;
                    if (copyQueue)
                    {
                        _b.Device.CopyAfter(_b.Submit("moe experts"));
                    }
                    lru.BeginBatch();
                    slot = _m.AllocateSlot(Layer, e, scan);
                }
                if (slot < 0)
                {
                    _onCpu[e] = true;
                    cpu++;
                    continue;
                }
                uploads--;
                try
                {
                    if (_experts.NeedsAcquire && !_held[e])
                    {
                        // Uploads read from the arena in windows: the next misses are read together (merged, in flight).
                        UploadAssigned(pages, passes, copyQueue);
                        ReleaseExperts();
                        AcquireMisses(distinct, di, UploadWindow, scan);
                    }
                    _upDst[_assigned] = cache.SlotRange(slot);
                    _upW[_assigned] = _experts.Get(e);
                }
                catch
                {
                    _m.InvalidateSlot(Layer, e); // it has a slot, but is not among the assigned ones yet
                    throw;
                }
                _upE[_assigned++] = e;
                _slotOf[e] = slot;
                _onCpu[e] = false;
                _passOf[e] = NotUploaded;
                inPass++;
                if (!passes)
                {
                    UploadAssigned(pages, passes, copyQueue);
                }
            }
            UploadAssigned(pages, passes, copyQueue);
        }
        catch
        {
            for (int i = _uploaded; i < _assigned; i++)
            {
                _m.InvalidateSlot(Layer, _upE[i]); // the slot holds no valid copy of the expert
            }
            throw;
        }
        if (policy == ExpertMissPolicy.Upload)
        {
            ReleaseExperts(); // the uploads copied them into staging already
        }
        if (cpu > 0 && policy == ExpertMissPolicy.Upload)
        {
            // Out of unpinned slots (a tiny cache): these misses need the normalized input on the CPU.
            ModelConfig c = _b.Config;
            ulong normBytes = (ulong)_plan.Tokens * (ulong)c.EmbeddingLength * 4;
            ulong nOff = (ulong)_m.MaxPairs * 8;
            _b.Device.Copy(_m.Readback.Slice(nOff, normBytes), _input.Slice(0, normBytes));
            _b.Device.Wait(_b.Submit("moe norm"));
        }
        return cpu;
    }

    // The misses that have a slot but no copy yet: _uploaded .. _assigned-1 of _upE, _upDst and _upW. _pending: the
    // experts of the current pass whose GEMMs are not recorded.
    private int _assigned, _uploaded, _pending;
    private ExpertPages _uploadPages;
    private bool _uploadPasses;
    private Action<int>? _onUploaded;

    /// <summary>_passOf of an expert whose copy is not recorded: no pass may read its slot.</summary>
    private const int NotUploaded = -1;

    /// <summary>Uploads the misses that were assigned a slot, in order. With <paramref name="passes"/> they go in one
    /// stream, and the GEMMs of every <see cref="GpuMoeOptions.PrefillPassExperts"/> experts are recorded and submitted
    /// as soon as their copies are, so the GPU computes while the CPU copies the next ones.</summary>
    private void UploadAssigned(ExpertPages pages, bool passes, bool copyQueue)
    {
        if (_assigned == 0)
        {
            return;
        }
        (_uploadPages, _uploadPasses) = (pages, passes);
        if (passes)
        {
            _m.Uploader!.UploadLayer(_upDst, _upW, _assigned, copyQueue, _onUploaded ??= OnUploaded,
                _m.Options.UploadThreads);
        }
        else
        {
            _m.Uploader!.Upload(_upDst, _upW, _assigned);
            OnUploaded(0); // one at a time
        }
        _assigned = _uploaded = 0;
    }

    /// <summary>The copy of assigned miss <paramref name="i"/> is recorded: it joins the current pass.</summary>
    private void OnUploaded(int i)
    {
        _uploaded = i + 1;
        _passOf[_upE[i]] = _pass;
        _m.Stats.UploadedBytes += _upW[i].Bytes;
        int group = _m.Options.PrefillPassExperts;
        if (_uploadPasses && group > 0 && ++_pending >= group)
        {
            FlushPass(_uploadPages);
            _pending = 0;
        }
    }

    /// <summary>Acquires up to <paramref name="max"/> misses (slot -1) of <paramref name="distinct"/> from index
    /// <paramref name="from"/> on.</summary>
    private void AcquireMisses(ReadOnlySpan<int> distinct, int from, int max, bool scan)
    {
        if (!_experts.NeedsAcquire)
        {
            return;
        }
        Span<int> list = stackalloc int[Math.Min(distinct.Length - from, Math.Min(max, 256))];
        int count = 0;
        for (int i = from; i < distinct.Length && count < list.Length; i++)
        {
            if (_slotOf[distinct[i]] < 0 && !_held[distinct[i]])
            {
                list[count++] = distinct[i];
            }
        }
        AcquireExperts(list[..count], scan);
    }

    /// <summary>Records the current pass's GEMMs, submits them and starts the next pass, keeping the experts pinned:
    /// the GPU computes the experts resolved so far while the CPU uploads the next ones. Each pair's rows are
    /// computed by the same kernels as in one pass, so the result is the same.</summary>
    private void FlushPass(ExpertPages pages)
    {
        RecordPass(pages);
        _pass++;
        _b.Submit("moe experts");
    }

    /// <summary>Cuts the pairs of the current pass's GPU experts into tiles (<see cref="ExpertTiles.Cut"/>, appended to
    /// the tile table) and records the grouped GEMMs for them.</summary>
    private void RecordPass(ExpertPages pages)
    {
        ReadOnlySpan<int> distinct = _plan.Experts;
        int experts = 0;
        for (int i = 0; i < distinct.Length; i++)
        {
            int e = distinct[i];
            if (!_onCpu[e] && _slotOf[e] >= 0 && _passOf[e] == _pass)
            {
                (int start, int count) = _plan.PairsOf(i);
                _passPairs[experts++] = new ExpertPairs(_slotOf[e], start, count);
            }
        }
        var table = new Span<uint>((uint*)(_m.Table.MappedPointer + _m.TilesOffset), _m.MaxTiles * ExpertTiles.TileUints);
        int runs = ExpertTiles.Cut(_b.Kernels.Paths.ExpertTiles, _uniformRows, _passPairs.AsSpan(0, experts), table,
            ref _tilesUsed, _runs);
        if (runs > 0)
        {
            RecordGemms(pages, _runs.AsSpan(0, runs));
        }
    }

    /// <summary>Records the grouped GEMMs of a pass's tile <paramref name="runs"/> (their columns and stages are set
    /// here, per weight type): gate and up, SwiGLU of the pass's pairs, down. On the int8 path the batch's input is
    /// quantized once for all its passes, and the SwiGLU writes the down projection's int8 input itself.</summary>
    private void RecordGemms(ExpertPages pages, Span<ExpertTileRun> runs)
    {
        ModelConfig c = _b.Config;
        GpuKernels kr = _b.Kernels;
        int n = _plan.Tokens, k = c.ExpertUsedCount, nEmbd = c.EmbeddingLength, nff = c.ExpertFeedForwardLength;
        int pairs = n * k;
        GgmlType gate = _layout.GateType, up = _layout.UpType, down = _layout.DownType;
        bool fused = _layout.FusedGateUp;
        (GpuBufferRange gateOut, GpuBufferRange upOut) = GateUpRanges(pairs);
        GpuBufferRange tiles = _m.Table.Slice(_m.TilesOffset, _m.Table.Size - _m.TilesOffset);
        ulong order = _m.OrderOffset - _m.TilesOffset;
        ExpertTilePath path = kr.Paths.ExpertTiles;
        ReadOnlySpan<ExpertTileRun> Shaped(Span<ExpertTileRun> r, GgmlType type)
        {
            foreach (ref ExpertTileRun run in r)
            {
                (int bn, int nb) = ExpertTiles.Shape(path, type, run.Bm);
                run = run with { Bn = bn, Nb = nb };
            }
            return r;
        }

        // The input's copy sits at the start of the quantization scratch, the activations' behind it.
        GpuKernels.QuantizedRows? input = null, act = null;
        if (kr.Int8Experts(gate, nEmbd) && (fused || kr.Int8Experts(up, nEmbd) &&
                GpuKernels.ActivationBlock(up) == GpuKernels.ActivationBlock(gate)))
        {
            input = kr.QuantizedPlace(n, nEmbd, gate, 0);
        }
        // An adapter on the down projection reads the fp32 activations.
        if (kr.Int8Experts(down, nff) && GpuKernels.SwigluTilesCover(nff, down) && _lora is not { Down.Length: > 0 })
        {
            act = kr.QuantizedPlace(pairs, nff, down, input?.Xq.Length ?? 0);
            if (act is null && input is not null)
            {
                // No room for both: the activations alone. The gate GEMM of each pass then quantizes the input itself, to
                // the same place, before the SwiGLU writes there.
                input = null;
                act = kr.QuantizedPlace(pairs, nff, down, 0);
            }
        }
        if (act is null)
        {
            input = null; // the down GEMM quantizes the activations itself, over the input's copy
        }
        if (input is { } q && !_inputQuantized)
        {
            kr.Quantize(_input, n, nEmbd, q);
            _inputQuantized = true;
        }
        kr.GemmExpert(gate, pages, 0, nEmbd, fused ? 2 * nff : nff, _input, n, k, tiles, order, _plan.PlannedPairs,
            Shaped(runs, gate), pairs, gateOut, input);
        if (!fused)
        {
            kr.GemmExpert(up, pages, _layout.UpOffset, nEmbd, nff, _input, n, k, tiles, order, _plan.PlannedPairs,
                Shaped(runs, up), pairs, upOut, input);
        }
        if (act is not null || GpuKernels.SwigluTilesCover(nff, null))
        {
            kr.MoeSwigluTiles(_m.GateUp, _m.Act, act, pairs, nff, tiles, order, runs, split: !fused, lora: LoraTerms);
        }
        else
        {
            kr.MoeSwiglu(_m.GateUp, _m.Act, pairs, nff, split: !fused, lora: LoraTerms);
        }
        kr.GemmExpert(down, pages, _layout.DownOffset, nff, nEmbd, _m.Act, pairs, 1, tiles, order, _plan.PlannedPairs,
            Shaped(runs, down), pairs, _m.Down, act);
    }
}
