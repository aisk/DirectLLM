namespace DirectLLM.Model;

/// <summary>The forward driver: embedding, then per layer an attention block and an FFN (or MoE) block, then the head.
/// Each block is an <see cref="IBlockExecutor"/> that may live on any device; the hidden state between blocks is fp32
/// host memory. A planner can hand this class any mix of per-layer executors.</summary>
internal sealed class Transformer : IDisposable
{
    private readonly HiddenState _hidden;
    private readonly IDisposable[] _owned;

    public ModelConfig Config { get; }
    public IEmbedding Embedding { get; }
    public IReadOnlyList<IAttentionBlock> Attention { get; }
    public IReadOnlyList<IBlockExecutor> Ffn { get; }
    public IOutputHead Head { get; }

    /// <summary>The multi-token-prediction draft head over the MTP layer after the trunk, when the build loaded it
    /// (speculative decoding, see <see cref="Runtime.SpeculativeOptions"/>); disposed with the model.</summary>
    public IMtpHead? Mtp { get; init; }

    /// <summary>Largest number of tokens per batch; longer inputs are split into batches.</summary>
    public int MaxBatch { get; }

    public Transformer(ModelConfig config, IEmbedding embedding, IReadOnlyList<IAttentionBlock> attention,
        IReadOnlyList<IBlockExecutor> ffn, IOutputHead head, int maxBatch, params IDisposable[] owned)
    {
        if (attention.Count != config.LayerCount || ffn.Count != config.LayerCount)
        {
            throw new ArgumentException("One attention and one FFN executor per layer are required");
        }
        for (int i = 0; i < config.LayerCount; i++)
        {
            if (attention[i].Layer != i || ffn[i].Layer != i)
            {
                throw new ArgumentException($"Executor for layer {i} reports a different layer");
            }
        }
        Config = config;
        Embedding = embedding;
        Attention = attention;
        Ffn = ffn;
        Head = head;
        MaxBatch = Math.Max(1, maxBatch);
        _hidden = new HiddenState(MaxBatch, config.HiddenWidth);
        _owned = owned;
        _cpuPool = owned.OfType<Cpu.CpuBackend>().FirstOrDefault()?.Pool;
    }

    // The CPU backend's workers: a forward pass binds its thread to the core they leave free (CpuThreadPool.PinCaller).
    private readonly Cpu.CpuThreadPool? _cpuPool;

    /// <summary>Debug hook: called with llama.cpp-style names ("ffn_inp-N" after attention, "l_out-N" after the FFN)
    /// and the hidden state of the current batch.</summary>
    public Action<string, HiddenState>? Trace { get; set; }

    /// <summary>Counters of the routed-expert machinery when MoE layers run on a device with an expert cache.</summary>
    public ExpertStats? ExpertStats { get; set; }

    /// <summary>Watches the memory signals and shrinks elastic memory (the VRAM expert cache) at step boundaries;
    /// owned by the model (in <see cref="Owned"/>).</summary>
    public Runtime.Memory.MemoryGovernor? Memory { get; init; }

    /// <summary>What the GPU build's plan probed (null on the CPU): the layer rebuild plans against it with the memory
    /// figures of a later sample.</summary>
    internal Runtime.HardwareInfo? Hardware { get; init; }

    /// <summary>A KV cache of <paramref name="capacity"/> positions. When its VRAM cannot be allocated, expert-cache
    /// pages are released (<see cref="Runtime.Memory.MemoryGovernor.Release"/>) one at a time and the allocation is
    /// retried: a cached copy of file data gives way to session state. Without <paramref name="reclaim"/> the first
    /// failure is the caller's (who freed what the cache needs before).</summary>
    public KvCache CreateKvCache(int capacity, bool reclaim = true)
    {
        while (true)
        {
            try
            {
                return new KvCache(Attention, capacity) { Reclaim = KvReclaim };
            }
            catch (Gpu.OutOfVideoMemoryException e) when (reclaim &&
                (KvReclaim?.Reclaim(1, $"a new KV cache: {e.Message}") ?? Memory?.Release(1, $"a new KV cache: {e.Message}")) > 0)
            {
            }
        }
    }

    /// <summary>Whether the plan set VRAM aside, used by nothing else, for this many more bytes of KV: a new session then
    /// takes its whole cache at once (<see cref="KvCache.HoldCapacity"/>). Null: the caches grow as the context fills (an expert
    /// cache uses the room meanwhile, there is VRAM to spare, or no GPU).</summary>
    public Func<ulong, bool>? KvPlanned { get; set; }

    /// <summary>Where the sessions' KV caches borrow VRAM from as they grow (the expert cache, through
    /// <see cref="Memory"/>), and give it back to; null: a growth that does not fit fails
    /// (<see cref="KvCache.Reserve"/>).</summary>
    public IKvReclaim? KvReclaim { get; init; }

    /// <summary>Owned shared state (backends), e.g. for device-loss handling.</summary>
    internal IReadOnlyList<IDisposable> Owned => _owned;

    /// <summary>Submits the recorded work of every device and waits for it, so session state can be read back or
    /// uploaded (<see cref="KvCache.Save"/>, <see cref="KvCache.Restore"/>).</summary>
    internal void FlushDevices()
    {
        foreach (Gpu.GpuBackend gpu in _owned.OfType<Gpu.GpuBackend>())
        {
            gpu.Device.Flush("session state");
        }
    }

    /// <summary>Runs <paramref name="tokens"/> at positions [kv.Length, kv.Length + n) and appends them to the cache.
    /// Returns logits of the last token [vocab], or of every token [n x vocab] when <paramref name="allLogits"/>.
    /// If it throws (or is cancelled) part-way, the batches completed so far stay in the cache (kv.Length counts
    /// them) and no recorded device work is left behind. <paramref name="sink"/> receives the final hidden state of
    /// each batch (<see cref="IHiddenSink"/>).</summary>
    public float[] Forward(ReadOnlySpan<int> tokens, KvCache kv, bool allLogits = false, CancellationToken ct = default,
        IHiddenSink? sink = null)
    {
        CheckInput(tokens, kv);
        float[] logits = new float[(allLogits ? tokens.Length : 1) * (long)Config.VocabSize];
        ForwardInto(tokens, kv, logits, allLogits, ct, sink: sink);
        return logits;
    }

    /// <summary><see cref="Forward"/> into a caller-owned buffer of at least [vocab] floats ([n x vocab] with
    /// <paramref name="allLogits"/>), so decoding does not allocate a logits array per token.
    ///
    /// <paramref name="decode"/> marks a generation step: recurrent layers take no checkpoint after it (prompt batches
    /// always do, whatever their size), and cancellation is only checked before it starts, so a cancelled generation
    /// keeps every token it evaluated (a step stopped part-way would roll the recurrent state back to the last
    /// checkpoint, the end of the prompt). Prompt batches are also cancelled between layers.
    ///
    /// <paramref name="sink"/>, when given, receives each batch's hidden state after the last layer and before the
    /// head (a multi-token-prediction draft head's input); without one nothing is copied.</summary>
    public void ForwardInto(ReadOnlySpan<int> tokens, KvCache kv, Span<float> logits, bool allLogits = false,
        CancellationToken ct = default, bool decode = false, IHiddenSink? sink = null)
        => ForwardInto(tokens, kv, logits, allLogits, ct, decode, sink, null, 0);

    /// <summary><see cref="ForwardInto(ReadOnlySpan{int}, KvCache, Span{float}, bool, CancellationToken, bool, IHiddenSink?)"/>
    /// for tokens [<paramref name="mediaIndex"/>, mediaIndex + n) of a sequence with images: the rows of image
    /// placeholder tokens take the encoder's embeddings (in every stream of Qwen4's residual) instead of the token
    /// embedding, and the cache stages M-RoPE positions for them (<see cref="KvCache.StagePositions"/>).</summary>
    public void ForwardInto(ReadOnlySpan<int> tokens, KvCache kv, Span<float> logits, bool allLogits,
        CancellationToken ct, bool decode, IHiddenSink? sink, PromptMedia? media, int mediaIndex)
    {
        CheckInput(tokens, kv);
        sink?.Reserve(kv.Length + tokens.Length);
        int vocab = Config.VocabSize;
        if (logits.Length < (allLogits ? tokens.Length : 1) * (long)vocab)
        {
            throw new ArgumentException("Logits buffer too small", nameof(logits));
        }
        int done = 0, maxBatch = Math.Min(MaxBatch, kv.MaxBatch);
        using Cpu.CpuThreadPool.CallerPin pin = _cpuPool?.PinCaller() ?? default;
        try
        {
            while (done < tokens.Length)
            {
                ct.ThrowIfCancellationRequested();
                int left = tokens.Length - done;
                int subBatches = SubBatchesFor(left, kv, decode, media);
                int n = subBatches > 1 ? Math.Min(left, subBatches * MaxBatch) : Math.Min(maxBatch, left);
                ReadOnlySpan<int> step = tokens.Slice(done, n);
                int next = Math.Min(MaxBatch, left - n);
                if (_nextTokens.Length < next)
                {
                    _nextTokens = new int[MaxBatch];
                }
                tokens.Slice(done + n, next).CopyTo(_nextTokens);
                ReadOnlyMemory<int> nextTokens = _nextTokens.AsMemory(0, next);
                HiddenState last = subBatches > 1
                    ? RunSuperBatch(step, kv, ct, subBatches, nextTokens, sink)
                    : RunBatch(step, kv, ct, decode, nextTokens, sink, media, mediaIndex + done);

                // The head: every row of every batch, or the last row of the call.
                if (allLogits)
                {
                    for (int s = 0; s < subBatches; s++)
                    {
                        HiddenState h = subBatches > 1 ? _sub[s] : last;
                        int[] rows = Enumerable.Range(0, h.NTokens).ToArray();
                        Head.Logits(h, rows, logits.Slice((int)((long)(done + s * MaxBatch) * vocab), h.NTokens * vocab));
                    }
                }
                else if (done + n == tokens.Length)
                {
                    Head.Logits(last, [last.NTokens - 1], logits.Slice(0, vocab));
                }
                foreach (IDisposable d in _owned)
                {
                    if (d is IForwardParticipant p)
                    {
                        p.CompleteBatch();
                    }
                }
                // Only now is the step complete (its KV written and its logits produced).
                kv.Advance(n);
                done += n;
                if (done < tokens.Length)
                {
                    // Between two steps of a long prompt every participant completed its step, as between calls:
                    // the governor reacts within a prefill instead of after it.
                    Memory?.OnStepBoundary();
                }
            }
        }
        catch
        {
            foreach (IDisposable d in _owned)
            {
                if (d is IForwardParticipant p)
                {
                    p.AbortForward();
                }
            }
            throw;
        }
    }

    /// <summary>One batch of at most <see cref="MaxBatch"/> tokens through every layer (batch-major): embedding,
    /// the layers, the sink. Returns the hidden state for the head.</summary>
    private HiddenState RunBatch(ReadOnlySpan<int> batch, KvCache kv, CancellationToken ct, bool decode,
        ReadOnlyMemory<int> nextTokens, IHiddenSink? sink, PromptMedia? media, int mediaIndex)
    {
        int n = batch.Length;
        Embedding.Lookup(batch, _hidden);
        if (media is not null)
        {
            InsertMedia(media, mediaIndex, n);
        }
        Trace?.Invoke("embd", _hidden);
        var ctx = new BlockContext(kv.Length, kv, ct, decode)
        {
            Tokens = kv.Stage(batch),
            Positions = kv.StagePositions(n, media, mediaIndex),
            NextTokens = nextTokens,
        };
        for (int layer = 0; layer < Config.LayerCount; layer++)
        {
            if (!decode)
            {
                ct.ThrowIfCancellationRequested();
            }
            Attention[layer].Run(_hidden, ctx);
            Trace?.Invoke($"ffn_inp-{layer}", _hidden);
            Ffn[layer].Run(_hidden, ctx);
            Trace?.Invoke($"l_out-{layer}", _hidden);
        }
        sink?.Accept(_hidden, ctx.Pos0);
        return _hidden;
    }

    // ------------------------------------------------------------------ super-batches

    /// <summary>Tokens a long prompt runs layer by layer (layer-major) instead of batch by batch: up to this many,
    /// in batches of <see cref="MaxBatch"/> (sub-batches), each layer runs every sub-batch before the next layer runs
    /// any. Kernels and scratch stay at one batch; what changes is that a MoE layer sees the sub-batches one after the
    /// other and keeps their experts in the cache between them, so a long prompt uploads each expert about once per
    /// super-batch instead of once per batch (docs/design.md, Super-batches). 0 (or less than two batches): off.
    /// Set by the GPU build when every layer is on the GPU (<see cref="Runtime.DebugOptions.SuperBatchTokens"/>); a step of
    /// it is the unit that commits (<see cref="KvCache.Advance"/>) or rolls back.</summary>
    public int SuperBatchTokens { get; set; }

    // The hidden states of a super-batch's sub-batches: [0] is _hidden (slot 0), the others are created on first use.
    private HiddenState[] _sub = [];

    /// <summary>Sub-batches the next step of a call with <paramref name="left"/> tokens to go runs layer by layer
    /// (1: one batch, batch-major). Decode steps, caches and prompts with images (the GPU's M-RoPE table is kept per
    /// batch) and calls that fit one batch run batch-major, as does everything when a device cannot hold the
    /// sub-batches' hidden states or the cache their rows (<see cref="KvCache.MaxBatch"/>).</summary>
    private int SubBatchesFor(int left, KvCache kv, bool decode, PromptMedia? media)
    {
        int count = Math.Min(SuperBatchTokens / MaxBatch, (left + MaxBatch - 1) / MaxBatch);
        if (decode || media is not null || kv.HasMedia || count < 2 || (long)count * MaxBatch > kv.MaxBatch)
        {
            return 1;
        }
        return ReserveSubBatches(count) ? count : 1;
    }

    /// <summary>Makes room for <paramref name="count"/> sub-batches: their host hidden states and the devices' copies
    /// (<see cref="ISuperBatchDevice"/>). When the VRAM is not there, expert-cache pages are released for it once
    /// (<see cref="KvReclaim"/>); if it still fails super-batches are turned off for this model (batch-major is the
    /// fallback, never an error).</summary>
    private bool ReserveSubBatches(int count)
    {
        if (_sub.Length < count)
        {
            var grown = new HiddenState[count];
            _sub.CopyTo(grown, 0);
            grown[0] = _hidden;
            for (int s = Math.Max(1, _sub.Length); s < count; s++)
            {
                grown[s] = new HiddenState(MaxBatch, Config.HiddenWidth, slot: s);
            }
            _sub = grown;
        }
        foreach (ISuperBatchDevice d in _owned.OfType<ISuperBatchDevice>())
        {
            try
            {
                try
                {
                    d.ReserveHiddenSlots(count);
                }
                catch (Gpu.OutOfVideoMemoryException e) when (
                    (KvReclaim?.Reclaim(d.HiddenSlotBytes(count), $"super-batch hidden states: {e.Message}") ?? 0) > 0)
                {
                    d.ReserveHiddenSlots(count);
                }
            }
            catch (Gpu.OutOfVideoMemoryException)
            {
                SuperBatchTokens = 0;
                return false;
            }
        }
        return true;
    }

    /// <summary>One super-batch (layer-major): <paramref name="tokens"/> in <paramref name="count"/> sub-batches of
    /// <see cref="MaxBatch"/> (the last may be shorter), staged in the cache at once; each layer runs its attention
    /// and FFN block on sub-batch 0, 1, ... in turn (the layer's KV and recurrent state advance sub-batch by
    /// sub-batch, each recurrent layer checkpointing at every sub-batch end while keeping the super-batch's start),
    /// then the next layer. Cancellation is checked before every layer of every sub-batch. Returns the last
    /// sub-batch's hidden state; the sink gets every sub-batch.</summary>
    private HiddenState RunSuperBatch(ReadOnlySpan<int> tokens, KvCache kv, CancellationToken ct, int count,
        ReadOnlyMemory<int> nextTokens, IHiddenSink? sink)
    {
        int pos0 = kv.Length;
        ReadOnlyMemory<int> staged = kv.Stage(tokens);
        if (_contexts.Length < count)
        {
            _contexts = new BlockContext[count];
        }
        for (int s = 0; s < count; s++)
        {
            int start = s * MaxBatch, n = Math.Min(MaxBatch, tokens.Length - start);
            Embedding.Lookup(tokens.Slice(start, n), _sub[s]);
            Trace?.Invoke("embd", _sub[s]);
            int after = Math.Min(MaxBatch, tokens.Length - start - n);
            _contexts[s] = new BlockContext(pos0 + start, kv, ct)
            {
                Tokens = staged.Slice(start, n),
                NextTokens = s + 1 < count ? staged.Slice(start + n, after) : nextTokens,
                SubBatch = s,
                SubBatches = count,
                KeepCheckpoint = pos0,
            };
        }
        if (_mixed.Length < count)
        {
            _mixed = new bool[count];
        }
        _aheadCount = count;
        try
        {
            for (int layer = 0; layer < Config.LayerCount; layer++)
            {
                Array.Clear(_mixed, 0, count);
                _aheadLayer = layer;
                for (int s = 0; s < count; s++)
                {
                    ct.ThrowIfCancellationRequested();
                    HiddenState h = _sub[s];
                    if (!_mixed[s])
                    {
                        Attention[layer].Run(h, _contexts[s]);
                    }
                    Trace?.Invoke($"ffn_inp-{layer}", h);
                    // The first sub-batch's FFN may record the later sub-batches' token mixers while it waits for
                    // its routing (route-ahead): they read only this layer's input and KV, not its FFN output.
                    Ffn[layer].Run(h, s == 0 && RouteAhead ? _contexts[s] with { Ahead = _ahead ??= RunAhead } : _contexts[s]);
                    Trace?.Invoke($"l_out-{layer}", h);
                }
            }
            if (sink is not null)
            {
                for (int s = 0; s < count; s++)
                {
                    sink.Accept(_sub[s], _contexts[s].Pos0);
                }
            }
        }
        finally
        {
            Array.Clear(_contexts); // they reference the session's cache
        }
        return _sub[count - 1];
    }

    private BlockContext[] _contexts = [];

    // Route-ahead (BlockContext.Ahead): the layer and sub-batches of the running super-batch, which of its sub-batches'
    // token mixers ran, and the cached delegate.
    private bool[] _mixed = [];
    private int _aheadLayer, _aheadCount;
    private Action? _ahead;

    /// <summary>Whether a super-batch's first FFN of a layer may record the layer's other token mixers while it waits
    /// for its routing (<see cref="BlockContext.Ahead"/>; on by default, the route-ahead debug key).</summary>
    public bool RouteAhead { get; set; } = true;

    /// <summary>Runs the token mixers of the current layer's sub-batches 1 and up that have not run.</summary>
    private void RunAhead()
    {
        for (int s = 1; s < _aheadCount; s++)
        {
            if (!_mixed[s])
            {
                Attention[_aheadLayer].Run(_sub[s], _contexts[s]);
                _mixed[s] = true;
            }
        }
    }

    /// <summary>Overwrites the embedding rows of the batch's image tokens (sequence indexes [index, index + n)) with
    /// the encoder's output, copied into every residual stream.</summary>
    private void InsertMedia(PromptMedia media, int index, int n)
    {
        int nEmbd = Config.EmbeddingLength, width = Config.HiddenWidth;
        Span<float> hidden = _hidden.Span;
        for (int i = 0; i < n; i++)
        {
            MediaSpan? span = media.At(index + i);
            if (span is null)
            {
                continue;
            }
            float[] rows = span.Embeddings;
            if (rows.Length != (long)span.Count * nEmbd)
            {
                throw new InvalidOperationException(
                    $"Image embeddings have {rows.Length} floats, expected {span.Count} x n_embd {nEmbd}");
            }
            ReadOnlySpan<float> row = rows.AsSpan((index + i - span.Start) * nEmbd, nEmbd);
            for (int s = 0; s < width; s += nEmbd)
            {
                row.CopyTo(hidden.Slice(i * width + s, nEmbd));
            }
        }
    }

    private int[] _nextTokens = [];

    private void CheckInput(ReadOnlySpan<int> tokens, KvCache kv)
    {
        if (tokens.Length == 0)
        {
            throw new ArgumentException("No tokens", nameof(tokens));
        }
        if (kv.Length + tokens.Length > kv.Capacity)
        {
            throw new Runtime.ContextOverflowException($"Context overflow: {kv.Length} + {tokens.Length} > {kv.Capacity}");
        }
        // The whole call at once, before anything of it is recorded: a growth that finds no VRAM fails here.
        kv.Reserve(kv.Length + tokens.Length);
    }

    /// <summary>Disposes every block, the head and the owned resources, each even if an earlier one throws (an
    /// expert store left behind would keep GiBs of arena, its reader threads and a file handle); the first exception
    /// is rethrown at the end.</summary>
    public void Dispose()
    {
        Exception? first = null;

        void Run(IDisposable d)
        {
            try
            {
                d.Dispose();
            }
            catch (Exception e)
            {
                first ??= e;
            }
        }

        foreach (IAttentionBlock a in Attention)
        {
            Run(a);
        }
        foreach (IBlockExecutor f in Ffn)
        {
            Run(f);
        }
        Run(Head);
        if (Mtp is not null)
        {
            Run(Mtp);
        }
        foreach (IDisposable d in _owned)
        {
            Run(d);
        }
        if (first is not null)
        {
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(first);
        }
    }
}
