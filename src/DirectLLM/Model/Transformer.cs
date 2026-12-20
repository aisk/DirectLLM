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

    /// <summary>Largest number of tokens per forward step; longer inputs are split into chunks.</summary>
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
    }

    /// <summary>Debug hook: called with llama.cpp-style names ("ffn_inp-N" after attention, "l_out-N" after the FFN)
    /// and the hidden state of the current chunk.</summary>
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
    /// retried: a cached copy of file data gives way to session state.</summary>
    public KvCache CreateKvCache(int capacity)
    {
        while (true)
        {
            try
            {
                return new KvCache(Attention, capacity) { Reclaim = KvReclaim };
            }
            catch (Gpu.OutOfVideoMemoryException e) when (
                (KvReclaim?.Reclaim(1, $"a new KV cache: {e.Message}") ?? Memory?.Release(1, $"a new KV cache: {e.Message}")) > 0)
            {
            }
        }
    }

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
    /// If it throws (or is cancelled) part-way, the chunks completed so far stay in the cache (kv.Length counts
    /// them) and no recorded device work is left behind. <paramref name="sink"/> receives the final hidden state of
    /// each chunk (<see cref="IHiddenSink"/>).</summary>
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
    /// <paramref name="decode"/> marks a generation step: recurrent layers take no checkpoint after it (prompt chunks
    /// always do, whatever their size), and cancellation is only checked before it starts, so a cancelled generation
    /// keeps every token it evaluated (a step stopped part-way would roll the recurrent state back to the last
    /// checkpoint, the end of the prompt). Prompt chunks are also cancelled between layers.
    ///
    /// <paramref name="sink"/>, when given, receives each chunk's hidden state after the last layer and before the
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
        int done = 0;
        Memory?.ForwardStarted();
        try
        {
            while (done < tokens.Length)
            {
                ct.ThrowIfCancellationRequested();
                int n = Math.Min(MaxBatch, tokens.Length - done);
                ReadOnlySpan<int> chunk = tokens.Slice(done, n);
                Embedding.Lookup(chunk, _hidden);
                if (media is not null)
                {
                    InsertMedia(media, mediaIndex + done, n);
                }
                Trace?.Invoke("embd", _hidden);
                int next = Math.Min(MaxBatch, tokens.Length - done - n);
                if (_nextTokens.Length < next)
                {
                    _nextTokens = new int[MaxBatch];
                }
                tokens.Slice(done + n, next).CopyTo(_nextTokens);
                var ctx = new BlockContext(kv.Length, kv, ct, decode)
                {
                    Tokens = kv.Stage(chunk),
                    Positions = kv.StagePositions(n, media, mediaIndex + done),
                    NextTokens = _nextTokens.AsMemory(0, next),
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
                bool last = done + n == tokens.Length;
                if (allLogits)
                {
                    int[] rows = Enumerable.Range(0, n).ToArray();
                    Head.Logits(_hidden, rows, logits.Slice((int)((long)done * vocab), n * vocab));
                }
                else if (last)
                {
                    Head.Logits(_hidden, [n - 1], logits.Slice(0, vocab));
                }
                foreach (IDisposable d in _owned)
                {
                    if (d is IForwardParticipant p)
                    {
                        p.CompleteChunk();
                    }
                }
                // Only now is the chunk complete (its KV written and its logits produced).
                kv.Advance(n);
                done += n;
                if (done < tokens.Length)
                {
                    // Between two chunks of a long prompt every participant completed its chunk, as between steps:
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
        finally
        {
            Memory?.ForwardEnded();
        }
    }

    /// <summary>Overwrites the embedding rows of the chunk's image tokens (sequence indexes [index, index + n)) with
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
