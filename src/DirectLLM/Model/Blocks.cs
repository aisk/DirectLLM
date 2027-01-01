namespace DirectLLM.Model;

internal enum BlockKind
{
    Attention,
    Ffn,
    Moe,
}

/// <summary>A device that can hold the authoritative copy of a <see cref="HiddenState"/>.</summary>
internal interface IHiddenStateDevice
{
    /// <summary>Device name, matching <see cref="IBlockExecutor.Device"/> of its blocks.</summary>
    string Device { get; }

    /// <summary>Copies the device copy of <paramref name="hidden"/> into <paramref name="destination"/>
    /// ([n_tokens x n_embd] host floats), waiting for the device as needed.</summary>
    void Download(HiddenState hidden, Span<float> destination);
}

/// <summary>The fp32 hidden state [n_tokens x n_embd]: the only contract between devices. Pinned host memory, so
/// executors may take pointers to it.
///
/// A device executor may keep the state on its device between consecutive blocks instead of copying it back after
/// each one: it marks the state with <see cref="MarkOnDevice"/>, and every host accessor (<see cref="Data"/>,
/// <see cref="Row"/>, <see cref="Span"/>, <see cref="Pointer"/>) first downloads it (<see cref="SyncToHost"/>).
/// CPU executors therefore need no changes; a GPU->CPU boundary costs one download.</summary>
internal sealed class HiddenState
{
    private float[] _data;
    private IHiddenStateDevice? _device;

    /// <param name="slot">Which device copy holds this state (<see cref="Slot"/>).</param>
    public HiddenState(int maxTokens, int nEmbd, int slot = 0)
    {
        NEmbd = nEmbd;
        Slot = slot;
        _data = GC.AllocateArray<float>(Math.Max(1, maxTokens) * nEmbd, pinned: true);
    }

    public int NTokens { get; private set; }
    public int NEmbd { get; }

    /// <summary>The device copy this state lives in: 0 for the trunk's one, 1 and up for the other sub-batches of a
    /// super-batch (<see cref="Transformer.SuperBatchTokens"/>), which a device keeps apart
    /// (<see cref="ISuperBatchDevice"/>) so each keeps its residual between the layers.</summary>
    public int Slot { get; }

    /// <summary>Host array (synchronized from the device first if needed).</summary>
    public float[] Data
    {
        get
        {
            SyncToHost();
            return _data;
        }
    }

    public int Capacity => _data.Length / NEmbd;

    /// <summary>The device holding the authoritative copy, or null when the host copy is current.</summary>
    public IHiddenStateDevice? DeviceOwner => _device;

    /// <summary>Called by a device executor after it updated its device copy: the host copy is stale from now on.</summary>
    public void MarkOnDevice(IHiddenStateDevice device) => _device = device;

    /// <summary>Makes the host copy current (downloads from the owning device, if any).</summary>
    public void SyncToHost()
    {
        if (_device is { } device)
        {
            device.Download(this, _data.AsSpan(0, NTokens * NEmbd));
            _device = null;
        }
    }

    /// <summary>The host array without synchronizing, for a device uploading a current host copy
    /// (<see cref="DeviceOwner"/> is null) or downloading into it.</summary>
    public float[] RawData => _data;

    /// <summary>Sets the token count for new contents written by the caller (e.g. the embedding lookup). Any device
    /// copy is dropped: the host becomes authoritative.</summary>
    public void Resize(int nTokens)
    {
        _device = null;
        if (nTokens > Capacity)
        {
            _data = GC.AllocateArray<float>(nTokens * NEmbd, pinned: true);
        }
        NTokens = nTokens;
    }

    public Span<float> Row(int t) => Data.AsSpan(t * NEmbd, NEmbd);

    public Span<float> Span => Data.AsSpan(0, NTokens * NEmbd);

    public unsafe float* Pointer => (float*)System.Runtime.CompilerServices.Unsafe.AsPointer(ref Data[0]);
}

/// <summary>What a block needs besides the hidden state: where the batch sits in the sequence and the session's KV cache.
/// <paramref name="Decode"/>: a generation step (one token, see <see cref="Transformer.ForwardInto"/>). A recurrent
/// layer snapshots its state after every other batch (<see cref="Checkpoint"/>), whatever its size; decode-only
/// work (the CPU expert warmer) runs only in decode steps.</summary>
internal readonly record struct BlockContext(int Pos0, KvCache Kv, CancellationToken Cancellation, bool Decode = false)
{
    /// <summary>The storage a layer's block runs on in place of its layer of <see cref="Kv"/>: the prefill stream's copy in
    /// VRAM of a CPU layer's cache; null: the cache's own.</summary>
    public IKvLayer? LayerKv { get; init; }

    /// <summary>The storage of the layer's K and V the block reads and writes.</summary>
    public IKvLayer KvOf(int layer) => LayerKv ?? Kv[layer];

    /// <summary>The token ids of the batch (Qwen4's n-gram embedding hashes them), staged in the cache's token log;
    /// empty when the caller has none.</summary>
    public ReadOnlyMemory<int> Tokens { get; init; }

    /// <summary>The (t, h, w) M-RoPE position of each token of the batch ([3 x n]), or empty when every token's
    /// rotary position is its slot (Pos0 + i): always without images (<see cref="KvCache.StagePositions"/>).</summary>
    public ReadOnlyMemory<int> Positions { get; init; }

    /// <summary>The token ids of the next batch of the same forward pass (a long prompt's next batch), so a layer can
    /// start reading what that batch will need; empty for the last batch.</summary>
    public ReadOnlyMemory<int> NextTokens { get; init; }

    /// <summary>The token ids before the batch (positions [0, Pos0)), from the cache's token log.</summary>
    public ReadOnlySpan<int> History => Kv.History(Pos0);

    /// <summary>Whether a recurrent layer takes a checkpoint after this batch: every prompt batch.</summary>
    public bool Checkpoint => !Decode;

    /// <summary>The batch's index in its super-batch (<see cref="Transformer.SuperBatchTokens"/>): 0 for the first one
    /// and for a batch run on its own. A layer runs sub-batches 0 .. <see cref="SubBatches"/> - 1 in order before the
    /// next layer runs any, so a MoE layer may keep the experts of earlier sub-batches pinned for the later ones.</summary>
    public int SubBatch { get; init; }

    /// <summary>Batches in the super-batch (1: a batch run on its own).</summary>
    public int SubBatches { get; init; } = 1;

    /// <summary>A position whose recurrent checkpoint the batch must not evict (0: none): the super-batch's start,
    /// which a cancelled or failed super-batch rolls back to, since none of its sub-batches is committed before the
    /// last one ends (<see cref="CheckpointRing{TBuffer}.TakeCheckpoint"/>).</summary>
    public int KeepCheckpoint { get; init; }

    /// <summary>Route-ahead (an FFN block of a super-batch's first sub-batch, else null): records the token mixers of
    /// the layer's later sub-batches, which do not depend on this block. A MoE body that waits for its routing calls it
    /// once after submitting the routing, so the GPU runs those mixers while the CPU resolves and uploads the experts;
    /// it records on the later sub-batches' own hidden states, and the caller runs whatever it did not.</summary>
    public Action? Ahead { get; init; }
}

/// <summary>A device that holds the hidden states of a super-batch's sub-batches apart
/// (<see cref="HiddenState.Slot"/>, <see cref="Transformer.SuperBatchTokens"/>).</summary>
internal interface ISuperBatchDevice
{
    /// <summary>Makes room for the hidden states of slots [0, <paramref name="slots"/>). Throws
    /// <c>OutOfVideoMemoryException</c> when the memory is not there (nothing is kept of a partial allocation).</summary>
    void ReserveHiddenSlots(int slots);

    /// <summary>Bytes <see cref="ReserveHiddenSlots"/> would allocate for <paramref name="slots"/> slots beyond what is
    /// held now.</summary>
    ulong HiddenSlotBytes(int slots);
}

/// <summary>One block of one layer on one device. The seam between devices: a block reads and updates the
/// hidden state in place (including its residual add); everything else is the implementation's business.</summary>
internal interface IBlockExecutor : IDisposable
{
    int Layer { get; }
    BlockKind Kind { get; }

    /// <summary>Device name for reports, e.g. "cpu".</summary>
    string Device { get; }

    void Run(HiddenState hidden, in BlockContext ctx);
}

/// <summary>An attention block also creates the KV storage of its layer, on its own device.</summary>
internal interface IAttentionBlock : IBlockExecutor
{
    IKvLayer CreateKvLayer(int capacity);
}

/// <summary>An attention block that can write a batch's keys and values without computing its output: for rows whose
/// output nobody reads, such as a single-layer draft head's catch-up rows (later rows attend to their KV; their own
/// output would only feed the layer's FFN and a draft that is never made).</summary>
internal interface IKvFillBlock : IAttentionBlock
{
    /// <summary>Whether <see cref="FillKv"/> is available (the block's body supports it).</summary>
    bool CanFillKv { get; }

    /// <summary>Stores the KV of <paramref name="hidden"/>'s rows at positions [ctx.Pos0, ctx.Pos0 + n), as
    /// <see cref="IBlockExecutor.Run"/> would, bit for bit, and leaves <paramref name="hidden"/> as it is.</summary>
    void FillKv(HiddenState hidden, in BlockContext ctx);
}

/// <summary>KV storage of one layer, owned by the device the layer runs on. Slot i holds position <see cref="Origin"/>
/// + i; the valid length is kept by <see cref="KvCache"/>, so storage needs no bookkeeping by default.</summary>
internal interface IKvLayer : IDisposable
{
    int Capacity { get; }
    string Device { get; }
    long Bytes { get; }

    /// <summary>Positions the storage holds now: a growable layer (the GPU's) starts with fewer than
    /// <see cref="Capacity"/> and grows as the context fills (<see cref="Resize"/>); the others hold all of them (host
    /// memory is committed by the OS page by page as it is written).</summary>
    int Allocated => Capacity;

    /// <summary>Bytes the storage would take holding <paramref name="positions"/> positions (<see cref="Bytes"/> for a
    /// layer that does not grow).</summary>
    long BytesAt(int positions) => Bytes;

    /// <summary>Reallocates the storage for <paramref name="positions"/> positions (at most <see cref="Capacity"/>),
    /// keeping positions [0, <paramref name="length"/>). Throws <c>OutOfVideoMemoryException</c> (and keeps the old
    /// storage) when there is no room. Default: nothing to do.</summary>
    void Resize(int positions, int length)
    {
    }

    /// <summary>The largest batch the storage always has room for beside what the batch reads (<see cref="KvWindow"/>).</summary>
    int MaxBatch => int.MaxValue;

    /// <summary>Host bytes <see cref="Save"/> takes for <paramref name="length"/> positions.</summary>
    long SaveBytes(int length) => Bytes * length / Math.Max(1, Allocated);

    /// <summary>The first position the storage holds: above 0 when a sliding-window layer dropped older rows.</summary>
    int Origin => 0;

    /// <summary>Makes room for a batch of <paramref name="n"/> tokens at <paramref name="pos0"/>, the length: a
    /// sliding-window layer drops rows no query reads any more (<see cref="KvWindow"/>). A GPU layer records the move;
    /// <see cref="CommitRoom"/> submits it. Default: nothing to do.</summary>
    void MakeRoom(int pos0, int n)
    {
    }

    /// <summary>Submits what <see cref="MakeRoom"/> recorded, before anything can discard the open list: the layer already
    /// reads its rows where the move puts them. When the submission fails, every layer whose move was in it reads them where
    /// they still are.</summary>
    void CommitRoom()
    {
    }

    /// <summary>The longest length not above <paramref name="length"/> this layer can be truncated to. A KV layer can
    /// return to any length (the default), one with a sliding window to those whose window it holds; a recurrent layer only to the positions it holds a state for (its current
    /// one, its checkpoints and 0). <see cref="KvCache.Truncate"/> settles on a length every layer can restore.</summary>
    int RestorableLength(int length) => length;

    /// <summary>True for a recurrent state that can only return to checkpointed positions.</summary>
    bool IsRecurrent => false;

    /// <summary>Called when the cache drops positions from <paramref name="length"/> on (they will be
    /// overwritten); <paramref name="length"/> is one <see cref="RestorableLength"/> accepted. Default: nothing to do.</summary>
    void Truncate(int length)
    {
    }

    /// <summary>Called when the cache is emptied. Default: <see cref="Truncate"/>(0).</summary>
    void Clear() => Truncate(0);

    /// <summary>Speculation starts at cache length <paramref name="position"/> (<see cref="KvCache.BeginSpeculation"/>):
    /// a recurrent layer keeps its state after each newest token from here on, so any of them can be restored.
    /// Default: nothing to do (KV can be truncated anywhere).</summary>
    void BeginSpeculation(int position)
    {
    }

    /// <summary>Speculation ended: a recurrent layer drops the states it kept for it.</summary>
    void EndSpeculation()
    {
    }

    /// <summary>Copies the state of positions [<see cref="Origin"/>, <paramref name="length"/>) to the host
    /// (<see cref="KvLayerState"/>): K and V rows, a recurrent state with its checkpoints and speculation slots. A GPU
    /// layer reads back what submitted work wrote: the caller submits the open list first.</summary>
    KvLayerState Save(int length);

    /// <summary>Replaces this (new) layer's state with <paramref name="state"/>, which a layer of the same kind and
    /// shape saved on either device. A GPU layer uploads it: the caller submits the open list first.</summary>
    void Load(KvLayerState state);

    /// <summary>Copies the rows of positions [<paramref name="first"/>, <paramref name="end"/>) to the host, the same bytes
    /// <see cref="Save"/> has for them: K and V, and of a QSA layer the raw indexer keys and the pools that end in the range.
    /// So ranges that follow each other hold every row and pool once, wherever they are cut. The arrays of
    /// <paramref name="reuse"/> (an earlier range, which is lost) are filled again where the sizes match. A GPU layer reads
    /// back what submitted work wrote: the caller submits the open list first. Default: a recurrent layer has no rows.</summary>
    KvLayerState SaveRows(int first, int end, KvLayerState? reuse = null) =>
        IsRecurrent ? new KvLayerState { Start = first, Length = end } : throw new NotSupportedException();

    /// <summary>Writes rows that <see cref="SaveRows"/> copied from a layer of the same shape on either device to their
    /// positions, in storage that already has room for them; the layer's other rows stay. A sliding-window layer
    /// without that room keeps the newest of these, or throws when they need some of its earlier ones. The arrays have been read
    /// when it returns. A GPU layer uploads: the caller submits the open list first. Default: a recurrent layer has no rows.</summary>
    void LoadRows(KvLayerState rows)
    {
        if (!IsRecurrent)
        {
            throw new NotSupportedException();
        }
    }

    /// <summary>What a saved row of this layer holds: the layout a disk extent's layer table records, so a reader
    /// that expects other shapes rejects a file instead of misreading it.</summary>
    KvRowLayout Layout => default;

    /// <summary>A recurrent layer's live state at <paramref name="length"/> (its position) without its checkpoints: an
    /// anchor of the prefix cache (docs/design-prefix-cache.md, "Anchors"). Null for a layer without recurrent state.
    /// A GPU layer reads back submitted work: the caller submits the open list first.</summary>
    float[]? SaveRecurrent(int length) => null;
}

/// <summary>The kind of a cache layer's saved rows.</summary>
internal enum KvLayerKind
{
    /// <summary>Not described (a test's fake layer).</summary>
    Unknown,

    /// <summary>K and V rows.</summary>
    Kv,

    /// <summary>K and V rows, and the QSA indexer's raw and pooled keys (fp16).</summary>
    Qsa,

    /// <summary>A recurrent state (fp32), no rows.</summary>
    Recurrent,
}

/// <summary>What a cache layer saves per position (<see cref="IKvLayer.Layout"/>): bytes of a K row and a V row,
/// fp16 elements of an indexer key row and the positions a pooled key covers (QSA), and floats of a recurrent state.</summary>
internal readonly record struct KvRowLayout(KvLayerKind Kind, int KRowBytes = 0, int VRowBytes = 0, int IndexRowElements = 0,
    int PoolRatio = 0, long StateFloats = 0);

/// <summary>Shared state of a model (e.g. a device backend) that must be told when a forward pass ends with an
/// exception or cancellation part-way, so recorded-but-unsubmitted work does not leak into the next pass.</summary>
internal interface IForwardParticipant
{
    /// <summary>Cleans up after a failed forward. Must not throw.</summary>
    void AbortForward();

    /// <summary>Called after a batch's blocks (and head, if any) were recorded, before its KV is committed: a
    /// participant may check deferred results here and throw to fail the forward.</summary>
    void CompleteBatch()
    {
    }
}

/// <summary>Token embedding lookup (get_rows) into the hidden state.</summary>
internal interface IEmbedding
{
    void Lookup(ReadOnlySpan<int> tokens, HiddenState hidden);
}

/// <summary>Receives the trunk's final hidden state (after the last layer, before the head's norm) of each forward
/// batch (<see cref="Transformer.ForwardInto"/>): what a multi-token-prediction head reads (its input is
/// eh_proj · [enorm(embedding); hnorm(hidden)]). Without a sink nothing is copied.</summary>
internal interface IHiddenSink
{
    /// <summary>Called once per batch with <paramref name="hidden"/> holding the rows of positions
    /// [<paramref name="pos0"/>, pos0 + hidden.NTokens), [n x HiddenWidth] (hc x n_embd for Qwen4's streams). The
    /// state may live on a device (<see cref="HiddenState.DeviceOwner"/>): read it there, or through
    /// <see cref="HiddenState.Data"/>, which downloads it. The rows are only valid during the call, and the sink must
    /// not change them (the head reads them next).</summary>
    void Accept(HiddenState hidden, int pos0);

    /// <summary>Called before a forward pass that will reach <paramref name="positions"/> tokens: a sink with a KV cache
    /// of its own (the MTP head) grows it now, all at once, as the pass's cache does, instead of batch by batch
    /// through the prompt (each growth past the plan's share takes an expert-cache page back).</summary>
    void Reserve(int positions)
    {
    }
}

/// <summary>Final norm and output projection.</summary>
internal interface IOutputHead : IDisposable
{
    /// <summary>Writes logits [rows.Length x vocab] for the given hidden rows.</summary>
    void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits);
}
