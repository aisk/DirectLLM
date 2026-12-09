using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The GPU attention blocks of a Qwen3.5 (qwen35) hybrid model: <see cref="GpuDeltaNetBlock"/> for the
/// recurrent layers, <see cref="GpuGatedAttnBlock"/> for the others (graph as the CPU blocks in
/// <see cref="Qwen35Blocks"/>). The FFN is <see cref="GpuFfnBlock"/> (its norm is post_attention_norm).</summary>
public static class GpuQwen35Blocks
{
    public static IAttentionBlock Create(GpuBackend backend, GgufFile f, int layer) =>
        backend.Config.Linear!.IsRecurrent(layer)
            ? new GpuDeltaNetBlock(backend, f, layer)
            : new GpuGatedAttnBlock(backend, f, layer);

    /// <summary>Weight bytes (GPU footprint) of layer <paramref name="layer"/>'s attention block.</summary>
    public static ulong WeightBytes(GgufFile f, ModelConfig c, int layer) =>
        ArenaRequests(f, c, layer).Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));

    /// <summary>Weight-arena requests of layer <paramref name="layer"/>'s attention block in upload order.</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer) =>
        c.Linear!.IsRecurrent(layer) ? GpuDeltaNetBlock.ArenaRequests(f, c, layer) : GpuGatedAttnBlock.ArenaRequests(f, c, layer);

    /// <summary>Matrix tensors of layer <paramref name="layer"/>'s attention block (for the GPU type check).</summary>
    public static IEnumerable<string> MatrixNames(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        if (!c.Linear!.IsRecurrent(layer))
        {
            return new[] { "attn_q", "attn_k", "attn_v", "attn_output" }.Select(n => p + n + ".weight");
        }
        return new[] { "attn_qkv_gate", "attn_qkv", "attn_gate", "ssm_beta_alpha", "ssm_beta", "ssm_alpha", "ssm_out" }
            .Select(n => p + n + ".weight").Where(n => f.FindTensor(n) is not null);
    }

    /// <summary>VRAM of one session's state for layer <paramref name="layer"/>: the KV cache of a full-attention
    /// layer, or the recurrent state with its checkpoints (<see cref="DeltaNetStateLayer.MaxCheckpoints"/>) of a
    /// Gated DeltaNet layer.</summary>
    public static ulong SessionBytes(ModelConfig c, int layer, int contextSize) =>
        c.Linear!.IsRecurrent(layer)
            ? GpuDeltaNetStateLayer.TotalBytesFor(c.Linear)
            : GpuKvLayer.BytesFor(contextSize, c.KvDim);
}

/// <summary>The recurrent state of one Gated DeltaNet layer of one session in VRAM: conv history then delta state
/// (layouts as <see cref="DeltaNetStateLayer"/>), fp32, plus up to <see cref="DeltaNetStateLayer.MaxCheckpoints"/>
/// snapshots. Same semantics as the CPU layer: it holds exactly the first <see cref="Position"/> tokens and can return
/// to 0, to its position and to its checkpoints. Snapshots and restores are GPU copies recorded in order with the
/// forward passes (a restore between two passes runs before the next one).
///
/// The checkpoint buffers are allocated with the layer (the planner reserves them, and the KV budget check covers
/// them), so taking a checkpoint never allocates VRAM. Recorded work that is discarded instead of submitted
/// (<see cref="GpuDevice.WorkDiscarded"/>) never ran: snapshots recorded in that list are dropped, and if the live
/// state was written in it, the layer can only return to an older checkpoint or 0 (<see cref="RestorableLength"/>);
/// the session truncates to such a length before its next forward pass.</summary>
public sealed class GpuDeltaNetStateLayer : IKvLayer
{
    private readonly GpuBackend _b;
    private readonly GpuBuffer _live;
    private readonly List<(int Position, GpuBuffer Data, ulong Epoch, int[] Host)> _checkpoints = new();
    private readonly Stack<GpuBuffer> _spare = new();
    private readonly List<GpuBuffer> _owned = new();
    private readonly ulong _bytes;
    private readonly ulong _convBytes;
    private readonly ulong _stateBytes;
    private readonly int _layer;
    private readonly int[] _host;
    private ulong _liveEpoch;
    private bool _liveLost;

    public int Capacity { get; }
    public string Device => "gpu";
    public bool IsRecurrent => true;

    /// <summary>Tokens the state has consumed.</summary>
    public int Position { get; private set; }

    /// <summary>The live state and every checkpoint buffer (allocated up front).</summary>
    public long Bytes => (long)_bytes * (1 + DeltaNetStateLayer.MaxCheckpoints);

    /// <summary>Positions of the checkpoints, ascending.</summary>
    public IReadOnlyList<int> CheckpointPositions => _checkpoints.Select(c => c.Position).ToArray();

    /// <summary>True after discarded work wrote the live state: it no longer holds <see cref="Position"/> tokens.</summary>
    public bool LiveStateLost => _liveLost;

    /// <summary>Bytes of one copy of the state (conv history + delta state, then <paramref name="extraFloats"/>).</summary>
    public static ulong BytesFor(LinearAttentionConfig c, long extraFloats = 0) =>
        (ulong)(c.ConvStateFloats + c.StateFloats + extraFloats) * 4;

    /// <summary>VRAM of one layer: the live state and <see cref="DeltaNetStateLayer.MaxCheckpoints"/> snapshots.</summary>
    public static ulong TotalBytesFor(LinearAttentionConfig c, long extraFloats = 0) =>
        BytesFor(c, extraFloats) * (1 + DeltaNetStateLayer.MaxCheckpoints);

    /// <param name="extraFloats">More recurrent state of the same layer in VRAM after the delta state (Qwen4's
    /// n-gram conv history, <see cref="Extra"/>), zeroed on reset and checkpointed with it.</param>
    /// <param name="hostInts">Host-side state checkpointed with it (Qwen4's last token ids, <see cref="Host"/>).</param>
    public GpuDeltaNetStateLayer(GpuBackend backend, int layer, int capacity, LinearAttentionConfig config,
        long extraFloats = 0, int hostInts = 0)
    {
        _b = backend;
        _layer = layer;
        Capacity = capacity;
        _convBytes = (ulong)config.ConvStateFloats * 4;
        _stateBytes = (ulong)config.StateFloats * 4;
        _host = new int[hostInts];
        _bytes = BytesFor(config, extraFloats);
        try
        {
            _live = Own(backend.Device.CreateBuffer(_bytes, GpuBufferKind.Device, $"gdn.{layer}.state"));
            for (int i = 0; i < DeltaNetStateLayer.MaxCheckpoints; i++)
            {
                _spare.Push(Own(backend.Device.CreateBuffer(_bytes, GpuBufferKind.Device, $"gdn.{layer}.checkpoint")));
            }
            backend.Kernels.Zero(_live.Slice(0, _live.Size));
        }
        catch
        {
            foreach (GpuBuffer b in _owned)
            {
                b.Dispose();
            }
            throw;
        }
        TouchLive();
        backend.PendingWorkDiscarded += OnWorkDiscarded;
    }

    private GpuBuffer Own(GpuBuffer b)
    {
        _owned.Add(b);
        return b;
    }

    /// <summary>The live state is written by work recorded in the open list.</summary>
    private void TouchLive() => _liveEpoch = _b.Device.OpenEpoch;

    private void OnWorkDiscarded()
    {
        ulong epoch = _b.Device.DiscardedEpoch;
        for (int i = _checkpoints.Count - 1; i >= 0; i--)
        {
            if (_checkpoints[i].Epoch == epoch)
            {
                _spare.Push(_checkpoints[i].Data);
                _checkpoints.RemoveAt(i);
            }
        }
        if (_liveEpoch == epoch)
        {
            _liveLost = true;
        }
    }

    /// <summary>The conv history of the live state.</summary>
    public GpuBufferRange Conv => _live.Slice(0, _convBytes);

    /// <summary>The delta state of the live state.</summary>
    public GpuBufferRange State => _live.Slice(_convBytes, _stateBytes);

    /// <summary>The extra state after the delta state (see the constructor).</summary>
    public GpuBufferRange Extra => _live.Slice(_convBytes + _stateBytes, _bytes - _convBytes - _stateBytes);

    /// <summary>The host-side state of the live state (see the constructor), zeroed on reset; restored with the
    /// checkpoints.</summary>
    public Span<int> Host => _host;

    /// <summary>Called by the block before it records work on the live state. A live state lost with discarded work
    /// is restored first when that is possible at <see cref="Position"/> (0 or a checkpoint there, e.g. a discarded
    /// restore); otherwise the cache had to be truncated (<see cref="KvCache.HoldsLength"/> is false).</summary>
    public void BeginUpdate()
    {
        if (_liveLost)
        {
            if (Position != 0 && !_checkpoints.Exists(c => c.Position == Position))
            {
                throw new InvalidOperationException(
                    $"Layer {_layer}: the recurrent state was lost with discarded GPU work (truncate the cache first)");
            }
            Truncate(Position); // restores a lost state
        }
        TouchLive();
    }

    /// <summary>Called by the block after it recorded <paramref name="n"/> tokens.</summary>
    public void Advance(int n, bool checkpoint)
    {
        TouchLive();
        Position += n;
        if (checkpoint)
        {
            Checkpoint();
        }
    }

    /// <summary>Records a snapshot of the live state at <see cref="Position"/> (replacing one at the same position).</summary>
    public void Checkpoint()
    {
        GpuBuffer buffer;
        int at = _checkpoints.FindIndex(c => c.Position == Position);
        if (at >= 0)
        {
            buffer = _checkpoints[at].Data;
            _checkpoints.RemoveAt(at);
        }
        else if (_spare.Count > 0)
        {
            buffer = _spare.Pop();
        }
        else
        {
            buffer = _checkpoints[0].Data; // the oldest position
            _checkpoints.RemoveAt(0);
        }
        _b.Device.Copy(buffer.Slice(0, _bytes), _live.Slice(0, _bytes));
        _checkpoints.Add((Position, buffer, _b.Device.OpenEpoch, (int[])_host.Clone()));
        _checkpoints.Sort((a, b) => a.Position.CompareTo(b.Position));
    }

    public int RestorableLength(int length)
    {
        if (Position <= length && !_liveLost)
        {
            return Position;
        }
        for (int i = _checkpoints.Count - 1; i >= 0; i--)
        {
            if (_checkpoints[i].Position <= length)
            {
                return _checkpoints[i].Position;
            }
        }
        return 0;
    }

    public void Truncate(int length)
    {
        if (length != Position || _liveLost)
        {
            if (length == 0)
            {
                _b.Kernels.Zero(_live.Slice(0, _live.Size));
                Array.Clear(_host);
            }
            else
            {
                int at = _checkpoints.FindIndex(c => c.Position == length);
                if (at < 0)
                {
                    throw new InvalidOperationException(
                        $"Recurrent state at {Position} has no checkpoint at {length} (use KvCache.Truncate)");
                }
                _b.Device.Copy(_live.Slice(0, _bytes), _checkpoints[at].Data.Slice(0, _bytes));
                _checkpoints[at].Host.CopyTo(_host, 0);
            }
            Position = length;
            _liveLost = false;
            TouchLive();
        }
        for (int i = _checkpoints.Count - 1; i >= 0; i--)
        {
            if (_checkpoints[i].Position > length)
            {
                _spare.Push(_checkpoints[i].Data);
                _checkpoints.RemoveAt(i);
            }
        }
    }

    public void Clear()
    {
        if (!_b.Device.IsLost)
        {
            _b.Kernels.Zero(_live.Slice(0, _live.Size));
            TouchLive();
        }
        Position = 0;
        _liveLost = false;
        Array.Clear(_host);
        foreach ((_, GpuBuffer data, _, _) in _checkpoints)
        {
            _spare.Push(data);
        }
        _checkpoints.Clear();
    }

    public void Dispose()
    {
        _b.PendingWorkDiscarded -= OnWorkDiscarded;
        foreach (GpuBuffer b in _owned)
        {
            b.Dispose();
        }
        _owned.Clear();
        _checkpoints.Clear();
        _spare.Clear();
    }
}

/// <summary>Qwen3.5's Gated DeltaNet on the GPU (see <see cref="CpuDeltaNetBlock"/> for the math): rms norm, the
/// q|k|v|z and beta|alpha projections, the causal conv (gdn_conv.hlsl), the L2 norms and gates (gdn_prep.hlsl),
/// the delta rule over the session's VRAM state (gdn_recurrent.hlsl), the gated RMSNorm (gdn_norm_gate.hlsl) and
/// ssm_out with the residual add. Records only; the hidden state stays on the GPU.</summary>
public sealed class GpuDeltaNetBlock : IAttentionBlock
{
    private readonly GpuBackend _b;
    private readonly LinearAttentionConfig _lc;
    private readonly GpuBufferRange _attnNorm, _taps, _params, _ssmNorm;
    private readonly GpuWeight _wQkv, _wZ, _wBeta, _wAlpha, _wOut;
    private readonly bool _fusedQkvz, _fusedBa, _qwen4;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "gpu";

    /// <param name="qwen4">Qwen4's variant: no attn_norm (the hyper-connection mixer leaves the input in
    /// <see cref="GpuBackend.Norm"/>), a sigmoid output gate, and the output written to <see cref="GpuBackend.Y"/>
    /// instead of added to the hidden state (see <see cref="Record"/>).</param>
    public GpuDeltaNetBlock(GpuBackend backend, GgufFile f, int layer, bool qwen4 = false)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        _lc = c.Linear ?? throw new ArgumentException("Not a hybrid model", nameof(backend));
        LinearAttentionConfig lc = _lc;
        CheckShapes(lc);
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, channels = lc.ConvChannels, hv = lc.ValueHeads;
        _qwen4 = qwen4;
        if (!qwen4)
        {
            _attnNorm = backend.UploadVectors(f, p + "attn_norm", nEmbd, p + "attn_norm.weight");
        }
        if (f.FindTensor(p + "attn_qkv_gate.weight") is not null)
        {
            _fusedQkvz = true;
            _wQkv = GpuWeight.Upload(backend, f, p + "attn_qkv_gate.weight", nEmbd, channels + lc.ValueDim);
        }
        else
        {
            _wQkv = GpuWeight.Upload(backend, f, p + "attn_qkv.weight", nEmbd, channels);
            _wZ = GpuWeight.Upload(backend, f, p + "attn_gate.weight", nEmbd, lc.ValueDim);
        }
        if (f.FindTensor(p + "ssm_beta_alpha.weight") is not null)
        {
            _fusedBa = true;
            _wBeta = GpuWeight.Upload(backend, f, p + "ssm_beta_alpha.weight", nEmbd, 2 * hv);
        }
        else
        {
            _wBeta = GpuWeight.Upload(backend, f, p + "ssm_beta.weight", nEmbd, hv);
            _wAlpha = GpuWeight.Upload(backend, f, p + "ssm_alpha.weight", nEmbd, hv);
        }
        _taps = backend.UploadVectors(f, p + "ssm_conv1d", lc.ConvKernel * channels, p + "ssm_conv1d.weight");
        _params = backend.UploadVectors(f, p + "ssm_dt_a", hv, p + "ssm_dt.bias", p + "ssm_a");
        _ssmNorm = backend.UploadVectors(f, p + "ssm_norm", lc.HeadDim, p + "ssm_norm.weight");
        _wOut = GpuWeight.Upload(backend, f, p + "ssm_out.weight", lc.ValueDim, nEmbd);
    }

    /// <summary>Throws when the GPU kernels do not cover the layer's shapes.</summary>
    public static void CheckShapes(LinearAttentionConfig lc)
    {
        if (lc.ConvKernel is < 2 or > 8 || lc.HeadDim < 16 || lc.HeadDim > 1024 ||
            !System.Numerics.BitOperations.IsPow2(lc.HeadDim) || lc.ValueHeads % lc.KeyHeads != 0)
        {
            throw new NotSupportedException(
                $"GPU Gated DeltaNet supports conv kernels of 2-8 taps and power-of-two head dims from 16 to 1024 " +
                $"(conv {lc.ConvKernel}, head dim {lc.HeadDim}, heads {lc.KeyHeads}/{lc.ValueHeads})");
        }
    }

    /// <summary>Weight-arena requests of this block in upload order (raw bytes).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        LinearAttentionConfig lc = c.Linear!;
        string p = $"blk.{layer}.";
        if (!c.IsQwen4)
        {
            yield return (ulong)c.EmbeddingLength * 4;
        }
        foreach (string n in new[] { "attn_qkv_gate", "attn_qkv", "attn_gate", "ssm_beta_alpha", "ssm_beta", "ssm_alpha" })
        {
            if (f.FindTensor(p + n + ".weight") is { } t)
            {
                yield return (ulong)t.ByteSize;
            }
        }
        yield return (ulong)lc.ConvKernel * (ulong)lc.ConvChannels * 4;
        yield return (ulong)lc.ValueHeads * 8;
        yield return (ulong)lc.HeadDim * 4;
        yield return (ulong)f.GetTensor(p + "ssm_out.weight").ByteSize;
    }

    public IKvLayer CreateKvLayer(int capacity)
    {
        _b.CheckKvBudget(GpuDeltaNetStateLayer.TotalBytesFor(_lc));
        return new GpuDeltaNetStateLayer(_b, Layer, capacity, _lc);
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        var st = (GpuDeltaNetStateLayer)ctx.Kv[Layer];
        int n = hidden.NTokens;
        if (st.Position != ctx.Pos0)
        {
            throw new InvalidOperationException(
                $"Layer {Layer}: recurrent state holds {st.Position} tokens, the batch starts at {ctx.Pos0}");
        }
        _b.EnsureOnGpu(hidden);
        st.BeginUpdate();
        Record(n, st.Conv, st.State, _b.Hidden);
        hidden.MarkOnDevice(_b);
        // Prompt batches leave a checkpoint behind (KvCache.Truncate can return to it); decode steps do not.
        st.Advance(n, checkpoint: ctx.Checkpoint);
    }

    /// <summary>Records the layer for <paramref name="n"/> tokens over the given state. Qwen3.5: normalizes
    /// <see cref="GpuBackend.Hidden"/> and adds the output into <paramref name="output"/> (the hidden state). Qwen4:
    /// reads the mixed input from <see cref="GpuBackend.Norm"/> and writes the output to <paramref name="output"/>.</summary>
    internal void Record(int n, GpuBufferRange convState, GpuBufferRange state, GpuBufferRange output)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        LinearAttentionConfig lc = _lc;
        GpuKernels k = b.Kernels;
        int channels = lc.ConvChannels, valueDim = lc.ValueDim, hv = lc.ValueHeads;
        if (!_qwen4)
        {
            k.RmsNorm(b.Hidden, _attnNorm, b.Norm, n, c.EmbeddingLength, c.RmsEps);
        }
        int xStride, zStride, zOffset;
        GpuBuffer qkvz = b.Qkvz!, ba = b.Ba!;
        _wQkv.MatMul(k, b.Norm, n, qkvz);
        if (_fusedQkvz)
        {
            xStride = zStride = channels + valueDim;
            zOffset = channels;
        }
        else
        {
            zOffset = n * channels;
            _wZ.MatMul(k, b.Norm, n, qkvz.Slice((ulong)zOffset * 4));
            xStride = channels;
            zStride = valueDim;
        }
        _wBeta.MatMul(k, b.Norm, n, ba);
        if (!_fusedBa)
        {
            _wAlpha.MatMul(k, b.Norm, n, ba.Slice((ulong)n * (ulong)hv * 4));
        }
        k.GdnConv(qkvz, xStride, _taps, convState, b.Conv!, n, channels, lc.ConvKernel);
        k.GdnPrep(ba, _fusedBa, _params, b.Conv!, b.Gb!, n, lc.KeyHeads, hv, lc.HeadDim, channels, c.RmsEps);
        k.GdnRecurrent(b.Conv!, b.Gb!, state, b.Core!, n, lc.KeyHeads, hv, lc.HeadDim, channels);
        k.GdnNormGate(qkvz, zStride, zOffset, _ssmNorm, b.Core!, n, hv, lc.HeadDim, c.RmsEps, sigmoid: _qwen4);
        _wOut.MatMul(k, b.Core!, n, output, accumulate: !_qwen4);
    }

    public void Dispose()
    {
    }
}

/// <summary>Qwen3.5's gated full attention on the GPU (see <see cref="CpuGatedAttnBlock"/>): [q | gate] per head
/// from one projection, QK RMSNorm and partial NEOX RoPE (gated_qk_norm_rope.hlsl), the shared attention kernels
/// (own or DirectML) at head dim 256, then attn * sigmoid(gate) (sigmoid_gate.hlsl) and the output projection with
/// the residual add. The KV cache lives in VRAM (<see cref="GpuKvLayer"/>).</summary>
public sealed class GpuGatedAttnBlock : IAttentionBlock
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _attnNorm, _qkNorm;
    private readonly GpuWeight _wq, _wk, _wv, _wo;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "gpu";

    public GpuGatedAttnBlock(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        if (c.HeadDim is not (64 or 128 or 256))
        {
            throw new NotSupportedException($"GPU attention supports head_dim 64, 128 or 256, not {c.HeadDim}");
        }
        string p = $"blk.{layer}.";
        _attnNorm = backend.UploadVectors(f, p + "attn_norm", c.EmbeddingLength, p + "attn_norm.weight");
        _qkNorm = backend.UploadVectors(f, p + "attn_qk_norm", c.HeadDim, p + "attn_q_norm.weight", p + "attn_k_norm.weight");
        _wq = GpuWeight.Upload(backend, f, p + "attn_q.weight", c.EmbeddingLength, 2 * c.QDim);
        _wk = GpuWeight.Upload(backend, f, p + "attn_k.weight", c.EmbeddingLength, c.KvDim);
        _wv = GpuWeight.Upload(backend, f, p + "attn_v.weight", c.EmbeddingLength, c.KvDim);
        _wo = GpuWeight.Upload(backend, f, p + "attn_output.weight", c.QDim, c.EmbeddingLength);
    }

    /// <summary>Weight-arena requests of this block in upload order (raw bytes).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer) =>
        GpuAttnBlock.ArenaRequests(f, c, layer);

    public IKvLayer CreateKvLayer(int capacity)
    {
        _b.RopeTable(capacity);
        _b.CheckKvBudget(GpuKvLayer.BytesFor(capacity, _b.Config.KvDim));
        return new GpuKvLayer(_b.Device, Layer, capacity, _b.Config.KvDim);
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        var kv = (GpuKvLayer)ctx.Kv[Layer];
        int n = hidden.NTokens;
        int pos0 = ctx.Pos0;
        if (pos0 + n > kv.Capacity)
        {
            throw new InvalidOperationException($"Context overflow: {pos0 + n} > {kv.Capacity}");
        }
        _b.EnsureOnGpu(hidden);
        GpuBackend b = _b;
        GpuKernels k = b.Kernels;
        GpuBuffer qg = b.Qkvz!;
        k.RmsNorm(b.Hidden, _attnNorm, b.Norm, n, c.EmbeddingLength, c.RmsEps);
        _wq.MatMul(k, b.Norm, n, qg);
        _wk.MatMul(k, b.Norm, n, b.K);
        _wv.MatMul(k, b.Norm, n, b.V);
        k.GatedQkNormRope(qg, b.Q, b.K, b.V, _qkNorm, b.RopeTable(kv.Capacity), kv.K, kv.V, n, pos0, c.HeadCount,
            c.HeadCountKv, c.HeadDim, c.RopeDims, c.RmsEps, GpuBackend.RoundQueryLikeCpu && n < 64);
        k.Attention(b.Q, kv.K, kv.V, b.Att, b.Partials, b.AttentionSlots, n, pos0, c.HeadCount, c.HeadCountKv,
            c.HeadDim);
        k.SigmoidGate(qg, b.Att, n, c.QDim, c.HeadDim);
        _wo.MatMul(k, b.Att, n, b.Hidden, accumulate: true);
        hidden.MarkOnDevice(_b);
    }

    public void Dispose()
    {
    }
}
