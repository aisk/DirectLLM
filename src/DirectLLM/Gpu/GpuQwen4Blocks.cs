using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Gpu;

/// <summary>The GPU blocks of a Qwen4 (qwen4exp) model, graph as the CPU blocks in <see cref="Qwen4Blocks"/>. The
/// hidden state is the hyper-connection residual [n x hc x n_embd] in <see cref="GpuBackend.Hidden"/>. Each block
/// mixes it into one input in <see cref="GpuBackend.Norm"/> (<see cref="GpuHcMixer"/>), runs its body (Gated DeltaNet
/// with a sigmoid gate, gated attention with QSA, MoE with the shared expert), which writes
/// <see cref="GpuBackend.Y"/>, and adds Y back into every stream.</summary>
public static class GpuQwen4Blocks
{
    public static IAttentionBlock CreateAttention(GpuBackend backend, GgufFile f, int layer) =>
        new GpuQwen4AttnBlock(backend, f, layer);

    public static IBlockExecutor CreateFfn(GpuBackend backend, GpuMoeShared moe, GgufFile f, int layer)
    {
        if (!backend.Config.IsMoe)
        {
            throw new NotSupportedException("Dense Qwen4 (no experts) is not supported yet");
        }
        return new GpuQwen4FfnBlock(backend, moe, f, layer);
    }

    /// <summary>Weight-arena requests of layer <paramref name="layer"/>'s attention block in upload order: the
    /// mixer, the body, and the n-gram embedding on its layer.</summary>
    public static IEnumerable<ulong> AttentionArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        IEnumerable<ulong> r = GpuHcMixer.ArenaRequests(f, c, $"blk.{layer}.hc_attn_", inject: true);
        r = r.Concat(c.Linear!.IsRecurrent(layer)
            ? GpuDeltaNetBlock.ArenaRequests(f, c, layer)
            : GpuQsaAttention.ArenaRequests(f, c, layer));
        return c.Qwen4!.PleLayer == layer ? r.Concat(GpuPle.ArenaRequests(f, c, layer)) : r;
    }

    /// <summary>Weight-arena requests of layer <paramref name="layer"/>'s FFN block in upload order: the mixer, the
    /// router, the shared expert.</summary>
    public static IEnumerable<ulong> FfnArenaRequests(GgufFile f, ModelConfig c, int layer) =>
        GpuHcMixer.ArenaRequests(f, c, $"blk.{layer}.hc_ffn_", inject: true)
            .Concat(GpuMoeBlock.ArenaRequests(f, c, layer))
            .Concat(c.HasSharedExpert ? GpuSharedExpertBlock.ArenaRequests(f, c, layer) : []);

    /// <summary>Weight-arena requests of the output head: its mixer, then the output matrix.</summary>
    public static IEnumerable<ulong> HeadArenaRequests(GgufFile f, ModelConfig c)
    {
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        return GpuHcMixer.ArenaRequests(f, c, "output_hc_", inject: false).Append((ulong)t.ByteSize);
    }

    /// <summary>VRAM of one session's state for layer <paramref name="layer"/>: K/V and the indexer keys of an
    /// attention layer, or the recurrent state (with the n-gram conv history on the PLE layer) times
    /// (1 + checkpoints).</summary>
    public static ulong SessionBytes(ModelConfig c, int layer, int contextSize) =>
        c.Linear!.IsRecurrent(layer)
            ? GpuDeltaNetStateLayer.TotalBytesFor(c.Linear, PleStateFloats(c, layer))
            : GpuQsaKvLayer.BytesFor(c, contextSize);

    /// <summary>VRAM floats of the n-gram conv history on layer <paramref name="layer"/> (0 elsewhere).</summary>
    public static long PleStateFloats(ModelConfig c, int layer) =>
        c.Qwen4!.PleLayer == layer ? (long)c.Qwen4.PleConvHistory * c.HiddenWidth : 0;

    /// <summary>Matrices of layer <paramref name="layer"/> that need GPU kernels.</summary>
    public static IEnumerable<string> MatrixNames(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        var names = new List<string>();
        foreach (string m in new[] { "hc_attn_down_inject", "hc_attn_down", "hc_attn_inject", "hc_attn_up",
                     "hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject", "hc_ffn_up", "indexer.q_proj",
                     "indexer.k_proj", "ple_key", "ple_value", "ffn_gate_inp" })
        {
            if (f.FindTensor(p + m + ".weight") is not null)
            {
                names.Add(p + m + ".weight");
            }
        }
        names.AddRange(GpuQwen35Blocks.MatrixNames(f, c, layer));
        if (c.HasSharedExpert)
        {
            names.AddRange(GpuSharedExpertBlock.MatrixNames(layer));
        }
        return names;
    }
}

/// <summary>One hyper-connection mixer on the GPU (see <see cref="CpuHcMixer"/>): per-stream RMSNorm (grouped
/// rmsnorm.hlsl), the down (+ inject) projection, lo = silu(down / hc) (hc_lo.hlsl), gate = W_up · lo, and the mixed
/// input mean_s(xn_s * sigmoid(gate_s)) (hc_mix.hlsl). <see cref="Combine"/> adds a block output into every stream with
/// the weights 2 sigmoid(inject / hc) (hc_combine.hlsl). Scratch: the backend's HcXn, HcDown, HcLo and HcGate.</summary>
public sealed class GpuHcMixer
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _gamma;
    private readonly GpuWeight _down, _up, _inject;
    private readonly bool _merged, _hasInject;
    private readonly int _hc, _lr, _nEmbd;

    /// <summary><paramref name="prefix"/>: "blk.N.hc_attn_", "blk.N.hc_ffn_" or "output_hc_" (no inject).</summary>
    public GpuHcMixer(GpuBackend backend, GgufFile f, string prefix, bool inject)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        Qwen4Config q = c.Qwen4!;
        _hc = q.HcCount;
        _lr = q.HcLowRank;
        _nEmbd = c.EmbeddingLength;
        int hcDim = c.HiddenWidth;
        _hasInject = inject;
        _gamma = backend.UploadVectors(f, prefix + "norm", hcDim, prefix + "norm.weight");
        if (inject && f.FindTensor(prefix + "down_inject.weight") is not null)
        {
            _merged = true;
            _down = GpuWeight.Upload(backend, f, prefix + "down_inject.weight", hcDim, _lr + _hc);
        }
        else
        {
            _down = GpuWeight.Upload(backend, f, prefix + "down.weight", hcDim, _lr);
            if (inject)
            {
                _inject = GpuWeight.Upload(backend, f, prefix + "inject.weight", hcDim, _hc);
            }
        }
        _up = GpuWeight.Upload(backend, f, prefix + "up.weight", _lr, hcDim);
    }

    /// <summary>Weight-arena requests of a mixer in upload order.</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, string prefix, bool inject)
    {
        yield return (ulong)c.HiddenWidth * 4;
        if (inject && f.FindTensor(prefix + "down_inject.weight") is { } merged)
        {
            yield return GpuWeight.UploadBytes(merged);
        }
        else
        {
            yield return GpuWeight.UploadBytes(f.GetTensor(prefix + "down.weight"));
            if (inject)
            {
                yield return GpuWeight.UploadBytes(f.GetTensor(prefix + "inject.weight"));
            }
        }
        yield return GpuWeight.UploadBytes(f.GetTensor(prefix + "up.weight"));
    }

    /// <summary>Normalizes the streams of <paramref name="count"/> tokens of <paramref name="r"/> from token
    /// <paramref name="token"/> on into the backend's HcXn at token <paramref name="dst"/>.</summary>
    public void Normalize(GpuBufferRange r, int token, int count, int dst)
    {
        ModelConfig c = _b.Config;
        ulong row = (ulong)c.HiddenWidth * 4;
        _b.Kernels.RmsNormGrouped(r, _gamma, _b.HcXn!.Slice((ulong)dst * row, (ulong)count * row), count * _hc,
            _nEmbd, c.RmsEps, row0: token * _hc, groups: _hc);
    }

    /// <summary>The mixed input of the <paramref name="n"/> normalized tokens in HcXn, into
    /// <paramref name="mixed"/> [n x n_embd]; with an inject matrix, also the combine weights (kept in HcDown until
    /// <see cref="Combine"/>).</summary>
    public void MixNormalized(int n, GpuBufferRange mixed)
    {
        GpuBackend b = _b;
        GpuKernels k = b.Kernels;
        _down.MatMul(k, b.HcXn!, n, b.HcDown!);
        if (_hasInject && !_merged)
        {
            _inject.MatMul(k, b.HcXn!, n, b.HcDown!.Slice((ulong)n * (ulong)_lr * 4));
        }
        k.HcLo(b.HcDown!, _merged ? _lr + _hc : _lr, b.HcLo!, n, _lr, _hc);
        _up.MatMul(k, b.HcLo!, n, b.HcGate!);
        k.HcMix(b.HcXn!, b.HcGate!, mixed, n, _nEmbd, _hc);
    }

    /// <summary>Mixes the residual <paramref name="r"/> of <paramref name="n"/> tokens into <paramref name="mixed"/>.</summary>
    public void Mix(GpuBufferRange r, int n, GpuBufferRange mixed)
    {
        Normalize(r, 0, n, 0);
        MixNormalized(n, mixed);
    }

    /// <summary>R[t, s] += y[t] * 2 sigmoid(inject[t, s] / hc), with the inject rows of the last <see cref="Mix"/>.</summary>
    public void Combine(GpuBufferRange y, int n, GpuBufferRange r)
    {
        if (!_hasInject)
        {
            throw new InvalidOperationException("The head mixer has no inject weights");
        }
        if (_merged)
        {
            _b.Kernels.HcCombine(y, _b.HcDown!, _lr + _hc, _lr, r, n, _nEmbd, _hc);
        }
        else
        {
            _b.Kernels.HcCombine(y, _b.HcDown!.Slice((ulong)n * (ulong)_lr * 4), _hc, 0, r, n, _nEmbd, _hc);
        }
    }
}

/// <summary>KV storage of a Qwen4 QSA layer in VRAM (see <see cref="CpuQsaKvLayer"/>): the fp16 K/V cache, the raw
/// indexer keys [capacity x dim] and the pooled keys [capacity / ratio + 1 x dim], both fp16. Pools are fixed relative
/// to position 0, so a truncation leaves stale pools past the new end, which the next batch that completes them
/// rebuilds.</summary>
public sealed class GpuQsaKvLayer : IKvLayer
{
    public GpuQsaKvLayer(GpuDevice device, int layer, int capacity, ModelConfig c)
    {
        Kv = new GpuKvLayer(device, layer, capacity, c.KvDim);
        try
        {
            Qwen4Config q = c.Qwen4!;
            int dim = Math.Max(1, q.IndexerDim);
            Raw = device.CreateBuffer((ulong)capacity * (ulong)dim * 2, GpuBufferKind.Device, $"idx.{layer}.raw");
            Pooled = device.CreateBuffer(PooledBytes(c, capacity), GpuBufferKind.Device, $"idx.{layer}.pooled");
        }
        catch
        {
            Kv.Dispose();
            Raw?.Dispose();
            throw;
        }
    }

    public GpuKvLayer Kv { get; }
    public GpuBuffer Raw { get; }
    public GpuBuffer Pooled { get; }
    public int Capacity => Kv.Capacity;
    public string Device => "gpu";
    public long Bytes => Kv.Bytes + (long)Raw.Size + (long)Pooled.Size;

    private static ulong PooledBytes(ModelConfig c, int capacity)
    {
        Qwen4Config q = c.Qwen4!;
        return (ulong)(capacity / Math.Max(1, q.CompressRatio) + 1) * (ulong)Math.Max(1, q.IndexerDim) * 2;
    }

    /// <summary>VRAM of one layer at <paramref name="capacity"/> positions.</summary>
    public static ulong BytesFor(ModelConfig c, int capacity)
    {
        ulong kv = GpuKvLayer.BytesFor(capacity, c.KvDim);
        Qwen4Config q = c.Qwen4!;
        return q.IndexerHeads == 0 ? kv
            : kv + (ulong)capacity * (ulong)q.IndexerDim * 2 + PooledBytes(c, capacity);
    }

    public void Dispose()
    {
        Kv.Dispose();
        Raw.Dispose();
        Pooled.Dispose();
    }
}

/// <summary>Qwen4's gated attention with QSA on the GPU (see <see cref="CpuQsaAttention"/> for the math): the
/// [q | gate], k and v projections of the mixed input, QK norms + partial RoPE + the fp16 KV store
/// (gated_qk_norm_rope.hlsl), the indexer's raw keys (qsa_store.hlsl) and the pools they complete (qsa_pool.hlsl).
/// Below position (top / ratio + 1) x ratio - 1 every pool is kept, so the layer runs the dense attention (own kernel
/// or DirectML). From there each token scores the pools it sees (qsa_query, qsa_score), selects its top pools plus its
/// incomplete one (qsa_select.hlsl) and attends to exactly those cells (attn.hlsl SPARSE). Then attn *
/// sigmoid(gate) and the output projection into <see cref="GpuBackend.Y"/>.</summary>
public sealed class GpuQsaAttention
{
    private readonly GpuBackend _b;
    private readonly Qwen4Config _q;
    private readonly GpuBufferRange _qkNorm, _idxNorms;
    private readonly GpuWeight _wq, _wk, _wv, _wo, _iq, _ik;
    private readonly bool _qsa;
    private readonly int _layer;

    public GpuQsaAttention(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        _layer = layer;
        ModelConfig c = backend.Config;
        _q = c.Qwen4!;
        if (c.HeadDim is not (64 or 128 or 256))
        {
            throw new NotSupportedException($"GPU attention supports head_dim 64, 128 or 256, not {c.HeadDim}");
        }
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength;
        _qkNorm = backend.UploadVectors(f, p + "attn_qk_norm", c.HeadDim, p + "attn_q_norm.weight", p + "attn_k_norm.weight");
        _wq = GpuWeight.Upload(backend, f, p + "attn_q.weight", nEmbd, 2 * c.QDim);
        _wk = GpuWeight.Upload(backend, f, p + "attn_k.weight", nEmbd, c.KvDim);
        _wv = GpuWeight.Upload(backend, f, p + "attn_v.weight", nEmbd, c.KvDim);
        _wo = GpuWeight.Upload(backend, f, p + "attn_output.weight", c.QDim, nEmbd);
        _qsa = HasIndexer(f, c, layer);
        if (_qsa)
        {
            int dim = _q.IndexerDim;
            CheckIndexer(c);
            _iq = GpuWeight.Upload(backend, f, p + "indexer.q_proj.weight", nEmbd, _q.IndexerHeads * dim);
            _ik = GpuWeight.Upload(backend, f, p + "indexer.k_proj.weight", nEmbd, dim);
            _idxNorms = backend.UploadVectors(f, p + "indexer_norms", dim, p + "indexer.q_norm.weight",
                p + "indexer.k_norm.weight");
        }
    }

    private static bool HasIndexer(GgufFile f, ModelConfig c, int layer) =>
        c.Qwen4!.IsQsa(layer) && f.FindTensor($"blk.{layer}.indexer.k_proj.weight") is not null;

    /// <summary>Throws when the GPU QSA kernels do not cover the indexer's shapes.</summary>
    public static void CheckIndexer(ModelConfig c)
    {
        Qwen4Config q = c.Qwen4!;
        int dim = q.IndexerDim;
        if (dim < 32 || dim > 512 || !System.Numerics.BitOperations.IsPow2(dim) || dim < c.RopeDims ||
            q.IndexerHeads > 8)
        {
            throw new NotSupportedException(
                $"GPU QSA supports power-of-two indexer dims from 32 to 512 (at least the rope dims) and up to 8 " +
                $"indexer heads (dim {dim}, heads {q.IndexerHeads}, rope {c.RopeDims})");
        }
    }

    /// <summary>Weight-arena requests in upload order.</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        yield return (ulong)c.HeadDim * 8;
        foreach (string n in new[] { "attn_q", "attn_k", "attn_v", "attn_output" })
        {
            yield return (ulong)f.GetTensor(p + n + ".weight").ByteSize;
        }
        if (HasIndexer(f, c, layer))
        {
            yield return GpuWeight.UploadBytes(f.GetTensor(p + "indexer.q_proj.weight"));
            yield return GpuWeight.UploadBytes(f.GetTensor(p + "indexer.k_proj.weight"));
            yield return (ulong)c.Qwen4!.IndexerDim * 8;
        }
    }

    public IKvLayer CreateKvLayer(int capacity)
    {
        _b.RopeTable(capacity);
        if (_qsa)
        {
            _b.EnsureQsaScratch(capacity);
        }
        _b.CheckKvBudget(GpuQsaKvLayer.BytesFor(_b.Config, capacity));
        return new GpuQsaKvLayer(_b.Device, _layer, capacity, _b.Config);
    }

    /// <summary>Records the layer for the <paramref name="n"/> mixed tokens in <see cref="GpuBackend.Norm"/>; writes
    /// the output to <paramref name="output"/> [n x n_embd].</summary>
    public void Record(int n, in BlockContext ctx, GpuBufferRange output)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        GpuKernels k = b.Kernels;
        var layer = (GpuQsaKvLayer)ctx.Kv[_layer];
        GpuKvLayer kv = layer.Kv;
        int pos0 = ctx.Pos0;
        if (pos0 + n > kv.Capacity)
        {
            throw new InvalidOperationException($"Context overflow: {pos0 + n} > {kv.Capacity}");
        }
        Qwen4Config q = _q;
        bool sparse = _qsa && !CpuQsaAttention.ForceDense && pos0 + n - 1 >= CpuQsaAttention.SparseFrom(q);
        GpuBuffer qg = b.Qkvz!;
        GpuBufferRange rope = b.RopeTable(kv.Capacity);
        _wq.MatMul(k, b.Norm, n, qg);
        _wk.MatMul(k, b.Norm, n, b.K);
        _wv.MatMul(k, b.Norm, n, b.V);
        k.GatedQkNormRope(qg, b.Q, b.K, b.V, _qkNorm, rope, kv.K, kv.V, n, pos0, c.HeadCount, c.HeadCountKv,
            c.HeadDim, c.RopeDims, c.RmsEps, GpuBackend.RoundQueryLikeCpu && n < 64);
        if (_qsa)
        {
            int dim = q.IndexerDim, ratio = q.CompressRatio;
            _ik.MatMul(k, b.Norm, n, b.IdxK!);
            k.QsaStore(b.IdxK!, layer.Raw, n, pos0, dim);
            int first = pos0 / ratio, last = (pos0 + n) / ratio;
            if (last > first)
            {
                k.QsaPool(layer.Raw, _idxNorms.Slice((ulong)dim * 4, (ulong)dim * 4), rope, layer.Pooled, first,
                    last - first, ratio, dim, c.RopeDims, c.RmsEps);
            }
        }
        if (sparse)
        {
            int dim = q.IndexerDim, ratio = q.CompressRatio;
            _iq.MatMul(k, b.Norm, n, b.IdxQ!);
            k.QsaQuery(b.IdxQ!, _idxNorms.Slice(0, (ulong)dim * 4), rope, n, pos0, q.IndexerHeads, dim, c.RopeDims,
                c.RmsEps);
            k.QsaScore(b.IdxQ!, layer.Pooled, b.IdxScores!, n, pos0, ratio, q.IndexerHeads, dim, b.QsaScoreStride,
                1.0f / MathF.Sqrt(dim));
            k.QsaSelect(b.IdxScores!, b.IdxSel!, b.IdxCount!, n, pos0, ratio, q.TopPools, b.QsaScoreStride,
                b.QsaSelStride);
            k.SparseAttention(b.Q, kv.K, kv.V, b.IdxSel!, b.IdxCount!, b.QsaSelStride, b.Att, b.Partials,
                b.AttentionSlots, n, c.HeadCount, c.HeadCountKv, c.HeadDim, kv.Capacity);
        }
        else
        {
            k.Attention(b.Q, kv.K, kv.V, b.Att, b.Partials, b.AttentionSlots, n, pos0, c.HeadCount, c.HeadCountKv,
                c.HeadDim);
        }
        k.SigmoidGate(qg, b.Att, n, c.QDim, c.HeadDim);
        _wo.MatMul(k, b.Att, n, output);
    }
}

/// <summary>Qwen4's n-gram embedding (PLE) on the GPU (see <see cref="CpuPle"/>). The host hashes each token's rows
/// and dequantizes just those rows of the n-gram table from the mmap (16 rows of 128 for Qwen4-35B-A3B: 88 bytes each in
/// Q5_0), then uploads them through a staging buffer: the table itself never reaches VRAM. The GPU computes the key
/// and value projections, the per-stream gate (ple_gate.hlsl) and the dilated conv with the residual add
/// (ple_conv.hlsl). The conv history lives in VRAM after the layer's DeltaNet state and the last token ids on the host
/// side of it (<see cref="GpuDeltaNetStateLayer.Extra"/>, <see cref="GpuDeltaNetStateLayer.Host"/>), so both follow
/// its checkpoints.</summary>
public sealed unsafe class GpuPle : IDisposable
{
    private readonly GpuBackend _b;
    private readonly Qwen4Config _q;
    private readonly GgufTensor _table;
    private readonly byte* _tableData;
    private readonly long _tableRowBytes;
    private readonly float _tableScale;
    private readonly GpuWeight _key, _value;
    private readonly GpuBufferRange _gammas, _taps;
    private readonly bool _roundInputs;
    private readonly GpuBuffer _emb, _normed;
    private readonly GpuBuffer[] _staging = new GpuBuffer[2];
    private int _stagingIndex;
    private readonly int _layer;

    public GpuPle(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        _layer = layer;
        ModelConfig c = backend.Config;
        _q = c.Qwen4!;
        Qwen4Config q = _q;
        int nEmbd = c.EmbeddingLength, hcDim = c.HiddenWidth, embDim = q.PleEmbedDim;
        string p = $"blk.{layer}.";
        CheckShapes(c);
        _table = f.GetTensor("per_layer_token_embd.weight");
        if (_table.Ne(0) != q.PleHeadDim || !Dequant.IsSupported(_table.Type))
        {
            throw new NotSupportedException($"per_layer_token_embd: {_table} (expected rows of {q.PleHeadDim})");
        }
        long tableRows = _table.Ne(1);
        for (int h = 0; h < q.PleHeads; h++)
        {
            if (q.PleHeadOffsets[h] + q.PleHeadVocab[h] > (ulong)tableRows)
            {
                throw new InvalidDataException($"PLE head {h} reaches past the {tableRows} table rows");
            }
        }
        _tableData = f.TensorData(_table);
        _tableRowBytes = _table.ByteSize / tableRows;
        _tableScale = f.FindTensor("per_layer_token_embd.scale") is { } scale
            ? *(float*)f.TensorData(scale)
            : 1.0f;
        _key = GpuWeight.Upload(backend, f, p + "ple_key.weight", embDim, hcDim);
        _value = GpuWeight.Upload(backend, f, p + "ple_value.weight", embDim, nEmbd);
        _gammas = backend.UploadVectors(f, p + "ple_norms", hcDim, p + "ple_norm_key.weight",
            p + "ple_norm_query.weight", p + "ple_norm_conv.weight");
        GgufTensor conv = f.GetTensor(p + "ple_conv1d.weight");
        if (conv.ElementCount != (long)hcDim * q.PleConvKernel || conv.Ne(0) != q.PleConvKernel ||
            conv.Type is not (GgmlType.F32 or GgmlType.F16))
        {
            throw new InvalidDataException($"{conv.Name}: expected F32/F16 [{q.PleConvKernel} x {hcDim}], got {conv}");
        }
        _taps = backend.UploadAsF32(f, conv);
        _roundInputs = conv.Type == GgmlType.F16;
        ulong b = (ulong)backend.MaxBatch * 4;
        var created = new List<GpuBuffer>();
        try
        {
            _emb = Track(backend.Device.CreateBuffer(b * (ulong)embDim, GpuBufferKind.Device, "ple-emb"));
            _normed = Track(backend.Device.CreateBuffer(b * (ulong)hcDim, GpuBufferKind.Device, "ple-normed"));
            for (int i = 0; i < _staging.Length; i++)
            {
                _staging[i] = Track(backend.Device.CreateBuffer(b * (ulong)embDim, GpuBufferKind.HostVisible, $"ple-in-{i}"));
            }
        }
        catch
        {
            foreach (GpuBuffer x in created)
            {
                x.Dispose();
            }
            throw;
        }

        GpuBuffer Track(GpuBuffer x)
        {
            created.Add(x);
            return x;
        }
    }

    /// <summary>Throws when the GPU kernels do not cover the n-gram embedding's shapes.</summary>
    public static void CheckShapes(ModelConfig c)
    {
        Qwen4Config q = c.Qwen4!;
        if (q.PleConvKernel is < 2 or > 8 || q.PleConvHistory > 64 || q.PleEmbedDim % 32 != 0 ||
            c.EmbeddingLength % 4 != 0)
        {
            throw new NotSupportedException(
                $"GPU n-gram embedding: conv kernel {q.PleConvKernel} (2-8), history {q.PleConvHistory} (at most 64), " +
                $"embedding {q.PleEmbedDim} (a multiple of 32)");
        }
    }

    /// <summary>Weight-arena requests in upload order.</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        yield return GpuWeight.UploadBytes(f.GetTensor(p + "ple_key.weight"));
        yield return GpuWeight.UploadBytes(f.GetTensor(p + "ple_value.weight"));
        yield return (ulong)c.HiddenWidth * 12;
        yield return (ulong)c.HiddenWidth * (ulong)c.Qwen4!.PleConvKernel * 4;
    }

    /// <summary>VRAM of the embedding and conv-input buffers (the staging is host memory).</summary>
    public static ulong ScratchBytes(ModelConfig c, int maxBatch) =>
        (ulong)Math.Max(1, maxBatch) * 4 * (ulong)(c.Qwen4!.PleEmbedDim + c.HiddenWidth);

    /// <summary>Host-side ints of the session state: the last ngram_size - 1 token ids (+ 1, 0 = none).</summary>
    public int HostInts => _q.PleNgramSize - 1;

    /// <summary>VRAM floats of the session state: the conv history.</summary>
    public long StateFloats => (long)_q.PleConvHistory * _b.Config.HiddenWidth;

    /// <summary>Records the n-gram embedding of <paramref name="tokens"/> into the residual (Hidden) and moves the
    /// state on by n tokens.</summary>
    public void Record(ReadOnlySpan<int> tokens, GpuDeltaNetStateLayer st)
    {
        int n = tokens.Length;
        if (n == 0)
        {
            throw new InvalidOperationException($"Layer {_layer}: the n-gram embedding needs the batch's token ids");
        }
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        Qwen4Config q = _q;
        GpuKernels k = b.Kernels;
        int heads = q.PleHeads, headDim = q.PleHeadDim, embDim = q.PleEmbedDim, nPrev = q.PleNgramSize - 1;
        long t0 = CpuProfiler.Start();
        Span<int> host = st.Host;
        Span<int> prev = stackalloc int[nPrev];
        for (int i = 0; i < nPrev; i++)
        {
            prev[i] = host[i] - 1;
        }
        int[] rows = new int[n * heads];
        CpuPle.HashRows(q, tokens, prev, rows);

        // Gather the rows on the host straight into a staging buffer, then copy them in on the queue.
        GpuBuffer staging = _staging[_stagingIndex];
        _stagingIndex = (_stagingIndex + 1) % _staging.Length;
        if (staging.Epoch == b.Device.OpenEpoch)
        {
            b.Submit("ple upload");
        }
        if (!b.Device.IsComplete(staging.LastUseFence))
        {
            b.Device.Wait(staging.LastUseFence);
        }
        float* dst = (float*)staging.MappedPointer;
        byte* table = _tableData;
        long rowBytes = _tableRowBytes;
        GgmlType type = _table.Type;
        float scale = _tableScale;
        void Gather(int i)
        {
            float* d = dst + (long)i * headDim;
            if (scale == 1.0f)
            {
                Dequant.Row(type, table + rows[i] * rowBytes, d, headDim);
                return;
            }
            float* tmp = stackalloc float[headDim];
            Dequant.Row(type, table + rows[i] * rowBytes, tmp, headDim);
            for (int j = 0; j < headDim; j++)
            {
                d[j] = tmp[j] * scale;
            }
        }
        if (rows.Length >= 256)
        {
            Parallel.For(0, rows.Length, Gather);
        }
        else
        {
            for (int i = 0; i < rows.Length; i++)
            {
                Gather(i);
            }
        }
        ulong bytes = (ulong)n * (ulong)embDim * 4;
        b.Device.Copy(_emb.Slice(0, bytes), staging.Slice(0, bytes));
        CpuProfiler.Stop("ple.gather", t0);

        _key.MatMul(k, _emb, n, b.HcXn!);
        _value.MatMul(k, _emb, n, b.Y!);
        k.PleGate(b.Hidden, b.HcXn!, b.Y!, _gammas, b.HcGate!, _normed, n, c.EmbeddingLength, q.HcCount, c.RmsEps);
        k.PleConv(_normed, b.HcGate!, _taps, b.Hidden, st.Extra, n, c.HiddenWidth, q.PleConvKernel, q.PleNgramSize,
            _roundInputs);

        // The last token ids move on with the state.
        for (int i = 0; i < nPrev; i++)
        {
            int back = n - nPrev + i;
            prev[i] = back >= 0 ? tokens[back] + 1 : host[i + n];
        }
        prev.CopyTo(host);
    }

    public void Dispose()
    {
        _emb.Dispose();
        _normed.Dispose();
        foreach (GpuBuffer s in _staging)
        {
            s.Dispose();
        }
    }
}

/// <summary>A Qwen4 token mixer on the GPU: (the n-gram embedding on the PLE layer,) the hyper-connection mix, a Gated
/// DeltaNet (sigmoid gate) or QSA gated attention body, and the combine into every stream.</summary>
public sealed class GpuQwen4AttnBlock : IAttentionBlock
{
    private readonly GpuBackend _b;
    private readonly GpuHcMixer _mix;
    private readonly GpuDeltaNetBlock? _deltaNet;
    private readonly GpuQsaAttention? _attn;
    private readonly GpuPle? _ple;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "gpu";

    public GpuQwen4AttnBlock(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        bool recurrent = c.Linear!.IsRecurrent(layer);
        if (c.Qwen4!.PleLayer == layer && !recurrent)
        {
            throw new NotSupportedException($"The n-gram embedding layer {layer} must be a recurrent layer");
        }
        // Upload order as GpuQwen4Blocks.AttentionArenaRequests.
        _mix = new GpuHcMixer(backend, f, $"blk.{layer}.hc_attn_", inject: true);
        if (recurrent)
        {
            _deltaNet = new GpuDeltaNetBlock(backend, f, layer, qwen4: true);
        }
        else
        {
            _attn = new GpuQsaAttention(backend, f, layer);
        }
        if (c.Qwen4.PleLayer == layer)
        {
            _ple = new GpuPle(backend, f, layer);
        }
    }

    public IKvLayer CreateKvLayer(int capacity)
    {
        if (_attn is not null)
        {
            return _attn.CreateKvLayer(capacity);
        }
        LinearAttentionConfig lc = _b.Config.Linear!;
        long extra = _ple?.StateFloats ?? 0;
        _b.CheckKvBudget(GpuDeltaNetStateLayer.TotalBytesFor(lc, extra));
        return new GpuDeltaNetStateLayer(_b, Layer, capacity, lc, extra, _ple?.HostInts ?? 0);
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        int n = hidden.NTokens;
        GpuBackend b = _b;
        b.EnsureOnGpu(hidden);
        if (_deltaNet is not null)
        {
            var st = (GpuDeltaNetStateLayer)ctx.Kv[Layer];
            if (st.Position != ctx.Pos0)
            {
                throw new InvalidOperationException(
                    $"Layer {Layer}: recurrent state holds {st.Position} tokens, the batch starts at {ctx.Pos0}");
            }
            st.BeginUpdate();
            _ple?.Record(ctx.Tokens.Span, st);
            _mix.Mix(b.Hidden, n, b.Norm);
            _deltaNet.Record(n, st.Conv, st.State, b.Y!);
            _mix.Combine(b.Y!, n, b.Hidden);
            hidden.MarkOnDevice(b);
            // Prompt batches leave a checkpoint behind (KvCache.Truncate can return to it); decode steps do not.
            st.Advance(n, checkpoint: ctx.Checkpoint);
            return;
        }
        _mix.Mix(b.Hidden, n, b.Norm);
        _attn!.Record(n, ctx, b.Y!);
        _mix.Combine(b.Y!, n, b.Hidden);
        hidden.MarkOnDevice(b);
    }

    public void Dispose() => _ple?.Dispose();
}

/// <summary>A Qwen4 FFN on the GPU: the hyper-connection mix, the routed experts (any expert mode) plus the gated
/// shared expert into <see cref="GpuBackend.Y"/>, and the combine.</summary>
public sealed class GpuQwen4FfnBlock : IBlockExecutor
{
    private readonly GpuBackend _b;
    private readonly GpuHcMixer _mix;
    private readonly IBlockExecutor _inner;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Moe;
    public string Device => "gpu";

    /// <summary>The routed-expert block (tests, expert statistics).</summary>
    public GpuMoeBlock Routed { get; }

    public GpuQwen4FfnBlock(GpuBackend backend, GpuMoeShared moe, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        _mix = new GpuHcMixer(backend, f, $"blk.{layer}.hc_ffn_", inject: true);
        Routed = new GpuMoeBlock(backend, moe, f, layer);
        _inner = backend.Config.HasSharedExpert ? new GpuSharedExpertBlock(backend, f, layer, Routed) : Routed;
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        int n = hidden.NTokens;
        b.EnsureOnGpu(hidden);
        _mix.Mix(b.Hidden, n, b.Norm);
        if (!c.HasSharedExpert)
        {
            b.Kernels.Zero(b.Y!.Slice(0, (ulong)n * (ulong)c.EmbeddingLength * 4));
        }
        _inner.Run(hidden, ctx); // routed (+ shared) experts into Y
        _mix.Combine(b.Y!, n, b.Hidden);
        hidden.MarkOnDevice(b);
    }

    public void Dispose() => _inner.Dispose();
}

/// <summary>Qwen4's output head on the GPU: the final hyper-connection mixer (in place of output_norm) for the
/// requested rows, then the output projection; logits are read back like <see cref="GpuOutputHead"/>.</summary>
public sealed unsafe class GpuQwen4Head : IOutputHead
{
    private const int MaxRowsPerPass = 32;

    private readonly GpuBackend _b;
    private readonly GpuHcMixer _mix;
    private readonly GpuWeight _w;
    private readonly GpuBuffer _mixed;
    private readonly GpuBuffer _logits;
    private readonly GpuBuffer _readback;

    public GpuQwen4Head(GpuBackend backend, GgufFile f)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        _mix = new GpuHcMixer(backend, f, "output_hc_", inject: false);
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        _w = GpuWeight.Upload(backend, f, t.Name, c.EmbeddingLength, checked((int)t.Ne(1)));
        if (_w.Rows < c.VocabSize)
        {
            throw new InvalidDataException($"{t.Name} has {_w.Rows} rows, vocabulary has {c.VocabSize}");
        }
        int rows = Math.Min(MaxRowsPerPass, backend.MaxBatch);
        _mixed = backend.Device.CreateBuffer((ulong)rows * (ulong)c.EmbeddingLength * 4, GpuBufferKind.Device, "head-mixed");
        _logits = backend.Device.CreateBuffer((ulong)rows * (ulong)_w.Rows * 4, GpuBufferKind.Device, "logits");
        _readback = backend.Device.CreateBuffer((ulong)rows * (ulong)_w.Rows * 4, GpuBufferKind.Readback, "logits-readback");
    }

    public void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits)
    {
        ModelConfig c = _b.Config;
        int stride = _w.Rows, vocab = c.VocabSize, m = rows.Length;
        if (logits.Length < (long)m * vocab)
        {
            throw new ArgumentException($"Logits buffer too small: {logits.Length} < {m} x {vocab}");
        }
        _b.EnsureOnGpu(hidden);
        GpuKernels k = _b.Kernels;
        int perPass = (int)(_mixed.Size / ((ulong)c.EmbeddingLength * 4));
        for (int done = 0; done < m;)
        {
            int count = Math.Min(perPass, m - done);
            for (int i = 0; i < count;)
            {
                int run = 1;
                while (i + run < count && rows[done + i + run] == rows[done + i] + run)
                {
                    run++;
                }
                int row = rows[done + i];
                if ((uint)row >= (uint)hidden.NTokens)
                {
                    throw new ArgumentOutOfRangeException(nameof(rows), $"row {row} of {hidden.NTokens}");
                }
                _mix.Normalize(_b.Hidden, row, run, i);
                i += run;
            }
            _mix.MixNormalized(count, _mixed);
            _w.MatMul(k, _mixed, count, _logits);
            ulong bytes = (ulong)count * (ulong)stride * 4;
            _b.Device.Copy(_readback.Slice(0, bytes), _logits.Slice(0, bytes));
            long t0 = CpuProfiler.Start();
            _b.WaitSpin(_b.Submit("logits"));
            CpuProfiler.Stop("gpu.wait-logits", t0);
            for (int r = 0; r < count; r++)
            {
                new ReadOnlySpan<float>((float*)_readback.MappedPointer + (long)r * stride, vocab)
                    .CopyTo(logits.Slice((done + r) * vocab, vocab));
            }
            done += count;
        }
    }

    public void Dispose()
    {
        _mixed.Dispose();
        _logits.Dispose();
        _readback.Dispose();
    }
}
