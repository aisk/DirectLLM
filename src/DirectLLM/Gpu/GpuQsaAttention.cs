using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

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
