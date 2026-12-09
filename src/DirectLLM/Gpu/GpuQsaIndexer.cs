using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Qwen4's QSA on the GPU (see <see cref="CpuQsaAttention"/> for the math): the key selector of a
/// <see cref="GpuGatedAttention"/> body. Every Qwen4 attention layer keeps its K/V in a <see cref="GpuQsaKvLayer"/>;
/// a layer with indexer weights also stores the indexer's raw keys of each batch (qsa_store.hlsl) and the pools they
/// complete (qsa_pool.hlsl). Below position (top / ratio + 1) x ratio - 1 every pool is kept, so the layer runs the
/// dense attention (own kernel or DirectML). From there each token scores the pools it sees (qsa_query, qsa_score) and
/// selects its top pools plus its incomplete one (qsa_select.hlsl); the body then attends to exactly those cells.</summary>
public sealed class GpuQsaIndexer
{
    private readonly GpuBackend _b;
    private readonly Qwen4Config _q;
    private readonly GpuBufferRange _idxNorms;
    private readonly GpuWeight _iq, _ik;
    private readonly bool _indexer;
    private readonly int _layer;

    public GpuQsaIndexer(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        _layer = layer;
        ModelConfig c = backend.Config;
        _q = c.Qwen4!;
        _indexer = HasIndexer(f, c, layer);
        if (_indexer)
        {
            string p = $"blk.{layer}.";
            int dim = _q.IndexerDim, nEmbd = c.EmbeddingLength;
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

    /// <summary>Weight-arena requests in upload order (after <see cref="GpuGatedAttention.ArenaRequests"/>).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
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
        if (_indexer)
        {
            _b.EnsureQsaScratch(capacity);
        }
        _b.CheckKvBudget(GpuQsaKvLayer.BytesFor(_b.Config, capacity));
        return new GpuQsaKvLayer(_b.Device, _layer, capacity, _b.Config);
    }

    /// <summary>Records the indexer for the batch after its K/V were stored: the raw keys of the <paramref name="n"/>
    /// tokens of <paramref name="input"/> and the pools they complete, and past the dense range the per-token
    /// selection into the backend's IdxSel / IdxCount. Returns whether the batch attends sparsely.</summary>
    public bool Select(GpuBufferRange input, int n, int pos0, GpuQsaKvLayer layer, GpuBufferRange rope)
    {
        if (!_indexer)
        {
            return false;
        }
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        GpuKernels k = b.Kernels;
        Qwen4Config q = _q;
        int dim = q.IndexerDim, ratio = q.CompressRatio;
        _ik.MatMul(k, input, n, b.IdxK!);
        k.QsaStore(b.IdxK!, layer.Raw, n, pos0, dim);
        int first = pos0 / ratio, last = (pos0 + n) / ratio;
        if (last > first)
        {
            k.QsaPool(layer.Raw, _idxNorms.Slice((ulong)dim * 4, (ulong)dim * 4), rope, layer.Pooled, first,
                last - first, ratio, dim, c.RopeDims, c.RmsEps);
        }
        if (CpuQsaAttention.ForceDense || pos0 + n - 1 < CpuQsaAttention.SparseFrom(q))
        {
            return false;
        }
        _iq.MatMul(k, input, n, b.IdxQ!);
        k.QsaQuery(b.IdxQ!, _idxNorms.Slice(0, (ulong)dim * 4), rope, n, pos0, q.IndexerHeads, dim, c.RopeDims,
            c.RmsEps);
        k.QsaScore(b.IdxQ!, layer.Pooled, b.IdxScores!, n, pos0, ratio, q.IndexerHeads, dim, b.QsaScoreStride,
            1.0f / MathF.Sqrt(dim));
        k.QsaSelect(b.IdxScores!, b.IdxSel!, b.IdxCount!, n, pos0, ratio, q.TopPools, b.QsaScoreStride,
            b.QsaSelStride);
        return true;
    }
}
