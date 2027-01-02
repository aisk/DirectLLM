using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Qwen4's QSA on the GPU (see <see cref="CpuQsaIndexer"/> for the math): the key selector of a
/// <see cref="GpuGatedAttention"/> body. Every Qwen4 attention layer keeps its K/V in a <see cref="GpuQsaKvLayer"/>;
/// a layer with indexer weights also stores the indexer's raw keys of each batch (qsa_store.hlsl) and the pools they
/// complete (qsa_pool.hlsl). Below position (top / ratio + 1) x ratio - 1 every pool is kept, so the layer runs the
/// dense attention (own kernel or DirectML). From there each token scores the pools it sees (qsa_query, qsa_score) and
/// selects its top pools plus its incomplete one (qsa_select.hlsl); the body then attends to exactly those cells.</summary>
internal sealed class GpuQsaIndexer
{
    private readonly GpuBackend _b;
    private readonly Qwen4Config _q;
    private readonly GpuBufferRange _idxNorms;
    private readonly GpuWeight _iq, _ik;
    private readonly bool _indexer;
    private readonly int _layer;
    private readonly GpuBuffer? _idxQ, _idxK, _sel, _count;
    private readonly ScratchSlot? _scores;
    private readonly QsaPoolTrace? _trace;

    private const string IdxQ = "idx-q", IdxK = "idx-k", IdxScores = "idx-scores", IdxSel = "idx-sel",
        IdxCount = "idx-count";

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
            _idxQ = backend.Scratch[IdxQ];
            _idxK = backend.Scratch[IdxK];
            _sel = backend.Scratch[IdxSel];
            _count = backend.Scratch[IdxCount];
            _scores = backend.Scratch.Slot(IdxScores);
            if (backend.Attention.QsaTrace is { } trace)
            {
                _trace = new QsaPoolTrace(backend.Device, layer, SelectionStride, _q.CompressRatio,
                    (c.KRowBytes + c.VRowBytes) * _q.CompressRatio, trace);
            }
        }
    }

    /// <summary>The selected cells [n x <see cref="SelectionStride"/>] of the last sparse <see cref="Select"/>.</summary>
    public GpuBuffer Selection => _sel!;

    /// <summary>The number of selected cells per token [n].</summary>
    public GpuBuffer SelectionCount => _count!;

    /// <summary>Cells per row of <see cref="Selection"/>.</summary>
    public int SelectionStride => GpuKernels.QsaSelectionStride(_q.TopPools, _q.CompressRatio);

    /// <summary>Scratch of the indexer (none without indexer heads): queries [n x heads x dim], raw keys [n x dim],
    /// pool scores [n x pools] (grown with the context: pools of the largest session), selections
    /// [n x <see cref="SelectionStride"/>] and their counts [n].</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c)
    {
        Qwen4Config q = c.Qwen4!;
        if (q.IndexerHeads == 0 || q.CompressRatio == 0)
        {
            return [];
        }
        return
        [
            ScratchBuffer.PerToken(IdxQ, q.IndexerHeads * q.IndexerDim),
            ScratchBuffer.PerToken(IdxK, q.IndexerDim),
            ScratchBuffer.OfContext(IdxScores, (b, context) => (ulong)b * (ulong)ScorePools(q, context) * 4),
            ScratchBuffer.PerToken(IdxSel, GpuKernels.QsaSelectionStride(q.TopPools, q.CompressRatio)),
            ScratchBuffer.PerToken(IdxCount, 1),
        ];
    }

    /// <summary>Floats per token of the pool scores for sessions of <paramref name="context"/> tokens.</summary>
    private static int ScorePools(Qwen4Config q, int context) => Math.Max(1, context / q.CompressRatio);

    private static bool HasIndexer(GgufFile f, ModelConfig c, int layer) =>
        c.Qwen4!.IsQsa(layer) && f.FindTensor($"blk.{layer}.indexer.k_proj.weight") is not null;

    /// <summary>Throws when the GPU QSA kernels do not cover the indexer's shapes.</summary>
    public static void CheckIndexer(ModelConfig c)
    {
        Qwen4Config q = c.Qwen4!;
        int dim = q.IndexerDim;
        if (!GpuKernels.QsaSupportsIndexerDim(dim) || dim < c.RopeDims || q.IndexerHeads > GpuKernels.QsaMaxIndexerHeads)
        {
            throw new NotSupportedException(
                $"GPU QSA supports power-of-two indexer dims from {GpuKernels.QsaMinIndexerDim} to " +
                $"{GpuKernels.QsaMaxIndexerDim} (at least the rope dims) and up to {GpuKernels.QsaMaxIndexerHeads} " +
                $"indexer heads (dim {dim}, heads {q.IndexerHeads}, rope {c.RopeDims})");
        }
    }

    /// <summary>The key selector's manifest (after <see cref="GpuGatedAttention.Manifest"/>): the indexer weights of
    /// a layer that has them, and its decode kernels in the dense range (k projection, key store; a pool every ratio
    /// tokens is not counted).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, int layer)
    {
        if (!c.Qwen4!.IsQsa(layer))
        {
            return BlockManifest.Empty;
        }
        if (!HasIndexer(f, c, layer))
        {
            return BlockManifest.Of(0, [], () => CheckIndexer(c));
        }
        string p = $"blk.{layer}.";
        return BlockManifest.Of(2,
        [
            WeightSpec.Matrix(f, p + "indexer.q_proj.weight"),
            WeightSpec.Matrix(f, p + "indexer.k_proj.weight"),
            WeightSpec.Vectors(c.Qwen4.IndexerDim, p + "indexer.q_norm.weight", p + "indexer.k_norm.weight"),
        ], () => CheckIndexer(c));
    }

    public IKvLayer CreateKvLayer(int capacity)
    {
        _b.RopeTable(capacity);
        if (_indexer)
        {
            _b.Scratch.Grow(IdxScores, capacity, out _);
        }
        return new GpuQsaKvLayer(_b.Device, _layer, capacity, _b.Config, _indexer, _b);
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
        _ik.MatMul(k, input, n, _idxK!);
        k.QsaStore(_idxK!, layer.Raw, n, pos0, dim);
        int first = pos0 / ratio, last = (pos0 + n) / ratio;
        if (last > first)
        {
            k.QsaPool(layer.Raw, _idxNorms.Slice((ulong)dim * 4, (ulong)dim * 4), rope, layer.Pooled, first,
                last - first, ratio, dim, c.RopeDims, c.RmsEps);
        }
        if (b.Attention.ForceDenseQsa || pos0 + n - 1 < q.SparseFrom)
        {
            return false;
        }
        GpuBuffer scores = _scores!.Buffer!;
        int scoreStride = ScorePools(q, _scores.Context);
        _iq.MatMul(k, input, n, _idxQ!);
        k.QsaQuery(_idxQ!, _idxNorms.Slice(0, (ulong)dim * 4), rope, n, pos0, q.IndexerHeads, dim, c.RopeDims,
            c.RmsEps);
        k.QsaScore(_idxQ!, layer.Pooled, scores, n, pos0, ratio, q.IndexerHeads, dim, scoreStride,
            1.0f / MathF.Sqrt(dim));
        k.QsaSelect(scores, _sel!, _count!, n, pos0, ratio, q.TopPools, scoreStride, SelectionStride);
        _trace?.Record(_sel!, n, pos0, q.SparseFrom);
        return true;
    }

    public void Dispose() => _trace?.Dispose();
}
