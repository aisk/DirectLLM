using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>Qwen4's QSA on the CPU (llama.cpp build_qsa_sel): the key selector of a <see cref="CpuGatedAttention"/>
/// body. Every Qwen4 attention layer keeps its K/V in a <see cref="CpuQsaKvLayer"/>; a layer with indexer weights also
/// stores the indexer's raw keys of each batch and the pools they complete. A token attends only to the cells its
/// indexer keeps: the top <see cref="Qwen4Config.TopPools"/> complete pools by score sum_h relu(q_h . pooled) /
/// sqrt(dim) among the pools that end at or before it, plus the up to ratio - 1 cells of its incomplete pool (itself
/// included). While a token sees at most TopPools complete pools (positions below
/// <see cref="Qwen4Config.SparseFrom"/>, 2051 for Qwen4-35B-A3B) every pool is kept and this is dense causal attention,
/// which the body runs through <see cref="CpuAttention.Run"/>. Equal scores keep the lower pool (as ds4 does;
/// llama.cpp's ggml_top_k leaves ties to std::partial_sort).</summary>
internal sealed unsafe class CpuQsaIndexer
{
    private readonly CpuBackend _b;
    private readonly Qwen4Config _q;
    private readonly WeightRef _iq, _ik;
    private readonly float* _iqNorm, _ikNorm;
    private readonly bool _indexer;
    private float* _kRaw, _iqOut;

    public CpuQsaIndexer(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        _q = c.Qwen4!;
        string p = $"blk.{layer}.";
        _indexer = _q.IsQsa(layer) && f.FindTensor(p + "indexer.k_proj.weight") is not null;
        if (_indexer)
        {
            int dim = _q.IndexerDim, nEmbd = c.EmbeddingLength;
            if (dim < c.RopeDims || dim % 8 != 0)
            {
                throw new NotSupportedException($"indexer head dim {dim} (rope dims {c.RopeDims})");
            }
            _iq = CpuBlockUtil.Weight(f, p + "indexer.q_proj.weight");
            _ik = CpuBlockUtil.Weight(f, p + "indexer.k_proj.weight");
            CpuBlockUtil.Check(_iq, nEmbd, _q.IndexerHeads * dim);
            CpuBlockUtil.Check(_ik, nEmbd, dim);
            _iqNorm = CpuBlockUtil.F32Vector(f, p + "indexer.q_norm.weight", dim);
            _ikNorm = CpuBlockUtil.F32Vector(f, p + "indexer.k_norm.weight", dim);
        }
    }

    public IKvLayer CreateKvLayer(int capacity) => new CpuQsaKvLayer(capacity, _b.Config.Kv,
        _b.Config.HeadCountKv, _b.Config.HeadDim, _q, _indexer);

    /// <summary>Whether a batch of <paramref name="n"/> tokens from <paramref name="pos0"/> has a token that can drop
    /// a pool (and the layer has an indexer, and the engine does not force dense attention,
    /// <see cref="AttentionTuning.ForceDenseQsa"/>).</summary>
    public bool IsSparse(int n, int pos0) =>
        _indexer && !_b.Attention.ForceDenseQsa && pos0 + n - 1 >= _q.SparseFrom;

    /// <summary>Adds the indexer's projections of the batch's input to <paramref name="items"/>: the raw keys, and
    /// with <paramref name="sparse"/> the queries, into scratch that <see cref="Store"/> and <see cref="Attend"/>
    /// read. Returns how many it added.</summary>
    public int AddProjections(Span<(WeightRef W, IntPtr Y)> items, int n, bool sparse)
    {
        if (!_indexer)
        {
            return 0;
        }
        int dim = _q.IndexerDim;
        _kRaw = _b.Scratch("qsa.kraw", (long)n * dim);
        items[0] = (_ik, (IntPtr)_kRaw);
        if (!sparse)
        {
            return 1;
        }
        _iqOut = _b.Scratch("qsa.iq", (long)n * _q.IndexerHeads * dim);
        items[1] = (_iq, (IntPtr)_iqOut);
        return 2;
    }

    /// <summary>After the batch's K/V were stored: stores its raw indexer keys and pools the pools they
    /// complete.</summary>
    public void Store(CpuQsaKvLayer layer, int n, int pos0, KvCache kv)
    {
        if (_indexer)
        {
            UpdateIndexer(layer, _kRaw, n, pos0, kv);
        }
    }

    /// <summary>Attention of a batch with tokens that may drop pools (<see cref="IsSparse"/>): the rotated queries
    /// <paramref name="q"/> [n x heads x head_dim] into <paramref name="att"/>.</summary>
    public void Attend(CpuQsaKvLayer layer, float* q, float* att, int n, int pos0, float* rope) =>
        RunSparse(layer, q, att, _iqOut, n, pos0, rope);

    /// <summary>Stores the raw indexer keys of positions [pos0, pos0 + n) and pools the pools they complete:
    /// rope(rms_norm(mean of the members) * k_norm, the pool's first position).</summary>
    private void UpdateIndexer(CpuQsaKvLayer layer, float* kRaw, int n, int pos0, KvCache kv)
    {
        ModelConfig c = _b.Config;
        int dim = _q.IndexerDim, ratio = _q.CompressRatio;
        float* raw = layer.Raw;
        for (long i = 0; i < (long)n * dim; i++)
        {
            raw[(long)pos0 * dim + i] = (float)(Half)kRaw[i];
        }
        int first = pos0 / ratio, last = (pos0 + n) / ratio; // pools [first, last) end inside the batch or before
        float* mean = stackalloc float[dim];
        float* cache = stackalloc float[c.RopeDims];
        for (int pl = first; pl < last; pl++)
        {
            if ((pl + 1) * ratio - 1 < pos0)
            {
                continue; // completed by an earlier batch
            }
            new Span<float>(mean, dim).Clear();
            for (int m = 0; m < ratio; m++)
            {
                float* src = raw + (long)(pl * ratio + m) * dim;
                for (int d = 0; d < dim; d++)
                {
                    mean[d] += src[d];
                }
            }
            for (int d = 0; d < dim; d++)
            {
                mean[d] *= 1.0f / ratio;
            }
            float* dst = layer.Pooled + (long)pl * dim;
            CpuOps.RmsNorm(mean, _ikNorm, dst, dim, c.RmsEps);
            if (kv.HasMedia)
            {
                // A pool sits at the M-RoPE position of its first member.
                (int t, int h, int w) = kv.RopePosition(pl * ratio);
                CpuOps.MRopeCache(t, h, w, c.RopeDims, c.RopeFreqBase, c.RopeSections!, cache);
            }
            else
            {
                CpuOps.RopeCache(pl * ratio, c.RopeDims, c.RopeFreqBase, cache);
            }
            CpuOps.RopeNeox(dst, cache, c.RopeDims);
            for (int d = 0; d < dim; d++)
            {
                dst[d] = (float)(Half)dst[d];
            }
        }
    }

    /// <summary>Attention of tokens that may drop pools: per token, the indexer picks its cells, then each head
    /// attends to exactly those (ascending positions).</summary>
    private void RunSparse(CpuQsaKvLayer layer, float* q, float* att, float* iq, int n, int pos0, float* rope)
    {
        ModelConfig c = _b.Config;
        int hd = c.HeadDim, nHead = c.HeadCount, nKv = c.HeadCountKv, qDim = c.QDim;
        int dim = _q.IndexerDim, ih = _q.IndexerHeads, ratio = _q.CompressRatio, top = _q.TopPools;
        int ropeDims = c.RopeDims;
        float eps = c.RmsEps;
        float scale = 1.0f / MathF.Sqrt(dim);
        float attScale = 1.0f / MathF.Sqrt(hd);
        int group = nHead / nKv;
        CpuThreadPool pool = _b.Pool;
        CpuKvLayer kv = layer.Kv;
        KvFormat kf = kv.Format.K, vf = kv.Format.V;
        int kHead = kf.HeadBytes(hd), vHead = vf.HeadBytes(hd);
        int kBlock = kf.RotationBlock(hd), vBlock = vf.RotationBlock(hd);
        float* pooled = layer.Pooled;
        float* iqNorm = _iqNorm;
        int maxSel = top * ratio + ratio - 1;
        int cap = kv.Capacity;
        int maxPools = cap / ratio + 1;
        int threads = pool.Threads;
        // Per worker: the pool scores, the selection, the scores of a kv head's query heads (also KthLargest's
        // copy of the pool scores) and one K or V row in fp32.
        long scFloats = Math.Max(maxPools, (long)group * maxSel);
        long perWorker = maxPools + maxSel + scFloats + hd + 16;
        float* work = _b.Scratch("qsa.sel", threads * perWorker);

        pool.ForDynamic(n, 1, (t, worker) =>
        {
            int pos = pos0 + t;
            float* w = work + worker * perWorker;
            float* poolScore = w;
            int* sel = (int*)(w + maxPools);
            float* sc = w + maxPools + maxSel;
            float* row = (float*)(((nint)(sc + scFloats) + 31) & ~(nint)31);
            int nVis = (pos + 1) / ratio, nTail = (pos + 1) % ratio;
            int count = 0;
            if (nVis <= top)
            {
                for (int j = 0; j < nVis * ratio; j++)
                {
                    sel[count++] = j;
                }
            }
            else
            {
                // Indexer query of this token, then the score of every visible pool.
                float* qi = iq + (long)t * ih * dim;
                float* r = rope + (long)t * ropeDims;
                for (int h = 0; h < ih; h++)
                {
                    CpuOps.RmsNorm(qi + h * dim, iqNorm, qi + h * dim, dim, eps);
                    CpuOps.RopeNeox(qi + h * dim, r, ropeDims);
                }
                for (int j = 0; j < nVis; j++)
                {
                    float* pk = pooled + (long)j * dim;
                    float s = 0;
                    for (int h = 0; h < ih; h++)
                    {
                        s += MathF.Max(VecDot.F32(qi + h * dim, pk, dim), 0.0f) * scale;
                    }
                    poolScore[j] = s;
                }
                // The top pools, equal scores keeping the lower pool, in ascending order.
                float cut = KthLargest(poolScore, nVis, top, sc);
                int above = 0;
                for (int j = 0; j < nVis; j++)
                {
                    above += poolScore[j] > cut ? 1 : 0;
                }
                int ties = top - above;
                for (int j = 0; j < nVis; j++)
                {
                    bool keep = poolScore[j] > cut || (poolScore[j] == cut && ties-- > 0);
                    if (keep)
                    {
                        for (int m = 0; m < ratio; m++)
                        {
                            sel[count++] = j * ratio + m;
                        }
                    }
                }
            }
            for (int m = nTail - 1; m >= 0; m--)
            {
                sel[count++] = pos - m;
            }

            float* qt = q + (long)t * qDim;
            if (kBlock != 0)
            {
                float* rotated = stackalloc float[qDim];
                KvRows.Rotated(qt, rotated, qDim, kBlock);
                qt = rotated;
            }
            // A kv head at a time: each selected K and V row is read (and widened) once for the group's query heads,
            // not once per head. Every head's dot products and accumulation run in the same order as one head at a
            // time would, so the result is the same bit for bit.
            for (int g = 0; g < nKv; g++)
            {
                byte* kb = kv.K + g * kHead;
                byte* vb = kv.V + g * vHead;
                float* qg = qt + g * group * hd;
                for (int i = 0; i < count; i++)
                {
                    float rowScale = KvRows.Widen(kb + (long)sel[i] * kv.KRowBytes, row, hd, kf) * attScale;
                    for (int j = 0; j < group; j++)
                    {
                        sc[j * count + i] = DotF32(row, qg + j * hd, hd) * rowScale;
                    }
                }
                for (int j = 0; j < group; j++)
                {
                    CpuOps.Softmax(sc + j * count, count);
                }
                float* og = att + (long)t * qDim + g * group * hd;
                new Span<float>(og, group * hd).Clear();
                for (int i = 0; i < count; i++)
                {
                    float rowScale = KvRows.Widen(vb + (long)sel[i] * kv.VRowBytes, row, hd, vf);
                    for (int j = 0; j < group; j++)
                    {
                        var s = Vector256.Create(sc[j * count + i] * rowScale);
                        float* oh = og + j * hd;
                        for (int d = 0; d < hd; d += 8)
                        {
                            Fma.MultiplyAdd(Vector256.Load(row + d), s, Vector256.Load(oh + d)).Store(oh + d);
                        }
                    }
                }
                KvRows.Fwht(og, group * hd, vBlock);
            }
        });
    }

    /// <summary>q . k over a widened K row, in two accumulators (the dense kernel's order).</summary>
    private static float DotF32(float* k, float* q, int hd)
    {
        Vector256<float> acc0 = default, acc1 = default;
        for (int d = 0; d < hd; d += 16)
        {
            acc0 = Fma.MultiplyAdd(Vector256.Load(k + d), Vector256.Load(q + d), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Load(k + d + 8), Vector256.Load(q + d + 8), acc1);
        }
        return VecDot.HSum(acc0 + acc1);
    }

    /// <summary>The k-th largest of <paramref name="x"/>[0, n) (k &lt;= n), using <paramref name="tmp"/> [n]: a
    /// quickselect, linear in n, which gives the value a sort would (the scores are sums of relus, never NaN).</summary>
    internal static float KthLargest(float* x, int n, int k, float* tmp)
    {
        new ReadOnlySpan<float>(x, n).CopyTo(new Span<float>(tmp, n));
        int target = n - k, lo = 0, hi = n - 1;
        while (lo < hi)
        {
            // Median of three as the pivot, then a Hoare partition of [lo, hi].
            int mid = lo + (hi - lo) / 2;
            float a = tmp[lo], b = tmp[mid], c = tmp[hi];
            float pivot = a < b ? (b < c ? b : a < c ? c : a) : (a < c ? a : b < c ? c : b);
            int i = lo, j = hi;
            while (i <= j)
            {
                while (tmp[i] < pivot)
                {
                    i++;
                }
                while (tmp[j] > pivot)
                {
                    j--;
                }
                if (i <= j)
                {
                    (tmp[i], tmp[j]) = (tmp[j], tmp[i]);
                    i++;
                    j--;
                }
            }
            // [lo, j] <= pivot <= [i, hi], and (j, i) == pivot.
            if (target <= j)
            {
                hi = j;
            }
            else if (target >= i)
            {
                lo = i;
            }
            else
            {
                return tmp[target];
            }
        }
        return tmp[target];
    }
}
