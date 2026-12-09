using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>KV storage of a Qwen4 QSA layer: the fp16 K/V cache plus the indexer's raw keys (one per position) and
/// pooled keys (one per complete pool of <see cref="Qwen4Config.CompressRatio"/> positions), both rounded to fp16 like
/// llama.cpp's f16 indexer cache. Pools are fixed relative to position 0, so a truncation only leaves stale pools past
/// the new end, which are rebuilt when a later batch completes them again.</summary>
public sealed unsafe class CpuQsaKvLayer : IKvLayer
{
    private readonly NativeBuffer _raw, _pooled;

    public CpuKvLayer Kv { get; }
    public int Capacity => Kv.Capacity;
    public string Device => "cpu";
    public long Bytes => Kv.Bytes + _raw.Bytes + _pooled.Bytes;

    public CpuQsaKvLayer(int capacity, int kvDim, Qwen4Config q)
    {
        Kv = new CpuKvLayer(capacity, kvDim);
        int dim = Math.Max(1, q.IndexerDim);
        _raw = new NativeBuffer((long)capacity * dim * sizeof(float));
        _pooled = new NativeBuffer((long)(capacity / Math.Max(1, q.CompressRatio) + 1) * dim * sizeof(float));
    }

    /// <summary>Raw indexer keys [capacity x dim].</summary>
    public float* Raw => _raw.Floats;

    /// <summary>Pooled indexer keys [pools x dim] (normed and rotated).</summary>
    public float* Pooled => _pooled.Floats;

    public void Dispose()
    {
        Kv.Dispose();
        _raw.Dispose();
        _pooled.Dispose();
    }
}

/// <summary>Qwen4's full-attention body on the CPU (llama.cpp build_layer_attn + build_qsa_sel): Qwen3.5's gated
/// attention ([q | gate] per head, q/k RMS norms, partial NEOX RoPE, sigmoid gate) where a token attends only to the
/// cells its indexer keeps: the top <see cref="Qwen4Config.TopPools"/> complete pools by score
/// sum_h relu(q_h . pooled) / sqrt(dim) among the pools that end at or before it, plus the up to ratio - 1 cells of
/// its incomplete pool (itself included). While a token sees at most TopPools complete pools (positions below
/// (TopPools + 1) x ratio - 1, 2051 for Qwen4-35B-A3B) every pool is kept and this is dense causal attention, which
/// runs through <see cref="CpuAttention.Run"/>. Equal scores keep the lower pool (as ds4 does; llama.cpp's
/// ggml_top_k leaves ties to std::partial_sort).</summary>
public sealed unsafe class CpuQsaAttention
{
    private readonly CpuBackend _b;
    private readonly Qwen4Config _q;
    private readonly WeightRef _wq, _wk, _wv, _wo, _iq, _ik;
    private readonly float* _qNorm, _kNorm, _iqNorm, _ikNorm;
    private readonly bool _qsa;
    private readonly int _layer;

    /// <summary>Dense attention everywhere (tests: compare against the indexer below its budget).</summary>
    public static bool ForceDense { get; set; }

    public CpuQsaAttention(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        _layer = layer;
        ModelConfig c = backend.Config;
        _q = c.Qwen4!;
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength;
        _qNorm = CpuBlockUtil.F32Vector(f, p + "attn_q_norm.weight", c.HeadDim);
        _kNorm = CpuBlockUtil.F32Vector(f, p + "attn_k_norm.weight", c.HeadDim);
        _wq = CpuBlockUtil.Weight(f, p + "attn_q.weight");
        _wk = CpuBlockUtil.Weight(f, p + "attn_k.weight");
        _wv = CpuBlockUtil.Weight(f, p + "attn_v.weight");
        _wo = CpuBlockUtil.Weight(f, p + "attn_output.weight");
        CpuBlockUtil.Check(_wq, nEmbd, 2 * c.QDim);
        CpuBlockUtil.Check(_wk, nEmbd, c.KvDim);
        CpuBlockUtil.Check(_wv, nEmbd, c.KvDim);
        CpuBlockUtil.Check(_wo, c.QDim, nEmbd);
        if (c.HeadDim % 16 != 0)
        {
            throw new NotSupportedException($"head_dim {c.HeadDim} must be a multiple of 16");
        }
        _qsa = _q.IsQsa(layer) && f.FindTensor(p + "indexer.k_proj.weight") is not null;
        if (_qsa)
        {
            int dim = _q.IndexerDim;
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

    public IKvLayer CreateKvLayer(int capacity) => new CpuQsaKvLayer(capacity, _b.Config.KvDim, _q);

    /// <summary>First position whose token can drop a pool: it sees TopPools + 1 complete pools.</summary>
    public static int SparseFrom(Qwen4Config q) => q.SparseFrom;

    /// <summary><paramref name="o"/> [n x n_embd] = attention output for the mixed input <paramref name="x"/>.</summary>
    public void Forward(float* x, int n, float* o, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        var layer = (CpuQsaKvLayer)ctx.Kv[_layer];
        CpuKvLayer kv = layer.Kv;
        int pos0 = ctx.Pos0;
        int hd = c.HeadDim, nHead = c.HeadCount, nKv = c.HeadCountKv;
        int qDim = c.QDim, kvDim = c.KvDim, ropeDims = c.RopeDims;
        float eps = c.RmsEps;
        if (pos0 + n > kv.Capacity)
        {
            throw new InvalidOperationException($"Context overflow: {pos0 + n} > {kv.Capacity}");
        }
        CpuThreadPool pool = _b.Pool;
        bool sparse = _qsa && !ForceDense && pos0 + n - 1 >= SparseFrom(_q);
        float* qg = _b.Scratch("q4.qg", (long)n * 2 * qDim);
        float* q = _b.Scratch("q4.q", (long)n * qDim);
        float* gate = _b.Scratch("q4.gate", (long)n * qDim);
        float* k = _b.Scratch("q4.k", (long)n * kvDim);
        float* v = _b.Scratch("q4.v", (long)n * kvDim);
        float* att = _b.Scratch("q4.att", (long)n * qDim);
        float* rope = _b.RopeTable(pos0, n);
        int idim = _q.IndexerDim, ih = _q.IndexerHeads;
        float* kRaw = _qsa ? _b.Scratch("q4.kraw", (long)n * idim) : null;
        float* iq = sparse ? _b.Scratch("q4.iq", (long)n * ih * idim) : null;

        long t0 = CpuProfiler.Start();
        if (sparse)
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, x, n, (_wq, (IntPtr)qg), (_wk, (IntPtr)k), (_wv, (IntPtr)v),
                (_ik, (IntPtr)kRaw), (_iq, (IntPtr)iq));
        }
        else if (_qsa)
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, x, n, (_wq, (IntPtr)qg), (_wk, (IntPtr)k), (_wv, (IntPtr)v),
                (_ik, (IntPtr)kRaw));
        }
        else
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, x, n, (_wq, (IntPtr)qg), (_wk, (IntPtr)k), (_wv, (IntPtr)v));
        }
        CpuProfiler.Stop("attn.qkv", t0);
        t0 = CpuProfiler.Start();

        float* qNorm = _qNorm, kNorm = _kNorm;
        long headBytes = (long)hd * sizeof(float);
        pool.For(n * (nHead + nKv), (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                int t = i / (nHead + nKv);
                int h = i % (nHead + nKv);
                float* r = rope + (long)t * ropeDims;
                float* head;
                if (h < nHead)
                {
                    float* src = qg + (long)t * 2 * qDim + (long)h * 2 * hd;
                    head = q + (long)t * qDim + h * hd;
                    Buffer.MemoryCopy(src, head, headBytes, headBytes);
                    Buffer.MemoryCopy(src + hd, gate + (long)t * qDim + h * hd, headBytes, headBytes);
                    CpuOps.RmsNorm(head, qNorm, head, hd, eps);
                }
                else
                {
                    head = k + (long)t * kvDim + (h - nHead) * hd;
                    CpuOps.RmsNorm(head, kNorm, head, hd, eps);
                }
                CpuOps.RopeNeox(head, r, ropeDims);
            }
        });
        CpuAttention.Store(kv, k, v, n, pos0);
        if (_qsa)
        {
            UpdateIndexer(layer, kRaw, n, pos0);
        }
        CpuProfiler.Stop("attn.rope", t0);
        t0 = CpuProfiler.Start();
        float* scores = _b.Scratch("scores", CpuAttention.ScratchFloats(pool.Threads, kv.Capacity, nHead, nKv));
        if (!sparse)
        {
            CpuAttention.Run(pool, kv, q, att, n, pos0, nHead, nKv, hd, scores);
        }
        else
        {
            RunSparse(layer, q, att, iq, n, pos0, rope);
        }
        CpuProfiler.Stop("attn.core", t0);
        t0 = CpuProfiler.Start();
        pool.For(n, (s, e) =>
        {
            for (long i = (long)s * qDim; i < (long)e * qDim; i++)
            {
                att[i] *= DeltaNet.Sigmoid(gate[i]);
            }
        });
        _b.MatMul.Run(_wo, att, n, o);
        CpuProfiler.Stop("attn.out", t0);
    }

    /// <summary>Stores the raw indexer keys of positions [pos0, pos0 + n) and pools the pools they complete:
    /// rope(rms_norm(mean of the members) * k_norm, the pool's first position).</summary>
    private void UpdateIndexer(CpuQsaKvLayer layer, float* kRaw, int n, int pos0)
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
            CpuOps.RopeCache(pl * ratio, c.RopeDims, c.RopeFreqBase, cache);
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
        int hd = c.HeadDim, nHead = c.HeadCount, nKv = c.HeadCountKv, qDim = c.QDim, kvDim = c.KvDim;
        int dim = _q.IndexerDim, ih = _q.IndexerHeads, ratio = _q.CompressRatio, top = _q.TopPools;
        int ropeDims = c.RopeDims;
        float eps = c.RmsEps;
        float scale = 1.0f / MathF.Sqrt(dim);
        float attScale = 1.0f / MathF.Sqrt(hd);
        bool roundQ = CpuAttention.RoundQueryToF16 && n < AttentionNumerics.RoundQueryBelow;
        int group = nHead / nKv;
        CpuThreadPool pool = _b.Pool;
        CpuKvLayer kv = layer.Kv;
        float* pooled = layer.Pooled;
        float* iqNorm = _iqNorm;
        int maxSel = top * ratio + ratio - 1;
        int cap = kv.Capacity;
        int maxPools = cap / ratio + 1;
        int threads = pool.Threads;
        float* work = _b.Scratch("q4.sel", (long)threads * (maxPools + maxSel + cap + 8));

        pool.ForDynamic(n, 1, (t, worker) =>
        {
            int pos = pos0 + t;
            float* w = work + (long)worker * (maxPools + maxSel + cap + 8);
            float* poolScore = w;
            int* sel = (int*)(w + maxPools);
            float* sc = w + maxPools + maxSel;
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

            for (int h = 0; h < nHead; h++)
            {
                float* qh = q + (long)t * qDim + h * hd;
                if (roundQ)
                {
                    for (int d = 0; d < hd; d++)
                    {
                        qh[d] = (float)(Half)qh[d];
                    }
                }
                ushort* kb = kv.K + (h / group) * hd;
                ushort* vb = kv.V + (h / group) * hd;
                for (int i = 0; i < count; i++)
                {
                    sc[i] = DotF16(kb + (long)sel[i] * kvDim, qh, hd) * attScale;
                }
                CpuOps.Softmax(sc, count);
                float* oh = att + (long)t * qDim + h * hd;
                new Span<float>(oh, hd).Clear();
                for (int i = 0; i < count; i++)
                {
                    ushort* vr = vb + (long)sel[i] * kvDim;
                    var s = Vector256.Create(sc[i]);
                    for (int d = 0; d < hd; d += 8)
                    {
                        Fma.MultiplyAdd(Fp16.Load8(vr + d), s, Vector256.Load(oh + d)).Store(oh + d);
                    }
                }
            }
        });
    }

    /// <summary>The k-th largest of <paramref name="x"/>[0, n) (k &lt;= n), using <paramref name="tmp"/> [n].</summary>
    private static float KthLargest(float* x, int n, int k, float* tmp)
    {
        new ReadOnlySpan<float>(x, n).CopyTo(new Span<float>(tmp, n));
        Span<float> s = new(tmp, n);
        s.Sort();
        return s[n - k];
    }

    private static float DotF16(ushort* k, float* q, int hd)
    {
        Vector256<float> acc0 = default, acc1 = default;
        for (int d = 0; d < hd; d += 16)
        {
            acc0 = Fma.MultiplyAdd(Fp16.Load8(k + d), Vector256.Load(q + d), acc0);
            acc1 = Fma.MultiplyAdd(Fp16.Load8(k + d + 8), Vector256.Load(q + d + 8), acc1);
        }
        return VecDot.HSum(acc0 + acc1);
    }
}
