using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>The gated full-attention body on the CPU: Wo · (attention(rope(q_norm(q)), rope(k_norm(k)), v) *
/// sigmoid(gate)), with [q | gate] per head from one projection of the input, partial NEOX RoPE (the first
/// rope.dimension_count dims of each head; Qwen3.5's interleaved M-RoPE reduces to it for text, every section having
/// the same position) and the fp16 KV cache in host memory.
///
/// Qwen3.5 runs it dense under <see cref="CpuPreNormAttention"/>. Qwen4 runs it under
/// <see cref="CpuHyperConnectionAttention"/> with QSA as its key selector (<see cref="CpuQsaIndexer"/>): the same
/// projections and gate, the indexer's keys stored next to K/V, and past the dense range each token attends only to the
/// cells it selected.</summary>
internal sealed unsafe class CpuGatedAttention : ICpuKvFillBody
{
    private readonly CpuBackend _b;
    private readonly WeightRef _wq, _wk, _wv, _wo;
    private readonly float* _qNorm, _kNorm;
    private readonly CpuQsaIndexer? _qsa;
    private readonly (WeightRef W, IntPtr Y)[] _projections = new (WeightRef, IntPtr)[5];

    public int Layer { get; }

    /// <param name="qsa">The key selector (null: dense attention over a <see cref="CpuKvLayer"/>).</param>
    public CpuGatedAttention(CpuBackend backend, GgufFile f, int layer, CpuQsaIndexer? qsa = null)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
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
        _qsa = qsa;
    }

    public IKvLayer CreateKvLayer(int capacity) =>
        _qsa is not null ? _qsa.CreateKvLayer(capacity) : new CpuKvLayer(capacity, _b.Config.KvDim);

    private CpuKvLayer KvOf(in BlockContext ctx) =>
        _qsa is null ? (CpuKvLayer)ctx.Kv[Layer] : ((CpuQsaKvLayer)ctx.Kv[Layer]).Kv;

    public void Forward(float* input, int n, float* output, bool accumulate, float* residual, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        CpuKvLayer kv = KvOf(ctx);
        int pos0 = ctx.Pos0;
        int hd = c.HeadDim, nHead = c.HeadCount, nKv = c.HeadCountKv;
        int qDim = c.QDim, kvDim = c.KvDim, ropeDims = c.RopeDims;
        float eps = c.RmsEps;
        if (pos0 + n > kv.Capacity)
        {
            throw new InvalidOperationException($"Context overflow: {pos0 + n} > {kv.Capacity}");
        }
        CpuThreadPool pool = _b.Pool;
        CpuQsaIndexer? qsa = _qsa;
        bool sparse = qsa is not null && qsa.IsSparse(n, pos0);
        float* qg = _b.Scratch("qg", (long)n * 2 * qDim);
        float* q = _b.Scratch("q", (long)n * qDim);
        float* gate = _b.Scratch("gate", (long)n * qDim);
        float* k = _b.Scratch("k", (long)n * kvDim);
        float* v = _b.Scratch("v", (long)n * kvDim);
        float* att = _b.Scratch("att", (long)n * qDim);
        float* rope = _b.RopeTable(ctx, n);

        long t0 = CpuProfiler.Start();
        // The indexer's projections share the input's quantized activations with q, k and v.
        _projections[0] = (_wq, (IntPtr)qg);
        _projections[1] = (_wk, (IntPtr)k);
        _projections[2] = (_wv, (IntPtr)v);
        int count = 3 + (qsa?.AddProjections(_projections.AsSpan(3), n, sparse) ?? 0);
        CpuBlockUtil.MatMulShared(_b.MatMul, input, n, _projections.AsSpan(0, count));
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
                    // Per head the projection holds [q | gate].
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
        qsa?.Store((CpuQsaKvLayer)ctx.Kv[Layer], n, pos0, ctx.Kv);
        CpuProfiler.Stop("attn.rope", t0);
        t0 = CpuProfiler.Start();
        if (sparse)
        {
            qsa!.Attend((CpuQsaKvLayer)ctx.Kv[Layer], q, att, n, pos0, rope);
        }
        else
        {
            float* scores = _b.Scratch("scores", CpuAttention.ScratchFloats(pool.Threads, kv.Capacity, nHead, nKv));
            CpuAttention.Run(pool, kv, q, att, n, pos0, nHead, nKv, hd, scores, _b.Attention.RoundQueryToF16,
                groupedDecode: true);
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
        float* o = CpuBodyOutput.Target(_b, output, accumulate, n);
        _b.MatMul.Run(_wo, att, n, o);
        CpuBodyOutput.Finish(_b, output, o, n);
        CpuProfiler.Stop("attn.out", t0);
    }

    /// <summary>Forward's K/V (and indexer keys) of the batch, without the queries, the attention or the output.</summary>
    public void FillKv(float* input, int n, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        CpuKvLayer kv = KvOf(ctx);
        int pos0 = ctx.Pos0;
        int hd = c.HeadDim, nKv = c.HeadCountKv, kvDim = c.KvDim, ropeDims = c.RopeDims;
        float eps = c.RmsEps;
        if (pos0 + n > kv.Capacity)
        {
            throw new InvalidOperationException($"Context overflow: {pos0 + n} > {kv.Capacity}");
        }
        float* k = _b.Scratch("k", (long)n * kvDim);
        float* v = _b.Scratch("v", (long)n * kvDim);
        float* rope = _b.RopeTable(ctx, n);
        long t0 = CpuProfiler.Start();
        _projections[0] = (_wk, (IntPtr)k);
        _projections[1] = (_wv, (IntPtr)v);
        int count = 2 + (_qsa?.AddProjections(_projections.AsSpan(2), n, sparse: false) ?? 0);
        CpuBlockUtil.MatMulShared(_b.MatMul, input, n, _projections.AsSpan(0, count));
        float* kNorm = _kNorm;
        _b.Pool.For(n * nKv, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                float* head = k + (long)i * hd; // token i / nKv, kv head i % nKv
                CpuOps.RmsNorm(head, kNorm, head, hd, eps);
                CpuOps.RopeNeox(head, rope + (long)(i / nKv) * ropeDims, ropeDims);
            }
        });
        CpuAttention.Store(kv, k, v, n, pos0);
        _qsa?.Store((CpuQsaKvLayer)ctx.Kv[Layer], n, pos0, ctx.Kv);
        CpuProfiler.Stop("attn.kv-fill", t0);
    }

    public void Dispose()
    {
    }
}
