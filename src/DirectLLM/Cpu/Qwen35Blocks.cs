using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>The CPU attention blocks of a Qwen3.5 (qwen35) hybrid model: a Gated DeltaNet block for the recurrent
/// layers and a gated full-attention block for the others. The FFN is the dense <see cref="CpuFfnBlock"/> (its norm is
/// post_attention_norm). Graph as in llama.cpp src/models/qwen35.cpp.</summary>
public static class Qwen35Blocks
{
    public static IAttentionBlock CreateCpu(CpuBackend backend, GgufFile f, int layer) =>
        backend.Config.Linear!.IsRecurrent(layer)
            ? new CpuDeltaNetBlock(backend, f, layer)
            : new CpuGatedAttnBlock(backend, f, layer);
}

/// <summary>x += Wo · (attention(rope(qk_norm(q)), rope(k_norm(k)), v) * sigmoid(gate)), with [q | gate] per head
/// from one projection, partial NEOX RoPE (the first rope.dimension_count dims of each head; Qwen3.5's interleaved
/// M-RoPE reduces to it for text, every section having the same position) and the KV cache in host memory.</summary>
public sealed unsafe class CpuGatedAttnBlock : IAttentionBlock
{
    private readonly CpuBackend _b;
    private readonly WeightRef _wq, _wk, _wv, _wo;
    private readonly float* _attnNorm, _qNorm, _kNorm;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "cpu";

    public CpuGatedAttnBlock(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        _attnNorm = CpuBlockUtil.F32Vector(f, p + "attn_norm.weight", c.EmbeddingLength);
        _qNorm = CpuBlockUtil.F32Vector(f, p + "attn_q_norm.weight", c.HeadDim);
        _kNorm = CpuBlockUtil.F32Vector(f, p + "attn_k_norm.weight", c.HeadDim);
        _wq = CpuBlockUtil.Weight(f, p + "attn_q.weight");
        _wk = CpuBlockUtil.Weight(f, p + "attn_k.weight");
        _wv = CpuBlockUtil.Weight(f, p + "attn_v.weight");
        _wo = CpuBlockUtil.Weight(f, p + "attn_output.weight");
        CpuBlockUtil.Check(_wq, c.EmbeddingLength, 2 * c.QDim);
        CpuBlockUtil.Check(_wk, c.EmbeddingLength, c.KvDim);
        CpuBlockUtil.Check(_wv, c.EmbeddingLength, c.KvDim);
        CpuBlockUtil.Check(_wo, c.QDim, c.EmbeddingLength);
        if (c.HeadDim % 16 != 0)
        {
            throw new NotSupportedException($"head_dim {c.HeadDim} must be a multiple of 16");
        }
    }

    public IKvLayer CreateKvLayer(int capacity) => new CpuKvLayer(capacity, _b.Config.KvDim);

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        var kv = (CpuKvLayer)ctx.Kv[Layer];
        int n = hidden.NTokens;
        int pos0 = ctx.Pos0;
        int nEmbd = c.EmbeddingLength, hd = c.HeadDim, nHead = c.HeadCount, nKv = c.HeadCountKv;
        int qDim = c.QDim, kvDim = c.KvDim, ropeDims = c.RopeDims;
        float eps = c.RmsEps;
        if (pos0 + n > kv.Capacity)
        {
            throw new InvalidOperationException($"Context overflow: {pos0 + n} > {kv.Capacity}");
        }
        CpuThreadPool pool = _b.Pool;
        float* x = hidden.Pointer;
        float* norm = _b.Scratch("norm", (long)n * nEmbd);
        float* qg = _b.Scratch("qg", (long)n * 2 * qDim);
        float* q = _b.Scratch("q", (long)n * qDim);
        float* gate = _b.Scratch("gate", (long)n * qDim);
        float* k = _b.Scratch("k", (long)n * kvDim);
        float* v = _b.Scratch("v", (long)n * kvDim);
        float* att = _b.Scratch("att", (long)n * qDim);
        float* o = _b.Scratch("o", (long)n * nEmbd);
        float* scores = _b.Scratch("scores", CpuAttention.ScratchFloats(pool.Threads, kv.Capacity, nHead, nKv));
        float* rope = _b.RopeTable(pos0, n);

        long t0 = CpuProfiler.Start();
        CpuBlockUtil.NormRows(pool, x, _attnNorm, norm, n, nEmbd, eps);
        CpuBlockUtil.MatMulShared(_b.MatMul, norm, n, (_wq, (IntPtr)qg), (_wk, (IntPtr)k), (_wv, (IntPtr)v));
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
        CpuProfiler.Stop("attn.rope", t0);
        t0 = CpuProfiler.Start();
        CpuAttention.Run(pool, kv, q, att, n, pos0, nHead, nKv, hd, scores);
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
        CpuOps.Add(x, o, (long)n * nEmbd);
        CpuProfiler.Stop("attn.out", t0);
    }

    public void Dispose()
    {
    }
}

/// <summary>x += W_out · (rms_norm(delta_rule(conv(W_qkv · h))) * silu(z)), h = rms(x): Qwen3.5's Gated DeltaNet
/// (linear attention) on the CPU. The projection gives q|k|v (and z, the output gate; one fused matrix
/// attn_qkv_gate or attn_qkv + attn_gate); q|k|v go through the causal conv1d and SiLU, q and k are L2-normalized
/// per head, and beta = sigmoid(b), g = softplus(a + dt_bias) * ssm_a (ssm_a = -exp(A_log)) come from
/// ssm_beta_alpha (or ssm_beta + ssm_alpha). The session's state is a <see cref="DeltaNetStateLayer"/>.</summary>
public sealed unsafe class CpuDeltaNetBlock : IAttentionBlock
{
    private readonly CpuBackend _b;
    private readonly LinearAttentionConfig _lc;
    private readonly WeightRef _wQkv, _wZ, _wBeta, _wAlpha, _wOut;
    private readonly bool _fusedQkvz, _fusedBa, _sigmoidGate;
    private readonly float* _attnNorm, _dtBias, _a, _ssmNorm;
    private readonly NativeBuffer _convT; // conv taps as [kernel x channels]

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "cpu";

    /// <summary><paramref name="qwen4"/>: Qwen4's variant, without attn_norm (the caller's hyper-connection mixer
    /// gives the input; use <see cref="Forward"/>) and with a sigmoid output gate instead of SiLU.</summary>
    public CpuDeltaNetBlock(CpuBackend backend, GgufFile f, int layer, bool qwen4 = false)
    {
        _sigmoidGate = qwen4;
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        _lc = c.Linear ?? throw new ArgumentException("Not a hybrid model", nameof(backend));
        LinearAttentionConfig lc = _lc;
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, channels = lc.ConvChannels, hv = lc.ValueHeads;
        _attnNorm = qwen4 ? null : CpuBlockUtil.F32Vector(f, p + "attn_norm.weight", nEmbd);
        if (f.FindTensor(p + "attn_qkv_gate.weight") is not null)
        {
            _fusedQkvz = true;
            _wQkv = CpuBlockUtil.Weight(f, p + "attn_qkv_gate.weight");
            CpuBlockUtil.Check(_wQkv, nEmbd, channels + lc.ValueDim);
        }
        else
        {
            _wQkv = CpuBlockUtil.Weight(f, p + "attn_qkv.weight");
            _wZ = CpuBlockUtil.Weight(f, p + "attn_gate.weight");
            CpuBlockUtil.Check(_wQkv, nEmbd, channels);
            CpuBlockUtil.Check(_wZ, nEmbd, lc.ValueDim);
        }
        if (f.FindTensor(p + "ssm_beta_alpha.weight") is not null)
        {
            _fusedBa = true;
            _wBeta = CpuBlockUtil.Weight(f, p + "ssm_beta_alpha.weight");
            CpuBlockUtil.Check(_wBeta, nEmbd, 2 * hv);
        }
        else
        {
            _wBeta = CpuBlockUtil.Weight(f, p + "ssm_beta.weight");
            _wAlpha = CpuBlockUtil.Weight(f, p + "ssm_alpha.weight");
            CpuBlockUtil.Check(_wBeta, nEmbd, hv);
            CpuBlockUtil.Check(_wAlpha, nEmbd, hv);
        }
        _wOut = CpuBlockUtil.Weight(f, p + "ssm_out.weight");
        CpuBlockUtil.Check(_wOut, lc.ValueDim, nEmbd);
        _dtBias = CpuBlockUtil.F32Vector(f, p + "ssm_dt.bias", hv);
        _a = CpuBlockUtil.F32Vector(f, p + "ssm_a", hv);
        _ssmNorm = CpuBlockUtil.F32Vector(f, p + "ssm_norm.weight", lc.HeadDim);
        float* conv = CpuBlockUtil.F32Vector(f, p + "ssm_conv1d.weight", lc.ConvKernel * channels);
        _convT = new NativeBuffer((long)lc.ConvKernel * channels * sizeof(float));
        for (int ch = 0; ch < channels; ch++)
        {
            for (int i = 0; i < lc.ConvKernel; i++)
            {
                _convT.Floats[(long)i * channels + ch] = conv[(long)ch * lc.ConvKernel + i];
            }
        }
    }

    public IKvLayer CreateKvLayer(int capacity) => new DeltaNetStateLayer(capacity, _lc);

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        if (_attnNorm is null)
        {
            throw new InvalidOperationException("A Qwen4 DeltaNet block runs through Forward");
        }
        ModelConfig c = _b.Config;
        int n = hidden.NTokens, nEmbd = c.EmbeddingLength;
        float* x = hidden.Pointer;
        float* norm = _b.Scratch("norm", (long)n * nEmbd);
        float* o = _b.Scratch("o", (long)n * nEmbd);
        CpuBlockUtil.NormRows(_b.Pool, x, _attnNorm, norm, n, nEmbd, c.RmsEps);
        Forward(norm, n, o, ctx);
        CpuOps.Add(x, o, (long)n * nEmbd);
    }

    /// <summary>The block without its norm and residual add: <paramref name="o"/> [n x n_embd] =
    /// W_out · gated_norm(delta_rule(...)) for the normalized input <paramref name="norm"/> [n x n_embd]; advances the
    /// session's recurrent state.</summary>
    public void Forward(float* norm, int n, float* o, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        LinearAttentionConfig lc = _lc;
        var st = (DeltaNetStateLayer)ctx.Kv[Layer];
        if (st.Position != ctx.Pos0)
        {
            throw new InvalidOperationException(
                $"Layer {Layer}: recurrent state holds {st.Position} tokens, the batch starts at {ctx.Pos0}");
        }
        int nEmbd = c.EmbeddingLength, d = lc.HeadDim, hk = lc.KeyHeads, hv = lc.ValueHeads;
        int channels = lc.ConvChannels, keyDim = lc.KeyDim, valueDim = lc.ValueDim, kernel = lc.ConvKernel;
        float eps = c.RmsEps;
        CpuThreadPool pool = _b.Pool;
        int qkvzCols = _fusedQkvz ? channels + valueDim : channels;
        float* qkvz = _b.Scratch("dn.qkvz", (long)n * qkvzCols);
        float* zSep = _fusedQkvz ? null : _b.Scratch("dn.z", (long)n * valueDim);
        float* ba = _b.Scratch("dn.ba", (long)n * 2 * hv);
        float* conv = _b.Scratch("dn.conv", (long)n * channels);
        float* gb = _b.Scratch("dn.gb", (long)n * 2 * hv); // [n x hv] g, then [n x hv] beta
        float* core = _b.Scratch("dn.core", (long)n * valueDim);

        long t0 = CpuProfiler.Start();
        if (_fusedQkvz && _fusedBa)
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, norm, n, (_wQkv, (IntPtr)qkvz), (_wBeta, (IntPtr)ba));
        }
        else if (_fusedQkvz)
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, norm, n, (_wQkv, (IntPtr)qkvz), (_wBeta, (IntPtr)ba),
                (_wAlpha, (IntPtr)(ba + (long)n * hv)));
        }
        else if (_fusedBa)
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, norm, n, (_wQkv, (IntPtr)qkvz), (_wZ, (IntPtr)zSep), (_wBeta, (IntPtr)ba));
        }
        else
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, norm, n, (_wQkv, (IntPtr)qkvz), (_wZ, (IntPtr)zSep),
                (_wBeta, (IntPtr)ba), (_wAlpha, (IntPtr)(ba + (long)n * hv)));
        }
        float* z = _fusedQkvz ? qkvz + channels : zSep;
        long zStride = _fusedQkvz ? qkvzCols : valueDim;
        CpuProfiler.Stop("dn.proj", t0);
        t0 = CpuProfiler.Start();

        // Gates: fused rows are [beta (hv) | alpha (hv)] per token; separate ones are [n x hv] beta, then alpha.
        float* dtBias = _dtBias, aLog = _a;
        bool fusedBa = _fusedBa;
        for (int t = 0; t < n; t++)
        {
            for (int h = 0; h < hv; h++)
            {
                float b = fusedBa ? ba[(long)t * 2 * hv + h] : ba[(long)t * hv + h];
                float a = fusedBa ? ba[(long)t * 2 * hv + hv + h] : ba[(long)n * hv + (long)t * hv + h];
                gb[(long)t * hv + h] = DeltaNet.Softplus(a + dtBias[h]) * aLog[h];
                gb[(long)n * hv + (long)t * hv + h] = DeltaNet.Sigmoid(b);
            }
        }

        // Causal conv1d + SiLU over q|k|v, channels split over the workers, then the history moves on.
        float* convState = st.Conv;
        float* convT = _convT.Floats;
        int blocks = Math.Max(1, Math.Min(pool.Threads * 2, channels / 64));
        pool.For(blocks, (s, e) =>
        {
            for (int blk = s; blk < e; blk++)
            {
                int c0 = (int)((long)channels * blk / blocks) & ~7;
                int c1 = blk == blocks - 1 ? channels : (int)((long)channels * (blk + 1) / blocks) & ~7;
                DeltaNet.ConvSilu(qkvz, qkvzCols, n, channels, convState, convT, kernel, conv, c0, c1);
            }
        });
        DeltaNet.ConvShift(qkvz, qkvzCols, n, channels, convState, kernel);

        // L2-normalize the q and k heads.
        pool.For(n * 2 * hk, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                int t = i / (2 * hk), h = i % (2 * hk);
                DeltaNet.L2Norm(conv + (long)t * channels + (long)h * d, d, eps);
            }
        });
        CpuProfiler.Stop("dn.conv", t0);
        t0 = CpuProfiler.Start();

        // The delta rule, one value head per work item; value head h reads key head h % hk.
        float* state = st.State;
        pool.ForDynamic(hv, 1, (h, _) =>
        {
            int kh = h % hk;
            DeltaNet.Recurrence(state + (long)h * d * d, d,
                conv + (long)kh * d, conv + keyDim + (long)kh * d, conv + 2L * keyDim + (long)h * d, channels, channels,
                gb + h, gb + (long)n * hv + h, hv, core + (long)h * d, valueDim, n);
        });
        CpuProfiler.Stop("dn.core", t0);
        t0 = CpuProfiler.Start();

        // Gated RMSNorm per head: rms_norm(core) * ssm_norm * silu(z) (Qwen4: sigmoid(z)).
        float* ssmNorm = _ssmNorm;
        bool sigmoidGate = _sigmoidGate;
        pool.For(n * hv, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                int t = i / hv, h = i % hv;
                float* oh = core + (long)t * valueDim + (long)h * d;
                float* zh = z + t * zStride + (long)h * d;
                CpuOps.RmsNorm(oh, ssmNorm, oh, d, eps);
                for (int j = 0; j < d; j++)
                {
                    float zj = zh[j];
                    oh[j] *= sigmoidGate ? 1.0f / (1.0f + MathF.Exp(-zj)) : zj / (1.0f + MathF.Exp(-zj));
                }
            }
        });
        _b.MatMul.Run(_wOut, core, n, o);
        CpuProfiler.Stop("dn.out", t0);

        // Prompt batches leave a checkpoint behind (KvCache.Truncate can return to it); decode steps do not.
        st.Advance(n, checkpoint: ctx.Checkpoint);
    }

    public void Dispose() => _convT.Dispose();
}
