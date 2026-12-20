using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>The Gated DeltaNet body (linear attention) on the CPU: W_out · (rms_norm(delta_rule(conv(W_qkv · x))) *
/// silu(z)) for the input x. The projection gives q|k|v (and z, the output gate; one fused matrix attn_qkv_gate or
/// attn_qkv + attn_gate); q|k|v go through the causal conv1d and SiLU, q and k are L2-normalized per head, and
/// beta = sigmoid(b), g = softplus(a + dt_bias) * ssm_a (ssm_a = -exp(A_log)) come from ssm_beta_alpha (or ssm_beta +
/// ssm_alpha). The session's state is a <see cref="DeltaNetStateLayer"/>. Qwen3.5 wraps it in
/// <see cref="CpuPreNormAttention"/>, Qwen4 (sigmoid output gate) in <see cref="CpuHyperConnectionAttention"/>.</summary>
internal sealed unsafe class CpuDeltaNetBody : ICpuAttentionBody
{
    private readonly CpuBackend _b;
    private readonly LinearAttentionConfig _lc;
    private readonly WeightRef _wQkv, _wZ, _wBeta, _wAlpha, _wOut;
    private readonly bool _fusedQkvz, _fusedBa, _sigmoidGate;
    private readonly float* _dtBias, _a, _ssmNorm;
    private readonly NativeBuffer _convT; // conv taps as [kernel x channels]
    private readonly long _extraStateFloats;

    public int Layer { get; }

    /// <param name="sigmoidGate">The output gate: sigmoid(z) (Qwen4) instead of silu(z) (Qwen3.5).</param>
    /// <param name="extraStateFloats">Floats the layer's state keeps after the DeltaNet state for a wrapper part
    /// (Qwen4's n-gram embedding, <see cref="DeltaNetStateLayer.Extra"/>).</param>
    public CpuDeltaNetBody(CpuBackend backend, GgufFile f, int layer, bool sigmoidGate = false,
        long extraStateFloats = 0)
    {
        _sigmoidGate = sigmoidGate;
        _extraStateFloats = extraStateFloats;
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        _lc = c.Linear ?? throw new ArgumentException("Not a hybrid model", nameof(backend));
        LinearAttentionConfig lc = _lc;
        string p = $"blk.{layer}.";
        int nEmbd = c.EmbeddingLength, channels = lc.ConvChannels, hv = lc.ValueHeads;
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

    public IKvLayer CreateKvLayer(int capacity) => new DeltaNetStateLayer(capacity, _lc, _extraStateFloats);

    /// <summary>The layer's recurrent state, checked to hold exactly the tokens before the batch.</summary>
    public static DeltaNetStateLayer StateOf(in BlockContext ctx, int layer)
    {
        var st = (DeltaNetStateLayer)ctx.Kv[layer];
        if (st.Position != ctx.Pos0)
        {
            throw new InvalidOperationException(
                $"Layer {layer}: recurrent state holds {st.Position} tokens, the batch starts at {ctx.Pos0}");
        }
        return st;
    }

    /// <summary><paramref name="output"/> [n x n_embd] = W_out · gated_norm(delta_rule(...)) for the input
    /// <paramref name="input"/> [n x n_embd]; advances the session's recurrent state.</summary>
    public void Forward(float* input, int n, float* output, bool accumulate, float* residual, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        LinearAttentionConfig lc = _lc;
        DeltaNetStateLayer st = StateOf(ctx, Layer);
        st.OpenBatch(n);
        int d = lc.HeadDim, hk = lc.KeyHeads, hv = lc.ValueHeads;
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
            CpuBlockUtil.MatMulShared(_b.MatMul, input, n, (_wQkv, (IntPtr)qkvz), (_wBeta, (IntPtr)ba));
        }
        else if (_fusedQkvz)
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, input, n, (_wQkv, (IntPtr)qkvz), (_wBeta, (IntPtr)ba),
                (_wAlpha, (IntPtr)(ba + (long)n * hv)));
        }
        else if (_fusedBa)
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, input, n, (_wQkv, (IntPtr)qkvz), (_wZ, (IntPtr)zSep),
                (_wBeta, (IntPtr)ba));
        }
        else
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, input, n, (_wQkv, (IntPtr)qkvz), (_wZ, (IntPtr)zSep),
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
        // While speculating, the conv history after each kept row goes to its slot.
        for (int row = 0; row < n - 1; row++)
        {
            float* slot = st.StepSlot(row, n);
            if (slot != null)
            {
                long bytes = st.ConvFloats * sizeof(float);
                Buffer.MemoryCopy(convState, slot, bytes, bytes);
                DeltaNet.ConvShift(qkvz, qkvzCols, row + 1, channels, slot, kernel);
            }
        }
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

        // The delta rule, one value head per work item; value head h reads key head h % hk. While speculating, in
        // parts that end after each kept row, whose state goes to its slot (token by token either way, so the parts
        // compute exactly what one call would).
        float* state = st.State;
        long slotState = st.StateOffset;
        int parts = 0;
        int* ends = stackalloc int[CheckpointRing<NativeBuffer>.SpeculationSlots + 1];
        float** slots = stackalloc float*[CheckpointRing<NativeBuffer>.SpeculationSlots + 1];
        for (int row = 0; row < n - 1; row++)
        {
            float* slot = st.StepSlot(row, n);
            if (slot != null)
            {
                ends[parts] = row + 1;
                slots[parts++] = slot + slotState;
            }
        }
        ends[parts] = n;
        slots[parts] = null;
        pool.ForDynamic(hv, 1, (h, _) =>
        {
            int kh = h % hk;
            float* sh = state + (long)h * d * d;
            for (int part = 0, from = 0; part <= parts; from = ends[part++])
            {
                long r0 = (long)from * channels;
                DeltaNet.Recurrence(sh, d,
                    conv + r0 + (long)kh * d, conv + r0 + keyDim + (long)kh * d, conv + r0 + 2L * keyDim + (long)h * d,
                    channels, channels, gb + (long)from * hv + h, gb + (long)n * hv + (long)from * hv + h, hv,
                    core + (long)from * valueDim + (long)h * d, valueDim, ends[part] - from);
                if (slots[part] != null)
                {
                    long bytes = (long)d * d * sizeof(float);
                    Buffer.MemoryCopy(sh, slots[part] + (long)h * d * d, bytes, bytes);
                }
            }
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
        float* o = CpuBodyOutput.Target(_b, output, accumulate, n);
        _b.MatMul.Run(_wOut, core, n, o);
        CpuProfiler.Stop("dn.out", t0);

        // Prompt batches leave a checkpoint behind (KvCache.Truncate can return to it); decode steps do not.
        st.Advance(n, checkpoint: ctx.Checkpoint, keep: ctx.KeepCheckpoint);
        CpuBodyOutput.Finish(_b, output, o, n);
    }

    public void Dispose() => _convT.Dispose();
}
