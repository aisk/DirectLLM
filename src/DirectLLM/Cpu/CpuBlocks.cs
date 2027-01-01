using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;

namespace DirectLLM.Cpu;

/// <summary>Helpers shared by the CPU blocks.</summary>
internal static unsafe class CpuBlockUtil
{
    public static WeightRef Weight(GgufFile f, string name) => WeightRef.From(f, f.GetTensor(name));

    /// <summary>A float vector (F32, or F16 / BF16 widened at load: <see cref="GgufFile.F32Data"/>).</summary>
    public static float* F32Vector(GgufFile f, string name, int expected)
    {
        GgufTensor t = f.GetTensor(name);
        if (!GgufFile.IsFloatType(t.Type) || t.ElementCount != expected)
        {
            throw new InvalidDataException($"{name}: expected F32[{expected}], got {t}");
        }
        return f.F32Data(t);
    }

    public static void Check(in WeightRef w, int cols, int rows)
    {
        if (w.Cols != cols || w.Rows != rows)
        {
            throw new InvalidDataException($"{w.Name}: expected {cols}x{rows}, got {w.Cols}x{w.Rows}");
        }
        if (!VecDot.HasDirect(w.Type))
        {
            throw new UnsupportedModelException(UnsupportedModelReason.QuantType,
                $"{w.Name}: weight type {w.Type} is not supported on the CPU") { Device = ComputeDevice.Cpu };
        }
    }

    /// <summary>RmsNorm of every row, rows in parallel when there are several.</summary>
    public static void NormRows(CpuThreadPool pool, float* x, float* w, float* y, int n, int dim, float eps)
    {
        if (n == 1)
        {
            CpuOps.RmsNorm(x, w, y, dim, eps);
            return;
        }
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                CpuOps.RmsNorm(x + (long)t * dim, w, y + (long)t * dim, dim, eps);
            }
        });
    }

    /// <summary>x *= sigmoid(gate) for <paramref name="n"/> rows of <paramref name="dim"/>, rows in parallel.</summary>
    public static void SigmoidGate(CpuThreadPool pool, float* x, float* gate, int n, int dim) => pool.For(n, (s, e) =>
    {
        for (long i = (long)s * dim; i < (long)e * dim; i++)
        {
            x[i] *= DeltaNet.Sigmoid(gate[i]);
        }
    });

    /// <summary>Several matmuls over the same input; activations are quantized once per activation format.</summary>
    public static void MatMulShared(CpuMatMul mm, float* x, int n, params ReadOnlySpan<(WeightRef W, IntPtr Y)> items)
    {
        if (n == 1)
        {
            GgmlType vdt = ActivationQuant.VecDotType(items[0].W.Type);
            bool same = true;
            foreach ((WeightRef w, IntPtr _) in items)
            {
                same &= ActivationQuant.VecDotType(w.Type) == vdt && VecDot.HasDirect(w.Type) && w.Cols == items[0].W.Cols;
            }
            if (same)
            {
                // One parallel region for all of them.
                mm.ComputeOne(items, mm.Quantize(items[0].W.Type, x, 1, items[0].W.Cols, out _));
                AddLora(mm, x, 1, items);
                return;
            }
        }
        GgmlType? current = null;
        byte* act = null;
        long arb = 0;
        foreach ((WeightRef w, IntPtr y) in items)
        {
            GgmlType vdt = ActivationQuant.VecDotType(w.Type);
            if (vdt != current)
            {
                act = mm.Quantize(w.Type, x, n, w.Cols, out arb);
                current = vdt;
            }
            mm.Compute(w, act, arb, n, (float*)y, w.Rows, 0, w.Rows);
        }
        AddLora(mm, x, n, items);
    }

    private static void AddLora(CpuMatMul mm, float* x, int n, ReadOnlySpan<(WeightRef W, IntPtr Y)> items)
    {
        if (mm.Lora is null)
        {
            return;
        }
        foreach ((WeightRef w, IntPtr y) in items)
        {
            mm.AddLora(w, x, n, (float*)y, w.Rows, 0, w.Rows);
        }
    }
}

/// <summary>The dense attention body on the CPU: Wo · attention(rope(qk_norm(Wq,Wk,Wv · input))), with the layer's KV
/// cache in host memory. The config's <see cref="AttentionStyle"/> picks the variant: QK norm or none, projection
/// biases, NEOX or interleaved RoPE, a query scale, a sigmoid gate on the attention's output; the config also says
/// which layers have a sliding window (<see cref="ModelConfig.WindowOf"/>) and which rotate
/// (<see cref="ModelConfig.HasRope"/>). Qwen3, Qwen2, Llama, Granite and Muse Glimmer run it under
/// <see cref="CpuPreNormAttention"/>.</summary>
internal sealed unsafe class CpuDenseAttention : ICpuKvFillBody
{
    private readonly CpuBackend _b;
    private readonly WeightRef _wq, _wk, _wv, _wo;
    private readonly WeightRef? _gate;
    private readonly float* _qNorm, _kNorm, _qBias, _kBias, _vBias;

    public int Layer { get; }

    public CpuDenseAttention(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        if (c.Attention.QkNorm)
        {
            _qNorm = CpuBlockUtil.F32Vector(f, p + "attn_q_norm.weight", c.HeadDim);
            _kNorm = CpuBlockUtil.F32Vector(f, p + "attn_k_norm.weight", c.HeadDim);
        }
        if (c.Attention.Bias)
        {
            _qBias = CpuBlockUtil.F32Vector(f, p + "attn_q.bias", c.QDim);
            _kBias = CpuBlockUtil.F32Vector(f, p + "attn_k.bias", c.KvDim);
            _vBias = CpuBlockUtil.F32Vector(f, p + "attn_v.bias", c.KvDim);
        }
        _wq = CpuBlockUtil.Weight(f, p + "attn_q.weight");
        _wk = CpuBlockUtil.Weight(f, p + "attn_k.weight");
        _wv = CpuBlockUtil.Weight(f, p + "attn_v.weight");
        _wo = CpuBlockUtil.Weight(f, p + "attn_output.weight");
        CpuBlockUtil.Check(_wq, c.EmbeddingLength, c.QDim);
        CpuBlockUtil.Check(_wk, c.EmbeddingLength, c.KvDim);
        CpuBlockUtil.Check(_wv, c.EmbeddingLength, c.KvDim);
        CpuBlockUtil.Check(_wo, c.QDim, c.EmbeddingLength);
        if (c.Attention.SeparateGate)
        {
            WeightRef gate = CpuBlockUtil.Weight(f, p + "attn_gate.weight");
            CpuBlockUtil.Check(gate, c.EmbeddingLength, c.QDim);
            _gate = gate;
            backend.RegisterStep(layer, CpuStep.AttnIn, _wq, _wk, _wv, gate);
        }
        else
        {
            backend.RegisterStep(layer, CpuStep.AttnIn, _wq, _wk, _wv);
        }
        backend.RegisterStep(layer, CpuStep.AttnOut, _wo);
        if (c.HeadDim % 16 != 0)
        {
            throw new NotSupportedException($"head_dim {c.HeadDim} must be a multiple of 16");
        }
    }

    public IKvLayer CreateKvLayer(int capacity) => 
        new CpuKvLayer(capacity, _b.Config.Kv, _b.Config.HeadCountKv, _b.Config.HeadDim,
            new KvWindow(capacity, _b.Config.WindowOf(Layer), _b.WindowReserve));

    public void Forward(float* input, int n, float* output, bool accumulate, float* residual, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        (CpuKvLayer kv, int slot0) = KvFor(ctx, n);
        int hd = c.HeadDim, nHead = c.HeadCount, nKv = c.HeadCountKv;
        CpuThreadPool pool = _b.Pool;
        float* q = _b.Scratch("q", (long)n * c.QDim);
        float* k = _b.Scratch("k", (long)n * c.KvDim);
        float* v = _b.Scratch("v", (long)n * c.KvDim);
        float* att = _b.Scratch("att", (long)n * c.QDim);
        float* scores = _b.Scratch("scores", CpuAttention.ScratchFloats(pool.Threads, kv.Rows, nHead, nKv));
        float* rope = c.HasRope(Layer) ? _b.RopeTable(ctx, n) : null;
        float* gate = null;

        long t0 = CpuProfiler.Start();
        if (_gate is { } wg)
        {
            gate = _b.Scratch("attn.gate", (long)n * c.QDim);
            CpuBlockUtil.MatMulShared(_b.MatMul, input, n, (_wq, (IntPtr)q), (_wk, (IntPtr)k), (_wv, (IntPtr)v),
                (wg, (IntPtr)gate));
        }
        else
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, input, n, (_wq, (IntPtr)q), (_wk, (IntPtr)k), (_wv, (IntPtr)v));
        }
        CpuProfiler.Stop("attn.qkv", t0);
        t0 = CpuProfiler.Start();
        PrepareHeads(q, k, v, n, rope);
        CpuAttention.Store(kv, k, v, n, slot0);
        CpuProfiler.Stop("attn.rope", t0);
        t0 = CpuProfiler.Start();
        CpuAttention.Run(pool, kv, q, att, n, slot0, c.WindowOf(Layer), nHead, nKv, hd, scores, groupedDecode: true);
        CpuProfiler.Stop("attn.core", t0);
        t0 = CpuProfiler.Start();
        if (n == 1)
        {
            _b.PrefetchNext(Layer, CpuStep.AttnOut);
        }
        if (gate is not null)
        {
            CpuBlockUtil.SigmoidGate(pool, att, gate, n, c.QDim);
        }
        float* o = CpuBodyOutput.Target(_b, output, accumulate, n);
        _b.MatMul.Run(_wo, att, n, o);
        CpuBodyOutput.Finish(_b, output, o, n);
        CpuProfiler.Stop("attn.out", t0);
    }

    /// <summary>Forward's K/V of the batch, without the queries, the attention or the output.</summary>
    public void FillKv(float* input, int n, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        (CpuKvLayer kv, int slot0) = KvFor(ctx, n);
        float* k = _b.Scratch("k", (long)n * c.KvDim);
        float* v = _b.Scratch("v", (long)n * c.KvDim);
        float* rope = c.HasRope(Layer) ? _b.RopeTable(ctx, n) : null;
        long t0 = CpuProfiler.Start();
        CpuBlockUtil.MatMulShared(_b.MatMul, input, n, (_wk, (IntPtr)k), (_wv, (IntPtr)v));
        PrepareHeads(null, k, v, n, rope);
        CpuAttention.Store(kv, k, v, n, slot0);
        CpuProfiler.Stop("attn.kv-fill", t0);
    }

    /// <summary>The layer's cache and the batch's first slot in it.</summary>
    private (CpuKvLayer Kv, int Slot0) KvFor(in BlockContext ctx, int n)
    {
        var kv = (CpuKvLayer)ctx.Kv[Layer];
        return (kv, kv.Slot(ctx.Pos0, n));
    }

    /// <summary>The projections' way into the attention, in place: biases, QK norm and RoPE, and the query scale.
    /// <paramref name="q"/> null: K and V only. <paramref name="rope"/> null: no rotation.</summary>
    private void PrepareHeads(float* q, float* k, float* v, int n, float* rope)
    {
        ModelConfig c = _b.Config;
        AttentionStyle style = c.Attention;
        int hd = c.HeadDim, nQ = q is null ? 0 : c.HeadCount, heads = nQ + c.HeadCountKv;
        int qDim = c.QDim, kvDim = c.KvDim;
        float eps = c.RmsEps;
        float* qNorm = _qNorm, kNorm = _kNorm, qBias = _qBias, kBias = _kBias;
        if (_vBias is not null)
        {
            for (int t = 0; t < n; t++)
            {
                CpuOps.Add(v + (long)t * kvDim, _vBias, kvDim);
            }
        }
        _b.Pool.For(n * heads, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                int t = i / heads;
                int h = i % heads;
                bool isQ = h < nQ;
                float* head = isQ ? q + (long)t * qDim + h * hd : k + (long)t * kvDim + (h - nQ) * hd;
                if (qBias is not null)
                {
                    CpuOps.Add(head, isQ ? qBias + h * hd : kBias + (h - nQ) * hd, hd);
                }
                if (style.QkNorm)
                {
                    CpuOps.RmsNorm(head, isQ ? qNorm : kNorm, head, hd, eps);
                }
                if (rope is not null)
                {
                    float* r = rope + (long)t * hd;
                    if (style.Interleaved)
                    {
                        CpuOps.RopeInterleaved(head, r, hd);
                    }
                    else
                    {
                        CpuOps.RopeNeox(head, r, hd);
                    }
                }
                if (isQ && style.QueryScale != 1f)
                {
                    CpuOps.Scale(head, style.QueryScale, hd);
                }
            }
        });
    }

    public void Dispose()
    {
    }
}

/// <summary>The dense SwiGLU FFN body on the CPU: W_down · (silu(W_gate · input) * (W_up · input)).</summary>
internal sealed unsafe class CpuDenseFfnBody : ICpuBody
{
    private readonly CpuBackend _b;
    private readonly WeightRef _gate, _up, _down;

    public int Layer { get; }

    public CpuDenseFfnBody(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        _gate = CpuBlockUtil.Weight(f, p + "ffn_gate.weight");
        _up = CpuBlockUtil.Weight(f, p + "ffn_up.weight");
        _down = CpuBlockUtil.Weight(f, p + "ffn_down.weight");
        CpuBlockUtil.Check(_gate, c.EmbeddingLength, c.FeedForwardLength);
        CpuBlockUtil.Check(_up, c.EmbeddingLength, c.FeedForwardLength);
        CpuBlockUtil.Check(_down, c.FeedForwardLength, c.EmbeddingLength);
        backend.RegisterStep(layer, CpuStep.FfnIn, _gate, _up);
        backend.RegisterStep(layer, CpuStep.FfnOut, _down);
    }

    public void Forward(float* input, int n, float* output, bool accumulate, float* residual, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int nEmbd = c.EmbeddingLength, nFf = c.FeedForwardLength;
        float* gate = _b.Scratch("ffn.gate", (long)n * nFf);
        float* up = _b.Scratch("up", (long)n * nFf);
        float* o = CpuBodyOutput.Target(_b, output, accumulate, n);

        long t0 = CpuProfiler.Start();
        if (n == 1)
        {
            byte* act = _b.MatMul.GateUpSilu(_gate, _up, input, gate, up, _down.Type, out long arb);
            if (act is not null)
            {
                CpuProfiler.Stop("ffn.gate_up", t0);
                t0 = CpuProfiler.Start();
                _b.PrefetchNext(Layer, CpuStep.FfnOut);
                _b.MatMul.Compute(_down, act, arb, 1, o, nEmbd, 0, nEmbd);
                _b.MatMul.AddLora(_down, gate, 1, o, nEmbd, 0, nEmbd); // gate holds silu(gate) * up
                CpuBodyOutput.Finish(_b, output, o, 1);
                CpuProfiler.Stop("ffn.down", t0);
                return;
            }
        }
        CpuBlockUtil.MatMulShared(_b.MatMul, input, n, (_gate, (IntPtr)gate), (_up, (IntPtr)up));
        CpuProfiler.Stop("ffn.gate_up", t0);
        t0 = CpuProfiler.Start();
        _b.Pool.For(n, (s, e) => CpuOps.SiluMul(gate + (long)s * nFf, up + (long)s * nFf, (e - s) * nFf));
        CpuProfiler.Stop("ffn.silu", t0);
        t0 = CpuProfiler.Start();
        if (n == 1)
        {
            _b.PrefetchNext(Layer, CpuStep.FfnOut);
        }
        _b.MatMul.Run(_down, gate, n, o);
        CpuBodyOutput.Finish(_b, output, o, n);
        CpuProfiler.Stop("ffn.down", t0);
    }

    public void Dispose()
    {
    }
}

/// <summary>Embedding lookup from the memory-mapped token_embd (dequantizes one row per token).</summary>
internal sealed unsafe class CpuEmbedding : IEmbedding
{
    private readonly WeightRef _w;
    private readonly Adapters.LoraTensor[] _lora;

    /// <param name="lora">The adapters' token embedding pairs: each row gains scale · B · A[token].</param>
    public CpuEmbedding(GgufFile f, Adapters.LoraTensor[]? lora = null)
    {
        _lora = lora ?? [];
        _w = CpuBlockUtil.Weight(f, "token_embd.weight");
        if (!Dequant.IsSupported(_w.Type))
        {
            throw new NotSupportedException($"token_embd type {_w.Type} is not supported");
        }
    }

    public void Lookup(ReadOnlySpan<int> tokens, HiddenState hidden)
    {
        hidden.Resize(tokens.Length);
        float* x = hidden.Pointer;
        for (int t = 0; t < tokens.Length; t++)
        {
            int id = tokens[t];
            if ((uint)id >= (uint)_w.Rows)
            {
                throw new ArgumentOutOfRangeException(nameof(tokens), $"Token id {id} out of range [0, {_w.Rows})");
            }
            Dequant.Row(_w.Type, _w.Row(id), x + (long)t * _w.Cols, _w.Cols);
        }
        CpuLora.AddLookup(_lora, tokens, x, _w.Cols);
    }
}

/// <summary>An embedding whose rows are normalized before the first layer: rms_norm(row), without a weight.</summary>
internal sealed unsafe class CpuNormedEmbedding(IEmbedding inner, float eps) : IEmbedding
{
    public void Lookup(ReadOnlySpan<int> tokens, HiddenState hidden)
    {
        inner.Lookup(tokens, hidden);
        float* x = hidden.Pointer;
        for (int t = 0; t < tokens.Length; t++)
        {
            float* row = x + (long)t * hidden.NEmbd;
            CpuOps.RmsNorm(row, row, hidden.NEmbd, eps);
        }
    }
}
