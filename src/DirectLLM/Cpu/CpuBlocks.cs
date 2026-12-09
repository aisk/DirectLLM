using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>Helpers shared by the CPU blocks.</summary>
internal static unsafe class CpuBlockUtil
{
    public static WeightRef Weight(GgufFile f, string name) => WeightRef.From(f, f.GetTensor(name));

    public static float* F32Vector(GgufFile f, string name, int expected)
    {
        GgufTensor t = f.GetTensor(name);
        if (t.Type != GgmlType.F32 || t.ElementCount != expected)
        {
            throw new InvalidDataException($"{name}: expected F32[{expected}], got {t}");
        }
        return (float*)f.TensorData(t);
    }

    public static void Check(in WeightRef w, int cols, int rows)
    {
        if (w.Cols != cols || w.Rows != rows)
        {
            throw new InvalidDataException($"{w.Name}: expected {cols}x{rows}, got {w.Cols}x{w.Rows}");
        }
        if (!VecDot.HasDirect(w.Type))
        {
            throw new NotSupportedException($"{w.Name}: weight type {w.Type} is not supported on the CPU");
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

    /// <summary>Several matmuls over the same input; activations are quantized once per activation format.</summary>
    public static void MatMulShared(CpuMatMul mm, float* x, int n, params ReadOnlySpan<(WeightRef W, IntPtr Y)> items)
    {
        if (n == 1 && CpuMatMul.FusedDecode)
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
    }
}

/// <summary>x += Wo · attention(rope(qk_norm(Wq,Wk,Wv · rms(x)))) on the CPU, with the layer's KV cache in host memory.</summary>
public sealed unsafe class CpuAttnBlock : IAttentionBlock
{
    private readonly CpuBackend _b;
    private readonly WeightRef _wq, _wk, _wv, _wo;
    private readonly float* _attnNorm, _qNorm, _kNorm;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "cpu";

    public CpuAttnBlock(CpuBackend backend, GgufFile f, int layer)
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
        CpuBlockUtil.Check(_wq, c.EmbeddingLength, c.QDim);
        CpuBlockUtil.Check(_wk, c.EmbeddingLength, c.KvDim);
        CpuBlockUtil.Check(_wv, c.EmbeddingLength, c.KvDim);
        CpuBlockUtil.Check(_wo, c.QDim, c.EmbeddingLength);
        backend.RegisterStep(layer, CpuStep.AttnIn, _wq, _wk, _wv);
        backend.RegisterStep(layer, CpuStep.AttnOut, _wo);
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
        int qDim = c.QDim, kvDim = c.KvDim;
        float eps = c.RmsEps;
        if (pos0 + n > kv.Capacity)
        {
            throw new InvalidOperationException($"Context overflow: {pos0 + n} > {kv.Capacity}");
        }
        CpuThreadPool pool = _b.Pool;
        float* x = hidden.Pointer;
        float* norm = _b.Scratch("norm", (long)n * nEmbd);
        float* q = _b.Scratch("q", (long)n * qDim);
        float* k = _b.Scratch("k", (long)n * kvDim);
        float* v = _b.Scratch("v", (long)n * kvDim);
        float* att = _b.Scratch("att", (long)n * qDim);
        float* o = _b.Scratch("o", (long)n * nEmbd);
        float* scores = _b.Scratch("scores", pool.Threads * CpuAttention.ScratchPerWorker(kv.Capacity, nHead, nKv));
        float* rope = _b.RopeTable(pos0, n);

        long t0 = CpuProfiler.Start();
        if (n == 1)
        {
            _b.PrefetchNext(Layer, CpuStep.AttnIn);
        }
        CpuBlockUtil.NormRows(pool, x, _attnNorm, norm, n, nEmbd, eps);
        CpuBlockUtil.MatMulShared(_b.MatMul, norm, n, (_wq, (IntPtr)q), (_wk, (IntPtr)k), (_wv, (IntPtr)v));
        CpuProfiler.Stop("attn.qkv", t0);
        t0 = CpuProfiler.Start();

        float* qNorm = _qNorm, kNorm = _kNorm;
        pool.For(n * (nHead + nKv), (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                int t = i / (nHead + nKv);
                int h = i % (nHead + nKv);
                float* r = rope + (long)t * hd;
                float* head = h < nHead ? q + (long)t * qDim + h * hd : k + (long)t * kvDim + (h - nHead) * hd;
                CpuOps.RmsNorm(head, h < nHead ? qNorm : kNorm, head, hd, eps);
                CpuOps.RopeNeox(head, r, hd);
            }
        });

        CpuAttention.Store(kv, k, v, n, pos0);
        CpuProfiler.Stop("attn.rope", t0);
        t0 = CpuProfiler.Start();
        CpuAttention.Run(pool, kv, q, att, n, pos0, nHead, nKv, hd, scores);
        CpuProfiler.Stop("attn.core", t0);
        t0 = CpuProfiler.Start();
        if (n == 1)
        {
            _b.PrefetchNext(Layer, CpuStep.AttnOut);
        }
        _b.MatMul.Run(_wo, att, n, o);
        CpuOps.Add(x, o, (long)n * nEmbd);
        CpuProfiler.Stop("attn.out", t0);
    }

    public void Dispose()
    {
    }
}

/// <summary>x += W_down · (silu(W_gate · h) * (W_up · h)), h = rms(x) on the CPU.</summary>
public sealed unsafe class CpuFfnBlock : IBlockExecutor
{
    private readonly CpuBackend _b;
    private readonly WeightRef _gate, _up, _down;
    private readonly float* _norm;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Ffn;
    public string Device => "cpu";

    public CpuFfnBlock(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        _norm = CpuBlockUtil.F32Vector(f, p + c.FfnNormName, c.EmbeddingLength);
        _gate = CpuBlockUtil.Weight(f, p + "ffn_gate.weight");
        _up = CpuBlockUtil.Weight(f, p + "ffn_up.weight");
        _down = CpuBlockUtil.Weight(f, p + "ffn_down.weight");
        CpuBlockUtil.Check(_gate, c.EmbeddingLength, c.FeedForwardLength);
        CpuBlockUtil.Check(_up, c.EmbeddingLength, c.FeedForwardLength);
        CpuBlockUtil.Check(_down, c.FeedForwardLength, c.EmbeddingLength);
        backend.RegisterStep(layer, CpuStep.FfnIn, _gate, _up);
        backend.RegisterStep(layer, CpuStep.FfnOut, _down);
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens;
        int nEmbd = c.EmbeddingLength, nFf = c.FeedForwardLength;
        CpuThreadPool pool = _b.Pool;
        float* x = hidden.Pointer;
        float* norm = _b.Scratch("norm", (long)n * nEmbd);
        float* gate = _b.Scratch("gate", (long)n * nFf);
        float* up = _b.Scratch("up", (long)n * nFf);
        float* o = _b.Scratch("o", (long)n * nEmbd);

        long t0 = CpuProfiler.Start();
        if (n == 1)
        {
            _b.PrefetchNext(Layer, CpuStep.FfnIn);
            CpuOps.RmsNorm(x, _norm, norm, nEmbd, c.RmsEps);
            long arb = 0;
            byte* act = CpuMatMul.FusedDecode ? _b.MatMul.GateUpSilu(_gate, _up, norm, gate, up, _down.Type, out arb) : null;
            if (act is not null)
            {
                CpuProfiler.Stop("ffn.gate_up", t0);
                t0 = CpuProfiler.Start();
                _b.PrefetchNext(Layer, CpuStep.FfnOut);
                _b.MatMul.Compute(_down, act, arb, 1, o, nEmbd, 0, nEmbd);
                CpuOps.Add(x, o, nEmbd);
                CpuProfiler.Stop("ffn.down", t0);
                return;
            }
        }
        CpuBlockUtil.NormRows(pool, x, _norm, norm, n, nEmbd, c.RmsEps);
        CpuBlockUtil.MatMulShared(_b.MatMul, norm, n, (_gate, (IntPtr)gate), (_up, (IntPtr)up));
        CpuProfiler.Stop("ffn.gate_up", t0);
        t0 = CpuProfiler.Start();
        pool.For(n, (s, e) => CpuOps.SiluMul(gate + (long)s * nFf, up + (long)s * nFf, (e - s) * nFf));
        CpuProfiler.Stop("ffn.silu", t0);
        t0 = CpuProfiler.Start();
        if (n == 1)
        {
            _b.PrefetchNext(Layer, CpuStep.FfnOut);
        }
        _b.MatMul.Run(_down, gate, n, o);
        CpuOps.Add(x, o, (long)n * nEmbd);
        CpuProfiler.Stop("ffn.down", t0);
    }

    public void Dispose()
    {
    }
}

/// <summary>Embedding lookup from the memory-mapped token_embd (dequantizes one row per token).</summary>
public sealed unsafe class CpuEmbedding : IEmbedding
{
    private readonly WeightRef _w;

    public CpuEmbedding(GgufFile f)
    {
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
    }
}

/// <summary>Final RmsNorm and output projection on the CPU. Uses token_embd when output.weight is absent (tied).</summary>
public sealed unsafe class CpuOutputHead : IOutputHead
{
    private readonly CpuBackend _b;
    private readonly float* _norm;
    private readonly WeightRef _w;

    public CpuOutputHead(CpuBackend backend, GgufFile f)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        _norm = CpuBlockUtil.F32Vector(f, "output_norm.weight", c.EmbeddingLength);
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        _w = WeightRef.From(f, t);
        CpuBlockUtil.Check(_w, c.EmbeddingLength, _w.Rows);
        if (_w.Rows < c.VocabSize)
        {
            throw new InvalidDataException($"{t.Name} has {_w.Rows} rows, vocabulary has {c.VocabSize}");
        }
    }

    public bool Tied => _w.Name == "token_embd.weight";

    public void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits)
    {
        int nEmbd = hidden.NEmbd;
        int m = rows.Length;
        int vocab = _b.Config.VocabSize;
        int stride = _w.Rows;
        if (logits.Length < (long)m * vocab)
        {
            throw new ArgumentException($"Logits buffer too small: {logits.Length} < {m} x {vocab}");
        }
        float* x = hidden.Pointer;
        float* norm = _b.Scratch("head_norm", (long)m * nEmbd);
        for (int i = 0; i < m; i++)
        {
            CpuOps.RmsNorm(x + (long)rows[i] * nEmbd, _norm, norm + (long)i * nEmbd, nEmbd, _b.Config.RmsEps);
        }
        if (stride == vocab)
        {
            fixed (float* y = logits)
            {
                _b.MatMul.Run(_w, norm, m, y);
            }
            return;
        }
        // A padded head (more rows than the vocabulary): compute every row, keep the first vocab of each.
        float* full = _b.Scratch("head_logits", (long)m * stride);
        _b.MatMul.Run(_w, norm, m, full);
        for (int i = 0; i < m; i++)
        {
            new ReadOnlySpan<float>(full + (long)i * stride, vocab).CopyTo(logits.Slice(i * vocab, vocab));
        }
    }

    public void Dispose()
    {
    }
}
