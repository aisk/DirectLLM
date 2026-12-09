using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>The CPU blocks of a Qwen4 (qwen4exp) model, graph as in llama.cpp src/models/qwen4exp.cpp. The hidden
/// state is the hyper-connection residual, [n_tokens x hc x n_embd]: hc parallel streams that start as copies of the
/// token embedding. Each block mixes the streams into one n_embd input (<see cref="CpuHcMixer"/>, which replaces the
/// pre-norm), runs the Qwen3.5 body on it (Gated DeltaNet with a sigmoid output gate, gated attention with QSA, MoE
/// with the shared expert) and adds the output back into every stream with its own weight; the final mixer replaces
/// output_norm.</summary>
public static class Qwen4Blocks
{
    public static IAttentionBlock CreateAttention(CpuBackend backend, GgufFile f, int layer) =>
        new CpuQwen4AttnBlock(backend, f, layer);

    /// <param name="store">The host expert arena the experts are read from (null = the mmap).</param>
    public static IBlockExecutor CreateFfn(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null)
    {
        ModelConfig c = backend.Config;
        if (!c.IsMoe)
        {
            throw new NotSupportedException("Dense Qwen4 (no experts) is not supported yet");
        }
        return new CpuQwen4FfnBlock(backend, f, layer, store);
    }
}

/// <summary>One hyper-connection mixer (llama.cpp build_hc_mix): per stream RMSNorm times gamma (the converter stored
/// 1 + w), then a low-rank gate over the flattened streams, lo = silu(W_down · xn / hc), gate = W_up · lo; the block
/// input is mean_s(xn_s * sigmoid(gate_s)). With an inject matrix it also gives the write weights of
/// <see cref="Combine"/>: inject = W_inject · xn / hc (W_down and W_inject are usually one merged matrix,
/// <c>*_down_inject</c>, rows lr then hc).</summary>
internal sealed unsafe class CpuHcMixer
{
    private readonly CpuBackend _b;
    private readonly float* _gamma;
    private readonly WeightRef _down, _up, _inject;
    private readonly bool _merged, _hasInject;
    private readonly int _hc, _lr, _nEmbd;

    /// <summary><paramref name="prefix"/>: "blk.N.hc_attn_", "blk.N.hc_ffn_" or "output_hc_" (no inject).</summary>
    public CpuHcMixer(CpuBackend backend, GgufFile f, string prefix, bool inject)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        Qwen4Config q = c.Qwen4!;
        _hc = q.HcCount;
        _lr = q.HcLowRank;
        _nEmbd = c.EmbeddingLength;
        int hcDim = _hc * _nEmbd;
        _gamma = CpuBlockUtil.F32Vector(f, prefix + "norm.weight", hcDim);
        _hasInject = inject;
        if (inject && f.FindTensor(prefix + "down_inject.weight") is not null)
        {
            _merged = true;
            _down = CpuBlockUtil.Weight(f, prefix + "down_inject.weight");
            CpuBlockUtil.Check(_down, hcDim, _lr + _hc);
        }
        else
        {
            _down = CpuBlockUtil.Weight(f, prefix + "down.weight");
            CpuBlockUtil.Check(_down, hcDim, _lr);
            if (inject)
            {
                _inject = CpuBlockUtil.Weight(f, prefix + "inject.weight");
                CpuBlockUtil.Check(_inject, hcDim, _hc);
            }
        }
        _up = CpuBlockUtil.Weight(f, prefix + "up.weight");
        CpuBlockUtil.Check(_up, _lr, hcDim);
    }

    /// <summary>Mixes the residual <paramref name="r"/> [n x hc x n_embd] into <paramref name="mixed"/> [n x n_embd]
    /// and, when the mixer has one, the write weights <paramref name="inject"/> [n x hc] (already 2 * sigmoid).</summary>
    public void Mix(float* r, int n, float* mixed, float* inject)
    {
        int hc = _hc, lr = _lr, nEmbd = _nEmbd, hcDim = hc * nEmbd;
        int downRows = _merged ? lr + hc : lr;
        CpuThreadPool pool = _b.Pool;
        float* xn = _b.Scratch("hc.xn", (long)n * hcDim);
        float* down = _b.Scratch("hc.down", (long)n * downRows);
        float* lo = _b.Scratch("hc.lo", (long)n * lr);
        float* gate = _b.Scratch("hc.gate", (long)n * hcDim);
        float* inj = _hasInject && !_merged ? _b.Scratch("hc.inj", (long)n * hc) : null;
        float eps = _b.Config.RmsEps;

        long t0 = CpuProfiler.Start();
        float* gamma = _gamma;
        pool.For(n * hc, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                int st = i % hc;
                CpuOps.RmsNorm(r + (long)i * nEmbd, gamma + (long)st * nEmbd, xn + (long)i * nEmbd, nEmbd, eps);
            }
        });
        if (inj is not null)
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, xn, n, (_down, (IntPtr)down), (_inject, (IntPtr)inj));
        }
        else
        {
            _b.MatMul.Run(_down, xn, n, down);
        }
        float inv = 1.0f / hc;
        for (int t = 0; t < n; t++)
        {
            float* dr = down + (long)t * downRows;
            float* lr0 = lo + (long)t * lr;
            for (int j = 0; j < lr; j++)
            {
                float v = dr[j] * inv;
                lr0[j] = v / (1.0f + MathF.Exp(-v));
            }
            if (inject is not null)
            {
                float* src = _merged ? dr + lr : inj + (long)t * hc;
                for (int st = 0; st < hc; st++)
                {
                    inject[(long)t * hc + st] = 2.0f / (1.0f + MathF.Exp(-(src[st] * inv)));
                }
            }
        }
        _b.MatMul.Run(_up, lo, n, gate);
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                float* x = xn + (long)t * hcDim;
                float* g = gate + (long)t * hcDim;
                float* m = mixed + (long)t * nEmbd;
                for (int i = 0; i < nEmbd; i++)
                {
                    float acc = 0;
                    for (int st = 0; st < hc; st++)
                    {
                        long k = (long)st * nEmbd + i;
                        acc += x[k] / (1.0f + MathF.Exp(-g[k]));
                    }
                    m[i] = acc * inv;
                }
            }
        });
        CpuProfiler.Stop("hc.mix", t0);
    }

    /// <summary>r[t, s] += y[t] * inject[t, s] (llama.cpp build_hc_combine, the weights already 2 * sigmoid).</summary>
    public static void Combine(CpuThreadPool pool, float* r, float* y, float* inject, int n, int hc, int nEmbd)
    {
        pool.For(n * hc, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                int t = i / hc;
                float w = inject[i];
                float* dst = r + (long)i * nEmbd;
                float* src = y + (long)t * nEmbd;
                for (int k = 0; k < nEmbd; k++)
                {
                    dst[k] += src[k] * w;
                }
            }
        });
    }
}

/// <summary>A Qwen4 token mixer: (the n-gram embedding on the PLE layer,) hyper-connection mix, then a Gated DeltaNet
/// (sigmoid gate) or a QSA gated attention body, then the combine into every stream.</summary>
public sealed unsafe class CpuQwen4AttnBlock : IAttentionBlock
{
    private readonly CpuBackend _b;
    private readonly CpuHcMixer _mix;
    private readonly CpuDeltaNetBlock? _deltaNet;
    private readonly CpuQsaAttention? _attn;
    private readonly CpuPle? _ple;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "cpu";

    public CpuQwen4AttnBlock(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        _mix = new CpuHcMixer(backend, f, $"blk.{layer}.hc_attn_", inject: true);
        bool recurrent = c.Linear!.IsRecurrent(layer);
        if (recurrent)
        {
            _deltaNet = new CpuDeltaNetBlock(backend, f, layer, qwen4: true);
        }
        else
        {
            _attn = new CpuQsaAttention(backend, f, layer);
        }
        if (c.Qwen4!.PleLayer == layer)
        {
            if (!recurrent)
            {
                throw new NotSupportedException($"The n-gram embedding layer {layer} must be a recurrent layer");
            }
            _ple = new CpuPle(backend, f, layer);
        }
    }

    public IKvLayer CreateKvLayer(int capacity) =>
        _attn is not null ? _attn.CreateKvLayer(capacity)
        : _ple is not null ? new DeltaNetStateLayer(capacity, _b.Config.Linear!, _ple.StateFloats)
        : _deltaNet!.CreateKvLayer(capacity);

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens, nEmbd = c.EmbeddingLength, hc = c.Qwen4!.HcCount;
        float* r = hidden.Pointer;
        if (_ple is not null)
        {
            var st = (DeltaNetStateLayer)ctx.Kv[Layer];
            if (st.Position != ctx.Pos0)
            {
                throw new InvalidOperationException(
                    $"Layer {Layer}: recurrent state holds {st.Position} tokens, the batch starts at {ctx.Pos0}");
            }
            _ple.Apply(r, n, ctx.Tokens.Span, st.Extra);
        }
        float* mixed = _b.Scratch("hc.mixed", (long)n * nEmbd);
        float* inject = _b.Scratch("hc.inject", (long)n * hc);
        float* y = _b.Scratch("hc.y", (long)n * nEmbd);
        _mix.Mix(r, n, mixed, inject);
        if (_deltaNet is not null)
        {
            _deltaNet.Forward(mixed, n, y, ctx);
        }
        else
        {
            _attn!.Forward(mixed, n, y, ctx);
        }
        CpuHcMixer.Combine(_b.Pool, r, y, inject, n, hc, nEmbd);
    }

    public void Dispose() => _deltaNet?.Dispose();
}

/// <summary>A Qwen4 FFN: hyper-connection mix, routed experts plus the gated shared expert, combine.</summary>
public sealed unsafe class CpuQwen4FfnBlock : IBlockExecutor
{
    private readonly CpuBackend _b;
    private readonly CpuHcMixer _mix;
    private readonly CpuSharedExpertBlock? _shared;
    private readonly CpuMoeBlock? _moe;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Moe;
    public string Device => "cpu";

    public CpuQwen4FfnBlock(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null)
    {
        _b = backend;
        Layer = layer;
        _mix = new CpuHcMixer(backend, f, $"blk.{layer}.hc_ffn_", inject: true);
        var moe = new CpuMoeBlock(backend, f, layer, store);
        if (backend.Config.HasSharedExpert)
        {
            _shared = new CpuSharedExpertBlock(backend, f, layer, moe);
        }
        else
        {
            _moe = moe;
        }
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens, nEmbd = c.EmbeddingLength, hc = c.Qwen4!.HcCount;
        float* r = hidden.Pointer;
        float* mixed = _b.Scratch("hc.mixed", (long)n * nEmbd);
        float* inject = _b.Scratch("hc.inject", (long)n * hc);
        float* y = _b.Scratch("hc.y", (long)n * nEmbd);
        _mix.Mix(r, n, mixed, inject);
        if (_shared is not null)
        {
            _shared.Forward(mixed, n, y);
        }
        else
        {
            _moe!.Forward(mixed, n, y);
        }
        CpuHcMixer.Combine(_b.Pool, r, y, inject, n, hc, nEmbd);
    }

    public void Dispose()
    {
        _shared?.Dispose();
        _moe?.Dispose();
    }
}

/// <summary>Qwen4 embedding: the token_embd row, copied into every hyper-connection stream.</summary>
public sealed unsafe class CpuQwen4Embedding : IEmbedding
{
    private readonly WeightRef _w;
    private readonly int _hc;

    public CpuQwen4Embedding(GgufFile f, ModelConfig config)
    {
        _w = CpuBlockUtil.Weight(f, "token_embd.weight");
        _hc = config.Qwen4!.HcCount;
        if (!Dequant.IsSupported(_w.Type))
        {
            throw new NotSupportedException($"token_embd type {_w.Type} is not supported");
        }
        if (_w.Cols * _hc != config.HiddenWidth)
        {
            throw new InvalidDataException($"token_embd has {_w.Cols} columns, n_embd is {config.EmbeddingLength}");
        }
    }

    public void Lookup(ReadOnlySpan<int> tokens, HiddenState hidden)
    {
        hidden.Resize(tokens.Length);
        float* x = hidden.Pointer;
        int nEmbd = _w.Cols;
        for (int t = 0; t < tokens.Length; t++)
        {
            int id = tokens[t];
            if ((uint)id >= (uint)_w.Rows)
            {
                throw new ArgumentOutOfRangeException(nameof(tokens), $"Token id {id} out of range [0, {_w.Rows})");
            }
            float* row = x + (long)t * _hc * nEmbd;
            Dequant.Row(_w.Type, _w.Row(id), row, nEmbd);
            for (int s = 1; s < _hc; s++)
            {
                Buffer.MemoryCopy(row, row + (long)s * nEmbd, nEmbd * sizeof(float), nEmbd * sizeof(float));
            }
        }
    }
}

/// <summary>Qwen4 output head: the final hyper-connection mixer (output_hc_*, in place of output_norm), then the
/// output projection (token_embd when output.weight is absent).</summary>
public sealed unsafe class CpuQwen4Head : IOutputHead
{
    private readonly CpuBackend _b;
    private readonly CpuHcMixer _mix;
    private readonly WeightRef _w;

    public CpuQwen4Head(CpuBackend backend, GgufFile f)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        _mix = new CpuHcMixer(backend, f, "output_hc_", inject: false);
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        _w = WeightRef.From(f, t);
        CpuBlockUtil.Check(_w, c.EmbeddingLength, _w.Rows);
        if (_w.Rows < c.VocabSize)
        {
            throw new InvalidDataException($"{t.Name} has {_w.Rows} rows, vocabulary has {c.VocabSize}");
        }
    }

    public void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits)
    {
        ModelConfig c = _b.Config;
        int width = hidden.NEmbd, nEmbd = c.EmbeddingLength;
        int m = rows.Length, vocab = c.VocabSize, stride = _w.Rows;
        if (logits.Length < (long)m * vocab)
        {
            throw new ArgumentException($"Logits buffer too small: {logits.Length} < {m} x {vocab}");
        }
        float* x = hidden.Pointer;
        float* picked = _b.Scratch("head_rows", (long)m * width);
        for (int i = 0; i < m; i++)
        {
            Buffer.MemoryCopy(x + (long)rows[i] * width, picked + (long)i * width, width * sizeof(float),
                width * sizeof(float));
        }
        float* mixed = _b.Scratch("head_norm", (long)m * nEmbd);
        _mix.Mix(picked, m, mixed, null);
        float* full = stride == vocab ? null : _b.Scratch("head_logits", (long)m * stride);
        fixed (float* y = logits)
        {
            _b.MatMul.Run(_w, mixed, m, full is null ? y : full);
        }
        if (full is not null)
        {
            for (int i = 0; i < m; i++)
            {
                new ReadOnlySpan<float>(full + (long)i * stride, vocab).CopyTo(logits.Slice(i * vocab, vocab));
            }
        }
    }

    public void Dispose()
    {
    }
}
