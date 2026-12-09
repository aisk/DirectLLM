using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>Qwen4's PLE n-gram hash embedding on one layer (llama.cpp qwen4exp.cpp build_ple and
/// llm_graph_input_qwen4exp_ple), applied to the residual before that layer's first mixer:
/// <list type="number">
/// <item>Per token, for n = 2 .. ngram_size: mixed = xor_j (tok[p - j] * mult[j]) (uint64), and heads_per_ngram rows
/// mixed % vocab[h] + offset[h] of the table per_layer_token_embd, concatenated to emb. An EOS among the predecessors
/// cuts the window (it and everything before it read as EOS); missing predecessors read as EOS.</item>
/// <item>key = W_key · emb [hc x n_embd], value = W_value · emb [n_embd]; per stream s,
/// sc = &lt;norm(key_s), norm(r_s)&gt; / sqrt(n_embd), gate_s = sigmoid(sign(sc) sqrt(max(|sc|, 1e-6))),
/// gated_s = value * gate_s.</item>
/// <item>conv = silu(depthwise causal conv over norm(gated), kernel K, dilation ngram_size); r += gated + conv.</item>
/// </list>
/// The table is read row by row from the memory-mapped file: a token touches (ngram_size - 1) x heads_per_ngram rows of
/// a table that can be far larger than RAM, so only those pages are ever read. The session state (in the layer's
/// <see cref="DeltaNetStateLayer.Extra"/>, checkpointed with it) is the conv history [(K - 1) x ngram_size inputs x hc
/// x n_embd] and the last ngram_size - 1 token ids (stored + 1, 0 = none).</summary>
public sealed unsafe class CpuPle
{
    private readonly CpuBackend _b;
    private readonly Qwen4Config _q;
    private readonly GgufTensor _table;
    private readonly byte* _tableData;
    private readonly long _tableRowBytes;
    private readonly long _tableRows;
    private readonly float _tableScale;
    private readonly WeightRef _key, _value;
    private readonly float* _normKey, _normQuery, _normConv;
    private readonly float* _conv; // [hc*n_embd x K]
    private readonly ushort* _convF16;
    private readonly int _layer;

    public CpuPle(CpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        _layer = layer;
        ModelConfig c = backend.Config;
        _q = c.Qwen4!;
        Qwen4Config q = _q;
        int nEmbd = c.EmbeddingLength, hcDim = q.HcCount * nEmbd, embDim = q.PleEmbedDim;
        string p = $"blk.{layer}.";
        _table = f.GetTensor("per_layer_token_embd.weight");
        if (_table.Ne(0) != q.PleHeadDim || !Dequant.IsSupported(_table.Type))
        {
            throw new NotSupportedException($"per_layer_token_embd: {_table} (expected rows of {q.PleHeadDim})");
        }
        _tableRows = _table.Ne(1);
        for (int h = 0; h < q.PleHeads; h++)
        {
            if (q.PleHeadOffsets[h] + q.PleHeadVocab[h] > (ulong)_tableRows)
            {
                throw new InvalidDataException($"PLE head {h} reaches past the {_tableRows} table rows");
            }
        }
        _tableData = f.TensorData(_table);
        _tableRowBytes = _table.ByteSize / _tableRows;
        _tableScale = f.FindTensor("per_layer_token_embd.scale") is { } scale
            ? *CpuBlockUtil.F32Vector(f, scale.Name, 1)
            : 1.0f;
        _key = CpuBlockUtil.Weight(f, p + "ple_key.weight");
        _value = CpuBlockUtil.Weight(f, p + "ple_value.weight");
        CpuBlockUtil.Check(_key, embDim, hcDim);
        CpuBlockUtil.Check(_value, embDim, nEmbd);
        _normKey = CpuBlockUtil.F32Vector(f, p + "ple_norm_key.weight", hcDim);
        _normQuery = CpuBlockUtil.F32Vector(f, p + "ple_norm_query.weight", hcDim);
        _normConv = CpuBlockUtil.F32Vector(f, p + "ple_norm_conv.weight", hcDim);
        GgufTensor conv = f.GetTensor(p + "ple_conv1d.weight");
        if (conv.ElementCount != (long)hcDim * q.PleConvKernel || conv.Ne(0) != q.PleConvKernel)
        {
            throw new InvalidDataException($"{conv.Name}: expected [{q.PleConvKernel} x {hcDim}], got {conv}");
        }
        switch (conv.Type)
        {
            case GgmlType.F32:
                _conv = (float*)f.TensorData(conv);
                break;
            case GgmlType.F16:
                _convF16 = (ushort*)f.TensorData(conv);
                break;
            default:
                throw new NotSupportedException($"{conv.Name}: type {conv.Type} is not supported");
        }
        int hist = q.PleConvHistory;
        StateFloats = (long)hist * hcDim + (q.PleNgramSize - 1);
    }

    /// <summary>Floats of session state (<see cref="DeltaNetStateLayer.Extra"/>).</summary>
    public long StateFloats { get; }

    /// <summary>Table rows of <paramref name="tokens"/> [n] given the earlier tokens <paramref name="prev"/> (oldest
    /// first, ngram_size - 1 entries, -1 = none): [n x heads] row indices.</summary>
    public static void HashRows(Qwen4Config q, ReadOnlySpan<int> tokens, ReadOnlySpan<int> prev, Span<int> rows)
    {
        int nGram = q.PleNgramSize, nPrev = nGram - 1, heads = q.PleHeads, perGram = q.PleHeadsPerNgram;
        long eos = q.PleEosToken;
        Span<long> ctx = stackalloc long[nGram];
        for (int t = 0; t < tokens.Length; t++)
        {
            ctx[0] = tokens[t];
            bool cut = false;
            for (int s = 1; s < nGram; s++)
            {
                int back = t - s;
                long tok = back >= 0 ? tokens[back] : prev[nPrev + back];
                cut = cut || tok < 0 || tok == eos;
                ctx[s] = cut ? eos : tok;
            }
            for (int ng = 2; ng <= nGram; ng++)
            {
                ulong mixed = (ulong)ctx[0] * q.PleMultipliers[0];
                for (int j = 1; j < ng; j++)
                {
                    mixed ^= (ulong)ctx[j] * q.PleMultipliers[j];
                }
                int b = (ng - 2) * perGram;
                for (int g = 0; g < perGram; g++)
                {
                    int h = b + g;
                    rows[t * heads + h] = checked((int)(mixed % q.PleHeadVocab[h] + q.PleHeadOffsets[h]));
                }
            }
        }
    }

    /// <summary>Adds the n-gram embedding of <paramref name="tokens"/> [n] to the residual <paramref name="r"/>
    /// [n x hc x n_embd] and moves the session <paramref name="state"/> on by n tokens.</summary>
    public void Apply(float* r, int n, ReadOnlySpan<int> tokens, float* state)
    {
        if (tokens.Length != n)
        {
            throw new InvalidOperationException($"Layer {_layer}: the n-gram embedding needs the batch's token ids");
        }
        Qwen4Config q = _q;
        ModelConfig c = _b.Config;
        int nEmbd = c.EmbeddingLength, hc = q.HcCount, hcDim = hc * nEmbd;
        int heads = q.PleHeads, headDim = q.PleHeadDim, embDim = q.PleEmbedDim;
        int nPrev = q.PleNgramSize - 1, kern = q.PleConvKernel, dil = q.PleNgramSize, hist = q.PleConvHistory;
        float eps = c.RmsEps;
        CpuThreadPool pool = _b.Pool;
        float* histBuf = state;
        int* prevTok = (int*)(state + (long)hist * hcDim);

        long t0 = CpuProfiler.Start();
        Span<int> prev = stackalloc int[nPrev];
        for (int i = 0; i < nPrev; i++)
        {
            prev[i] = prevTok[i] - 1;
        }
        int[] rows = new int[n * heads];
        HashRows(q, tokens, prev, rows);

        float* emb = _b.Scratch("ple.emb", (long)n * embDim);
        byte* table = _tableData;
        long rowBytes = _tableRowBytes;
        GgmlType type = _table.Type;
        float scale = _tableScale;
        pool.For(n * heads, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                float* dst = emb + (long)i * headDim;
                Dequant.Row(type, table + rows[i] * rowBytes, dst, headDim);
                if (scale != 1.0f)
                {
                    for (int k = 0; k < headDim; k++)
                    {
                        dst[k] *= scale;
                    }
                }
            }
        });
        CpuProfiler.Stop("ple.gather", t0);
        t0 = CpuProfiler.Start();

        float* key = _b.Scratch("ple.key", (long)n * hcDim);
        float* value = _b.Scratch("ple.value", (long)n * nEmbd);
        CpuBlockUtil.MatMulShared(_b.MatMul, emb, n, (_key, (IntPtr)key), (_value, (IntPtr)value));

        // Gate per stream, gated value, and the normalized conv input (written after the history).
        float* gated = _b.Scratch("ple.gated", (long)n * hcDim);
        float* xin = _b.Scratch("ple.xin", (long)(hist + n) * hcDim);
        Buffer.MemoryCopy(histBuf, xin, (long)hist * hcDim * sizeof(float), (long)hist * hcDim * sizeof(float));
        float* normKey = _normKey, normQuery = _normQuery, normConv = _normConv;
        float invSqrt = 1.0f / MathF.Sqrt(nEmbd);
        pool.For(n * hc, (s, e) =>
        {
            float* kn = stackalloc float[nEmbd];
            float* qn = stackalloc float[nEmbd];
            for (int i = s; i < e; i++)
            {
                int t = i / hc, st = i % hc;
                long off = (long)st * nEmbd;
                CpuOps.RmsNorm(key + (long)i * nEmbd, normKey + off, kn, nEmbd, eps);
                CpuOps.RmsNorm(r + (long)i * nEmbd, normQuery + off, qn, nEmbd, eps);
                float dot = 0;
                for (int k = 0; k < nEmbd; k++)
                {
                    dot += kn[k] * qn[k];
                }
                float sc = dot * invSqrt;
                float mag = MathF.Sqrt(MathF.Max(MathF.Abs(sc), 1e-6f));
                float gate = 1.0f / (1.0f + MathF.Exp(-(MathF.Sign(sc) * mag)));
                float* g = gated + (long)i * nEmbd;
                float* v = value + (long)t * nEmbd;
                for (int k = 0; k < nEmbd; k++)
                {
                    g[k] = v[k] * gate;
                }
                CpuOps.RmsNorm(g, normConv + off, xin + (long)(hist + t) * hcDim + off, nEmbd, eps);
            }
        });

        // Depthwise causal conv, dilated by the n-gram size: out[c, t] = sum_k w[k, c] x[c, t - (K - 1 - k) dil].
        // With an F16 kernel llama.cpp's mul_mat rounds the inputs to fp16 first; the sum is in double there.
        float* conv = _conv;
        ushort* convF16 = _convF16;
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                float* dst = r + (long)t * hcDim;
                float* g = gated + (long)t * hcDim;
                for (int ch = 0; ch < hcDim; ch++)
                {
                    double acc = 0;
                    for (int k = 0; k < kern; k++)
                    {
                        float x = xin[(long)(hist + t - (kern - 1 - k) * dil) * hcDim + ch];
                        acc += convF16 is null
                            ? (double)(conv[(long)ch * kern + k] * x)
                            : (double)(Fp16.ToFloat(convF16[(long)ch * kern + k]) * (float)(Half)x);
                    }
                    float y = (float)acc;
                    y /= 1.0f + MathF.Exp(-y);
                    dst[ch] += g[ch] + y;
                }
            }
        });

        // The history moves on: the last hist inputs, and the last token ids.
        Buffer.MemoryCopy(xin + (long)n * hcDim, histBuf, (long)hist * hcDim * sizeof(float), (long)hist * hcDim * sizeof(float));
        for (int i = 0; i < nPrev; i++)
        {
            int back = n - nPrev + i;
            prevTok[i] = back >= 0 ? tokens[back] + 1 : prevTok[i + n];
        }
        CpuProfiler.Stop("ple.mix", t0);
    }
}
