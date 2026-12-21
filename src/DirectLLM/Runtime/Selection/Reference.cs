using DirectLLM.Gguf;

namespace DirectLLM.Runtime.Selection;

/// <summary>The fp64 references the selectors' known-answer checks judge a candidate by: softmax attention, the
/// matrix product (over float or quantized weights) and the delta-rule recurrence. Inputs are floats (fp16 caches and
/// quantized weights as their float values); every product and sum is in double, in a fixed order, so a reference
/// gives the same bits on every machine and thread count.</summary>
internal static class Reference
{
    /// <summary>softmax(q k / sqrt(hd)) v of <paramref name="n"/> queries at positions [pos0, pos0 + n) over
    /// <paramref name="heads"/> heads in groups on <paramref name="kvHeads"/> KV heads: q [n][heads][hd], k and v
    /// [keys][kvHeads][hd] with keys = pos0 + n; the result is [n][heads][hd]. Causal: query t attends keys
    /// 0 .. pos0 + t; else every key.</summary>
    public static double[] Attention(float[] q, float[] k, float[] v, int n, int pos0, int heads, int kvHeads, int hd,
        bool causal = true)
    {
        int g = heads / kvHeads, qDim = heads * hd, kvDim = kvHeads * hd;
        double scale = 1 / Math.Sqrt(hd);
        var o = new double[n * qDim];
        // One query per task: each writes its own rows.
        Parallel.For(0, n, () => new double[pos0 + n], (t, _, w) =>
        {
            int keys = causal ? pos0 + t + 1 : pos0 + n;
            for (int h = 0; h < heads; h++)
            {
                int kvh = h / g;
                double max = double.NegativeInfinity;
                for (int j = 0; j < keys; j++)
                {
                    double s = 0;
                    for (int i = 0; i < hd; i++)
                    {
                        s += (double)q[t * qDim + h * hd + i] * k[j * kvDim + kvh * hd + i];
                    }
                    w[j] = s * scale;
                    max = Math.Max(max, w[j]);
                }
                double sum = 0;
                for (int j = 0; j < keys; j++)
                {
                    w[j] = Math.Exp(w[j] - max);
                    sum += w[j];
                }
                for (int i = 0; i < hd; i++)
                {
                    double acc = 0;
                    for (int j = 0; j < keys; j++)
                    {
                        acc += w[j] * v[j * kvDim + kvh * hd + i];
                    }
                    o[t * qDim + h * hd + i] = acc / sum;
                }
            }
            return w;
        }, _ => { });
        return o;
    }

    /// <summary>X W^T: <paramref name="x"/> [m][nIn] times <paramref name="w"/> [nOut][nIn] (row-major), [m][nOut].</summary>
    public static double[] Gemm(float[] w, float[] x, int m, int nIn, int nOut)
    {
        var y = new double[m * nOut];
        // One weight row per task.
        Parallel.For(0, nOut, r =>
        {
            for (int t = 0; t < m; t++)
            {
                double s = 0;
                for (int i = 0; i < nIn; i++)
                {
                    s += (double)w[r * nIn + i] * x[t * nIn + i];
                }
                y[t * nOut + r] = s;
            }
        });
        return y;
    }

    /// <summary>X W^T over the dequantized values of <paramref name="w"/>, <paramref name="nOut"/> rows of
    /// <paramref name="type"/>.</summary>
    public static double[] Gemm(GgmlType type, byte[] w, float[] x, int m, int nIn, int nOut) =>
        Gemm(Dequantize(type, w, nIn, nOut), x, m, nIn, nOut);

    /// <summary>The values of <paramref name="nOut"/> rows of <paramref name="nIn"/> weights of <paramref name="type"/>.</summary>
    public static unsafe float[] Dequantize(GgmlType type, byte[] w, int nIn, int nOut)
    {
        long rowBytes = GgmlTypeInfo.RowSize(type, nIn);
        var values = new float[(long)nIn * nOut];
        fixed (byte* src = w)
        fixed (float* dst = values)
        {
            for (int r = 0; r < nOut; r++)
            {
                Quant.Dequant.Row(type, src + r * rowBytes, dst + (long)r * nIn, nIn);
            }
        }
        return values;
    }

    /// <summary>The gated delta rule of <paramref name="n"/> tokens over <paramref name="hv"/> value heads
    /// (<paramref name="hk"/> key heads) of <paramref name="d"/>: per token row of <paramref name="conv"/> (width
    /// <paramref name="channels"/>) q, k (L2-normalized) and v; <paramref name="gb"/> the log decays [n][hv], then the
    /// betas [n][hv]; <paramref name="state"/> [hv][d][d] (row j, column i). Returns the outputs [n][hv][d] (scaled by
    /// 1/sqrt(d)) and the final state.</summary>
    public static (double[] O, double[] State) DeltaNet(float[] conv, float[] gb, float[] state, int n, int hk, int hv,
        int d, int channels)
    {
        int keyDim = hk * d, valueDim = hv * d;
        double scale = 1 / Math.Sqrt(d);
        var o = new double[n * valueDim];
        var s = state.Select(f => (double)f).ToArray();
        for (int h = 0; h < hv; h++)
        {
            int kh = h % hk;
            for (int t = 0; t < n; t++)
            {
                int row = t * channels;
                double decay = Math.Exp(gb[t * hv + h]), beta = gb[n * hv + t * hv + h];
                for (int j = 0; j < d; j++)
                {
                    int sj = (h * d + j) * d;
                    double sk = 0;
                    for (int i = 0; i < d; i++)
                    {
                        s[sj + i] *= decay;
                        sk += s[sj + i] * conv[row + keyDim + kh * d + i];
                    }
                    double delta = (conv[row + 2 * keyDim + h * d + j] - sk) * beta;
                    double sq = 0;
                    for (int i = 0; i < d; i++)
                    {
                        s[sj + i] += conv[row + keyDim + kh * d + i] * delta;
                        sq += s[sj + i] * conv[row + kh * d + i];
                    }
                    o[t * valueDim + h * d + j] = sq * scale;
                }
            }
        }
        return (o, s);
    }
}
