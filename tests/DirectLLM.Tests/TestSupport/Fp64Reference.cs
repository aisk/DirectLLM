using DirectLLM.Quant;

namespace DirectLLM.TestSupport;

/// <summary>The double-precision references the kernel tests judge outputs by: softmax attention and the dense
/// product. Inputs are floats (fp16 caches as their float values); every product and sum is in double.</summary>
internal static class Fp64Reference
{
    /// <summary>softmax(q k / sqrt(hd)) v of one query head <paramref name="q"/> [hd] into <paramref name="o"/> [hd].
    /// Key and value row j start at j * <paramref name="stride"/> of <paramref name="k"/> and <paramref name="v"/>
    /// (sliced to the head's first value); the rows attended are <paramref name="keys"/>, or 0 .. count - 1 when it is
    /// null.</summary>
    public static void AttendHead(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v, int stride,
        IReadOnlyList<int>? keys, int count, Span<double> o)
    {
        int hd = q.Length;
        double scale = 1.0 / Math.Sqrt(hd);
        var w = new double[count];
        double max = double.NegativeInfinity;
        for (int i = 0; i < count; i++)
        {
            int row = (keys?[i] ?? i) * stride;
            double dot = 0;
            for (int d = 0; d < hd; d++)
            {
                dot += (double)q[d] * k[row + d];
            }
            w[i] = dot * scale;
            max = Math.Max(max, w[i]);
        }
        double sum = 0;
        for (int i = 0; i < count; i++)
        {
            w[i] = Math.Exp(w[i] - max);
            sum += w[i];
        }
        for (int d = 0; d < hd; d++)
        {
            double acc = 0;
            for (int i = 0; i < count; i++)
            {
                acc += w[i] * v[(keys?[i] ?? i) * stride + d];
            }
            o[d] = acc / sum;
        }
    }

    /// <summary>Causal GQA attention of <paramref name="n"/> tokens at positions <paramref name="pos0"/>.. :
    /// q [n][nHead * hd] over the fp16 caches [slots][nKv * hd], token t seeing cells 0 .. pos0 + t.</summary>
    public static float[] CausalAttention(float[] q, ushort[] kCache, ushort[] vCache, int n, int pos0, int nHead,
        int nKv, int hd)
    {
        int qDim = nHead * hd, kvDim = nKv * hd, group = nHead / nKv;
        float[] k = Floats(kCache, (pos0 + n) * kvDim), v = Floats(vCache, (pos0 + n) * kvDim);
        var expected = new float[n * qDim];
        Parallel.For(0, n * nHead, th =>
        {
            int t = th / nHead, h = th % nHead, kvh = h / group;
            var o = new double[hd];
            AttendHead(q.AsSpan(t * qDim + h * hd, hd), k.AsSpan(kvh * hd), v.AsSpan(kvh * hd), kvDim, null,
                pos0 + t + 1, o);
            for (int d = 0; d < hd; d++)
            {
                expected[t * qDim + h * hd + d] = (float)o[d];
            }
        });
        return expected;
    }

    /// <summary>GQA attention of one token's queries [nHead][hd] over the cells <paramref name="keys"/> of the caches
    /// (as floats, [slots][nKv * hd]).</summary>
    public static double[] Attention(ReadOnlySpan<float> q, float[] k, float[] v, IReadOnlyList<int> keys, int nHead,
        int nKv, int hd)
    {
        int kvDim = nKv * hd, group = nHead / nKv;
        var o = new double[nHead * hd];
        for (int h = 0; h < nHead; h++)
        {
            int kvh = h / group;
            AttendHead(q.Slice(h * hd, hd), k.AsSpan(kvh * hd), v.AsSpan(kvh * hd), kvDim, keys, keys.Count,
                o.AsSpan(h * hd, hd));
        }
        return o;
    }

    /// <summary>Y[t][o] = sum_i X[t][i] W[o][i].</summary>
    public static double[] MatMul(ReadOnlySpan<double> x, ReadOnlySpan<float> w, int n, int nIn, int nOut)
    {
        var y = new double[n * nOut];
        for (int t = 0; t < n; t++)
        {
            for (int o = 0; o < nOut; o++)
            {
                double acc = 0;
                for (int i = 0; i < nIn; i++)
                {
                    acc += x[t * nIn + i] * w[o * nIn + i];
                }
                y[t * nOut + o] = acc;
            }
        }
        return y;
    }

    /// <summary><see cref="MatMul(ReadOnlySpan{double}, ReadOnlySpan{float}, int, int, int)"/> of float activations.</summary>
    public static double[] MatMul(ReadOnlySpan<float> x, ReadOnlySpan<float> w, int n, int nIn, int nOut)
    {
        var xd = new double[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            xd[i] = x[i];
        }
        return MatMul(xd, w, n, nIn, nOut);
    }

    private static float[] Floats(ushort[] half, int count)
    {
        var f = new float[count];
        for (int i = 0; i < count; i++)
        {
            f[i] = Fp16.ToFloat(half[i]);
        }
        return f;
    }
}
