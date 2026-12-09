using DirectLLM.Model;

namespace DirectLLM.Tests;

/// <summary>Double-precision references of the Qwen4 (qwen4exp) kernels, written from the math in llama.cpp's
/// qwen4exp graph and independent of the CPU and GPU blocks: the hyper-connection mixer and combine, the QSA indexer
/// (pooled keys, queries, scores, selection) and sparse attention, the PLE n-gram rows, gate and dilated conv, and the
/// sigmoid-gated norm of the Gated DeltaNet output. Inputs are the fp32 (or fp16-as-float) values the kernels read;
/// weights are in GGUF layout W[out][in].</summary>
internal static class Qwen4Reference
{
    public static double Sigmoid(double x) => 1.0 / (1.0 + Math.Exp(-x));

    public static double Silu(double x) => x * Sigmoid(x);

    /// <summary>rms_norm(x) * w over one row of x.Length values.</summary>
    public static double[] RmsNorm(ReadOnlySpan<double> x, ReadOnlySpan<float> w, double eps)
    {
        double ss = 0;
        foreach (double v in x)
        {
            ss += v * v;
        }
        double inv = 1.0 / Math.Sqrt(ss / x.Length + eps);
        var y = new double[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            y[i] = x[i] * inv * w[i];
        }
        return y;
    }

    public static double[] ToDouble(ReadOnlySpan<float> x)
    {
        var d = new double[x.Length];
        for (int i = 0; i < x.Length; i++)
        {
            d[i] = x[i];
        }
        return d;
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

    /// <summary>NEOX RoPE of x[0, ropeDims) in place with the (cos, sin) pairs of one row of the rope table.</summary>
    public static void RopeNeox(Span<double> x, ReadOnlySpan<float> table, int ropeDims)
    {
        int half = ropeDims / 2;
        for (int i = 0; i < half; i++)
        {
            double c = table[2 * i], s = table[2 * i + 1];
            double x0 = x[i], x1 = x[i + half];
            x[i] = x0 * c - x1 * s;
            x[i + half] = x0 * s + x1 * c;
        }
    }

    // ------------------------------------------------------------ hyper-connections

    /// <summary>One mixer over the residual <paramref name="r"/> [n][hc][nEmbd]: the per-stream norm XN, the down
    /// rows D [n][lr] and raw inject rows [n][hc], LO = silu(D / hc), G = W_up · LO [n][hc * nEmbd], the mixed input
    /// M [n][nEmbd] = mean_s XN_s * sigmoid(G_s), and the combine weights W [n][hc] = 2 sigmoid(inject / hc).</summary>
    public sealed record Mixer(double[] Xn, double[] Lo, double[] Gate, double[] Mixed, double[] Weights);

    /// <param name="down">[lr][hc * nEmbd] (merged: [lr + hc][hc * nEmbd], down then inject).</param>
    /// <param name="inject">[hc][hc * nEmbd] when not merged.</param>
    /// <param name="up">[hc * nEmbd][lr].</param>
    public static Mixer HcMix(float[] r, float[] gamma, float[] down, float[]? inject, float[] up, bool merged, int n,
        int hc, int nEmbd, int lr, double eps)
    {
        int hcDim = hc * nEmbd;
        var xn = new double[n * hcDim];
        for (int row = 0; row < n * hc; row++)
        {
            int s = row % hc;
            double[] y = RmsNorm(ToDouble(r.AsSpan(row * nEmbd, nEmbd)), gamma.AsSpan(s * nEmbd, nEmbd), eps);
            y.CopyTo(xn, row * nEmbd);
        }
        int downRows = merged ? lr + hc : lr;
        double[] d = MatMul(xn, down, n, hcDim, downRows);
        double[]? inj = inject is null ? null : MatMul(xn, inject, n, hcDim, hc);
        var lo = new double[n * lr];
        var weights = new double[n * hc];
        for (int t = 0; t < n; t++)
        {
            for (int j = 0; j < lr; j++)
            {
                lo[t * lr + j] = Silu(d[t * downRows + j] / hc);
            }
            for (int s = 0; s < hc; s++)
            {
                double raw = merged ? d[t * downRows + lr + s] : inj is null ? double.NaN : inj[t * hc + s];
                weights[t * hc + s] = 2 * Sigmoid(raw / hc);
            }
        }
        double[] g = MatMul(lo, up, n, lr, hcDim);
        var m = new double[n * nEmbd];
        for (int t = 0; t < n; t++)
        {
            for (int i = 0; i < nEmbd; i++)
            {
                double acc = 0;
                for (int s = 0; s < hc; s++)
                {
                    int k = t * hcDim + s * nEmbd + i;
                    acc += xn[k] * Sigmoid(g[k]);
                }
                m[t * nEmbd + i] = acc / hc;
            }
        }
        return new Mixer(xn, lo, g, m, weights);
    }

    /// <summary>R[t][s] + Y[t] * W[t][s] (llama.cpp build_hc_combine).</summary>
    public static double[] HcCombine(float[] r, float[] y, double[] weights, int n, int hc, int nEmbd)
    {
        var o = new double[r.Length];
        for (int t = 0; t < n; t++)
        {
            for (int s = 0; s < hc; s++)
            {
                for (int i = 0; i < nEmbd; i++)
                {
                    int k = (t * hc + s) * nEmbd + i;
                    o[k] = r[k] + (double)y[t * nEmbd + i] * weights[t * hc + s];
                }
            }
        }
        return o;
    }

    // ------------------------------------------------------------ QSA indexer and sparse attention

    /// <summary>The pooled key of pool <paramref name="p"/> over the raw (fp16) keys [slots][dim]:
    /// rope(rms_norm(mean of cells [p * ratio, (p + 1) * ratio)) * kNorm, position p * ratio).</summary>
    public static double[] PooledKey(float[] raw, int p, int ratio, int dim, float[] kNorm, float[] rope,
        int ropeDims, double eps)
    {
        var mean = new double[dim];
        for (int m = 0; m < ratio; m++)
        {
            for (int i = 0; i < dim; i++)
            {
                mean[i] += raw[(p * ratio + m) * dim + i];
            }
        }
        for (int i = 0; i < dim; i++)
        {
            mean[i] /= ratio;
        }
        double[] y = RmsNorm(mean, kNorm, eps);
        RopeNeox(y, rope.AsSpan(p * ratio * ropeDims, ropeDims), ropeDims);
        return y;
    }

    /// <summary>An indexer query head: rope(rms_norm(q) * qNorm, pos).</summary>
    public static double[] IndexerQuery(ReadOnlySpan<float> q, float[] qNorm, float[] rope, int pos, int ropeDims,
        double eps)
    {
        double[] y = RmsNorm(ToDouble(q), qNorm, eps);
        RopeNeox(y, rope.AsSpan(pos * ropeDims, ropeDims), ropeDims);
        return y;
    }

    /// <summary>S[p] = sum_h relu(Q[h] . POOLED[p]) * scale for one token's queries [heads][dim] and the
    /// <paramref name="visible"/> pools it sees.</summary>
    public static double[] Scores(ReadOnlySpan<float> q, float[] pooled, int visible, int heads, int dim, double scale)
    {
        var s = new double[visible];
        for (int p = 0; p < visible; p++)
        {
            for (int h = 0; h < heads; h++)
            {
                double dot = 0;
                for (int i = 0; i < dim; i++)
                {
                    dot += (double)q[h * dim + i] * pooled[p * dim + i];
                }
                s[p] += Math.Max(dot, 0) * scale;
            }
        }
        return s;
    }

    /// <summary>The cells the token at <paramref name="pos"/> attends to (ascending): all of [0, pos] while it sees at
    /// most <paramref name="top"/> complete pools, else its <paramref name="top"/> best pools by score (equal scores
    /// keep the lower pool), then the cells of its incomplete pool.</summary>
    public static List<int> Selection(ReadOnlySpan<float> scores, int pos, int ratio, int top)
    {
        int nVis = (pos + 1) / ratio, nTail = (pos + 1) % ratio;
        var sel = new List<int>();
        if (nVis <= top)
        {
            sel.AddRange(Enumerable.Range(0, nVis * ratio));
        }
        else
        {
            // Rank by (score descending, pool ascending) and keep the first top.
            float[] s = scores[..nVis].ToArray();
            int[] order = Enumerable.Range(0, nVis).OrderByDescending(j => s[j]).ThenBy(j => j).ToArray();
            foreach (int j in order.Take(top).Order())
            {
                sel.AddRange(Enumerable.Range(j * ratio, ratio));
            }
        }
        for (int m = nTail - 1; m >= 0; m--)
        {
            sel.Add(pos - m);
        }
        return sel;
    }

    /// <summary>GQA attention of one token's queries [nHead][hd] over the cells <paramref name="sel"/> of the fp16
    /// caches (as floats, [slots][nKv * hd]): softmax(q k / sqrt(hd)) v per head.</summary>
    public static double[] Attention(ReadOnlySpan<float> q, float[] k, float[] v, IReadOnlyList<int> sel, int nHead,
        int nKv, int hd)
    {
        int kvDim = nKv * hd, group = nHead / nKv;
        double scale = 1.0 / Math.Sqrt(hd);
        var o = new double[nHead * hd];
        var w = new double[sel.Count];
        for (int h = 0; h < nHead; h++)
        {
            int kh = h / group;
            double max = double.NegativeInfinity;
            for (int i = 0; i < sel.Count; i++)
            {
                double dot = 0;
                for (int j = 0; j < hd; j++)
                {
                    dot += (double)q[h * hd + j] * k[sel[i] * kvDim + kh * hd + j];
                }
                w[i] = dot * scale;
                max = Math.Max(max, w[i]);
            }
            double sum = 0;
            for (int i = 0; i < sel.Count; i++)
            {
                w[i] = Math.Exp(w[i] - max);
                sum += w[i];
            }
            for (int i = 0; i < sel.Count; i++)
            {
                for (int j = 0; j < hd; j++)
                {
                    o[h * hd + j] += w[i] / sum * v[sel[i] * kvDim + kh * hd + j];
                }
            }
        }
        return o;
    }

    // ------------------------------------------------------------ PLE n-gram embedding

    /// <summary>The table rows [heads] of the token at <paramref name="pos"/> of <paramref name="stream"/> (the whole
    /// token history; positions before 0 are missing): for n = 2 .. ngram_size the window tok[pos], tok[pos - 1], ..,
    /// tok[pos - n + 1], where a missing predecessor or an EOS cuts it (the cut and everything older read as EOS), hashed
    /// as xor_j tok_j * mult_j (uint64, wrapping) into heads_per_ngram rows mixed % vocab[h] + offset[h].</summary>
    public static int[] PleRows(Qwen4Config q, IReadOnlyList<int> stream, int pos)
    {
        int nGram = q.PleNgramSize, perGram = q.PleHeadsPerNgram;
        ulong eos = (ulong)q.PleEosToken;
        var window = new ulong[nGram];
        window[0] = (ulong)stream[pos];
        int cutAt = nGram;
        for (int j = 1; j < nGram; j++)
        {
            if (pos - j < 0 || stream[pos - j] == q.PleEosToken)
            {
                cutAt = j;
                break;
            }
        }
        for (int j = 1; j < nGram; j++)
        {
            window[j] = j >= cutAt ? eos : (ulong)stream[pos - j];
        }
        var rows = new int[q.PleHeads];
        for (int ng = 2; ng <= nGram; ng++)
        {
            ulong mixed = 0;
            for (int j = 0; j < ng; j++)
            {
                mixed ^= unchecked(window[j] * q.PleMultipliers[j]);
            }
            for (int g = 0; g < perGram; g++)
            {
                int h = (ng - 2) * perGram + g;
                rows[h] = (int)(mixed % q.PleHeadVocab[h] + q.PleHeadOffsets[h]);
            }
        }
        return rows;
    }

    /// <summary>The PLE gate of one (token, stream): sc = &lt;rms_norm(key) * gKey, rms_norm(r) * gQuery&gt; /
    /// sqrt(nEmbd), gate = sigmoid(sign(sc) sqrt(max(|sc|, 1e-6))); GATED = value * gate and NORMED =
    /// rms_norm(GATED) * gConv.</summary>
    public static (double[] Gated, double[] Normed) PleGate(ReadOnlySpan<float> r, ReadOnlySpan<float> key,
        ReadOnlySpan<float> value, ReadOnlySpan<float> gKey, ReadOnlySpan<float> gQuery, ReadOnlySpan<float> gConv,
        double eps)
    {
        int nEmbd = value.Length;
        double[] kn = RmsNorm(ToDouble(key), gKey, eps);
        double[] qn = RmsNorm(ToDouble(r), gQuery, eps);
        double dot = 0;
        for (int i = 0; i < nEmbd; i++)
        {
            dot += kn[i] * qn[i];
        }
        double sc = dot / Math.Sqrt(nEmbd);
        double gate = Sigmoid(Math.Sign(sc) * Math.Sqrt(Math.Max(Math.Abs(sc), 1e-6)));
        var gated = new double[nEmbd];
        for (int i = 0; i < nEmbd; i++)
        {
            gated[i] = value[i] * gate;
        }
        return (gated, RmsNorm(gated, gConv, eps));
    }

    /// <summary>The dilated causal conv and residual add over one batch: R[t][c] += GATED[t][c] +
    /// silu(sum_k W[c][k] x[c][t - (K - 1 - k) dil]), x the history [(K - 1) dil][channels] (oldest first) followed by
    /// NORMED; with <paramref name="roundInputs"/> the inputs are rounded to fp16 first. Returns the new R and the
    /// history after the batch.</summary>
    public static (double[] R, float[] History) PleConv(float[] normed, float[] gated, float[] taps, float[] r,
        float[] history, int n, int channels, int kernel, int dilation, bool roundInputs)
    {
        int hist = (kernel - 1) * dilation;
        float X(int row, int c) => row < hist ? history[row * channels + c] : normed[(row - hist) * channels + c];
        var o = new double[n * channels];
        for (int t = 0; t < n; t++)
        {
            for (int c = 0; c < channels; c++)
            {
                double acc = 0;
                for (int k = 0; k < kernel; k++)
                {
                    float x = X(hist + t - (kernel - 1 - k) * dilation, c);
                    acc += (double)taps[c * kernel + k] * (roundInputs ? (float)(Half)x : x);
                }
                o[t * channels + c] = r[t * channels + c] + (double)gated[t * channels + c] + Silu(acc);
            }
        }
        var next = new float[hist * channels];
        for (int i = 0; i < hist; i++)
        {
            for (int c = 0; c < channels; c++)
            {
                next[i * channels + c] = X(n + i, c);
            }
        }
        return (o, next);
    }

    // ------------------------------------------------------------ Gated DeltaNet output

    /// <summary>The gated norm of one value head: rms_norm(o) * norm * gate(z), gate = sigmoid (Qwen4) or silu
    /// (Qwen3.5).</summary>
    public static double[] NormGate(ReadOnlySpan<float> o, ReadOnlySpan<float> z, float[] norm, double eps,
        bool sigmoid)
    {
        double[] y = RmsNorm(ToDouble(o), norm, eps);
        for (int i = 0; i < y.Length; i++)
        {
            y[i] *= sigmoid ? Sigmoid(z[i]) : Silu(z[i]);
        }
        return y;
    }
}
