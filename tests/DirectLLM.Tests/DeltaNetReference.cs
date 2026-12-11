using DirectLLM.Cpu;

namespace DirectLLM.Tests;

/// <summary>Double-precision references of the gated delta rule for one head (see <see cref="DeltaNet"/>): the
/// token-by-token recurrence and the chunked form a GPU prefill kernel would use. Both take the state as
/// S[i, j] (key i, value j) in a [d x d] row-major array, tokens as [n x d] rows, g as the log-decay and beta after
/// the sigmoid, and write the outputs (already scaled by 1/sqrt(d)) and the final state.
///
/// Chunked form, for a chunk of C tokens starting from state S0, with A_t = exp(g_1 + ... + g_t) inside the chunk:
/// <code>
/// delta_t = beta_t (v_t - A_t S0^T k_t - sum_{s&lt;t} (A_t / A_s) (k_s . k_t) delta_s)   (I + L) Delta = diag(beta) (V - diag(A) K S0)
/// o_t     = scale (A_t S0^T q_t + sum_{s&lt;=t} (A_t / A_s) (k_s . q_t) delta_s)
/// S_C     = A_C S0 + sum_s (A_C / A_s) k_s delta_s^T
/// </code>
/// L is strictly lower triangular, L[t, s] = beta_t (A_t / A_s) (k_t . k_s), so Delta comes from one forward
/// substitution; the products with S0 and the intra-chunk terms are matrix products (WY form: (I + L)^-1 does not
/// depend on S0).</summary>
internal static class DeltaNetReference
{
    /// <summary>The recurrence, token by token (ggml_gated_delta_net).</summary>
    public static void Sequential(double[] state, int d, float[] q, float[] k, float[] v, float[] g, float[] beta, int n,
        double[] output)
    {
        double scale = 1.0 / Math.Sqrt(d);
        var delta = new double[d];
        for (int t = 0; t < n; t++)
        {
            double a = Math.Exp(g[t]);
            for (int x = 0; x < d * d; x++)
            {
                state[x] *= a;
            }
            for (int j = 0; j < d; j++)
            {
                double sk = 0;
                for (int i = 0; i < d; i++)
                {
                    sk += state[i * d + j] * k[t * d + i];
                }
                delta[j] = (v[t * d + j] - sk) * beta[t];
            }
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j < d; j++)
                {
                    state[i * d + j] += k[t * d + i] * delta[j];
                }
            }
            for (int j = 0; j < d; j++)
            {
                double o = 0;
                for (int i = 0; i < d; i++)
                {
                    o += state[i * d + j] * q[t * d + i];
                }
                output[t * d + j] = o * scale;
            }
        }
    }

    /// <summary>The chunked form with chunks of <paramref name="chunk"/> tokens (the last one may be shorter).</summary>
    public static void Chunked(double[] state, int d, float[] q, float[] k, float[] v, float[] g, float[] beta, int n,
        int chunk, double[] output)
    {
        double scale = 1.0 / Math.Sqrt(d);
        for (int c0 = 0; c0 < n; c0 += chunk)
        {
            int c = Math.Min(chunk, n - c0);
            // Cumulative log-decay inside the chunk.
            var lnA = new double[c];
            double acc = 0;
            for (int t = 0; t < c; t++)
            {
                acc += g[c0 + t];
                lnA[t] = acc;
            }
            double Ratio(int t, int s) => Math.Exp(lnA[t] - lnA[s]); // A_t / A_s

            double Dot(float[] x, int tx, float[] y, int ty)
            {
                double r = 0;
                for (int i = 0; i < d; i++)
                {
                    r += (double)x[(c0 + tx) * d + i] * y[(c0 + ty) * d + i];
                }
                return r;
            }

            // Right-hand side: beta_t (v_t - A_t S0^T k_t), then forward substitution through (I + L).
            var delta = new double[c, d];
            for (int t = 0; t < c; t++)
            {
                double at = Math.Exp(lnA[t]);
                for (int j = 0; j < d; j++)
                {
                    double sk = 0;
                    for (int i = 0; i < d; i++)
                    {
                        sk += state[i * d + j] * k[(c0 + t) * d + i];
                    }
                    delta[t, j] = beta[c0 + t] * (v[(c0 + t) * d + j] - at * sk);
                }
                for (int s = 0; s < t; s++)
                {
                    double l = beta[c0 + t] * Ratio(t, s) * Dot(k, t, k, s);
                    for (int j = 0; j < d; j++)
                    {
                        delta[t, j] -= l * delta[s, j];
                    }
                }
            }

            // Outputs: the decayed initial state plus the intra-chunk (causal) terms.
            for (int t = 0; t < c; t++)
            {
                double at = Math.Exp(lnA[t]);
                for (int j = 0; j < d; j++)
                {
                    double o = 0;
                    for (int i = 0; i < d; i++)
                    {
                        o += state[i * d + j] * q[(c0 + t) * d + i];
                    }
                    o *= at;
                    for (int s = 0; s <= t; s++)
                    {
                        o += Ratio(t, s) * Dot(k, s, q, t) * delta[s, j];
                    }
                    output[(c0 + t) * d + j] = o * scale;
                }
            }

            // State at the end of the chunk.
            double aC = Math.Exp(lnA[c - 1]);
            for (int x = 0; x < d * d; x++)
            {
                state[x] *= aC;
            }
            for (int s = 0; s < c; s++)
            {
                double r = Ratio(c - 1, s);
                for (int i = 0; i < d; i++)
                {
                    double ki = r * k[(c0 + s) * d + i];
                    for (int j = 0; j < d; j++)
                    {
                        state[i * d + j] += ki * delta[s, j];
                    }
                }
            }
        }
    }
}
