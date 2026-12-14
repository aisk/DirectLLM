using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace DirectLLM.Cpu;

/// <summary>Kernels of a Gated DeltaNet layer (Qwen3.5 linear attention) on fp32 rows, numbered like llama.cpp's
/// ggml ops (ggml_ssm_conv, ggml_gated_delta_net on the CPU).
///
/// The recurrent state of one value head is a [d x d] matrix S (key index i, value index j), stored transposed:
/// row j of the buffer holds S[:, j], so every per-token operation walks contiguous rows. Per token t:
/// <code>
/// S      *= exp(g_t)                          (gated decay)
/// delta_j = (v_t[j] - S[:, j] . k_t) * beta_t (delta rule)
/// S[:, j] += k_t * delta_j
/// o_t[j]  = (S[:, j] . q_t) / sqrt(d)
/// </code>
/// Prefill runs the same recurrence token by token, as llama.cpp's CPU op does; the chunked form (for GPUs, see
/// docs/model-reference.md, "Chunked form") is in the tests' DeltaNetReference.</summary>
internal static unsafe class DeltaNet
{
    /// <summary>Causal depthwise conv1d over the inputs and a rolling history, then SiLU (ggml_ssm_conv +
    /// ggml_silu), for channels [<paramref name="c0"/>, <paramref name="c1"/>) so callers can split the work.
    /// <paramref name="x"/>: n token rows, <paramref name="xStride"/> floats apart, channel c at x[t * xStride + c];
    /// <paramref name="state"/>: the previous kernel - 1 inputs [(kernel - 1) x channels], oldest first (not modified:
    /// see <see cref="ConvShift"/>); <paramref name="wT"/>: the taps transposed to [kernel x channels], oldest input
    /// first; <paramref name="y"/>: [n x channels].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ConvSilu(float* x, long xStride, int n, int channels, float* state, float* wT, int kernel,
        float* y, int c0, int c1)
    {
        int hist = kernel - 1;
        float** rows = stackalloc float*[16];
        if (kernel > 16)
        {
            throw new NotSupportedException($"conv kernel {kernel} > 16");
        }
        for (int t = 0; t < n; t++)
        {
            // Input i of the window of token t is token t - hist + i, or a history row before the batch.
            for (int i = 0; i < kernel; i++)
            {
                int src = t - hist + i;
                rows[i] = src >= 0 ? x + src * xStride : state + (long)(hist + src) * channels;
            }
            float* yt = y + (long)t * channels;
            int c = c0;
            for (; c + 8 <= c1; c += 8)
            {
                // Summed in tap order, like ggml_compute_forward_ssm_conv_f32.
                Vector256<float> sum = Vector256<float>.Zero;
                for (int i = 0; i < kernel; i++)
                {
                    sum += Vector256.Load(rows[i] + c) * Vector256.Load(wT + (long)i * channels + c);
                }
                (sum / (Vector256<float>.One + Vector256.Exp(-sum))).Store(yt + c);
            }
            for (; c < c1; c++)
            {
                float sum = 0;
                for (int i = 0; i < kernel; i++)
                {
                    sum += rows[i][c] * wT[(long)i * channels + c];
                }
                yt[c] = sum / (1.0f + MathF.Exp(-sum));
            }
        }
    }

    /// <summary>Moves the conv history past <paramref name="n"/> inputs: the state becomes the last kernel - 1
    /// inputs of history + x (see <see cref="ConvSilu"/> for the layouts).</summary>
    public static void ConvShift(float* x, long xStride, int n, int channels, float* state, int kernel)
    {
        int hist = kernel - 1;
        long rowBytes = (long)channels * sizeof(float);
        // New row r is combined-sequence element n + r: an old history row or an input.
        for (int r = 0; r < hist; r++)
        {
            int src = n + r - hist; // < 0: history row hist + src
            float* from = src >= 0 ? x + src * xStride : state + (long)(hist + src) * channels;
            Buffer.MemoryCopy(from, state + (long)r * channels, rowBytes, rowBytes);
        }
    }

    /// <summary>In-place L2 normalization of one head as llama.cpp's build_gdn_l2_norm computes it:
    /// rms_norm(x, eps / d) * (1 / sqrt(d)), i.e. x / sqrt(sum(x^2) + eps).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void L2Norm(float* x, int d, float eps)
    {
        double sum = 0;
        for (int i = 0; i < d; i++)
        {
            sum += x[i] * x[i];
        }
        float mean = (float)(sum / d);
        float scale = 1.0f / MathF.Sqrt(mean + eps / d);
        float post = 1.0f / MathF.Sqrt(d);
        for (int i = 0; i < d; i++)
        {
            x[i] = x[i] * scale * post;
        }
    }

    /// <summary>softplus as ggml computes it (op_softplus).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Softplus(float x) => x > 20.0f ? x : MathF.Log(1.0f + MathF.Exp(x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sigmoid(float x) => 1.0f / (1.0f + MathF.Exp(-x));

    /// <summary>Runs <paramref name="n"/> tokens of one value head through the gated delta rule.
    /// <paramref name="state"/>: [d x d], row j = S[:, j]; q/k/v/o: token t at base + t * stride (d floats);
    /// g and beta: token t at base + t * gbStride (the log-decay and the sigmoid-ed beta). d must be a multiple of 8.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Recurrence(float* state, int d, float* q, float* k, float* v, long qkStride, long vStride,
        float* g, float* beta, long gbStride, float* o, long oStride, int n)
    {
        float scale = 1.0f / MathF.Sqrt(d);
        for (int t = 0; t < n; t++)
        {
            float* qt = q + t * qkStride;
            float* kt = k + t * qkStride;
            float* vt = v + t * vStride;
            float* ot = o + t * oStride;
            var decay = Vector256.Create(MathF.Exp(g[t * gbStride]));
            float b = beta[t * gbStride];
            for (int j = 0; j < d; j++)
            {
                float* row = state + (long)j * d;
                // Decay the row and project it on k in one pass.
                Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
                int i = 0;
                for (; i + 32 <= d; i += 32)
                {
                    Vector256<float> r0 = Vector256.Load(row + i) * decay;
                    Vector256<float> r1 = Vector256.Load(row + i + 8) * decay;
                    Vector256<float> r2 = Vector256.Load(row + i + 16) * decay;
                    Vector256<float> r3 = Vector256.Load(row + i + 24) * decay;
                    r0.Store(row + i);
                    r1.Store(row + i + 8);
                    r2.Store(row + i + 16);
                    r3.Store(row + i + 24);
                    a0 = Fma.MultiplyAdd(r0, Vector256.Load(kt + i), a0);
                    a1 = Fma.MultiplyAdd(r1, Vector256.Load(kt + i + 8), a1);
                    a2 = Fma.MultiplyAdd(r2, Vector256.Load(kt + i + 16), a2);
                    a3 = Fma.MultiplyAdd(r3, Vector256.Load(kt + i + 24), a3);
                }
                for (; i < d; i += 8)
                {
                    Vector256<float> r0 = Vector256.Load(row + i) * decay;
                    r0.Store(row + i);
                    a0 = Fma.MultiplyAdd(r0, Vector256.Load(kt + i), a0);
                }
                float sk = VecDot.HSum((a0 + a1) + (a2 + a3));
                var delta = Vector256.Create((vt[j] - sk) * b);
                // Rank-1 update and the output projection on q.
                a0 = a1 = a2 = a3 = Vector256<float>.Zero;
                i = 0;
                for (; i + 32 <= d; i += 32)
                {
                    Vector256<float> r0 = Fma.MultiplyAdd(Vector256.Load(kt + i), delta, Vector256.Load(row + i));
                    Vector256<float> r1 = Fma.MultiplyAdd(Vector256.Load(kt + i + 8), delta, Vector256.Load(row + i + 8));
                    Vector256<float> r2 = Fma.MultiplyAdd(Vector256.Load(kt + i + 16), delta, Vector256.Load(row + i + 16));
                    Vector256<float> r3 = Fma.MultiplyAdd(Vector256.Load(kt + i + 24), delta, Vector256.Load(row + i + 24));
                    r0.Store(row + i);
                    r1.Store(row + i + 8);
                    r2.Store(row + i + 16);
                    r3.Store(row + i + 24);
                    a0 = Fma.MultiplyAdd(r0, Vector256.Load(qt + i), a0);
                    a1 = Fma.MultiplyAdd(r1, Vector256.Load(qt + i + 8), a1);
                    a2 = Fma.MultiplyAdd(r2, Vector256.Load(qt + i + 16), a2);
                    a3 = Fma.MultiplyAdd(r3, Vector256.Load(qt + i + 24), a3);
                }
                for (; i < d; i += 8)
                {
                    Vector256<float> r0 = Fma.MultiplyAdd(Vector256.Load(kt + i), delta, Vector256.Load(row + i));
                    r0.Store(row + i);
                    a0 = Fma.MultiplyAdd(r0, Vector256.Load(qt + i), a0);
                }
                ot[j] = VecDot.HSum((a0 + a1) + (a2 + a3)) * scale;
            }
        }
    }
}
