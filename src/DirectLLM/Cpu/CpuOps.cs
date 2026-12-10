using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace DirectLLM.Cpu;

/// <summary>Element-wise and normalization kernels on fp32 rows.</summary>
public static unsafe class CpuOps
{
    /// <summary>y = x / sqrt(mean(x^2) + eps) * w for one row (in place allowed). Sum in double like ggml (ggml_float).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RmsNorm(float* x, float* w, float* y, int n, float eps)
    {
        double sum = 0;
        for (int k = 0; k < n; k++)
        {
            sum += x[k] * x[k];
        }
        float mean = (float)(sum / n);
        float scale = 1.0f / MathF.Sqrt(mean + eps);
        var s = Vector256.Create(scale);
        int i = 0;
        for (; i + 8 <= n; i += 8)
        {
            (Vector256.Load(x + i) * s * Vector256.Load(w + i)).Store(y + i);
        }
        for (; i < n; i++)
        {
            y[i] = x[i] * scale * w[i];
        }
    }

    /// <summary>Index of the largest of <paramref name="n"/> values (the first one on ties).</summary>
    public static int Argmax(float* x, int n)
    {
        int best = 0;
        float max = x[0];
        for (int i = 1; i < n; i++)
        {
            if (x[i] > max)
            {
                max = x[i];
                best = i;
            }
        }
        return best;
    }

    /// <summary>RmsNorm over <paramref name="rows"/> rows of <paramref name="n"/>, each normalized independently.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RmsNormRows(float* x, float* w, float* y, int rows, int n, float eps)
    {
        for (int r = 0; r < rows; r++)
        {
            RmsNorm(x + (long)r * n, w, y + (long)r * n, n, eps);
        }
    }

    /// <summary>Rotation table for NEOX RoPE at one position: cos/sin pairs for i in [0, dims/2), computed like
    /// ggml_rope_cache_init (theta *= theta_scale iteratively, float).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RopeCache(int pos, int dims, float freqBase, float* cache)
    {
        float thetaScale = MathF.Pow(freqBase, -2.0f / dims);
        float theta = pos;
        for (int i0 = 0; i0 < dims; i0 += 2)
        {
            cache[i0] = MathF.Cos(theta);
            cache[i0 + 1] = MathF.Sin(theta);
            theta *= thetaScale;
        }
    }

    /// <summary>NEOX rotation of one head in place: pairs (i, i + dims/2).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void RopeNeox(float* x, float* cache, int dims)
    {
        int half = dims / 2;
        for (int i = 0; i < half; i++)
        {
            float c = cache[2 * i], s = cache[2 * i + 1];
            float x0 = x[i], x1 = x[i + half];
            x[i] = x0 * c - x1 * s;
            x[i + half] = x0 * s + x1 * c;
        }
    }

    /// <summary>gate = silu(gate) * up.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SiluMul(float* gate, float* up, int n)
    {
        for (int i = 0; i < n; i++)
        {
            float g = gate[i];
            gate[i] = g / (1.0f + MathF.Exp(-g)) * up[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Add(float* dst, float* src, long n) =>
        TensorPrimitives.Add(new ReadOnlySpan<float>(dst, (int)n), new ReadOnlySpan<float>(src, (int)n), new Span<float>(dst, (int)n));

    /// <summary>In-place softmax over n values; returns nothing. Uses max subtraction.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Softmax(float* x, int n)
    {
        float max = float.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            max = MathF.Max(max, x[i]);
        }
        float sum = 0;
        for (int i = 0; i < n; i++)
        {
            float e = MathF.Exp(x[i] - max);
            x[i] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int i = 0; i < n; i++)
        {
            x[i] *= inv;
        }
    }
}
