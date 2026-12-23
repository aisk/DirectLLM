using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace DirectLLM.Cpu;

/// <summary>Element-wise and normalization kernels on fp32 rows.</summary>
internal static unsafe class CpuOps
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

    /// <summary>Rotation table for RoPE at one position: cos/sin pairs for i in [0, dims/2), computed like
    /// ggml_rope_cache_init (theta *= theta_scale iteratively, float; pair i turns by theta / factors[i] when the
    /// model has frequency factors).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RopeCache(int pos, int dims, float freqBase, float* cache, float[]? factors = null)
    {
        float thetaScale = MathF.Pow(freqBase, -2.0f / dims);
        float theta = pos;
        for (int i0 = 0; i0 < dims; i0 += 2)
        {
            float t = factors is null ? theta : theta / factors[i0 / 2];
            cache[i0] = MathF.Cos(t);
            cache[i0 + 1] = MathF.Sin(t);
            theta *= thetaScale;
        }
    }

    /// <summary><see cref="RopeCache"/> for an interleaved M-RoPE position (ggml's IMROPE, Qwen3.5 and Qwen4): pair
    /// i turns by the temporal position <paramref name="t"/>, the height <paramref name="h"/> or the width
    /// <paramref name="w"/> as i % 3 says, while i stays below 3 x that section (pairs past every section take
    /// <paramref name="t"/>; the [11, 11, 10] sections over 32 pairs leave none). With t = h = w it equals
    /// <see cref="RopeCache"/>(t).</summary>
    public static void MRopeCache(int t, int h, int w, int dims, float freqBase, int[] sections, float* cache)
    {
        float thetaScale = MathF.Pow(freqBase, -2.0f / dims);
        int sectDims = 0;
        foreach (int s in sections)
        {
            sectDims += s;
        }
        int s1 = sections[1], s2 = sections[2];
        float tt = t, th = h, tw = w;
        for (int i0 = 0; i0 < dims; i0 += 2)
        {
            int sector = i0 / 2 % sectDims;
            float theta = sector % 3 == 1 && sector < 3 * s1 ? th
                : sector % 3 == 2 && sector < 3 * s2 ? tw
                : tt;
            cache[i0] = MathF.Cos(theta);
            cache[i0 + 1] = MathF.Sin(theta);
            tt *= thetaScale;
            th *= thetaScale;
            tw *= thetaScale;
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

    /// <summary>Interleaved rotation of one head in place (ggml's NORM mode): pairs (2i, 2i + 1).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void RopeInterleaved(float* x, float* cache, int dims)
    {
        for (int i = 0; i < dims; i += 2)
        {
            float c = cache[i], s = cache[i + 1];
            float x0 = x[i], x1 = x[i + 1];
            x[i] = x0 * c - x1 * s;
            x[i + 1] = x0 * s + x1 * c;
        }
    }

    /// <summary>gate = silu(gate) * up. The last n % 8 values go through the vector code too (the scalar exponential
    /// can differ in the last bit), so a value's bits do not depend on where the caller splits the rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SiluMul(float* gate, float* up, int n)
    {
        int i = 0;
        for (; i + 8 <= n; i += 8)
        {
            SiluMul(Vector256.Load(gate + i), Vector256.Load(up + i)).Store(gate + i);
        }
        if (i < n)
        {
            float* g = stackalloc float[8], u = stackalloc float[8];
            new Span<float>(g, 8).Clear();
            new Span<float>(u, 8).Clear();
            new ReadOnlySpan<float>(gate + i, n - i).CopyTo(new Span<float>(g, 8));
            new ReadOnlySpan<float>(up + i, n - i).CopyTo(new Span<float>(u, 8));
            SiluMul(Vector256.Load(g), Vector256.Load(u)).Store(g);
            new ReadOnlySpan<float>(g, n - i).CopyTo(new Span<float>(gate + i, n - i));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> SiluMul(Vector256<float> gate, Vector256<float> up) =>
        gate / (Vector256<float>.One + Vector256.Exp(-gate)) * up;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Add(float* dst, float* src, long n) =>
        TensorPrimitives.Add(new ReadOnlySpan<float>(dst, (int)n), new ReadOnlySpan<float>(src, (int)n), new Span<float>(dst, (int)n));

    /// <summary>x *= s.</summary>
    public static void Scale(float* x, float s, long n) =>
        TensorPrimitives.Multiply(new ReadOnlySpan<float>(x, (int)n), s, new Span<float>(x, (int)n));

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
