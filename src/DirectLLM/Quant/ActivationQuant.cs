using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DirectLLM.Gguf;

namespace DirectLLM.Quant;

/// <summary>Quantization of fp32 activations for integer dot products, matching ggml-cpu:
/// Q8_0 (fp16 scale, 32 per block) for Q8_0/Q4_0/Q5_0 weights and Q8_K (fp32 scale, 256 per block, 16 partial sums)
/// for K-quant weights.</summary>
internal static unsafe class ActivationQuant
{
    public const int Q8_0BlockBytes = 34;
    public const int Q8_KBlockBytes = 292;

    /// <summary>The activation format a weight type's dot product consumes.</summary>
    public static GgmlType VecDotType(GgmlType weightType) => weightType switch
    {
        GgmlType.Q8_0 or GgmlType.Q4_0 or GgmlType.Q4_1 or GgmlType.Q5_0 or GgmlType.Q5_1 or GgmlType.IQ4_NL
            or GgmlType.MXFP4 => GgmlType.Q8_0,
        GgmlType.Q2_K or GgmlType.Q3_K or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K or GgmlType.IQ4_XS
            or GgmlType.IQ3_XXS or GgmlType.IQ3_S or GgmlType.IQ2_XXS or GgmlType.IQ2_XS or GgmlType.IQ2_S => GgmlType.Q8_K,
        _ => GgmlType.F32,
    };

    public static long RowBytes(GgmlType vecDotType, int n) => vecDotType switch
    {
        GgmlType.Q8_0 => (long)n / 32 * Q8_0BlockBytes,
        GgmlType.Q8_K => (long)n / 256 * Q8_KBlockBytes,
        _ => (long)n * 4,
    };

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeRow(GgmlType vecDotType, float* x, byte* y, int n)
    {
        switch (vecDotType)
        {
            case GgmlType.Q8_0: QuantizeQ8_0(x, y, n); break;
            case GgmlType.Q8_K: QuantizeQ8_K(x, y, n); break;
            default: Buffer.MemoryCopy(x, y, (long)n * 4, (long)n * 4); break;
        }
    }

    /// <summary>quantize_row_q8_0 (AVX2 variant): d = amax/127 stored as fp16, q = round_even(x * 127/amax).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeQ8_0(float* x, byte* y, int n)
    {
        for (int i = 0; i < n / 32; i++, x += 32, y += Q8_0BlockBytes)
        {
            Vector256<float> v0 = Vector256.Load(x), v1 = Vector256.Load(x + 8), v2 = Vector256.Load(x + 16), v3 = Vector256.Load(x + 24);
            Vector256<float> m = Vector256.Max(Vector256.Max(Vector256.Abs(v0), Vector256.Abs(v1)), Vector256.Max(Vector256.Abs(v2), Vector256.Abs(v3)));
            float amax = HMax(m);
            float d = amax / 127f;
            *(ushort*)y = Fp16.FromFloat(d);
            float id = amax != 0f ? 127f / amax : 0f;
            sbyte* qs = (sbyte*)(y + 2);
            var vid = Vector256.Create(id);
            StoreRounded(v0 * vid, qs);
            StoreRounded(v1 * vid, qs + 8);
            StoreRounded(v2 * vid, qs + 16);
            StoreRounded(v3 * vid, qs + 24);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreRounded(Vector256<float> v, sbyte* dst)
    {
        Vector256<int> r = Vector256.ConvertToInt32(Vector256.Round(v));
        for (int k = 0; k < 8; k++)
        {
            dst[k] = (sbyte)r.GetElement(k);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HMax(Vector256<float> v)
    {
        Vector128<float> m = Vector128.Max(v.GetLower(), v.GetUpper());
        float a = MathF.Max(m.GetElement(0), m.GetElement(1));
        float b = MathF.Max(m.GetElement(2), m.GetElement(3));
        return MathF.Max(a, b);
    }

    /// <summary>quantize_row_q8_K_ref: iscale = -127/max (max is the signed value of largest magnitude),
    /// q = min(127, round_even(iscale*x)), d = 1/iscale, bsums = sums of 16.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void QuantizeQ8_K(float* x, byte* y, int n)
    {
        for (int i = 0; i < n / 256; i++, x += 256, y += Q8_KBlockBytes)
        {
            // The value of largest magnitude, first occurrence (NaNs never compare greater, as in the scalar scan).
            float max = 0, amax = 0;
            if (Avx.IsSupported)
            {
                Vector256<float> vmax = Vector256<float>.Zero;
                for (int j = 0; j < 256; j += 8)
                {
                    vmax = Avx.Max(Vector256.Abs(Vector256.Load(x + j)), vmax); // a NaN lane keeps vmax
                }
                Vector128<float> m4 = Sse.Max(Sse.Max(vmax.GetLower(), vmax.GetUpper()), Vector128<float>.Zero);
                amax = MathF.Max(MathF.Max(m4.GetElement(0), m4.GetElement(1)), MathF.Max(m4.GetElement(2), m4.GetElement(3)));
                if (amax > 0)
                {
                    for (int j = 0; ; j++)
                    {
                        if (MathF.Abs(x[j]) == amax)
                        {
                            max = x[j];
                            break;
                        }
                    }
                }
            }
            else
            {
                for (int j = 0; j < 256; j++)
                {
                    float ax = MathF.Abs(x[j]);
                    if (ax > amax)
                    {
                        amax = ax;
                        max = x[j];
                    }
                }
            }
            sbyte* qs = (sbyte*)(y + 4);
            short* bsums = (short*)(y + 4 + 256);
            if (amax == 0)
            {
                *(float*)y = 0;
                new Span<byte>(qs, 256 + 32).Clear();
                continue;
            }
            float iscale = -127f / max;
            var vs = Vector256.Create(iscale);
            for (int j = 0; j < 256; j += 32)
            {
                // Truncating narrows keep the low byte, like the (sbyte) cast.
                Vector256<int> r0 = Vector256.Min(Vector256.ConvertToInt32(Vector256.Round(Vector256.Load(x + j) * vs)), Vector256.Create(127));
                Vector256<int> r1 = Vector256.Min(Vector256.ConvertToInt32(Vector256.Round(Vector256.Load(x + j + 8) * vs)), Vector256.Create(127));
                Vector256<int> r2 = Vector256.Min(Vector256.ConvertToInt32(Vector256.Round(Vector256.Load(x + j + 16) * vs)), Vector256.Create(127));
                Vector256<int> r3 = Vector256.Min(Vector256.ConvertToInt32(Vector256.Round(Vector256.Load(x + j + 24) * vs)), Vector256.Create(127));
                Vector256.Narrow(Vector256.Narrow(r0, r1), Vector256.Narrow(r2, r3)).Store(qs + j);
            }
            for (int j = 0; j < 16; j++)
            {
                int sum = 0;
                for (int k = 0; k < 16; k++)
                {
                    sum += qs[j * 16 + k];
                }
                bsums[j] = (short)sum;
            }
            *(float*)y = 1 / iscale;
        }
    }
}
