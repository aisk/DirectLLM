using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace DirectLLM.Quant;

/// <summary>IEEE half and bfloat16 conversions, scalar and 8-wide.</summary>
internal static class Fp16
{
    private static readonly float[] Table = BuildTable();

    private static float[] BuildTable()
    {
        var t = new float[65536];
        for (int i = 0; i < t.Length; i++)
        {
            t[i] = (float)BitConverter.UInt16BitsToHalf((ushort)i);
        }
        return t;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ToFloat(ushort h) => Table[h];

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort FromFloat(float f) => BitConverter.HalfToUInt16Bits((Half)f);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float BF16ToFloat(ushort b) => BitConverter.Int32BitsToSingle(b << 16);

    /// <summary>Eight halves (widened to u32 lanes) to floats. Exact for zero, subnormals, normals, inf and NaN.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> ToFloat8(Vector256<uint> h)
    {
        Vector256<uint> sign = (h & Vector256.Create(0x8000u)) << 16;
        Vector256<uint> em = h & Vector256.Create(0x7fffu);
        // Shift exponent+mantissa into float position and rescale by 2^112: correct for normals and subnormals.
        Vector256<float> f = (em << 13).AsSingle() * Vector256.Create(5.192297e+33f); // 2^112
        Vector256<uint> infNan = Vector256.GreaterThanOrEqual(em, Vector256.Create(0x7c00u));
        Vector256<uint> bits = Vector256.ConditionalSelect(infNan, (em << 13) | Vector256.Create(0x7f800000u), f.AsUInt32());
        return (bits | sign).AsSingle();
    }

    /// <summary>Loads 8 halves from memory and converts them.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe Vector256<float> Load8(ushort* p) => ToFloat8(Vector256.WidenLower(Vector128.Load(p).ToVector256Unsafe()));

    public static unsafe void ToFloat(ushort* src, float* dst, int n)
    {
        int i = 0;
        for (; i + 8 <= n; i += 8)
        {
            Load8(src + i).Store(dst + i);
        }
        for (; i < n; i++)
        {
            dst[i] = Table[src[i]];
        }
    }

    /// <summary>bfloat16 values to floats (exact: the upper 16 bits of an fp32), 8 at a time.</summary>
    public static unsafe void BF16ToFloat(ushort* src, float* dst, int n)
    {
        int i = 0;
        for (; i + 8 <= n; i += 8)
        {
            (Vector256.WidenLower(Vector128.Load(src + i).ToVector256Unsafe()) << 16).AsSingle().Store(dst + i);
        }
        for (; i < n; i++)
        {
            dst[i] = BF16ToFloat(src[i]);
        }
    }

    public static unsafe void FromFloat(float* src, ushort* dst, int n)
    {
        for (int i = 0; i < n; i++)
        {
            dst[i] = BitConverter.HalfToUInt16Bits((Half)src[i]);
        }
    }
}
