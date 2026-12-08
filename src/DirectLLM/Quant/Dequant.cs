using System.Runtime.CompilerServices;
using DirectLLM.Gguf;

namespace DirectLLM.Quant;

/// <summary>Scalar reference dequantization (ggml-quants.c), one row at a time.</summary>
public static unsafe class Dequant
{
    public static bool IsSupported(GgmlType type) => type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16
        or GgmlType.Q8_0 or GgmlType.Q4_0 or GgmlType.Q4_1 or GgmlType.Q5_0 or GgmlType.Q5_1
        or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K;

    /// <summary>Dequantizes <paramref name="n"/> elements (a multiple of the block size) starting at <paramref name="src"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Row(GgmlType type, byte* src, float* dst, int n)
    {
        switch (type)
        {
            case GgmlType.F32: Buffer.MemoryCopy(src, dst, (long)n * 4, (long)n * 4); break;
            case GgmlType.F16: Fp16.ToFloat((ushort*)src, dst, n); break;
            case GgmlType.BF16:
                for (int i = 0; i < n; i++)
                {
                    dst[i] = Fp16.BF16ToFloat(((ushort*)src)[i]);
                }
                break;
            case GgmlType.Q8_0: Q8_0(src, dst, n); break;
            case GgmlType.Q4_0: Q4_0(src, dst, n); break;
            case GgmlType.Q4_1: Q4_1(src, dst, n); break;
            case GgmlType.Q5_0: Q5_0(src, dst, n); break;
            case GgmlType.Q5_1: Q5_1(src, dst, n); break;
            case GgmlType.Q4_K: Q4_K(src, dst, n); break;
            case GgmlType.Q5_K: Q5_K(src, dst, n); break;
            case GgmlType.Q6_K: Q6_K(src, dst, n); break;
            default: throw new NotSupportedException($"Dequantization of {type} is not supported");
        }
    }

    public static float[] Row(GgmlType type, ReadOnlySpan<byte> src, int n)
    {
        long need = GgmlTypeInfo.RowSize(type, n);
        if (src.Length < need)
        {
            throw new ArgumentException($"Need {need} bytes for {n} {type} elements, got {src.Length}");
        }
        var dst = new float[n];
        fixed (byte* s = src)
        fixed (float* d = dst)
        {
            Row(type, s, d, n);
        }
        return dst;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float H(byte* p) => Fp16.ToFloat(*(ushort*)p);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q8_0(byte* x, float* y, int n)
    {
        for (int i = 0; i < n / 32; i++, x += 34, y += 32)
        {
            float d = H(x);
            sbyte* qs = (sbyte*)(x + 2);
            for (int j = 0; j < 32; j++)
            {
                y[j] = qs[j] * d;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q4_0(byte* x, float* y, int n)
    {
        for (int i = 0; i < n / 32; i++, x += 18, y += 32)
        {
            float d = H(x);
            byte* qs = x + 2;
            for (int j = 0; j < 16; j++)
            {
                y[j] = ((qs[j] & 0xF) - 8) * d;
                y[j + 16] = ((qs[j] >> 4) - 8) * d;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q4_1(byte* x, float* y, int n)
    {
        for (int i = 0; i < n / 32; i++, x += 20, y += 32)
        {
            float d = H(x), m = H(x + 2);
            byte* qs = x + 4;
            for (int j = 0; j < 16; j++)
            {
                y[j] = (qs[j] & 0xF) * d + m;
                y[j + 16] = (qs[j] >> 4) * d + m;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q5_0(byte* x, float* y, int n)
    {
        for (int i = 0; i < n / 32; i++, x += 22, y += 32)
        {
            float d = H(x);
            uint qh = *(uint*)(x + 2);
            byte* qs = x + 6;
            for (int j = 0; j < 16; j++)
            {
                int xh0 = (int)(((qh >> j) << 4) & 0x10);
                int xh1 = (int)((qh >> (j + 12)) & 0x10);
                y[j] = (((qs[j] & 0x0F) | xh0) - 16) * d;
                y[j + 16] = (((qs[j] >> 4) | xh1) - 16) * d;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q5_1(byte* x, float* y, int n)
    {
        for (int i = 0; i < n / 32; i++, x += 24, y += 32)
        {
            float d = H(x), m = H(x + 2);
            uint qh = *(uint*)(x + 4);
            byte* qs = x + 8;
            for (int j = 0; j < 16; j++)
            {
                int xh0 = (int)(((qh >> j) << 4) & 0x10);
                int xh1 = (int)((qh >> (j + 12)) & 0x10);
                y[j] = ((qs[j] & 0x0F) | xh0) * d + m;
                y[j + 16] = ((qs[j] >> 4) | xh1) * d + m;
            }
        }
    }

    /// <summary>6-bit scale and min of sub-block j from the 12-byte K-quant scales array.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ScaleMinK4(int j, byte* q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q4_K(byte* x, float* y, int n)
    {
        for (int i = 0; i < n / 256; i++, x += 144)
        {
            float d = H(x), min = H(x + 2);
            byte* scales = x + 4;
            byte* q = x + 16;
            int isc = 0;
            for (int j = 0; j < 256; j += 64)
            {
                ScaleMinK4(isc, scales, out byte sc, out byte m);
                float d1 = d * sc, m1 = min * m;
                ScaleMinK4(isc + 1, scales, out sc, out m);
                float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; l++)
                {
                    *y++ = d1 * (q[l] & 0xF) - m1;
                }
                for (int l = 0; l < 32; l++)
                {
                    *y++ = d2 * (q[l] >> 4) - m2;
                }
                q += 32;
                isc += 2;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q5_K(byte* x, float* y, int n)
    {
        for (int i = 0; i < n / 256; i++, x += 176)
        {
            float d = H(x), min = H(x + 2);
            byte* scales = x + 4;
            byte* qh = x + 16;
            byte* ql = x + 48;
            int isc = 0;
            int u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64)
            {
                ScaleMinK4(isc, scales, out byte sc, out byte m);
                float d1 = d * sc, m1 = min * m;
                ScaleMinK4(isc + 1, scales, out sc, out m);
                float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; l++)
                {
                    *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) != 0 ? 16 : 0)) - m1;
                }
                for (int l = 0; l < 32; l++)
                {
                    *y++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0)) - m2;
                }
                ql += 32;
                isc += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q6_K(byte* x, float* y, int n)
    {
        for (int i = 0; i < n / 256; i++, x += 210)
        {
            byte* ql = x;
            byte* qh = x + 128;
            sbyte* sc = (sbyte*)(x + 192);
            float d = H(x + 208);
            for (int nn = 0; nn < 256; nn += 128)
            {
                for (int l = 0; l < 32; l++)
                {
                    int isc = l / 16;
                    int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l] = d * sc[isc] * q1;
                    y[l + 32] = d * sc[isc + 2] * q2;
                    y[l + 64] = d * sc[isc + 4] * q3;
                    y[l + 96] = d * sc[isc + 6] * q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    }
}
