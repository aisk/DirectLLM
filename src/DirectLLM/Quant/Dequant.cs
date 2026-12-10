using System.Runtime.CompilerServices;
using DirectLLM.Gguf;

namespace DirectLLM.Quant;

/// <summary>Scalar reference dequantization (ggml-quants.c), one row at a time.</summary>
public static unsafe class Dequant
{
    public static bool IsSupported(GgmlType type) => type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16
        or GgmlType.Q8_0 or GgmlType.Q4_0 or GgmlType.Q4_1 or GgmlType.Q5_0 or GgmlType.Q5_1
        or GgmlType.Q2_K or GgmlType.Q3_K or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K
        or GgmlType.IQ4_NL or GgmlType.IQ4_XS or GgmlType.IQ3_XXS or GgmlType.IQ3_S
        or GgmlType.IQ2_XXS or GgmlType.IQ2_XS or GgmlType.IQ2_S or GgmlType.MXFP4;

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
            case GgmlType.Q2_K: Q2_K(src, dst, n); break;
            case GgmlType.Q3_K: Q3_K(src, dst, n); break;
            case GgmlType.IQ4_NL: IQ4_NL(src, dst, n); break;
            case GgmlType.IQ4_XS: IQ4_XS(src, dst, n); break;
            case GgmlType.IQ3_XXS: IQ3_XXS(src, dst, n); break;
            case GgmlType.IQ3_S: IQ3_S(src, dst, n); break;
            case GgmlType.IQ2_XXS: IQ2_XXS(src, dst, n); break;
            case GgmlType.IQ2_XS: IQ2_XS(src, dst, n); break;
            case GgmlType.IQ2_S: IQ2_S(src, dst, n); break;
            case GgmlType.MXFP4: MXFP4(src, dst, n); break;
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

    // ------------------------------------------------------------------ low-bit K-quants

    /// <summary>dequantize_row_q2_K: 16 groups of 16, scale and min 4 bits each (low / high nibble of scales[g]);
    /// element l of a 32-byte qs chunk holds groups at 2-bit shifts 0, 2, 4, 6.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q2_K(byte* x, float* y, int n)
    {
        for (int i = 0; i < n / 256; i++, x += 84)
        {
            byte* scales = x;
            byte* q = x + 16;
            float d = H(x + 80), min = H(x + 82);
            int isc = 0;
            for (int nn = 0; nn < 256; nn += 128)
            {
                for (int shift = 0; shift < 8; shift += 2)
                {
                    byte sc = scales[isc++];
                    float dl = d * (sc & 0xF), ml = min * (sc >> 4);
                    for (int l = 0; l < 16; l++)
                    {
                        *y++ = dl * ((q[l] >> shift) & 3) - ml;
                    }
                    sc = scales[isc++];
                    dl = d * (sc & 0xF);
                    ml = min * (sc >> 4);
                    for (int l = 0; l < 16; l++)
                    {
                        *y++ = dl * ((q[l + 16] >> shift) & 3) - ml;
                    }
                }
                q += 32;
            }
        }
    }

    /// <summary>The 16 6-bit scales of a Q3_K block (before the -32 offset), unpacked from its 12 bytes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void ScalesQ3K(byte* scales, byte* out16)
    {
        const uint kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f;
        uint a0 = *(uint*)scales, a1 = *(uint*)(scales + 4), tmp = *(uint*)(scales + 8);
        uint* o = (uint*)out16;
        o[0] = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
        o[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
        o[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        o[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    }

    /// <summary>dequantize_row_q3_K: 2 low bits in qs (like Q2_K), a high bit in hmask (clear = minus 4), 16 6-bit
    /// scales minus 32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q3_K(byte* x, float* y, int n)
    {
        byte* sc = stackalloc byte[16];
        for (int i = 0; i < n / 256; i++, x += 110)
        {
            byte* hm = x;
            byte* q = x + 32;
            float dAll = H(x + 108);
            ScalesQ3K(x + 96, sc);
            int isc = 0;
            int m = 1;
            for (int nn = 0; nn < 256; nn += 128)
            {
                for (int shift = 0; shift < 8; shift += 2)
                {
                    float dl = dAll * (sc[isc++] - 32);
                    for (int l = 0; l < 16; l++)
                    {
                        *y++ = dl * (((q[l] >> shift) & 3) - ((hm[l] & m) != 0 ? 0 : 4));
                    }
                    dl = dAll * (sc[isc++] - 32);
                    for (int l = 0; l < 16; l++)
                    {
                        *y++ = dl * (((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) != 0 ? 0 : 4));
                    }
                    m <<= 1;
                }
                q += 32;
            }
        }
    }

    // ------------------------------------------------------------------ non-linear and codebook quants

    /// <summary>kvalues_iq4nl: the 16 levels of IQ4_NL / IQ4_XS.</summary>
    public static ReadOnlySpan<sbyte> KValuesIq4Nl => [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

    /// <summary>kvalues_mxfp4: the E2M1 values doubled (the block scale is halved to match).</summary>
    public static ReadOnlySpan<sbyte> KValuesMxfp4 => [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

    /// <summary>ggml_e8m0_to_fp32_half: 2^(e - 128), the halved MXFP4 block scale.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float E8M0Half(byte e) => BitConverter.UInt32BitsToSingle(e < 2 ? 0x00200000u << e : (uint)(e - 1) << 23);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void IQ4_NL(byte* x, float* y, int n)
    {
        ReadOnlySpan<sbyte> kv = KValuesIq4Nl;
        for (int i = 0; i < n / 32; i++, x += 18, y += 32)
        {
            float d = H(x);
            byte* qs = x + 2;
            for (int j = 0; j < 16; j++)
            {
                y[j] = d * kv[qs[j] & 0xF];
                y[j + 16] = d * kv[qs[j] >> 4];
            }
        }
    }

    /// <summary>dequantize_row_iq4_xs: 8 groups of 32 with 6-bit scales (low nibble in scales_l, 2 high bits in
    /// scales_h) minus 32, IQ4_NL levels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void IQ4_XS(byte* x, float* y, int n)
    {
        ReadOnlySpan<sbyte> kv = KValuesIq4Nl;
        for (int i = 0; i < n / 256; i++, x += 136)
        {
            float d = H(x);
            int scalesH = *(ushort*)(x + 2);
            byte* scalesL = x + 4;
            byte* qs = x + 8;
            for (int ib = 0; ib < 8; ib++, y += 32, qs += 16)
            {
                int ls = ((scalesL[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scalesH >> (2 * ib)) & 3) << 4);
                float dl = d * (ls - 32);
                for (int j = 0; j < 16; j++)
                {
                    y[j] = dl * kv[qs[j] & 0xF];
                    y[j + 16] = dl * kv[qs[j] >> 4];
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void MXFP4(byte* x, float* y, int n)
    {
        ReadOnlySpan<sbyte> kv = KValuesMxfp4;
        for (int i = 0; i < n / 32; i++, x += 17, y += 32)
        {
            float d = E8M0Half(x[0]);
            byte* qs = x + 1;
            for (int j = 0; j < 16; j++)
            {
                y[j] = kv[qs[j] & 0xF] * d;
                y[j + 16] = kv[qs[j] >> 4] * d;
            }
        }
    }

    /// <summary>8 grid magnitudes times db, negated where the sign byte has a bit set (kmask_iq2xs).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Grid8(float* y, float db, ulong grid, int signs)
    {
        for (int j = 0; j < 8; j++)
        {
            y[j] = db * (byte)(grid >> (8 * j)) * ((signs & (1 << j)) != 0 ? -1f : 1f);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void IQ2_XXS(byte* x, float* y, int n)
    {
        ReadOnlySpan<ulong> grid = IqTables.Iq2XxsGrid;
        ReadOnlySpan<byte> ksigns = IqTables.KSigns;
        for (int i = 0; i < n / 256; i++, x += 66)
        {
            float d = H(x);
            byte* qs = x + 2;
            for (int ib32 = 0; ib32 < 8; ib32++, qs += 8)
            {
                uint aux1 = *(uint*)(qs + 4);
                float db = d * (0.5f + (aux1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++, y += 8)
                {
                    Grid8(y, db, grid[qs[l]], ksigns[(int)((aux1 >> (7 * l)) & 127)]);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void IQ2_XS(byte* x, float* y, int n)
    {
        ReadOnlySpan<ulong> grid = IqTables.Iq2XsGrid;
        ReadOnlySpan<byte> ksigns = IqTables.KSigns;
        for (int i = 0; i < n / 256; i++, x += 74)
        {
            float d = H(x);
            ushort* qs = (ushort*)(x + 2);
            byte* scales = x + 66;
            for (int ib32 = 0; ib32 < 8; ib32++)
            {
                float db0 = d * (0.5f + (scales[ib32] & 0xF)) * 0.25f;
                float db1 = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++, y += 8)
                {
                    int q = qs[4 * ib32 + l];
                    Grid8(y, l < 2 ? db0 : db1, grid[q & 511], ksigns[q >> 9]);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void IQ2_S(byte* x, float* y, int n)
    {
        ReadOnlySpan<ulong> grid = IqTables.Iq2SGrid;
        for (int i = 0; i < n / 256; i++, x += 82)
        {
            float d = H(x);
            byte* qs = x + 2;
            byte* signs = qs + 32;
            byte* qh = x + 66;
            byte* scales = x + 74;
            for (int ib32 = 0; ib32 < 8; ib32++, qs += 4, signs += 4)
            {
                float db0 = d * (0.5f + (scales[ib32] & 0xF)) * 0.25f;
                float db1 = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++, y += 8)
                {
                    Grid8(y, l < 2 ? db0 : db1, grid[qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)], signs[l]);
                }
            }
        }
    }

    /// <summary>Two 4-magnitude IQ3 grid entries times db, signed by the 8 bits of <paramref name="signs"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Grid4x2(float* y, float db, uint g1, uint g2, int signs)
    {
        for (int j = 0; j < 4; j++)
        {
            y[j] = db * (byte)(g1 >> (8 * j)) * ((signs & (1 << j)) != 0 ? -1f : 1f);
            y[j + 4] = db * (byte)(g2 >> (8 * j)) * ((signs & (1 << (j + 4))) != 0 ? -1f : 1f);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void IQ3_XXS(byte* x, float* y, int n)
    {
        ReadOnlySpan<uint> grid = IqTables.Iq3XxsGrid;
        ReadOnlySpan<byte> ksigns = IqTables.KSigns;
        for (int i = 0; i < n / 256; i++, x += 98)
        {
            float d = H(x);
            byte* qs = x + 2;
            byte* scalesAndSigns = qs + 64;
            for (int ib32 = 0; ib32 < 8; ib32++, qs += 8)
            {
                uint aux = *(uint*)(scalesAndSigns + 4 * ib32);
                float db = d * (0.5f + (aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; l++, y += 8)
                {
                    Grid4x2(y, db, grid[qs[2 * l]], grid[qs[2 * l + 1]], ksigns[(int)((aux >> (7 * l)) & 127)]);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void IQ3_S(byte* x, float* y, int n)
    {
        ReadOnlySpan<uint> grid = IqTables.Iq3SGrid;
        for (int i = 0; i < n / 256; i++, x += 110)
        {
            float d = H(x);
            byte* qs = x + 2;
            byte* qh = x + 66;
            byte* signs = x + 74;
            byte* scales = x + 106;
            for (int ib32 = 0; ib32 < 8; ib32++, qs += 8, signs += 4)
            {
                int sc = scales[ib32 / 2];
                float db = d * (1 + 2 * ((ib32 & 1) == 0 ? sc & 0xF : sc >> 4));
                int h = qh[ib32];
                for (int l = 0; l < 4; l++, y += 8)
                {
                    Grid4x2(y, db, grid[qs[2 * l] | ((h << (8 - 2 * l)) & 256)],
                        grid[qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256)], signs[l]);
                }
            }
        }
    }
}
