using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.InteropServices;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>Dot products of the low-bit types: Q2_K and Q3_K, the IQ codebook and non-linear types against Q8_K, and
/// IQ4_NL and MXFP4 against Q8_0. The AVX2 paths follow ggml-cpu/arch/x86/quants.c; the scalar ones its generic
/// kernels (integer sums per group, one float scale per block).</summary>
public static unsafe partial class VecDot
{
    // ------------------------------------------------------------------ helpers

    /// <summary>Byte j of entry s is -1 when bit j of s is set, else +1: signs for <c>vpsignb</c>.</summary>
    private static readonly ulong[] s_signs8 = BuildSigns8();

    /// <summary><see cref="s_signs8"/> of the IQ2/IQ3 7-bit sign fields expanded by ksigns_iq2xs (keven_signs_q2xs).</summary>
    private static readonly ulong[] s_evenSigns = BuildEvenSigns();

    private static ulong[] BuildSigns8()
    {
        var t = new ulong[256];
        for (int s = 0; s < 256; s++)
        {
            ulong v = 0;
            for (int j = 0; j < 8; j++)
            {
                v |= ((s >> j & 1) != 0 ? 0xFFUL : 0x01UL) << (8 * j);
            }
            t[s] = v;
        }
        return t;
    }

    private static ulong[] BuildEvenSigns()
    {
        ulong[] signs8 = BuildSigns8();
        var t = new ulong[128];
        for (int i = 0; i < 128; i++)
        {
            t[i] = signs8[IqTables.KSigns[i]];
        }
        return t;
    }

    /// <summary>get_scale_shuffle_q3k(k): the low lane picks 16-bit scale 2k of a lane, the high lane scale 2k + 1.</summary>
    private static readonly Vector256<byte>[] s_scaleShuffle =
    [
        .. Enumerable.Range(0, 4).Select(k => Vector256.Create(
            Vector128.Create((ushort)(4 * k | (4 * k + 1) << 8)).AsByte(),
            Vector128.Create((ushort)(4 * k + 2 | (4 * k + 3) << 8)).AsByte())),
    ];

    /// <summary>The 32 int16 products of one 128-element half of a K-quant block (p0..p3, 32 elements each) times
    /// their 16-element group scales (<paramref name="scales"/>: the half's 8 int16 scales in both lanes).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> ScaleGroups(Vector256<short> scales, Vector256<short> p0, Vector256<short> p1,
        Vector256<short> p2, Vector256<short> p3)
    {
        Vector256<byte> s = scales.AsByte();
        Vector256<int> r0 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(s, s_scaleShuffle[0]).AsInt16(), p0);
        Vector256<int> r1 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(s, s_scaleShuffle[1]).AsInt16(), p1);
        Vector256<int> r2 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(s, s_scaleShuffle[2]).AsInt16(), p2);
        Vector256<int> r3 = Avx2.MultiplyAddAdjacent(Avx2.Shuffle(s, s_scaleShuffle[3]).AsInt16(), p3);
        return (r0 + r1) + (r2 + r3);
    }

    // ------------------------------------------------------------------ Q2_K x Q8_K

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q2_K(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return Q2_KScalar(x, y, nb);
        }
        Vector256<byte> m3 = Vector256.Create((byte)3);
        Vector128<byte> m4 = Vector128.Create((byte)0xF);
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 84, y += 292)
        {
            float yd = *(float*)y;
            float d = yd * H(x + 80);
            float dmin = -yd * H(x + 82);
            Vector128<byte> ms = Vector128.Load(x);
            Vector256<short> mins = Avx2.ConvertToVector256Int16(Sse2.ShiftRightLogical(ms.AsUInt16(), 4).AsByte() & m4);
            Vector256<int> prod = Avx2.MultiplyAddAdjacent(mins, Vector256.Load((short*)(y + 260)));
            acc = Fma.MultiplyAdd(Vector256.Create(dmin), Avx.ConvertToVector256Single(prod), acc);

            Vector256<short> all = Avx2.ConvertToVector256Int16(ms & m4);
            byte* q2 = x + 16;
            sbyte* q8 = (sbyte*)(y + 4);
            Vector256<int> sumi = default;
            for (int j = 0; j < 2; j++, q2 += 32, q8 += 128)
            {
                Vector128<short> half = j == 0 ? all.GetLower() : all.GetUpper();
                Vector256<byte> bits = Vector256.Load(q2);
                Vector256<short> p0 = Avx2.MultiplyAddAdjacent(bits & m3, Vector256.Load(q8));
                Vector256<short> p1 = Avx2.MultiplyAddAdjacent(Avx2.ShiftRightLogical(bits.AsUInt16(), 2).AsByte() & m3, Vector256.Load(q8 + 32));
                Vector256<short> p2 = Avx2.MultiplyAddAdjacent(Avx2.ShiftRightLogical(bits.AsUInt16(), 4).AsByte() & m3, Vector256.Load(q8 + 64));
                Vector256<short> p3 = Avx2.MultiplyAddAdjacent(Avx2.ShiftRightLogical(bits.AsUInt16(), 6).AsByte() & m3, Vector256.Load(q8 + 96));
                sumi += ScaleGroups(Vector256.Create(half, half), p0, p1, p2, p3);
            }
            acc = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(sumi), acc);
        }
        return HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q2_KScalar(byte* x, byte* y, int nb)
    {
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 84, y += 292)
        {
            float yd = *(float*)y;
            byte* sc = x;
            short* bsums = (short*)(y + 260);
            int summs = 0;
            for (int j = 0; j < 16; j++)
            {
                summs += bsums[j] * (sc[j] >> 4);
            }
            byte* q2 = x + 16;
            sbyte* q8 = (sbyte*)(y + 4);
            int isum = 0, isc = 0;
            for (int k = 0; k < 2; k++, q2 += 32)
            {
                for (int shift = 0; shift < 8; shift += 2)
                {
                    for (int half = 0; half < 2; half++)
                    {
                        int s = 0;
                        for (int l = 0; l < 16; l++)
                        {
                            s += q8[l] * ((q2[16 * half + l] >> shift) & 3);
                        }
                        isum += (sc[isc++] & 0xF) * s;
                        q8 += 16;
                    }
                }
            }
            sum += yd * H(x + 80) * isum - yd * H(x + 82) * summs;
        }
        return sum;
    }

    // ------------------------------------------------------------------ Q3_K x Q8_K

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q3_K(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return Q3_KScalar(x, y, nb);
        }
        Vector256<byte> m3 = Vector256.Create((byte)3);
        byte* sc = stackalloc byte[16];
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 110, y += 292)
        {
            float d = *(float*)y * H(x + 108);
            Dequant.ScalesQ3K(x + 96, sc);
            Vector256<short> all = Avx2.ConvertToVector256Int16(Vector128.Load((sbyte*)sc) - Vector128.Create((sbyte)32));
            Vector256<byte> hbits = Vector256.Load(x);
            byte* q3 = x + 32;
            sbyte* q8 = (sbyte*)(y + 4);
            Vector256<int> sumi = default;
            int bit = 0;
            for (int j = 0; j < 2; j++, q3 += 32, q8 += 128)
            {
                Vector128<short> half = j == 0 ? all.GetLower() : all.GetUpper();
                Vector256<byte> bits = Vector256.Load(q3);
                Vector256<short> p0 = Q3Part(bits & m3, hbits, bit++, q8);
                Vector256<short> p1 = Q3Part(Avx2.ShiftRightLogical(bits.AsUInt16(), 2).AsByte() & m3, hbits, bit++, q8 + 32);
                Vector256<short> p2 = Q3Part(Avx2.ShiftRightLogical(bits.AsUInt16(), 4).AsByte() & m3, hbits, bit++, q8 + 64);
                Vector256<short> p3 = Q3Part(Avx2.ShiftRightLogical(bits.AsUInt16(), 6).AsByte() & m3, hbits, bit++, q8 + 96);
                sumi += ScaleGroups(Vector256.Create(half, half), p0, p1, p2, p3);
            }
            acc = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(sumi), acc);
        }
        return HSum(acc);
    }

    /// <summary>32 Q3_K values (2 low bits <paramref name="low"/>, minus 4 where bit <paramref name="bit"/> of hmask is
    /// clear) times 32 int8 activations, as 16 int16 pair sums.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Q3Part(Vector256<byte> low, Vector256<byte> hbits, int bit, sbyte* q8)
    {
        // 4 where the high bit is clear.
        Vector256<byte> clear = Avx2.CompareEqual(hbits & Vector256.Create((byte)(1 << bit)), Vector256<byte>.Zero);
        Vector256<byte> h = clear & Vector256.Create((byte)4);
        Vector256<sbyte> a = Vector256.Load(q8);
        return Avx2.MultiplyAddAdjacent(low, a) - Avx2.MultiplyAddAdjacent(h, a);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q3_KScalar(byte* x, byte* y, int nb)
    {
        byte* sc = stackalloc byte[16];
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 110, y += 292)
        {
            Dequant.ScalesQ3K(x + 96, sc);
            byte* hm = x;
            byte* q3 = x + 32;
            sbyte* q8 = (sbyte*)(y + 4);
            int isum = 0, isc = 0, m = 1;
            for (int k = 0; k < 2; k++, q3 += 32)
            {
                for (int shift = 0; shift < 8; shift += 2, m <<= 1)
                {
                    for (int half = 0; half < 2; half++)
                    {
                        int s = 0;
                        for (int l = 16 * half; l < 16 * half + 16; l++)
                        {
                            s += q8[l - 16 * half] * (((q3[l] >> shift) & 3) - ((hm[l] & m) != 0 ? 0 : 4));
                        }
                        isum += (sc[isc++] - 32) * s;
                        q8 += 16;
                    }
                }
            }
            sum += *(float*)y * H(x + 108) * isum;
        }
        return sum;
    }

    // ------------------------------------------------------------------ IQ4_NL / MXFP4 x Q8_0, IQ4_XS x Q8_K

    /// <summary>32 values of a 16-level table (in both lanes of <paramref name="table"/>) looked up by the nibbles at
    /// <paramref name="qs"/>, low nibbles first.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<sbyte> Lookup16(Vector256<sbyte> table, byte* qs) =>
        Avx2.Shuffle(table.AsByte(), Nibbles32(qs)).AsSByte();

    private static Vector256<sbyte> Table16(ReadOnlySpan<sbyte> values)
    {
        Vector128<sbyte> t = Vector128.Create(values);
        return Vector256.Create(t, t);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ4_NL(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return IQ4_NLScalar(x, y, nb);
        }
        Vector256<sbyte> table = Table16(Dequant.KValuesIq4Nl);
        Vector256<float> acc = default;
        for (int ib = 0; ib < nb; ib++, x += 18, y += 34)
        {
            Vector256<sbyte> q = Lookup16(table, x + 2);
            Vector256<int> s = MulSumI8(q, Vector256.Load((sbyte*)(y + 2)));
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * H(y)), Avx.ConvertToVector256Single(s), acc);
        }
        return HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ4_NLScalar(byte* x, byte* y, int nb)
    {
        ReadOnlySpan<sbyte> kv = Dequant.KValuesIq4Nl;
        float sum = 0;
        for (int ib = 0; ib < nb; ib++, x += 18, y += 34)
        {
            byte* qs = x + 2;
            sbyte* q8 = (sbyte*)(y + 2);
            int s = 0;
            for (int j = 0; j < 16; j++)
            {
                s += q8[j] * kv[qs[j] & 0xF] + q8[j + 16] * kv[qs[j] >> 4];
            }
            sum += H(x) * H(y) * s;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float MXFP4(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return MXFP4Scalar(x, y, nb);
        }
        Vector256<sbyte> table = Table16(Dequant.KValuesMxfp4);
        Vector256<float> acc = default;
        for (int ib = 0; ib < nb; ib++, x += 17, y += 34)
        {
            Vector256<sbyte> q = Lookup16(table, x + 1);
            Vector256<int> s = MulSumI8(q, Vector256.Load((sbyte*)(y + 2)));
            acc = Fma.MultiplyAdd(Vector256.Create(Dequant.E8M0Half(x[0]) * H(y)), Avx.ConvertToVector256Single(s), acc);
        }
        return HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float MXFP4Scalar(byte* x, byte* y, int nb)
    {
        ReadOnlySpan<sbyte> kv = Dequant.KValuesMxfp4;
        float sum = 0;
        for (int ib = 0; ib < nb; ib++, x += 17, y += 34)
        {
            byte* qs = x + 1;
            sbyte* q8 = (sbyte*)(y + 2);
            int s = 0;
            for (int j = 0; j < 16; j++)
            {
                s += q8[j] * kv[qs[j] & 0xF] + q8[j + 16] * kv[qs[j] >> 4];
            }
            sum += Dequant.E8M0Half(x[0]) * H(y) * s;
        }
        return sum;
    }

    /// <summary>The 6-bit scale of group <paramref name="ib"/> of an IQ4_XS block, minus 32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ScaleIq4Xs(byte* x, int ib) =>
        (((x[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) | (((*(ushort*)(x + 2) >> (2 * ib)) & 3) << 4)) - 32;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ4_XS(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return IQ4_XSScalar(x, y, nb);
        }
        Vector256<sbyte> table = Table16(Dequant.KValuesIq4Nl);
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 136, y += 292)
        {
            byte* qs = x + 8;
            sbyte* q8 = (sbyte*)(y + 4);
            Vector256<int> sumi = default;
            for (int ib = 0; ib < 8; ib++, qs += 16, q8 += 32)
            {
                Vector256<int> s = MulSumI8(Lookup16(table, qs), Vector256.Load(q8));
                sumi += Avx2.MultiplyLow(s, Vector256.Create(ScaleIq4Xs(x, ib)));
            }
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * *(float*)y), Avx.ConvertToVector256Single(sumi), acc);
        }
        return HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ4_XSScalar(byte* x, byte* y, int nb)
    {
        ReadOnlySpan<sbyte> kv = Dequant.KValuesIq4Nl;
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 136, y += 292)
        {
            byte* qs = x + 8;
            sbyte* q8 = (sbyte*)(y + 4);
            int sumi = 0;
            for (int ib = 0; ib < 8; ib++, qs += 16, q8 += 32)
            {
                int s = 0;
                for (int j = 0; j < 16; j++)
                {
                    s += q8[j] * kv[qs[j] & 0xF] + q8[j + 16] * kv[qs[j] >> 4];
                }
                sumi += ScaleIq4Xs(x, ib) * s;
            }
            sum += H(x) * *(float*)y * sumi;
        }
        return sum;
    }

    // ------------------------------------------------------------------ IQ2 x Q8_K

    /// <summary>32 IQ2 grid magnitudes (4 entries of 8) dotted with 32 activations signed by <paramref name="signs"/>
    /// (4 x 8 bytes of +-1): 16 int16 pair sums, entries 0-1 in the low lane, 2-3 in the high lane.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Grid32(ulong g0, ulong g1, ulong g2, ulong g3, ulong s0, ulong s1, ulong s2, ulong s3,
        sbyte* q8)
    {
        Vector256<byte> grid = Vector256.Create(g0, g1, g2, g3).AsByte();
        Vector256<sbyte> a = Avx2.Sign(Vector256.Load(q8), Vector256.Create(s0, s1, s2, s3).AsSByte());
        return Avx2.MultiplyAddAdjacent(grid, a);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ2_XXS(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return IQ2_XXSScalar(x, y, nb);
        }
        ref ulong grid = ref MemoryMarshal.GetReference(IqTables.Iq2XxsGrid);
        ulong[] signs = s_evenSigns;
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 66, y += 292)
        {
            byte* q2 = x + 2;
            sbyte* q8 = (sbyte*)(y + 4);
            Vector256<int> sumi = default;
            for (int ib = 0; ib < 8; ib++, q2 += 8, q8 += 32)
            {
                uint aux = *(uint*)(q2 + 4);
                Vector256<short> dot = Grid32(Unsafe.Add(ref grid, q2[0]), Unsafe.Add(ref grid, q2[1]),
                    Unsafe.Add(ref grid, q2[2]), Unsafe.Add(ref grid, q2[3]),
                    signs[aux & 127], signs[(aux >> 7) & 127], signs[(aux >> 14) & 127], signs[(aux >> 21) & 127], q8);
                sumi += Avx2.MultiplyAddAdjacent(dot, Vector256.Create((short)(2 * (aux >> 28) + 1)));
            }
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * *(float*)y), Avx.ConvertToVector256Single(sumi), acc);
        }
        return 0.125f * HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ2_XXSScalar(byte* x, byte* y, int nb)
    {
        ReadOnlySpan<ulong> grid = IqTables.Iq2XxsGrid;
        ReadOnlySpan<byte> ksigns = IqTables.KSigns;
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 66, y += 292)
        {
            byte* q2 = x + 2;
            sbyte* q8 = (sbyte*)(y + 4);
            int bsum = 0;
            for (int ib = 0; ib < 8; ib++, q2 += 8)
            {
                uint aux = *(uint*)(q2 + 4);
                int s = 0;
                for (int l = 0; l < 4; l++, q8 += 8)
                {
                    s += GridDot8(grid[q2[l]], ksigns[(int)((aux >> (7 * l)) & 127)], q8);
                }
                bsum += s * (int)(2 * (aux >> 28) + 1);
            }
            sum += H(x) * *(float*)y * bsum;
        }
        return 0.125f * sum;
    }

    /// <summary>Sum of 8 grid magnitudes times 8 activations, negated per bit of <paramref name="signs"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int GridDot8(ulong grid, int signs, sbyte* q8)
    {
        int s = 0;
        for (int j = 0; j < 8; j++)
        {
            int v = (byte)(grid >> (8 * j)) * q8[j];
            s += (signs & (1 << j)) != 0 ? -v : v;
        }
        return s;
    }

    /// <summary>The two 4-bit scales of group <paramref name="ib"/> of an IQ2_XS / IQ2_S block as 2s + 1, the first for
    /// its low 16 elements (low lane), the second for the high 16.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Scales2(int sc) =>
        Vector256.Create(Vector128.Create((short)(2 * (sc & 0xF) + 1)), Vector128.Create((short)(2 * (sc >> 4) + 1)));

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ2_XS(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return IQ2_XSScalar(x, y, nb);
        }
        ref ulong grid = ref MemoryMarshal.GetReference(IqTables.Iq2XsGrid);
        ulong[] signs = s_evenSigns;
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 74, y += 292)
        {
            ushort* q2 = (ushort*)(x + 2);
            byte* scales = x + 66;
            sbyte* q8 = (sbyte*)(y + 4);
            Vector256<int> sumi = default;
            for (int ib = 0; ib < 8; ib++, q2 += 4, q8 += 32)
            {
                Vector256<short> dot = Grid32(Unsafe.Add(ref grid, q2[0] & 511), Unsafe.Add(ref grid, q2[1] & 511),
                    Unsafe.Add(ref grid, q2[2] & 511), Unsafe.Add(ref grid, q2[3] & 511),
                    signs[q2[0] >> 9], signs[q2[1] >> 9], signs[q2[2] >> 9], signs[q2[3] >> 9], q8);
                sumi += Avx2.MultiplyAddAdjacent(dot, Scales2(scales[ib]));
            }
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * *(float*)y), Avx.ConvertToVector256Single(sumi), acc);
        }
        return 0.125f * HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ2_XSScalar(byte* x, byte* y, int nb)
    {
        ReadOnlySpan<ulong> grid = IqTables.Iq2XsGrid;
        ReadOnlySpan<byte> ksigns = IqTables.KSigns;
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 74, y += 292)
        {
            ushort* q2 = (ushort*)(x + 2);
            byte* scales = x + 66;
            sbyte* q8 = (sbyte*)(y + 4);
            int bsum = 0;
            for (int ib = 0; ib < 8; ib++, q2 += 4)
            {
                int s1 = 0, s2 = 0;
                for (int l = 0; l < 4; l++, q8 += 8)
                {
                    int v = GridDot8(grid[q2[l] & 511], ksigns[q2[l] >> 9], q8);
                    if (l < 2)
                    {
                        s1 += v;
                    }
                    else
                    {
                        s2 += v;
                    }
                }
                bsum += s1 * (2 * (scales[ib] & 0xF) + 1) + s2 * (2 * (scales[ib] >> 4) + 1);
            }
            sum += H(x) * *(float*)y * bsum;
        }
        return 0.125f * sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ2_S(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return IQ2_SScalar(x, y, nb);
        }
        ref ulong grid = ref MemoryMarshal.GetReference(IqTables.Iq2SGrid);
        ulong[] signs = s_signs8;
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 82, y += 292)
        {
            byte* qs = x + 2;
            byte* sg = x + 34;
            byte* qh = x + 66;
            byte* scales = x + 74;
            sbyte* q8 = (sbyte*)(y + 4);
            Vector256<int> sumi = default;
            for (int ib = 0; ib < 8; ib++, qs += 4, sg += 4, q8 += 32)
            {
                int h = qh[ib];
                Vector256<short> dot = Grid32(Unsafe.Add(ref grid, qs[0] | ((h << 8) & 0x300)),
                    Unsafe.Add(ref grid, qs[1] | ((h << 6) & 0x300)), Unsafe.Add(ref grid, qs[2] | ((h << 4) & 0x300)),
                    Unsafe.Add(ref grid, qs[3] | ((h << 2) & 0x300)),
                    signs[sg[0]], signs[sg[1]], signs[sg[2]], signs[sg[3]], q8);
                sumi += Avx2.MultiplyAddAdjacent(dot, Scales2(scales[ib]));
            }
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * *(float*)y), Avx.ConvertToVector256Single(sumi), acc);
        }
        return 0.125f * HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ2_SScalar(byte* x, byte* y, int nb)
    {
        ReadOnlySpan<ulong> grid = IqTables.Iq2SGrid;
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 82, y += 292)
        {
            byte* qs = x + 2;
            byte* sg = x + 34;
            byte* qh = x + 66;
            byte* scales = x + 74;
            sbyte* q8 = (sbyte*)(y + 4);
            int bsum = 0;
            for (int ib = 0; ib < 8; ib++, qs += 4, sg += 4)
            {
                int s1 = 0, s2 = 0;
                for (int l = 0; l < 4; l++, q8 += 8)
                {
                    int v = GridDot8(grid[qs[l] | ((qh[ib] << (8 - 2 * l)) & 0x300)], sg[l], q8);
                    if (l < 2)
                    {
                        s1 += v;
                    }
                    else
                    {
                        s2 += v;
                    }
                }
                bsum += s1 * (2 * (scales[ib] & 0xF) + 1) + s2 * (2 * (scales[ib] >> 4) + 1);
            }
            sum += H(x) * *(float*)y * bsum;
        }
        return 0.125f * sum;
    }

    // ------------------------------------------------------------------ IQ3 x Q8_K

    /// <summary>32 IQ3 grid magnitudes (8 entries of 4) dotted with 32 activations signed by 4 x 8 bytes of +-1,
    /// summed into 8 int32 lanes and scaled by <paramref name="ls"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Grid3x32(Vector256<uint> grid, ulong s0, ulong s1, ulong s2, ulong s3, sbyte* q8, int ls)
    {
        Vector256<sbyte> a = Avx2.Sign(Vector256.Load(q8), Vector256.Create(s0, s1, s2, s3).AsSByte());
        Vector256<short> dot = Avx2.MultiplyAddAdjacent(grid.AsByte(), a);
        return Avx2.MultiplyAddAdjacent(dot, Vector256.Create((short)ls));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ3_XXS(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return IQ3_XXSScalar(x, y, nb);
        }
        ref uint grid = ref MemoryMarshal.GetReference(IqTables.Iq3XxsGrid);
        ulong[] signs = s_evenSigns;
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 98, y += 292)
        {
            byte* qs = x + 2;
            uint* ss = (uint*)(x + 66);
            sbyte* q8 = (sbyte*)(y + 4);
            Vector256<int> sumi = default;
            for (int ib = 0; ib < 8; ib++, qs += 8, q8 += 32)
            {
                uint aux = ss[ib];
                Vector256<uint> g = Vector256.Create(Unsafe.Add(ref grid, qs[0]), Unsafe.Add(ref grid, qs[1]),
                    Unsafe.Add(ref grid, qs[2]), Unsafe.Add(ref grid, qs[3]), Unsafe.Add(ref grid, qs[4]),
                    Unsafe.Add(ref grid, qs[5]), Unsafe.Add(ref grid, qs[6]), Unsafe.Add(ref grid, qs[7]));
                sumi += Grid3x32(g, signs[aux & 127], signs[(aux >> 7) & 127], signs[(aux >> 14) & 127],
                    signs[(aux >> 21) & 127], q8, (int)(2 * (aux >> 28) + 1));
            }
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * *(float*)y), Avx.ConvertToVector256Single(sumi), acc);
        }
        return 0.25f * HSum(acc);
    }

    /// <summary>Sum of two IQ3 grid entries (8 magnitudes) times 8 activations, negated per bit of <paramref name="signs"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int GridDot4x2(uint g1, uint g2, int signs, sbyte* q8) =>
        GridDot8(g1 | (ulong)g2 << 32, signs, q8);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ3_XXSScalar(byte* x, byte* y, int nb)
    {
        ReadOnlySpan<uint> grid = IqTables.Iq3XxsGrid;
        ReadOnlySpan<byte> ksigns = IqTables.KSigns;
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 98, y += 292)
        {
            byte* qs = x + 2;
            uint* ss = (uint*)(x + 66);
            sbyte* q8 = (sbyte*)(y + 4);
            int bsum = 0;
            for (int ib = 0; ib < 8; ib++, qs += 8)
            {
                uint aux = ss[ib];
                int s = 0;
                for (int l = 0; l < 4; l++, q8 += 8)
                {
                    s += GridDot4x2(grid[qs[2 * l]], grid[qs[2 * l + 1]], ksigns[(int)((aux >> (7 * l)) & 127)], q8);
                }
                bsum += s * (int)(2 * (aux >> 28) + 1);
            }
            sum += H(x) * *(float*)y * bsum;
        }
        return 0.25f * sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ3_S(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return IQ3_SScalar(x, y, nb);
        }
        ref uint grid = ref MemoryMarshal.GetReference(IqTables.Iq3SGrid);
        ulong[] signs = s_signs8;
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 110, y += 292)
        {
            byte* qs = x + 2;
            byte* qh = x + 66;
            byte* sg = x + 74;
            byte* scales = x + 106;
            sbyte* q8 = (sbyte*)(y + 4);
            Vector256<int> sumi = default;
            for (int ib = 0; ib < 8; ib++, qs += 8, sg += 4, q8 += 32)
            {
                int h = qh[ib];
                Vector256<uint> g = Vector256.Create(
                    Unsafe.Add(ref grid, qs[0] | ((h << 8) & 256)), Unsafe.Add(ref grid, qs[1] | ((h << 7) & 256)),
                    Unsafe.Add(ref grid, qs[2] | ((h << 6) & 256)), Unsafe.Add(ref grid, qs[3] | ((h << 5) & 256)),
                    Unsafe.Add(ref grid, qs[4] | ((h << 4) & 256)), Unsafe.Add(ref grid, qs[5] | ((h << 3) & 256)),
                    Unsafe.Add(ref grid, qs[6] | ((h << 2) & 256)), Unsafe.Add(ref grid, qs[7] | ((h << 1) & 256)));
                int sc = scales[ib / 2];
                int ls = 2 * ((ib & 1) == 0 ? sc & 0xF : sc >> 4) + 1;
                sumi += Grid3x32(g, signs[sg[0]], signs[sg[1]], signs[sg[2]], signs[sg[3]], q8, ls);
            }
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * *(float*)y), Avx.ConvertToVector256Single(sumi), acc);
        }
        return HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float IQ3_SScalar(byte* x, byte* y, int nb)
    {
        ReadOnlySpan<uint> grid = IqTables.Iq3SGrid;
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 110, y += 292)
        {
            byte* qs = x + 2;
            byte* qh = x + 66;
            byte* sg = x + 74;
            byte* scales = x + 106;
            sbyte* q8 = (sbyte*)(y + 4);
            int bsum = 0;
            for (int ib = 0; ib < 8; ib++, qs += 8, sg += 4)
            {
                int h = qh[ib];
                int s = 0;
                for (int l = 0; l < 4; l++, q8 += 8)
                {
                    s += GridDot4x2(grid[qs[2 * l] | ((h << (8 - 2 * l)) & 256)], grid[qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256)],
                        sg[l], q8);
                }
                int sc = scales[ib / 2];
                bsum += s * (2 * ((ib & 1) == 0 ? sc & 0xF : sc >> 4) + 1);
            }
            sum += H(x) * *(float*)y * bsum;
        }
        return sum;
    }
}
