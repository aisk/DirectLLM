using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DirectLLM.Gguf;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>One weight row against four activation rows at once (prefill). The weight blocks are unpacked once and
/// reused for all four tokens, which roughly halves the instruction count per product compared with four
/// <see cref="VecDot.Dot"/> calls. Integer math and the order of the float sums are those of the single-row
/// kernels, so the results are the same bit for bit: which rows of a batch share a call does not matter.</summary>
internal static unsafe class VecDotX4
{
    public static bool Supports(GgmlType type) => VecDot.UseAvx2 && type is GgmlType.Q8_0 or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K
        or GgmlType.Q4_0 or GgmlType.Q5_0;

    /// <summary>out[k] = dot(w, a + k * stride) for k in 0..3.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Dot(GgmlType type, byte* w, byte* a, long stride, int n, float* output) =>
        Dot(type, w, a, a + stride, a + 2 * stride, a + 3 * stride, n, output);

    /// <summary>out[k] = dot(w, ak): four activation rows anywhere (an expert's tokens are scattered over the
    /// batch).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Dot(GgmlType type, byte* w, byte* a0, byte* a1, byte* a2, byte* a3, int n, float* output)
    {
        switch (type)
        {
            case GgmlType.Q8_0: Q8_0(w, a0, a1, a2, a3, n / 32, output); break;
            case GgmlType.Q4_K: Q4_K(w, a0, a1, a2, a3, n / 256, output); break;
            case GgmlType.Q5_K: Q5_K(w, a0, a1, a2, a3, n / 256, output); break;
            case GgmlType.Q4_0: Q4_0(w, a0, a1, a2, a3, n / 32, output); break;
            case GgmlType.Q5_0: Q5_0(w, a0, a1, a2, a3, n / 32, output); break;
            case GgmlType.Q6_K: Q6_K(w, a0, a1, a2, a3, n / 256, output); break;
            default: throw new NotSupportedException(type.ToString());
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float H(byte* p) => Fp16.ToFloat(*(ushort*)p);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HSum(Vector128<float> r)
    {
        r += Sse.MoveHighToLow(r, r);
        r = Sse.AddScalar(r, Sse3.MoveHighAndDuplicate(r));
        return r.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> SignedDot(Vector256<byte> ax, Vector256<sbyte> qx, sbyte* y)
    {
        Vector256<sbyte> sy = Avx2.Sign(Vector256.Load(y), qx);
        Vector256<short> dot = Avx2.MultiplyAddAdjacent(ax, sy);
        return Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(dot, Vector256<short>.One));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q8_0(byte* x, byte* y0, byte* y1, byte* y2, byte* y3, int nb, float* output)
    {
        Vector256<float> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
        for (int ib = 0; ib < nb; ib++, x += 34, y0 += 34, y1 += 34, y2 += 34, y3 += 34)
        {
            float dx = H(x);
            Vector256<sbyte> qx = Vector256.Load((sbyte*)(x + 2));
            Vector256<byte> ax = Avx2.Sign(qx, qx).AsByte();
            acc0 = Fma.MultiplyAdd(Vector256.Create(dx * H(y0)), SignedDot(ax, qx, (sbyte*)(y0 + 2)), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(dx * H(y1)), SignedDot(ax, qx, (sbyte*)(y1 + 2)), acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(dx * H(y2)), SignedDot(ax, qx, (sbyte*)(y2 + 2)), acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(dx * H(y3)), SignedDot(ax, qx, (sbyte*)(y3 + 2)), acc3);
        }
        output[0] = VecDot.HSum(acc0);
        output[1] = VecDot.HSum(acc1);
        output[2] = VecDot.HSum(acc2);
        output[3] = VecDot.HSum(acc3);
    }

    /// <summary>Signed int8 weights (32 per block, fp16 scale) against four Q8_0 rows; the weights' sign is applied once.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Signed32(Vector256<sbyte> qx, float dx, byte* y0, byte* y1, byte* y2, byte* y3,
        ref Vector256<float> acc0, ref Vector256<float> acc1, ref Vector256<float> acc2, ref Vector256<float> acc3)
    {
        Vector256<byte> ax = Avx2.Sign(qx, qx).AsByte();
        acc0 = Fma.MultiplyAdd(Vector256.Create(dx * H(y0)), SignedDot(ax, qx, (sbyte*)(y0 + 2)), acc0);
        acc1 = Fma.MultiplyAdd(Vector256.Create(dx * H(y1)), SignedDot(ax, qx, (sbyte*)(y1 + 2)), acc1);
        acc2 = Fma.MultiplyAdd(Vector256.Create(dx * H(y2)), SignedDot(ax, qx, (sbyte*)(y2 + 2)), acc2);
        acc3 = Fma.MultiplyAdd(Vector256.Create(dx * H(y3)), SignedDot(ax, qx, (sbyte*)(y3 + 2)), acc3);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q4_0(byte* x, byte* y0, byte* y1, byte* y2, byte* y3, int nb, float* output)
    {
        Vector256<sbyte> off = Vector256.Create((sbyte)8);
        Vector256<float> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
        for (int ib = 0; ib < nb; ib++, x += 18, y0 += 34, y1 += 34, y2 += 34, y3 += 34)
        {
            Vector256<sbyte> qx = VecDot.Nibbles32(x + 2).AsSByte() - off;
            Signed32(qx, H(x), y0, y1, y2, y3, ref acc0, ref acc1, ref acc2, ref acc3);
        }
        output[0] = VecDot.HSum(acc0);
        output[1] = VecDot.HSum(acc1);
        output[2] = VecDot.HSum(acc2);
        output[3] = VecDot.HSum(acc3);
    }

    /// <summary>Whether <see cref="DotSharedPrefix"/> takes <paramref name="type"/>.</summary>
    public static bool SupportsSharedPrefix(GgmlType type) => VecDot.UseAvx2 && type is GgmlType.Q8_0 or GgmlType.Q4_0;

    /// <summary><see cref="Dot"/> of four activation rows whose first <paramref name="nShared"/> values (a multiple of
    /// 32) are the same row <paramref name="shared"/>, the rest at <paramref name="a"/> + k * stride: the shared blocks
    /// are summed once and the four sums continue from there, which is the same arithmetic, so the same result bit for
    /// bit, as <see cref="Dot"/> over the four concatenated rows.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DotSharedPrefix(GgmlType type, byte* w, byte* shared, int nShared, byte* a, long stride, int n,
        float* output)
    {
        int nbShared = nShared / 32, nb = (n - nShared) / 32;
        Vector256<float> acc = default;
        byte* y0 = a, y1 = a + stride, y2 = a + 2 * stride, y3 = a + 3 * stride;
        if (type == GgmlType.Q4_0)
        {
            Vector256<sbyte> off = Vector256.Create((sbyte)8);
            for (int ib = 0; ib < nbShared; ib++, w += 18, shared += 34)
            {
                Vector256<sbyte> qx = VecDot.Nibbles32(w + 2).AsSByte() - off;
                Vector256<byte> ax = Avx2.Sign(qx, qx).AsByte();
                acc = Fma.MultiplyAdd(Vector256.Create(H(w) * H(shared)), SignedDot(ax, qx, (sbyte*)(shared + 2)), acc);
            }
            Vector256<float> acc0 = acc, acc1 = acc, acc2 = acc, acc3 = acc;
            for (int ib = 0; ib < nb; ib++, w += 18, y0 += 34, y1 += 34, y2 += 34, y3 += 34)
            {
                Vector256<sbyte> qx = VecDot.Nibbles32(w + 2).AsSByte() - off;
                Signed32(qx, H(w), y0, y1, y2, y3, ref acc0, ref acc1, ref acc2, ref acc3);
            }
            output[0] = VecDot.HSum(acc0);
            output[1] = VecDot.HSum(acc1);
            output[2] = VecDot.HSum(acc2);
            output[3] = VecDot.HSum(acc3);
        }
        else if (type == GgmlType.Q8_0)
        {
            for (int ib = 0; ib < nbShared; ib++, w += 34, shared += 34)
            {
                Vector256<sbyte> qx = Vector256.Load((sbyte*)(w + 2));
                Vector256<byte> ax = Avx2.Sign(qx, qx).AsByte();
                acc = Fma.MultiplyAdd(Vector256.Create(H(w) * H(shared)), SignedDot(ax, qx, (sbyte*)(shared + 2)), acc);
            }
            Vector256<float> acc0 = acc, acc1 = acc, acc2 = acc, acc3 = acc;
            for (int ib = 0; ib < nb; ib++, w += 34, y0 += 34, y1 += 34, y2 += 34, y3 += 34)
            {
                Signed32(Vector256.Load((sbyte*)(w + 2)), H(w), y0, y1, y2, y3, ref acc0, ref acc1, ref acc2, ref acc3);
            }
            output[0] = VecDot.HSum(acc0);
            output[1] = VecDot.HSum(acc1);
            output[2] = VecDot.HSum(acc2);
            output[3] = VecDot.HSum(acc3);
        }
        else
        {
            throw new NotSupportedException(type.ToString());
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q5_0(byte* x, byte* y0, byte* y1, byte* y2, byte* y3, int nb, float* output)
    {
        Vector256<byte> mF0 = Vector256.Create((byte)0xF0);
        Vector256<float> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
        for (int ib = 0; ib < nb; ib++, x += 22, y0 += 34, y1 += 34, y2 += 34, y3 += 34)
        {
            Vector256<sbyte> qx = (VecDot.Nibbles32(x + 6) | Avx2.AndNot(VecDot.Bits32(x + 2), mF0)).AsSByte();
            Signed32(qx, H(x), y0, y1, y2, y3, ref acc0, ref acc1, ref acc2, ref acc3);
        }
        output[0] = VecDot.HSum(acc0);
        output[1] = VecDot.HSum(acc1);
        output[2] = VecDot.HSum(acc2);
        output[3] = VecDot.HSum(acc3);
    }

    private const uint KMask1 = 0x3f3f3f3f, KMask2 = 0x0f0f0f0f, KMask3 = 0x03030303;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> MinsProd(Vector128<short> mins, byte* y)
    {
        Vector256<short> q8sums = Vector256.Load((short*)(y + 260));
        Vector128<short> q8s = Ssse3.HorizontalAdd(q8sums.GetLower(), q8sums.GetUpper());
        return Sse2.MultiplyAddAdjacent(mins, q8s);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> MinsF(Vector128<short> mins, byte* y) =>
        Vector256.Create(Sse2.ConvertToVector128Single(MinsProd(mins, y)), Vector128<float>.Zero);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Q4Part(Vector256<byte> q4l, Vector256<byte> q4h, Vector256<short> scaleL, Vector256<short> scaleH, sbyte* q8)
    {
        Vector256<short> p16l = Avx2.MultiplyAddAdjacent(q4l, Vector256.Load(q8));
        Vector256<short> p16h = Avx2.MultiplyAddAdjacent(q4h, Vector256.Load(q8 + 32));
        return Avx2.MultiplyAddAdjacent(scaleL, p16l) + Avx2.MultiplyAddAdjacent(scaleH, p16h);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q4_K(byte* x, byte* y0, byte* y1, byte* y2, byte* y3, int nb, float* output)
    {
        Vector256<byte> m4 = Vector256.Create((byte)0xF);
        Vector256<float> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
        for (int i = 0; i < nb; i++, x += 144, y0 += 292, y1 += 292, y2 += 292, y3 += 292)
        {
            float dw = H(x);
            float dminw = H(x + 2);
            uint* s = (uint*)(x + 4);
            uint u0 = s[0], u1 = s[1], u2 = s[2];
            Vector128<uint> utmp = Vector128.Create(u0 & KMask1, (u2 & KMask2) | (((u0 >> 6) & KMask3) << 4),
                u1 & KMask1, ((u2 >> 4) & KMask2) | (((u1 >> 6) & KMask3) << 4));
            Vector256<short> minsAndScales = Avx2.ConvertToVector256Int16(utmp.AsByte());
            Vector128<short> mins = minsAndScales.GetUpper();
            Vector128<short> sc = minsAndScales.GetLower();

            float yd0 = *(float*)y0, yd1 = *(float*)y1, yd2 = *(float*)y2, yd3 = *(float*)y3;
            // Mins term folded into the lower half of each accumulator, as VecDot does.
            acc0 = Fma.MultiplyAdd(Vector256.Create(-yd0 * dminw), MinsF(mins, y0), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(-yd1 * dminw), MinsF(mins, y1), acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(-yd2 * dminw), MinsF(mins, y2), acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(-yd3 * dminw), MinsF(mins, y3), acc3);

            byte* q4 = x + 16;
            sbyte* q80 = (sbyte*)(y0 + 4), q81 = (sbyte*)(y1 + 4), q82 = (sbyte*)(y2 + 4), q83 = (sbyte*)(y3 + 4);
            Vector256<int> s0 = default, s1 = default, s2 = default, s3 = default;
            for (int j = 0; j < 4; j++)
            {
                Vector256<short> scaleL = Vector256.Create(sc.GetElement(2 * j));
                Vector256<short> scaleH = Vector256.Create(sc.GetElement(2 * j + 1));
                Vector256<byte> q4bits = Vector256.Load(q4 + 32 * j);
                Vector256<byte> q4l = q4bits & m4;
                Vector256<byte> q4h = Avx2.ShiftRightLogical(q4bits.AsUInt16(), 4).AsByte() & m4;
                int off = 64 * j;
                s0 += Q4Part(q4l, q4h, scaleL, scaleH, q80 + off);
                s1 += Q4Part(q4l, q4h, scaleL, scaleH, q81 + off);
                s2 += Q4Part(q4l, q4h, scaleL, scaleH, q82 + off);
                s3 += Q4Part(q4l, q4h, scaleL, scaleH, q83 + off);
            }
            acc0 = Fma.MultiplyAdd(Vector256.Create(yd0 * dw), Avx.ConvertToVector256Single(s0), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(yd1 * dw), Avx.ConvertToVector256Single(s1), acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(yd2 * dw), Avx.ConvertToVector256Single(s2), acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(yd3 * dw), Avx.ConvertToVector256Single(s3), acc3);
        }
        output[0] = VecDot.HSum(acc0);
        output[1] = VecDot.HSum(acc1);
        output[2] = VecDot.HSum(acc2);
        output[3] = VecDot.HSum(acc3);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q5_K(byte* x, byte* y0, byte* y1, byte* y2, byte* y3, int nb, float* output)
    {
        Vector256<byte> m4 = Vector256.Create((byte)0xF);
        Vector256<float> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
        for (int i = 0; i < nb; i++, x += 176, y0 += 292, y1 += 292, y2 += 292, y3 += 292)
        {
            float dw = H(x);
            float dminw = H(x + 2);
            uint* s = (uint*)(x + 4);
            uint u0 = s[0], u1 = s[1], u2 = s[2];
            Vector128<uint> utmp = Vector128.Create(u0 & KMask1, (u2 & KMask2) | (((u0 >> 6) & KMask3) << 4),
                u1 & KMask1, ((u2 >> 4) & KMask2) | (((u1 >> 6) & KMask3) << 4));
            Vector256<short> minsAndScales = Avx2.ConvertToVector256Int16(utmp.AsByte());
            Vector128<short> mins = minsAndScales.GetUpper();
            Vector128<short> sc = minsAndScales.GetLower();

            float yd0 = *(float*)y0, yd1 = *(float*)y1, yd2 = *(float*)y2, yd3 = *(float*)y3;
            acc0 = Fma.MultiplyAdd(Vector256.Create(-yd0 * dminw), MinsF(mins, y0), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(-yd1 * dminw), MinsF(mins, y1), acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(-yd2 * dminw), MinsF(mins, y2), acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(-yd3 * dminw), MinsF(mins, y3), acc3);

            Vector256<ushort> hbits = Vector256.Load((ushort*)(x + 16));
            byte* q5 = x + 48;
            sbyte* q80 = (sbyte*)(y0 + 4), q81 = (sbyte*)(y1 + 4), q82 = (sbyte*)(y2 + 4), q83 = (sbyte*)(y3 + 4);
            Vector256<int> s0 = default, s1 = default, s2 = default, s3 = default;
            for (int j = 0; j < 4; j++)
            {
                Vector256<short> scaleL = Vector256.Create(sc.GetElement(2 * j));
                Vector256<short> scaleH = Vector256.Create(sc.GetElement(2 * j + 1));
                // Bits 2j and 2j+1 of qh moved to bit 4 (see VecDot.Q5_K): shift right by 2j, then left by 4 / 3.
                Vector256<ushort> hs = Avx2.ShiftRightLogical(hbits, Vector128.CreateScalar((ushort)(2 * j)));
                VecDot.Q5Values(Vector256.Load(q5 + 32 * j), Avx2.ShiftLeftLogical(hs, 4), Avx2.ShiftLeftLogical(hs, 3), m4,
                    out Vector256<byte> q5l, out Vector256<byte> q5h);
                int off = 64 * j;
                s0 += Q4Part(q5l, q5h, scaleL, scaleH, q80 + off);
                s1 += Q4Part(q5l, q5h, scaleL, scaleH, q81 + off);
                s2 += Q4Part(q5l, q5h, scaleL, scaleH, q82 + off);
                s3 += Q4Part(q5l, q5h, scaleL, scaleH, q83 + off);
            }
            acc0 = Fma.MultiplyAdd(Vector256.Create(yd0 * dw), Avx.ConvertToVector256Single(s0), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(yd1 * dw), Avx.ConvertToVector256Single(s1), acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(yd2 * dw), Avx.ConvertToVector256Single(s2), acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(yd3 * dw), Avx.ConvertToVector256Single(s3), acc3);
        }
        output[0] = VecDot.HSum(acc0);
        output[1] = VecDot.HSum(acc1);
        output[2] = VecDot.HSum(acc2);
        output[3] = VecDot.HSum(acc3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Scale6(sbyte* sc, int k) =>
        Vector256.Create(Vector128.Create((short)sc[k]), Vector128.Create((short)sc[k + 1]));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Q6Part(Vector256<byte> q40, Vector256<byte> q41, Vector256<byte> q42, Vector256<byte> q43,
        Vector256<short> sc0, Vector256<short> sc1, Vector256<short> sc2, Vector256<short> sc3, sbyte* q8)
    {
        Vector256<int> r0 = Avx2.MultiplyAddAdjacent(sc0, Avx2.MultiplyAddAdjacent(q40, Vector256.Load(q8)));
        Vector256<int> r1 = Avx2.MultiplyAddAdjacent(sc1, Avx2.MultiplyAddAdjacent(q41, Vector256.Load(q8 + 32)));
        Vector256<int> r2 = Avx2.MultiplyAddAdjacent(sc2, Avx2.MultiplyAddAdjacent(q42, Vector256.Load(q8 + 64)));
        Vector256<int> r3 = Avx2.MultiplyAddAdjacent(sc3, Avx2.MultiplyAddAdjacent(q43, Vector256.Load(q8 + 96)));
        return (r0 + r1) + (r2 + r3);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Q6Sub(Vector256<short> scales16, byte* y) =>
        Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(Vector256.Load((short*)(y + 260)), scales16), 5);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Q6_K(byte* x, byte* y0, byte* y1, byte* y2, byte* y3, int nb, float* output)
    {
        Vector256<byte> m3 = Vector256.Create((byte)3), m15 = Vector256.Create((byte)15);
        Vector256<byte> m12 = Vector256.Create((byte)12), m48 = Vector256.Create((byte)48), m192 = Vector256.Create((byte)192);
        Vector256<float> acc0 = default, acc1 = default, acc2 = default, acc3 = default;
        for (int i = 0; i < nb; i++, x += 210, y0 += 292, y1 += 292, y2 += 292, y3 += 292)
        {
            float dw = H(x + 208);
            byte* q4 = x;
            byte* qh = x + 128;
            sbyte* scp = (sbyte*)(x + 192);
            Vector256<short> scales16 = Avx2.ConvertToVector256Int16(Vector128.Load(scp));
            Vector256<int> s0 = -Q6Sub(scales16, y0), s1 = -Q6Sub(scales16, y1), s2 = -Q6Sub(scales16, y2), s3 = -Q6Sub(scales16, y3);
            for (int j = 0; j < 2; j++)
            {
                Vector256<byte> q4bits1 = Vector256.Load(q4 + 64 * j);
                Vector256<byte> q4bits2 = Vector256.Load(q4 + 64 * j + 32);
                Vector256<byte> q4bitsH = Vector256.Load(qh + 32 * j);
                Vector256<byte> q40 = (q4bits1 & m15) | Avx2.ShiftLeftLogical((q4bitsH & m3).AsUInt16(), 4).AsByte();
                Vector256<byte> q41 = (q4bits2 & m15) | Avx2.ShiftLeftLogical((q4bitsH & m12).AsUInt16(), 2).AsByte();
                Vector256<byte> q42 = (Avx2.ShiftRightLogical(q4bits1.AsUInt16(), 4).AsByte() & m15) | (q4bitsH & m48);
                Vector256<byte> q43 = (Avx2.ShiftRightLogical(q4bits2.AsUInt16(), 4).AsByte() & m15)
                    | Avx2.ShiftRightLogical((q4bitsH & m192).AsUInt16(), 2).AsByte();
                int is0 = j * 8;
                Vector256<short> sc0 = Scale6(scp, is0), sc1 = Scale6(scp, is0 + 2), sc2 = Scale6(scp, is0 + 4), sc3 = Scale6(scp, is0 + 6);
                int off = 4 + 128 * j;
                s0 += Q6Part(q40, q41, q42, q43, sc0, sc1, sc2, sc3, (sbyte*)(y0 + off));
                s1 += Q6Part(q40, q41, q42, q43, sc0, sc1, sc2, sc3, (sbyte*)(y1 + off));
                s2 += Q6Part(q40, q41, q42, q43, sc0, sc1, sc2, sc3, (sbyte*)(y2 + off));
                s3 += Q6Part(q40, q41, q42, q43, sc0, sc1, sc2, sc3, (sbyte*)(y3 + off));
            }
            acc0 = Fma.MultiplyAdd(Vector256.Create(*(float*)y0 * dw), Avx.ConvertToVector256Single(s0), acc0);
            acc1 = Fma.MultiplyAdd(Vector256.Create(*(float*)y1 * dw), Avx.ConvertToVector256Single(s1), acc1);
            acc2 = Fma.MultiplyAdd(Vector256.Create(*(float*)y2 * dw), Avx.ConvertToVector256Single(s2), acc2);
            acc3 = Fma.MultiplyAdd(Vector256.Create(*(float*)y3 * dw), Avx.ConvertToVector256Single(s3), acc3);
        }
        output[0] = VecDot.HSum(acc0);
        output[1] = VecDot.HSum(acc1);
        output[2] = VecDot.HSum(acc2);
        output[3] = VecDot.HSum(acc3);
    }
}
