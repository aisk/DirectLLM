using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DirectLLM.Gguf;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>Dot products of one weight row with one (quantized) activation row.
/// AVX2 paths port ggml-cpu/arch/x86/quants.c; every type keeps a scalar fallback.
/// <c>nb</c> counts weight blocks.</summary>
internal static unsafe partial class VecDot
{
    public static bool UseAvx2 { get; set; } = Avx2.IsSupported && Fma.IsSupported;

    /// <summary>True when the weight type has a direct (non-dequantizing) dot product.</summary>
    public static bool HasDirect(GgmlType t) => t is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 or GgmlType.Q8_0
        or GgmlType.Q4_0 or GgmlType.Q4_1 or GgmlType.Q5_0 or GgmlType.Q5_1 or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K
        or GgmlType.Q2_K or GgmlType.Q3_K or GgmlType.IQ4_NL or GgmlType.IQ4_XS or GgmlType.IQ3_XXS or GgmlType.IQ3_S
        or GgmlType.IQ2_XXS or GgmlType.IQ2_XS or GgmlType.IQ2_S or GgmlType.MXFP4;

    /// <summary>Dot of a weight row (n elements of <paramref name="type"/>) with an activation row in
    /// <see cref="ActivationQuant.VecDotType"/> format.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Dot(GgmlType type, byte* w, byte* a, int n)
    {
        switch (type)
        {
            case GgmlType.Q8_0: return Q8_0(w, a, n / 32);
            case GgmlType.Q4_K: return Q4_K(w, a, n / 256);
            case GgmlType.Q6_K: return Q6_K(w, a, n / 256);
            case GgmlType.Q5_K: return Q5_K(w, a, n / 256);
            case GgmlType.Q4_0: return Q4_0(w, a, n / 32);
            case GgmlType.Q4_1: return Q4_1(w, a, n / 32);
            case GgmlType.Q5_0: return Q5_0(w, a, n / 32);
            case GgmlType.Q5_1: return Q5_1(w, a, n / 32);
            case GgmlType.Q2_K: return Q2_K(w, a, n / 256);
            case GgmlType.Q3_K: return Q3_K(w, a, n / 256);
            case GgmlType.IQ4_NL: return IQ4_NL(w, a, n / 32);
            case GgmlType.IQ4_XS: return IQ4_XS(w, a, n / 256);
            case GgmlType.IQ3_XXS: return IQ3_XXS(w, a, n / 256);
            case GgmlType.IQ3_S: return IQ3_S(w, a, n / 256);
            case GgmlType.IQ2_XXS: return IQ2_XXS(w, a, n / 256);
            case GgmlType.IQ2_XS: return IQ2_XS(w, a, n / 256);
            case GgmlType.IQ2_S: return IQ2_S(w, a, n / 256);
            case GgmlType.MXFP4: return MXFP4(w, a, n / 32);
            case GgmlType.F32: return F32((float*)w, (float*)a, n);
            case GgmlType.F16: return F16((ushort*)w, (float*)a, n);
            case GgmlType.BF16: return BF16((ushort*)w, (float*)a, n);
            default: throw new NotSupportedException($"No dot product for {type}");
        }
    }

    /// <summary><see cref="Dot"/> through the scalar kernels (the reference for the SIMD ones).</summary>
    public static float DotScalar(GgmlType type, byte* w, byte* a, int n) => type switch
    {
        GgmlType.Q8_0 => Q8_0Scalar(w, a, n / 32),
        GgmlType.Q4_0 => Q4_0Scalar(w, a, n / 32),
        GgmlType.Q4_1 => Q4_1Scalar(w, a, n / 32),
        GgmlType.Q5_0 => Q5_0Scalar(w, a, n / 32),
        GgmlType.Q5_1 => Q5_1Scalar(w, a, n / 32),
        GgmlType.Q2_K => Q2_KScalar(w, a, n / 256),
        GgmlType.Q3_K => Q3_KScalar(w, a, n / 256),
        GgmlType.Q4_K => Q4_KScalar(w, a, n / 256),
        GgmlType.Q5_K => Q5_KScalar(w, a, n / 256),
        GgmlType.Q6_K => Q6_KScalar(w, a, n / 256),
        GgmlType.IQ4_NL => IQ4_NLScalar(w, a, n / 32),
        GgmlType.IQ4_XS => IQ4_XSScalar(w, a, n / 256),
        GgmlType.IQ3_XXS => IQ3_XXSScalar(w, a, n / 256),
        GgmlType.IQ3_S => IQ3_SScalar(w, a, n / 256),
        GgmlType.IQ2_XXS => IQ2_XXSScalar(w, a, n / 256),
        GgmlType.IQ2_XS => IQ2_XSScalar(w, a, n / 256),
        GgmlType.IQ2_S => IQ2_SScalar(w, a, n / 256),
        GgmlType.MXFP4 => MXFP4Scalar(w, a, n / 32),
        _ => Dot(type, w, a, n),
    };

    // ------------------------------------------------------------------ helpers

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float H(byte* p) => Fp16.ToFloat(*(ushort*)p);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HSum(Vector256<float> v)
    {
        Vector128<float> r = v.GetLower() + v.GetUpper();
        r += Sse.MoveHighToLow(r, r);
        r = Sse.AddScalar(r, Sse3.MoveHighAndDuplicate(r));
        return r.ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HSum(Vector128<float> r)
    {
        r += Sse.MoveHighToLow(r, r);
        r = Sse.AddScalar(r, Sse3.MoveHighAndDuplicate(r));
        return r.ToScalar();
    }

    /// <summary>Signed int8 x int8 products, summed in groups of 4 into 8 int32 lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> MulSumI8(Vector256<sbyte> x, Vector256<sbyte> y)
    {
        Vector256<byte> ax = Avx2.Sign(x, x).AsByte();
        Vector256<sbyte> sy = Avx2.Sign(y, x);
        Vector256<short> dot = Avx2.MultiplyAddAdjacent(ax, sy);
        return Avx2.MultiplyAddAdjacent(dot, Vector256<short>.One);
    }

    // ------------------------------------------------------------------ fp

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float F32(float* w, float* a, int n)
    {
        int i = 0;
        float sum = 0;
        if (Vector256.IsHardwareAccelerated && n >= 32)
        {
            Vector256<float> s0 = default, s1 = default, s2 = default, s3 = default;
            for (; i + 32 <= n; i += 32)
            {
                s0 = Fma.MultiplyAdd(Vector256.Load(w + i), Vector256.Load(a + i), s0);
                s1 = Fma.MultiplyAdd(Vector256.Load(w + i + 8), Vector256.Load(a + i + 8), s1);
                s2 = Fma.MultiplyAdd(Vector256.Load(w + i + 16), Vector256.Load(a + i + 16), s2);
                s3 = Fma.MultiplyAdd(Vector256.Load(w + i + 24), Vector256.Load(a + i + 24), s3);
            }
            sum = HSum((s0 + s1) + (s2 + s3));
        }
        for (; i < n; i++)
        {
            sum += w[i] * a[i];
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float F16(ushort* w, float* a, int n)
    {
        int i = 0;
        float sum = 0;
        if (UseAvx2)
        {
            Vector256<float> s0 = default, s1 = default;
            for (; i + 16 <= n; i += 16)
            {
                s0 = Fma.MultiplyAdd(Fp16.Load8(w + i), Vector256.Load(a + i), s0);
                s1 = Fma.MultiplyAdd(Fp16.Load8(w + i + 8), Vector256.Load(a + i + 8), s1);
            }
            sum = HSum(s0 + s1);
        }
        for (; i < n; i++)
        {
            sum += Fp16.ToFloat(w[i]) * a[i];
        }
        return sum;
    }

    /// <summary>Eight bf16 values widened to floats (exact).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> LoadBF16(ushort* p) =>
        (Vector256.WidenLower(Vector128.Load(p).ToVector256Unsafe()) << 16).AsSingle();

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float BF16(ushort* w, float* a, int n)
    {
        int i = 0;
        float sum = 0;
        if (UseAvx2 && n >= 32)
        {
            // F32's accumulators and order: a BF16 row gives the bits of the same row widened to F32.
            Vector256<float> s0 = default, s1 = default, s2 = default, s3 = default;
            for (; i + 32 <= n; i += 32)
            {
                s0 = Fma.MultiplyAdd(LoadBF16(w + i), Vector256.Load(a + i), s0);
                s1 = Fma.MultiplyAdd(LoadBF16(w + i + 8), Vector256.Load(a + i + 8), s1);
                s2 = Fma.MultiplyAdd(LoadBF16(w + i + 16), Vector256.Load(a + i + 16), s2);
                s3 = Fma.MultiplyAdd(LoadBF16(w + i + 24), Vector256.Load(a + i + 24), s3);
            }
            sum = HSum((s0 + s1) + (s2 + s3));
        }
        for (; i < n; i++)
        {
            sum += Fp16.BF16ToFloat(w[i]) * a[i];
        }
        return sum;
    }

    // ------------------------------------------------------------------ Q8_0 x Q8_0

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q8_0(byte* x, byte* y, int nb)
    {
        if (UseAvx2)
        {
            Vector256<float> acc = default;
            for (int ib = 0; ib < nb; ib++, x += 34, y += 34)
            {
                var d = Vector256.Create(H(x) * H(y));
                Vector256<sbyte> qx = Vector256.Load((sbyte*)(x + 2));
                Vector256<sbyte> qy = Vector256.Load((sbyte*)(y + 2));
                Vector256<float> q = Avx.ConvertToVector256Single(MulSumI8(qx, qy));
                acc = Fma.MultiplyAdd(d, q, acc);
            }
            return HSum(acc);
        }
        return Q8_0Scalar(x, y, nb);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q8_0Scalar(byte* x, byte* y, int nb)
    {
        float sum = 0;
        for (int ib = 0; ib < nb; ib++, x += 34, y += 34)
        {
            sbyte* qx = (sbyte*)(x + 2);
            sbyte* qy = (sbyte*)(y + 2);
            int sumi = 0;
            for (int j = 0; j < 32; j++)
            {
                sumi += qx[j] * qy[j];
            }
            sum += sumi * (H(x) * H(y));
        }
        return sum;
    }

    // ------------------------------------------------------------------ Q4_0/Q4_1/Q5_0/Q5_1 x Q8_0

    /// <summary>bytes_from_nibbles_32: 16 bytes of nibbles to 32 bytes in [0, 15], low nibbles first.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<byte> Nibbles32(byte* p)
    {
        Vector128<byte> t = Vector128.Load(p);
        return Vector256.Create(t, Sse2.ShiftRightLogical(t.AsUInt16(), 4).AsByte()) & Vector256.Create((byte)0xF);
    }

    /// <summary>bytes_from_bits_32: byte i is 0xFF when bit i of the 32-bit word at <paramref name="p"/> is set.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<byte> Bits32(byte* p)
    {
        Vector256<byte> shuf = Vector256.Create(0x0000000000000000UL, 0x0101010101010101UL, 0x0202020202020202UL, 0x0303030303030303UL).AsByte();
        Vector256<byte> bytes = Avx2.Shuffle(Vector256.Create(*(uint*)p).AsByte(), shuf);
        bytes |= Vector256.Create(0x7fbfdfeff7fbfdfeUL).AsByte();
        return Avx2.CompareEqual(bytes, Vector256<byte>.AllBitsSet);
    }

    /// <summary>Unsigned x signed int8 products, summed in groups of 4 into 8 int32 lanes (x in [0, 127]).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> MulSumU8I8(Vector256<byte> x, Vector256<sbyte> y) =>
        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(x, y), Vector256<short>.One);

    /// <summary>Sum of 32 int8 values in groups of 4 into 8 int32 lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> SumI8(Vector256<sbyte> y) =>
        Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Vector256<byte>.One, y), Vector256<short>.One);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q4_0(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return Q4_0Scalar(x, y, nb);
        }
        Vector256<sbyte> off = Vector256.Create((sbyte)8);
        Vector256<float> acc = default;
        for (int ib = 0; ib < nb; ib++, x += 18, y += 34)
        {
            Vector256<sbyte> qx = Nibbles32(x + 2).AsSByte() - off;
            Vector256<sbyte> qy = Vector256.Load((sbyte*)(y + 2));
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * H(y)), Avx.ConvertToVector256Single(MulSumI8(qx, qy)), acc);
        }
        return HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q4_1(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return Q4_1Scalar(x, y, nb);
        }
        Vector256<float> acc = default, accM = default;
        for (int ib = 0; ib < nb; ib++, x += 20, y += 34)
        {
            float dy = H(y);
            Vector256<sbyte> qy = Vector256.Load((sbyte*)(y + 2));
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * dy), Avx.ConvertToVector256Single(MulSumU8I8(Nibbles32(x + 4), qy)), acc);
            accM = Fma.MultiplyAdd(Vector256.Create(H(x + 2) * dy), Avx.ConvertToVector256Single(SumI8(qy)), accM);
        }
        return HSum(acc) + HSum(accM);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q5_0(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return Q5_0Scalar(x, y, nb);
        }
        Vector256<byte> mF0 = Vector256.Create((byte)0xF0);
        Vector256<float> acc = default;
        for (int ib = 0; ib < nb; ib++, x += 22, y += 34)
        {
            // A clear fifth bit means value - 16: OR 0xF0 into the nibble (two's complement).
            Vector256<sbyte> qx = (Nibbles32(x + 6) | Avx2.AndNot(Bits32(x + 2), mF0)).AsSByte();
            Vector256<sbyte> qy = Vector256.Load((sbyte*)(y + 2));
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * H(y)), Avx.ConvertToVector256Single(MulSumI8(qx, qy)), acc);
        }
        return HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q5_1(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return Q5_1Scalar(x, y, nb);
        }
        Vector256<byte> m10 = Vector256.Create((byte)0x10);
        Vector256<float> acc = default, accM = default;
        for (int ib = 0; ib < nb; ib++, x += 24, y += 34)
        {
            float dy = H(y);
            Vector256<byte> qx = Nibbles32(x + 8) | (Bits32(x + 4) & m10);
            Vector256<sbyte> qy = Vector256.Load((sbyte*)(y + 2));
            acc = Fma.MultiplyAdd(Vector256.Create(H(x) * dy), Avx.ConvertToVector256Single(MulSumU8I8(qx, qy)), acc);
            accM = Fma.MultiplyAdd(Vector256.Create(H(x + 2) * dy), Avx.ConvertToVector256Single(SumI8(qy)), accM);
        }
        return HSum(acc) + HSum(accM);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q4_0Scalar(byte* x, byte* y, int nb)
    {
        float sum = 0;
        for (int ib = 0; ib < nb; ib++, x += 18, y += 34)
        {
            byte* qs = x + 2;
            sbyte* qy = (sbyte*)(y + 2);
            int sumi = 0;
            for (int j = 0; j < 16; j++)
            {
                sumi += ((qs[j] & 0xF) - 8) * qy[j] + ((qs[j] >> 4) - 8) * qy[j + 16];
            }
            sum += sumi * (H(x) * H(y));
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q4_1Scalar(byte* x, byte* y, int nb)
    {
        float sum = 0;
        for (int ib = 0; ib < nb; ib++, x += 20, y += 34)
        {
            byte* qs = x + 4;
            sbyte* qy = (sbyte*)(y + 2);
            int sumi = 0, sumy = 0;
            for (int j = 0; j < 16; j++)
            {
                sumi += (qs[j] & 0xF) * qy[j] + (qs[j] >> 4) * qy[j + 16];
                sumy += qy[j] + qy[j + 16];
            }
            float dy = H(y);
            sum += sumi * (H(x) * dy) + H(x + 2) * dy * sumy;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q5_0Scalar(byte* x, byte* y, int nb)
    {
        float sum = 0;
        for (int ib = 0; ib < nb; ib++, x += 22, y += 34)
        {
            uint qh = *(uint*)(x + 2);
            byte* qs = x + 6;
            sbyte* qy = (sbyte*)(y + 2);
            int sumi = 0;
            for (int j = 0; j < 16; j++)
            {
                int xh0 = (int)(((qh >> j) << 4) & 0x10);
                int xh1 = (int)((qh >> (j + 12)) & 0x10);
                sumi += (((qs[j] & 0xF) | xh0) - 16) * qy[j] + (((qs[j] >> 4) | xh1) - 16) * qy[j + 16];
            }
            sum += sumi * (H(x) * H(y));
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q5_1Scalar(byte* x, byte* y, int nb)
    {
        float sum = 0;
        for (int ib = 0; ib < nb; ib++, x += 24, y += 34)
        {
            uint qh = *(uint*)(x + 4);
            byte* qs = x + 8;
            sbyte* qy = (sbyte*)(y + 2);
            int sumi = 0, sumy = 0;
            for (int j = 0; j < 16; j++)
            {
                int xh0 = (int)(((qh >> j) << 4) & 0x10);
                int xh1 = (int)((qh >> (j + 12)) & 0x10);
                sumi += ((qs[j] & 0xF) | xh0) * qy[j] + ((qs[j] >> 4) | xh1) * qy[j + 16];
                sumy += qy[j] + qy[j + 16];
            }
            float dy = H(y);
            sum += sumi * (H(x) * dy) + H(x + 2) * dy * sumy;
        }
        return sum;
    }

    // ------------------------------------------------------------------ K-quants x Q8_K

    private const uint KMask1 = 0x3f3f3f3f, KMask2 = 0x0f0f0f0f, KMask3 = 0x03030303;

    /// <summary>Unpacks the 12-byte K-quant scales into 8 scales (u0,u1 bytes) and 8 mins (u2,u3 bytes).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<uint> UnpackScalesK4(byte* scales)
    {
        uint* s = (uint*)scales;
        uint u0 = s[0], u1 = s[1], u2 = s[2];
        uint t3 = ((u2 >> 4) & KMask2) | (((u1 >> 6) & KMask3) << 4);
        uint t2 = u1 & KMask1;
        uint t1 = (u2 & KMask2) | (((u0 >> 6) & KMask3) << 4);
        uint t0 = u0 & KMask1;
        return Vector128.Create(t0, t1, t2, t3);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q4_K(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return Q4_KScalar(x, y, nb);
        }
        Vector256<byte> m4 = Vector256.Create((byte)0xF);
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 144, y += 292)
        {
            float yd = *(float*)y;
            float d = yd * H(x);
            float dmin = -yd * H(x + 2);

            Vector128<uint> utmp = UnpackScalesK4(x + 4);
            Vector256<short> minsAndScales = Avx2.ConvertToVector256Int16(utmp.AsByte());

            Vector256<short> q8sums = Vector256.Load((short*)(y + 4 + 256));
            Vector128<short> q8s = Ssse3.HorizontalAdd(q8sums.GetLower(), q8sums.GetUpper());
            Vector128<int> prod = Sse2.MultiplyAddAdjacent(minsAndScales.GetUpper(), q8s);
            // Folded into the lower half of the accumulator: VecDotX4 has no registers for sums of their own, and
            // the two must give the same bits.
            acc = Fma.MultiplyAdd(Vector256.Create(dmin),
                Vector256.Create(Sse2.ConvertToVector128Single(prod), Vector128<float>.Zero), acc);

            Vector128<short> sc = minsAndScales.GetLower();
            byte* q4 = x + 16;
            sbyte* q8 = (sbyte*)(y + 4);
            Vector256<int> sumi = default;
            for (int j = 0; j < 4; j++)
            {
                Vector256<short> scaleL = Vector256.Create(sc.GetElement(2 * j));
                Vector256<short> scaleH = Vector256.Create(sc.GetElement(2 * j + 1));
                Vector256<byte> q4bits = Vector256.Load(q4);
                q4 += 32;
                Vector256<byte> q4l = q4bits & m4;
                Vector256<byte> q4h = Avx2.ShiftRightLogical(q4bits.AsUInt16(), 4).AsByte() & m4;
                Vector256<short> p16l = Avx2.MultiplyAddAdjacent(q4l, Vector256.Load(q8));
                Vector256<short> p16h = Avx2.MultiplyAddAdjacent(q4h, Vector256.Load(q8 + 32));
                q8 += 64;
                sumi += Avx2.MultiplyAddAdjacent(scaleL, p16l) + Avx2.MultiplyAddAdjacent(scaleH, p16h);
            }
            acc = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(sumi), acc);
        }
        return HSum(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q4_KScalar(byte* x, byte* y, int nb)
    {
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 144, y += 292)
        {
            float yd = *(float*)y;
            float d = yd * H(x), dmin = yd * H(x + 2);
            byte* scales = x + 4;
            byte* q = x + 16;
            sbyte* a = (sbyte*)(y + 4);
            short* bsums = (short*)(y + 260);
            int sumi = 0, summ = 0;
            for (int j = 0; j < 4; j++)
            {
                Dequant.ScaleMinK4(2 * j, scales, out byte sc1, out byte m1);
                Dequant.ScaleMinK4(2 * j + 1, scales, out byte sc2, out byte m2);
                int s1 = 0, s2 = 0;
                for (int l = 0; l < 32; l++)
                {
                    s1 += (q[l] & 0xF) * a[l];
                    s2 += (q[l] >> 4) * a[l + 32];
                }
                sumi += sc1 * s1 + sc2 * s2;
                summ += m1 * (bsums[4 * j] + bsums[4 * j + 1]) + m2 * (bsums[4 * j + 2] + bsums[4 * j + 3]);
                q += 32;
                a += 64;
            }
            sum += d * sumi - dmin * summ;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q5_K(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return Q5_KScalar(x, y, nb);
        }
        Vector256<byte> m4 = Vector256.Create((byte)0xF);
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 176, y += 292)
        {
            float yd = *(float*)y;
            float d = yd * H(x);
            float dmin = -yd * H(x + 2);

            Vector128<uint> utmp = UnpackScalesK4(x + 4);
            Vector256<short> minsAndScales = Avx2.ConvertToVector256Int16(utmp.AsByte());

            Vector256<short> q8sums = Vector256.Load((short*)(y + 4 + 256));
            Vector128<short> q8s = Ssse3.HorizontalAdd(q8sums.GetLower(), q8sums.GetUpper());
            Vector128<int> prod = Sse2.MultiplyAddAdjacent(minsAndScales.GetUpper(), q8s);
            // Folded into the lower half of the accumulator: VecDotX4 has no registers for sums of their own, and
            // the two must give the same bits.
            acc = Fma.MultiplyAdd(Vector256.Create(dmin),
                Vector256.Create(Sse2.ConvertToVector128Single(prod), Vector128<float>.Zero), acc);

            Vector128<short> sc = minsAndScales.GetLower();
            Vector256<ushort> hbits = Vector256.Load((ushort*)(x + 16));
            byte* q5 = x + 48;
            sbyte* q8 = (sbyte*)(y + 4);
            // Bit 2j of qh is the fifth bit of group j's low nibbles, bit 2j+1 that of its high nibbles; each is moved
            // to bit 4 (16-bit shifts are fine since only bit 4 of each byte is kept).
            Vector256<int> sumi =
                Q5Part(Vector256.Load(q5), Avx2.ShiftLeftLogical(hbits, 4), Avx2.ShiftLeftLogical(hbits, 3),
                    sc.GetElement(0), sc.GetElement(1), m4, q8)
                + Q5Part(Vector256.Load(q5 + 32), Avx2.ShiftLeftLogical(hbits, 2), Avx2.ShiftLeftLogical(hbits, 1),
                    sc.GetElement(2), sc.GetElement(3), m4, q8 + 64)
                + Q5Part(Vector256.Load(q5 + 64), hbits, Avx2.ShiftRightLogical(hbits, 1),
                    sc.GetElement(4), sc.GetElement(5), m4, q8 + 128)
                + Q5Part(Vector256.Load(q5 + 96), Avx2.ShiftRightLogical(hbits, 2), Avx2.ShiftRightLogical(hbits, 3),
                    sc.GetElement(6), sc.GetElement(7), m4, q8 + 192);
            acc = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(sumi), acc);
        }
        return HSum(acc);
    }

    /// <summary>One 64-element group of a Q5_K block against Q8_K: <paramref name="hl"/>/<paramref name="hh"/> carry the
    /// fifth bit of the low/high nibbles at bit 4 of each byte.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Q5Part(Vector256<byte> q5bits, Vector256<ushort> hl, Vector256<ushort> hh, short scL, short scH,
        Vector256<byte> m4, sbyte* q8)
    {
        Q5Values(q5bits, hl, hh, m4, out Vector256<byte> q5l, out Vector256<byte> q5h);
        Vector256<short> p16l = Avx2.MultiplyAddAdjacent(q5l, Vector256.Load(q8));
        Vector256<short> p16h = Avx2.MultiplyAddAdjacent(q5h, Vector256.Load(q8 + 32));
        return Avx2.MultiplyAddAdjacent(Vector256.Create(scL), p16l) + Avx2.MultiplyAddAdjacent(Vector256.Create(scH), p16h);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Q5Values(Vector256<byte> q5bits, Vector256<ushort> hl, Vector256<ushort> hh, Vector256<byte> m4,
        out Vector256<byte> q5l, out Vector256<byte> q5h)
    {
        Vector256<byte> m16 = Vector256.Create((byte)0x10);
        q5l = (q5bits & m4) | (hl.AsByte() & m16);
        q5h = (Avx2.ShiftRightLogical(q5bits.AsUInt16(), 4).AsByte() & m4) | (hh.AsByte() & m16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q5_KScalar(byte* x, byte* y, int nb)
    {
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 176, y += 292)
        {
            float yd = *(float*)y;
            float d = yd * H(x), dmin = yd * H(x + 2);
            byte* scales = x + 4;
            byte* qh = x + 16;
            byte* ql = x + 48;
            sbyte* a = (sbyte*)(y + 4);
            short* bsums = (short*)(y + 260);
            int sumi = 0, summ = 0;
            int u1 = 1, u2 = 2;
            for (int j = 0; j < 4; j++)
            {
                Dequant.ScaleMinK4(2 * j, scales, out byte sc1, out byte m1);
                Dequant.ScaleMinK4(2 * j + 1, scales, out byte sc2, out byte m2);
                int s1 = 0, s2 = 0;
                for (int l = 0; l < 32; l++)
                {
                    s1 += ((ql[l] & 0xF) + ((qh[l] & u1) != 0 ? 16 : 0)) * a[l];
                    s2 += ((ql[l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0)) * a[l + 32];
                }
                sumi += sc1 * s1 + sc2 * s2;
                summ += m1 * (bsums[4 * j] + bsums[4 * j + 1]) + m2 * (bsums[4 * j + 2] + bsums[4 * j + 3]);
                ql += 32;
                a += 64;
                u1 <<= 2;
                u2 <<= 2;
            }
            sum += d * sumi - dmin * summ;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q6_K(byte* x, byte* y, int nb)
    {
        if (!UseAvx2)
        {
            return Q6_KScalar(x, y, nb);
        }
        Vector256<byte> m3 = Vector256.Create((byte)3);
        Vector256<byte> m15 = Vector256.Create((byte)15);
        Vector256<byte> m12 = Vector256.Create((byte)12);
        Vector256<byte> m48 = Vector256.Create((byte)48);
        Vector256<byte> m192 = Vector256.Create((byte)192);
        Vector256<float> acc = default;
        for (int i = 0; i < nb; i++, x += 210, y += 292)
        {
            float d = *(float*)y * H(x + 208);
            byte* q4 = x;
            byte* qh = x + 128;
            sbyte* scp = (sbyte*)(x + 192);
            sbyte* q8 = (sbyte*)(y + 4);

            Vector256<short> q8sums = Vector256.Load((short*)(y + 260));
            Vector256<short> scales16 = Avx2.ConvertToVector256Int16(Vector128.Load(scp));
            Vector256<int> q8sclsub = Avx2.ShiftLeftLogical(Avx2.MultiplyAddAdjacent(q8sums, scales16), 5);

            Vector256<int> sumi = default;
            for (int j = 0; j < 2; j++)
            {
                Vector256<byte> q4bits1 = Vector256.Load(q4);
                Vector256<byte> q4bits2 = Vector256.Load(q4 + 32);
                Vector256<byte> q4bitsH = Vector256.Load(qh);
                q4 += 64;
                qh += 32;

                Vector256<byte> q4h0 = Avx2.ShiftLeftLogical((q4bitsH & m3).AsUInt16(), 4).AsByte();
                Vector256<byte> q4h1 = Avx2.ShiftLeftLogical((q4bitsH & m12).AsUInt16(), 2).AsByte();
                Vector256<byte> q4h2 = q4bitsH & m48;
                Vector256<byte> q4h3 = Avx2.ShiftRightLogical((q4bitsH & m192).AsUInt16(), 2).AsByte();

                Vector256<byte> q40 = (q4bits1 & m15) | q4h0;
                Vector256<byte> q41 = (q4bits2 & m15) | q4h1;
                Vector256<byte> q42 = (Avx2.ShiftRightLogical(q4bits1.AsUInt16(), 4).AsByte() & m15) | q4h2;
                Vector256<byte> q43 = (Avx2.ShiftRightLogical(q4bits2.AsUInt16(), 4).AsByte() & m15) | q4h3;

                Vector256<short> p0 = Avx2.MultiplyAddAdjacent(q40, Vector256.Load(q8));
                Vector256<short> p1 = Avx2.MultiplyAddAdjacent(q41, Vector256.Load(q8 + 32));
                Vector256<short> p2 = Avx2.MultiplyAddAdjacent(q42, Vector256.Load(q8 + 64));
                Vector256<short> p3 = Avx2.MultiplyAddAdjacent(q43, Vector256.Load(q8 + 96));
                q8 += 128;

                int is0 = j * 8;
                Vector256<int> r0 = Avx2.MultiplyAddAdjacent(Scale6(scp, is0 + 0), p0);
                Vector256<int> r1 = Avx2.MultiplyAddAdjacent(Scale6(scp, is0 + 2), p1);
                Vector256<int> r2 = Avx2.MultiplyAddAdjacent(Scale6(scp, is0 + 4), p2);
                Vector256<int> r3 = Avx2.MultiplyAddAdjacent(Scale6(scp, is0 + 6), p3);
                sumi += (r0 + r1) + (r2 + r3);
            }
            sumi -= q8sclsub;
            acc = Fma.MultiplyAdd(Vector256.Create(d), Avx.ConvertToVector256Single(sumi), acc);
        }
        return HSum(acc);
    }

    /// <summary>16 shorts: 8 x scales[k], 8 x scales[k+1].</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Scale6(sbyte* sc, int k) =>
        Vector256.Create(Vector128.Create((short)sc[k]), Vector128.Create((short)sc[k + 1]));

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float Q6_KScalar(byte* x, byte* y, int nb)
    {
        float sum = 0;
        for (int i = 0; i < nb; i++, x += 210, y += 292)
        {
            float d = *(float*)y * H(x + 208);
            byte* ql = x;
            byte* qh = x + 128;
            sbyte* sc = (sbyte*)(x + 192);
            sbyte* a = (sbyte*)(y + 4);
            int sumi = 0;
            for (int n = 0; n < 2; n++)
            {
                for (int l = 0; l < 32; l++)
                {
                    int isc = l / 16;
                    int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    sumi += sc[isc] * q1 * a[l] + sc[isc + 2] * q2 * a[l + 32]
                          + sc[isc + 4] * q3 * a[l + 64] + sc[isc + 6] * q4 * a[l + 96];
                }
                ql += 64;
                qh += 32;
                sc += 8;
                a += 128;
            }
            sum += d * sumi;
        }
        return sum;
    }
}
