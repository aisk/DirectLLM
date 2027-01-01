using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>The heads of quantized KV rows (<see cref="KvFormat"/>, <see cref="KvCoding.Q8"/> with a scale per head),
/// one at a time. The scalar functions are the reference of the vector ones (bit for bit) and of the shaders. A head x is rounded to fp16 (what the
/// fp16 cache would hold), rotated (x' = H x), and stored as scale = fp16(max |x'| / 127) and q = round(x' / scale),
/// half to even, in [-127, 127]; a scale of 0 stores zeros.</summary>
internal static unsafe class KvRows
{
    /// <summary>Throws unless the CPU kernels have a path for heads of <paramref name="headDim"/> values in
    /// <paramref name="format"/>. <see cref="KvFormats.For"/> gives a model whose heads q8 cannot hold fp16 rows.</summary>
    public static void Require(KvFormat format, int headDim)
    {
        if (format.Coding != KvCoding.F16 && (format.Coding != KvCoding.Q8 || format.ScaleBlock != 0 || headDim % 64 != 0))
        {
            throw new NotSupportedException($"KV rows {format.Id} with head_dim {headDim} have no CPU kernel");
        }
    }

    /// <summary>The orthonormal Walsh-Hadamard transform of each <paramref name="block"/> values (a power of two; 0:
    /// none) of <paramref name="x"/> [hd], in place. It is its own inverse.</summary>
    public static void FwhtScalar(float* x, int hd, int block)
    {
        if (block == 0)
        {
            return;
        }
        for (int len = 1; len < block; len *= 2)
        {
            for (int start = 0; start < hd; start += 2 * len)
            {
                for (int i = start; i < start + len; i++)
                {
                    (x[i], x[i + len]) = (x[i] + x[i + len], x[i] - x[i + len]);
                }
            }
        }
        float norm = 1.0f / MathF.Sqrt(block);
        for (int i = 0; i < hd; i++)
        {
            x[i] *= norm;
        }
    }

    /// <summary>Stores the head <paramref name="x"/> [hd], not rotated, at <paramref name="head"/>.</summary>
    public static void PackScalar(float* x, byte* head, int hd, KvFormat format)
    {
        float* r = stackalloc float[hd];
        for (int i = 0; i < hd; i++)
        {
            r[i] = Fp16.ToFloat(Fp16.FromFloat(x[i]));
        }
        FwhtScalar(r, hd, format.RotationBlock(hd));
        float max = 0;
        for (int i = 0; i < hd; i++)
        {
            max = MathF.Max(max, MathF.Abs(r[i]));
        }
        ushort stored = Fp16.FromFloat(max / 127);
        float scale = Fp16.ToFloat(stored);
        *(uint*)head = stored; // the scale, then two zero bytes
        var q = (sbyte*)(head + format.ValueOffset(hd));
        for (int i = 0; i < hd; i++)
        {
            q[i] = scale == 0 ? (sbyte)0 : (sbyte)Math.Clamp(MathF.Round(r[i] / scale), -127, 127);
        }
    }

    /// <summary>The values of a stored head as floats, still rotated.</summary>
    public static void WidenScalar(byte* head, float* x, int hd, KvFormat format)
    {
        float scale = Fp16.ToFloat(*(ushort*)head);
        var q = (sbyte*)(head + format.ValueOffset(hd));
        for (int i = 0; i < hd; i++)
        {
            x[i] = q[i] * scale;
        }
    }

    /// <summary>The head <paramref name="head"/> stands for, rotated back.</summary>
    public static void UnpackScalar(byte* head, float* x, int hd, KvFormat format)
    {
        WidenScalar(head, x, hd, format);
        FwhtScalar(x, hd, format.RotationBlock(hd));
    }

    /// <summary><see cref="FwhtScalar"/> for blocks of 64 and more.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Fwht(float* x, int hd, int block)
    {
        if (block == 0)
        {
            return;
        }
        // x - y as x + (-y): the lanes of y to negate in the pairs of 1, 2 and 4 values.
        Vector256<float> n1 = Vector256.Create(0f, -0f, 0f, -0f, 0f, -0f, 0f, -0f);
        Vector256<float> n2 = Vector256.Create(0f, 0f, -0f, -0f, 0f, 0f, -0f, -0f);
        Vector256<float> n4 = Vector256.Create(0f, 0f, 0f, 0f, -0f, -0f, -0f, -0f);
        for (int i = 0; i < hd; i += 8)
        {
            Vector256<float> v = Vector256.Load(x + i);
            v = Avx.DuplicateEvenIndexed(v) + (Avx.DuplicateOddIndexed(v) ^ n1);
            v = Avx.Permute(v, 0b01_00_01_00) + (Avx.Permute(v, 0b11_10_11_10) ^ n2);
            v = Avx.Permute2x128(v, v, 0x00) + (Avx.Permute2x128(v, v, 0x11) ^ n4);
            v.Store(x + i);
        }
        for (int len = 8; len < block; len *= 2)
        {
            for (int start = 0; start < hd; start += 2 * len)
            {
                for (int i = start; i < start + len; i += 8)
                {
                    Vector256<float> a = Vector256.Load(x + i), b = Vector256.Load(x + i + len);
                    (a + b).Store(x + i);
                    (a - b).Store(x + i + len);
                }
            }
        }
        Vector256<float> norm = Vector256.Create(1.0f / MathF.Sqrt(block));
        for (int i = 0; i < hd; i += 8)
        {
            (Vector256.Load(x + i) * norm).Store(x + i);
        }
    }

    /// <summary>A rotated copy of the head <paramref name="x"/>.</summary>
    public static void Rotated(float* x, float* y, int hd, int block)
    {
        new ReadOnlySpan<float>(x, hd).CopyTo(new Span<float>(y, hd));
        Fwht(y, hd, block);
    }

    /// <summary><see cref="PackScalar"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Pack(float* x, byte* head, int hd, KvFormat format)
    {
        float* r = stackalloc float[hd];
        Vector256<float> finite = Vector256<float>.AllBitsSet;
        for (int i = 0; i < hd; i += 8)
        {
            Vector256<float> v = Vector256.Load(x + i);
            finite &= Vector256.LessThan(Vector256.Abs(v), Vector256.Create(65520f));
            RoundToFp16(v).Store(r + i);
        }
        if (Avx.MoveMask(finite) != 0xFF)
        {
            // A NaN, or a value that is infinite in fp16: the head reads back as NaN.
            PackScalar(x, head, hd, format);
            return;
        }
        Fwht(r, hd, format.RotationBlock(hd));
        Vector256<float> max = Vector256<float>.Zero;
        for (int i = 0; i < hd; i += 8)
        {
            max = Avx.Max(max, Vector256.Abs(Vector256.Load(r + i)));
        }
        float m = 0;
        for (int i = 0; i < 8; i++)
        {
            m = MathF.Max(m, max[i]);
        }
        ushort stored = Fp16.FromFloat(m / 127);
        float scale = Fp16.ToFloat(stored);
        *(uint*)head = stored;
        byte* q = head + format.ValueOffset(hd);
        if (scale == 0)
        {
            new Span<byte>(q, hd).Clear();
            return;
        }
        Vector256<float> vs = Vector256.Create(scale);
        Vector256<int> lo = Vector256.Create(-127), hi = Vector256.Create(127);
        for (int i = 0; i < hd; i += 8)
        {
            // The conversion rounds half to even.
            Vector256<int> v = Avx.ConvertToVector256Int32(Vector256.Load(r + i) / vs);
            v = Avx2.Min(Avx2.Max(v, lo), hi);
            Vector128<short> w = Sse2.PackSignedSaturate(v.GetLower(), v.GetUpper());
            *(ulong*)(q + i) = Sse2.PackSignedSaturate(w, w).AsUInt64().ToScalar();
        }
    }

    /// <summary>fp32 values below 65520 (the first that fp16 rounds to infinity) rounded to fp16, half to even: adding 2^13 times the power of two below |x| (at least half the
    /// smallest normal's) leaves the mantissa fp16 has.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> RoundToFp16(Vector256<float> x)
    {
        Vector256<float> sign = x & Vector256.Create(-0f), a = Vector256.Abs(x);
        Vector256<int> exponent = Vector256.Max(a.AsInt32() & Vector256.Create(0x7f800000), Vector256.Create(113 << 23)); // 2^-14
        Vector256<float> magic = (exponent + Vector256.Create(13 << 23)).AsSingle();
        return (a + magic - magic) | sign;
    }

    /// <summary>The values of a stored head as floats, still rotated, up to the factor it returns (1 for fp16
    /// rows).</summary>
    public static float Widen(byte* head, float* x, int hd, KvFormat format)
    {
        if (format.Coding == KvCoding.F16)
        {
            Fp16.ToFloat((ushort*)head, x, hd);
            return 1;
        }
        for (int i = 0; i < hd; i += 8)
        {
            LoadQ8(head, i).Store(x + i);
        }
        return ScaleQ8(head);
    }

    /// <summary>Values [d, d + 8) of a q8 head, without its scale.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> LoadQ8(byte* head, int d) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32((sbyte*)head + 4 + d));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float ScaleQ8(byte* head) => Fp16.ToFloat(*(ushort*)head);
}
