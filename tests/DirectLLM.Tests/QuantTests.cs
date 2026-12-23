using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

public unsafe class QuantTests(ITestOutputHelper output)
{
    private static ushort H(float f) => BitConverter.HalfToUInt16Bits((Half)f);

    private static void PutHalf(byte[] b, int at, float f) => BitConverter.TryWriteBytes(b.AsSpan(at), H(f));

    [Fact]
    public void Q8_0KnownValues()
    {
        var b = new byte[34];
        PutHalf(b, 0, 0.5f);
        for (int i = 0; i < 32; i++)
        {
            b[2 + i] = (byte)(sbyte)(i - 16);
        }
        float[] y = Dequant.Row(GgmlType.Q8_0, b, 32);
        for (int i = 0; i < 32; i++)
        {
            Assert.Equal((i - 16) * 0.5f, y[i]);
        }
    }

    [Fact]
    public void Q4_0AndQ4_1KnownValues()
    {
        var b = new byte[18];
        PutHalf(b, 0, 2f);
        for (int j = 0; j < 16; j++)
        {
            b[2 + j] = (byte)(j | ((15 - j) << 4));
        }
        float[] y = Dequant.Row(GgmlType.Q4_0, b, 32);
        for (int j = 0; j < 16; j++)
        {
            Assert.Equal((j - 8) * 2f, y[j]);
            Assert.Equal((15 - j - 8) * 2f, y[j + 16]);
        }

        var c = new byte[20];
        PutHalf(c, 0, 0.25f);
        PutHalf(c, 2, -1f);
        for (int j = 0; j < 16; j++)
        {
            c[4 + j] = (byte)(j | (j << 4));
        }
        y = Dequant.Row(GgmlType.Q4_1, c, 32);
        for (int j = 0; j < 16; j++)
        {
            Assert.Equal(j * 0.25f - 1f, y[j]);
            Assert.Equal(j * 0.25f - 1f, y[j + 16]);
        }
    }

    [Fact]
    public void Q5_0AndQ5_1HighBits()
    {
        var b = new byte[22];
        PutHalf(b, 0, 1f);
        uint qh = 0b1010_1010_1010_1010_0101_0101_0101_0101u;
        BitConverter.TryWriteBytes(b.AsSpan(2), qh);
        for (int j = 0; j < 16; j++)
        {
            b[6 + j] = 0x37; // low nibble 7, high nibble 3
        }
        float[] y = Dequant.Row(GgmlType.Q5_0, b, 32);
        for (int j = 0; j < 16; j++)
        {
            int h0 = (int)((qh >> j) & 1), h1 = (int)((qh >> (j + 16)) & 1);
            Assert.Equal((7 | (h0 << 4)) - 16, y[j]);
            Assert.Equal((3 | (h1 << 4)) - 16, y[j + 16]);
        }

        var c = new byte[24];
        PutHalf(c, 0, 1f);
        PutHalf(c, 2, 0.5f);
        BitConverter.TryWriteBytes(c.AsSpan(4), qh);
        for (int j = 0; j < 16; j++)
        {
            c[8 + j] = 0x37;
        }
        y = Dequant.Row(GgmlType.Q5_1, c, 32);
        for (int j = 0; j < 16; j++)
        {
            int h0 = (int)((qh >> j) & 1), h1 = (int)((qh >> (j + 16)) & 1);
            Assert.Equal((7 | (h0 << 4)) + 0.5f, y[j]);
            Assert.Equal((3 | (h1 << 4)) + 0.5f, y[j + 16]);
        }
    }

    /// <summary>Q4_K with the 6-bit scales/mins of sub-block j set to (j+1, j) and all quants = j: y = d*(j+1)*j - dmin*j.</summary>
    [Fact]
    public void Q4_KKnownValues()
    {
        var b = new byte[144];
        PutHalf(b, 0, 0.5f);
        PutHalf(b, 2, 0.25f);
        byte[] sc = PackScalesK4(Enumerable.Range(0, 8).Select(j => (byte)(j + 1)).ToArray(), Enumerable.Range(0, 8).Select(j => (byte)j).ToArray());
        sc.CopyTo(b, 4);
        // Sub-block 2p uses low nibbles of qs[32p..32p+32), sub-block 2p+1 the high nibbles.
        for (int p = 0; p < 4; p++)
        {
            for (int l = 0; l < 32; l++)
            {
                b[16 + 32 * p + l] = (byte)((2 * p) | ((2 * p + 1) << 4));
            }
        }
        float[] y = Dequant.Row(GgmlType.Q4_K, b, 256);
        for (int j = 0; j < 8; j++)
        {
            float expected = 0.5f * (j + 1) * j - 0.25f * j;
            for (int l = 0; l < 32; l++)
            {
                Assert.Equal(expected, y[32 * j + l]);
            }
        }
    }

    /// <summary>Q5_K from random fields, checked per element against the reference formula (dequantize_row_q5_K):
    /// element e is in sub-block sb = e/32 at l = e%32; its low 4 bits are the low (even sb) or high (odd sb) nibble of
    /// qs[32*(sb/2) + l], its 5th bit is bit sb of qh[l], and y = d*sc[sb]*q - dmin*m[sb].</summary>
    [Fact]
    public void Q5_KKnownValues()
    {
        var rnd = new Random(55);
        byte[] sc = Enumerable.Range(0, 8).Select(_ => (byte)rnd.Next(64)).ToArray();
        byte[] m = Enumerable.Range(0, 8).Select(_ => (byte)rnd.Next(64)).ToArray();
        sc[7] = 63;
        m[0] = 63;
        var b = new byte[176 * 2];
        for (int blk = 0; blk < 2; blk++)
        {
            int o = 176 * blk;
            PutHalf(b, o, blk == 0 ? 0.5f : -0.125f);
            PutHalf(b, o + 2, blk == 0 ? 0.25f : 2f);
            PackScalesK4(sc, m).CopyTo(b, o + 4);
            for (int i = 0; i < 32 + 128; i++)
            {
                b[o + 16 + i] = (byte)rnd.Next(256); // qh[32], then qs[128]
            }
        }
        float[] y = Dequant.Row(GgmlType.Q5_K, b, 512);
        for (int blk = 0; blk < 2; blk++)
        {
            int o = 176 * blk;
            float d = blk == 0 ? 0.5f : -0.125f, dmin = blk == 0 ? 0.25f : 2f;
            for (int e = 0; e < 256; e++)
            {
                int sb = e / 32, l = e % 32;
                byte qs = b[o + 48 + 32 * (sb / 2) + l];
                int low = sb % 2 == 0 ? qs & 0xF : qs >> 4;
                int high = (b[o + 16 + l] >> sb) & 1;
                int q = low + 16 * high;
                float expected = d * sc[sb] * q - dmin * m[sb]; // all terms exact in float
                Assert.True(expected == y[256 * blk + e], $"block {blk} element {e}: expected {expected}, got {y[256 * blk + e]}");
            }
        }
        // Spot values that pin the layout: the first element of the last sub-block uses sc[7] = 63 and qh bit 7.
        int q0 = (b[48 + 96] >> 4) + 16 * ((b[16] >> 7) & 1);
        Assert.Equal(0.5f * 63 * q0 - 0.25f * m[7], y[224]);
        Assert.Equal(0.5f * sc[0] * ((b[48] & 0xF) + 16 * (b[16] & 1)) - 0.25f * 63, y[0]);
    }

    /// <summary>Inverse of get_scale_min_k4 for 6-bit values.</summary>
    private static byte[] PackScalesK4(byte[] d, byte[] m)
    {
        var q = new byte[12];
        for (int j = 0; j < 4; j++)
        {
            q[j] = (byte)((d[j] & 63) | ((d[j + 4] >> 4) << 6));
            q[j + 4] = (byte)((m[j] & 63) | ((m[j + 4] >> 4) << 6));
            q[j + 8] = (byte)((d[j + 4] & 0xF) | ((m[j + 4] & 0xF) << 4));
        }
        return q;
    }

    [Fact]
    public void ScaleMinK4RoundTrips()
    {
        var rnd = new Random(3);
        byte[] d = Enumerable.Range(0, 8).Select(_ => (byte)rnd.Next(64)).ToArray();
        byte[] m = Enumerable.Range(0, 8).Select(_ => (byte)rnd.Next(64)).ToArray();
        byte[] q = PackScalesK4(d, m);
        fixed (byte* p = q)
        {
            for (int j = 0; j < 8; j++)
            {
                Dequant.ScaleMinK4(j, p, out byte dd, out byte mm);
                Assert.Equal(d[j], dd);
                Assert.Equal(m[j], mm);
            }
        }
    }

    /// <summary>Q6_K with all 6-bit quants = 33 (value +1) and scales[k] = k - 8: y = d * (k-8) for the 16 elements of group k.</summary>
    [Fact]
    public void Q6_KKnownValues()
    {
        var b = new byte[210];
        for (int i = 0; i < 128; i++)
        {
            b[i] = 0x11; // low 4 bits = 1 in both nibbles
        }
        for (int i = 0; i < 64; i++)
        {
            b[128 + i] = 0b10_10_10_10; // high 2 bits = 2 in each pair -> q = 1 | 2<<4 = 33
        }
        for (int k = 0; k < 16; k++)
        {
            b[192 + k] = (byte)(sbyte)(k - 8);
        }
        PutHalf(b, 208, 0.125f);
        float[] y = Dequant.Row(GgmlType.Q6_K, b, 256);
        // Element order: half n (128 each), within it l in [0,32): y[l], y[l+32], y[l+64], y[l+96] use sc[is], sc[is+2], sc[is+4], sc[is+6]
        for (int n = 0; n < 2; n++)
        {
            for (int l = 0; l < 32; l++)
            {
                int isc = 8 * n + l / 16;
                for (int g = 0; g < 4; g++)
                {
                    Assert.Equal(0.125f * (isc + 2 * g - 8) * 1, y[128 * n + 32 * g + l]);
                }
            }
        }
    }

    [Fact]
    public void Fp16VectorConversionMatchesScalar()
    {
        var all = new ushort[65536];
        for (int i = 0; i < all.Length; i++)
        {
            all[i] = (ushort)i;
        }
        var dst = new float[65536];
        fixed (ushort* s = all)
        fixed (float* d = dst)
        {
            Fp16.ToFloat(s, d, all.Length);
        }
        for (int i = 0; i < all.Length; i++)
        {
            float expected = (float)BitConverter.UInt16BitsToHalf((ushort)i);
            Assert.True(expected.Equals(dst[i]) || (float.IsNaN(expected) && float.IsNaN(dst[i])), $"0x{i:X4}: {dst[i]} != {expected}");
        }
    }

    // ------------------------------------------------------------------ kernel parity on random blocks

    private static byte[] RandomBlocks(GgmlType type, int n, Random rnd)
    {
        int nb = n / GgmlTypeInfo.BlockSize(type);
        int bs = GgmlTypeInfo.TypeSize(type);
        var b = new byte[nb * bs];
        rnd.NextBytes(b);
        // Keep the fp16 scales sane (small, finite).
        for (int i = 0; i < nb; i++)
        {
            int o = i * bs;
            switch (type)
            {
                case GgmlType.Q8_0:
                case GgmlType.Q4_0:
                case GgmlType.Q5_0:
                    PutHalf(b, o, (float)(rnd.NextDouble() * 0.02));
                    break;
                case GgmlType.Q4_1:
                case GgmlType.Q5_1:
                case GgmlType.Q4_K:
                case GgmlType.Q5_K:
                    PutHalf(b, o, (float)(rnd.NextDouble() * 0.02));
                    PutHalf(b, o + 2, (float)(rnd.NextDouble() * 0.02));
                    break;
                case GgmlType.Q6_K:
                    PutHalf(b, o + 208, (float)(rnd.NextDouble() * 0.02));
                    break;
            }
        }
        if (type == GgmlType.F16)
        {
            for (int i = 0; i < n; i++)
            {
                PutHalf(b, 2 * i, (float)(rnd.NextDouble() * 2 - 1));
            }
        }
        if (type == GgmlType.BF16)
        {
            for (int i = 0; i < n; i++)
            {
                BitConverter.TryWriteBytes(b.AsSpan(2 * i), (ushort)(BitConverter.SingleToInt32Bits((float)(rnd.NextDouble() * 2 - 1)) >> 16));
            }
        }
        if (type == GgmlType.F32)
        {
            for (int i = 0; i < n; i++)
            {
                BitConverter.TryWriteBytes(b.AsSpan(4 * i), (float)(rnd.NextDouble() * 2 - 1));
            }
        }
        return b;
    }

    public static TheoryData<Enum> DotTypes => new()
    {
        GgmlType.F32, GgmlType.F16, GgmlType.BF16, GgmlType.Q8_0, GgmlType.Q4_0, GgmlType.Q4_1, GgmlType.Q5_0, GgmlType.Q5_1,
        GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K,
    };

    /// <summary>Fused dot product vs dequantize-then-dot against the dequantized quantized activations.</summary>
    [Theory]
    [MemberData(nameof(DotTypes))]
    public void DotMatchesDequantReference(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        const int n = 1024;
        var rnd = new Random((int)type + 7);
        byte[] w = RandomBlocks(type, n, rnd);
        float[] x = Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        GgmlType vdt = ActivationQuant.VecDotType(type);
        var act = new byte[ActivationQuant.RowBytes(vdt, n)];
        float[] wf = Dequant.Row(type, w, n);
        float[] xq = new float[n];
        fixed (float* px = x)
        fixed (byte* pa = act)
        fixed (byte* pw = w)
        fixed (float* pq = xq)
        {
            ActivationQuant.QuantizeRow(vdt, px, pa, n);
            // Dequantize the activations: Q8_0 is a regular ggml type; Q8_K is d * qs.
            if (vdt == GgmlType.Q8_0)
            {
                Dequant.Row(GgmlType.Q8_0, pa, pq, n);
            }
            else if (vdt == GgmlType.Q8_K)
            {
                for (int b = 0; b < n / 256; b++)
                {
                    byte* blk = pa + b * 292;
                    float d = *(float*)blk;
                    for (int i = 0; i < 256; i++)
                    {
                        pq[b * 256 + i] = d * ((sbyte*)(blk + 4))[i];
                    }
                    for (int g = 0; g < 16; g++)
                    {
                        int s = 0;
                        for (int i = 0; i < 16; i++)
                        {
                            s += ((sbyte*)(blk + 4))[16 * g + i];
                        }
                        Assert.Equal(s, ((short*)(blk + 260))[g]);
                    }
                }
            }
            else
            {
                Array.Copy(x, xq, n);
            }
            double reference = 0, scale = 0;
            for (int i = 0; i < n; i++)
            {
                reference += (double)wf[i] * xq[i];
                scale += Math.Abs((double)wf[i] * xq[i]);
            }
            float fused = VecDot.Dot(type, pw, pa, n);
            Assert.True(Math.Abs(fused - reference) <= 1e-4 * scale + 1e-6, $"{type}: fused {fused} vs reference {reference} (scale {scale})");
            // And the quantized activations are close to the originals.
            for (int i = 0; i < n; i++)
            {
                Assert.True(Math.Abs(xq[i] - x[i]) < 0.01f, $"{type}: activation {i} {xq[i]} vs {x[i]}");
            }
        }
    }

    private static float ScalarDot(GgmlType type, byte* w, byte* a, int n) => type switch
    {
        GgmlType.Q8_0 => VecDot.Q8_0Scalar(w, a, n / 32),
        GgmlType.Q4_0 => VecDot.Q4_0Scalar(w, a, n / 32),
        GgmlType.Q4_1 => VecDot.Q4_1Scalar(w, a, n / 32),
        GgmlType.Q5_0 => VecDot.Q5_0Scalar(w, a, n / 32),
        GgmlType.Q5_1 => VecDot.Q5_1Scalar(w, a, n / 32),
        GgmlType.Q4_K => VecDot.Q4_KScalar(w, a, n / 256),
        GgmlType.Q5_K => VecDot.Q5_KScalar(w, a, n / 256),
        GgmlType.Q6_K => VecDot.Q6_KScalar(w, a, n / 256),
        _ => throw new NotSupportedException(type.ToString()),
    };

    public static TheoryData<Enum> QuantDotTypes => new()
    {
        GgmlType.Q8_0, GgmlType.Q4_0, GgmlType.Q4_1, GgmlType.Q5_0, GgmlType.Q5_1, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K,
    };

    /// <summary>Integer parts of the AVX2 kernels are exact: with every scale 1 (weights, mins, activations) the dot is an
    /// integer, so AVX2, X4 and scalar must agree to the bit while it stays below 2^23. Covers all-zero, all-max and
    /// random quants against extreme activations.</summary>
    [Theory]
    [MemberData(nameof(QuantDotTypes))]
    public void Avx2IsExactOnEdgeBlocks(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        Skip.IfNot(VecDot.UseAvx2, "no AVX2");
        const int n = 256;
        GgmlType vdt = ActivationQuant.VecDotType(type);
        long arb = ActivationQuant.RowBytes(vdt, n);
        int bs = GgmlTypeInfo.TypeSize(type), nb = n / GgmlTypeInfo.BlockSize(type);
        var rnd = new Random(5);
        float* o4 = stackalloc float[4];
        for (int pattern = 0; pattern < 6; pattern++)
        {
            var w = new byte[nb * bs];
            switch (pattern)
            {
                case 0: break;
                case 1: Array.Fill(w, (byte)0xFF); break;
                default: rnd.NextBytes(w); break;
            }
            for (int b = 0; b < nb; b++)
            {
                int o = b * bs;
                switch (type)
                {
                    case GgmlType.Q8_0: case GgmlType.Q4_0: case GgmlType.Q5_0:
                        PutHalf(w, o, 1f);
                        break;
                    case GgmlType.Q4_1: case GgmlType.Q5_1:
                        PutHalf(w, o, 1f);
                        PutHalf(w, o + 2, 1f);
                        break;
                    case GgmlType.Q4_K: case GgmlType.Q5_K:
                        PutHalf(w, o, 1f);
                        PutHalf(w, o + 2, 1f);
                        if (pattern == 1)
                        {
                            // Scales and mins at their maximum (63).
                            for (int k = 0; k < 12; k++)
                            {
                                w[o + 4 + k] = 0xFF;
                            }
                        }
                        break;
                    case GgmlType.Q6_K:
                        PutHalf(w, o + 208, 1f);
                        // Scales within ±63 keep each AVX2 int32 lane below 2^24, so its float conversion is exact.
                        for (int k = 0; k < 16; k++)
                        {
                            w[o + 192 + k] = pattern == 1 ? (byte)(k % 2 == 0 ? 63 : -63) : (byte)(sbyte)rnd.Next(-63, 64);
                        }
                        break;
                }
            }
            // Activations: pattern-dependent extremes, written directly with scale 1 and consistent block sums. The
            // signed x signed kernels (Q8_0, Q4_0, Q5_0) use the sign trick, which like ggml cannot take -128; neither
            // quantizer emits it.
            int minQ = vdt == GgmlType.Q8_K ? -128 : -127;
            var act = new byte[arb * 4];
            for (int t = 0; t < 4; t++)
            {
                var q = new sbyte[n];
                for (int i = 0; i < n; i++)
                {
                    q[i] = (pattern, t) switch
                    {
                        (_, 0) => 127,
                        (_, 1) => -127,
                        (_, 2) => (sbyte)(i % 2 == 0 ? minQ : 127),
                        _ => (sbyte)rnd.Next(minQ, 128),
                    };
                }
                int o = (int)(t * arb);
                if (vdt == GgmlType.Q8_0)
                {
                    for (int b = 0; b < n / 32; b++)
                    {
                        PutHalf(act, o + 34 * b, 1f);
                        for (int i = 0; i < 32; i++)
                        {
                            act[o + 34 * b + 2 + i] = (byte)q[32 * b + i];
                        }
                    }
                }
                else
                {
                    BitConverter.TryWriteBytes(act.AsSpan(o), 1f);
                    for (int i = 0; i < 256; i++)
                    {
                        act[o + 4 + i] = (byte)q[i];
                    }
                    for (int g = 0; g < 16; g++)
                    {
                        short s = 0;
                        for (int i = 0; i < 16; i++)
                        {
                            s += q[16 * g + i];
                        }
                        BitConverter.TryWriteBytes(act.AsSpan(o + 260 + 2 * g), s);
                    }
                }
            }
            fixed (byte* pw = w)
            fixed (byte* pa = act)
            {
                bool x4 = VecDotX4.Supports(type);
                if (x4)
                {
                    VecDotX4.Dot(type, pw, pa, arb, n, o4);
                }
                for (int t = 0; t < 4; t++)
                {
                    float scalar = ScalarDot(type, pw, pa + t * arb, n);
                    float avx = VecDot.Dot(type, pw, pa + t * arb, n);
                    // Exact while every partial sum is an integer below 2^24; beyond that only the float rounding of
                    // the final additions may differ.
                    float tol = Math.Abs(scalar) < 1 << 23 ? 0f : 1e-6f * Math.Abs(scalar);
                    Assert.True(Math.Abs(scalar - avx) <= tol, $"{type} pattern {pattern} row {t}: avx2 {avx} vs scalar {scalar}");
                    Assert.True(!x4 || Math.Abs(o4[t] - avx) <= tol, $"{type} pattern {pattern} row {t}: x4 {o4[t]} vs single {avx}");
                }
            }
        }
    }

    [Theory]
    [MemberData(nameof(QuantDotTypes))]
    public void Avx2MatchesScalarAndX4MatchesSingle(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        Skip.IfNot(VecDot.UseAvx2, "no AVX2");
        const int n = 2048;
        var rnd = new Random(11);
        byte[] w = RandomBlocks(type, n, rnd);
        GgmlType vdt = ActivationQuant.VecDotType(type);
        long arb = ActivationQuant.RowBytes(vdt, n);
        var act = new byte[arb * 4];
        float[] x = Enumerable.Range(0, 4 * n).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        fixed (float* px = x)
        fixed (byte* pa = act)
        fixed (byte* pw = w)
        {
            for (int t = 0; t < 4; t++)
            {
                ActivationQuant.QuantizeRow(vdt, px + t * n, pa + t * arb, n);
            }
            float* o4 = stackalloc float[4];
            bool x4 = VecDotX4.Supports(type);
            if (x4)
            {
                VecDotX4.Dot(type, pw, pa, arb, n, o4);
            }
            for (int t = 0; t < 4; t++)
            {
                float avx = VecDot.Dot(type, pw, pa + t * arb, n);
                float scalar = ScalarDot(type, pw, pa + t * arb, n);
                Assert.True(Math.Abs(avx - scalar) <= 1e-5f * (Math.Abs(scalar) + 1), $"{type}: avx2 {avx} vs scalar {scalar}");
                Assert.True(!x4 || o4[t] == avx, $"{type}: x4 {o4[t]} vs single {avx}"); // the same bits
            }
        }
    }

    /// <summary>The float rounding of the Q4_K and Q5_K kernels (their integer sums are exact) against the same sum in
    /// double, over rows with large mins, relative to the size of the terms.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void KQuantDotRoundsLikeDouble(bool q4)
    {
        GgmlType type = q4 ? GgmlType.Q4_K : GgmlType.Q5_K;
        const int n = 2048, rows = 2000;
        int ts = GgmlTypeInfo.TypeSize(type);
        var rnd = new Random(3);
        byte[] w = RandomBlocks(type, n * rows, rnd);
        var act = new byte[ActivationQuant.RowBytes(GgmlType.Q8_K, n)];
        float[] x = Enumerable.Range(0, n).Select(_ => (float)(rnd.NextDouble() * 2 - 0.5)).ToArray();
        double sq = 0, max = 0;
        fixed (byte* pw = w, pa = act)
        fixed (float* px = x)
        {
            ActivationQuant.QuantizeRow(GgmlType.Q8_K, px, pa, n);
            for (int r = 0; r < rows; r++)
            {
                byte* row = pw + (long)r * (n / 256) * ts;
                double sum = 0, size = 0;
                for (int b = 0; b < n / 256; b++)
                {
                    byte* blk = row + b * ts, a = pa + b * 292;
                    double d = *(float*)a, dw = Fp16.ToFloat(*(ushort*)blk), dmin = Fp16.ToFloat(*(ushort*)(blk + 2));
                    double si = 0, sm = 0;
                    for (int g = 0; g < 8; g++)
                    {
                        Dequant.ScaleMinK4(g, blk + 4, out byte sc, out byte m);
                        for (int i = 0; i < 32; i++)
                        {
                            byte pair = blk[(q4 ? 16 : 48) + g / 2 * 32 + i];
                            int q = (g % 2 == 0 ? pair & 15 : pair >> 4) + (q4 ? 0 : ((blk[16 + i] >> g) & 1) << 4);
                            int v = ((sbyte*)(a + 4))[32 * g + i];
                            si += sc * q * v;
                            sm += m * v;
                        }
                    }
                    sum += d * dw * si - d * dmin * sm;
                    size += Math.Abs(d * dw * si) + Math.Abs(d * dmin * sm);
                }
                double err = Math.Abs(VecDot.Dot(type, row, pa, n) - sum) / size;
                sq += err * err;
                max = Math.Max(max, err);
            }
        }
        double rms = Math.Sqrt(sq / rows);
        output.WriteLine($"{type}: relative rounding error rms {rms:E2}, max {max:E2}");
        Assert.True(rms < 6e-8 && max < 3e-7, $"{type}: rms {rms:E2}, max {max:E2}");
    }

    /// <summary>The MTP head's eh_proj kernel: four rows sharing their first half give X4's sums over the four
    /// concatenated rows, bit for bit.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void SharedPrefixDotMatchesX4BitForBit(bool q4)
    {
        GgmlType type = q4 ? GgmlType.Q4_0 : GgmlType.Q8_0;
        Skip.IfNot(VecDotX4.SupportsSharedPrefix(type), "no AVX2");
        const int half = 1024, n = 2 * half;
        var rnd = new Random(5);
        byte[] w = RandomBlocks(type, n, rnd);
        long hrb = ActivationQuant.RowBytes(GgmlType.Q8_0, half), arb = ActivationQuant.RowBytes(GgmlType.Q8_0, n);
        float[] e = Enumerable.Range(0, half).Select(_ => (float)(rnd.NextDouble() * 2 - 1)).ToArray();
        float[] h = Enumerable.Range(0, 4 * half).Select(_ => (float)(rnd.NextDouble() * 4 - 2)).ToArray();
        var cat = new float[4 * n];
        for (int s = 0; s < 4; s++)
        {
            e.CopyTo(cat, s * n);
            Array.Copy(h, s * half, cat, s * n + half, half);
        }
        var eq = new byte[hrb];
        var hq = new byte[4 * hrb];
        var catq = new byte[4 * arb];
        fixed (float* pe = e, ph = h, pc = cat)
        fixed (byte* peq = eq, phq = hq, pcq = catq, pw = w)
        {
            ActivationQuant.QuantizeRow(GgmlType.Q8_0, pe, peq, half);
            for (int s = 0; s < 4; s++)
            {
                ActivationQuant.QuantizeRow(GgmlType.Q8_0, ph + s * half, phq + s * hrb, half);
                ActivationQuant.QuantizeRow(GgmlType.Q8_0, pc + s * n, pcq + s * arb, n);
            }
            float* expected = stackalloc float[4], actual = stackalloc float[4];
            VecDotX4.Dot(type, pw, pcq, arb, n, expected);
            VecDotX4.DotSharedPrefix(type, pw, peq, half, phq, hrb, n, actual);
            for (int s = 0; s < 4; s++)
            {
                Assert.Equal(BitConverter.SingleToInt32Bits(expected[s]), BitConverter.SingleToInt32Bits(actual[s]));
            }
        }
    }

    [Fact]
    public void Q8_KQuantizationMatchesReference()
    {
        var rnd = new Random(5);
        float[] x = Enumerable.Range(0, 256).Select(_ => (float)(rnd.NextDouble() * 6 - 3)).ToArray();
        var y = new byte[292];
        fixed (float* px = x)
        fixed (byte* py = y)
        {
            ActivationQuant.QuantizeQ8_K(px, py, 256);
            float max = 0, amax = 0;
            foreach (float v in x)
            {
                if (MathF.Abs(v) > amax)
                {
                    amax = MathF.Abs(v);
                    max = v;
                }
            }
            float iscale = -127f / max;
            Assert.Equal(1 / iscale, *(float*)py);
            for (int i = 0; i < 256; i++)
            {
                int expected = Math.Min(127, (int)MathF.Round(iscale * x[i], MidpointRounding.ToEven));
                Assert.Equal(expected, ((sbyte*)(py + 4))[i]);
            }
        }
    }

    /// <summary>The vectorized Q8_K quantization gives the bytes of the scalar quantize_row_q8_K_ref port, including
    /// ties of the largest magnitude (the first wins, whatever its sign), zero blocks and huge values.</summary>
    [Fact]
    public void Q8_KQuantizationMatchesScalarPort()
    {
        var rnd = new Random(11);
        for (int iter = 0; iter < 200; iter++)
        {
            int blocks = 1 + iter % 4;
            float scale = iter % 3 == 0 ? 1e-30f : iter % 3 == 1 ? 1f : 1e30f;
            float[] x = Enumerable.Range(0, 256 * blocks).Select(_ => (float)(rnd.NextDouble() * 2 - 1) * scale).ToArray();
            if (iter % 5 == 0)
            {
                Array.Clear(x, 0, 256); // a zero block
            }
            if (iter % 7 == 0)
            {
                x[3] = -2 * scale;
                x[100] = 2 * scale; // tie: the first (negative) one sets the sign
            }
            var got = new byte[292 * blocks];
            var want = new byte[292 * blocks];
            fixed (float* px = x)
            fixed (byte* pg = got, pw = want)
            {
                ActivationQuant.QuantizeQ8_K(px, pg, x.Length);
                for (int b = 0; b < blocks; b++)
                {
                    ScalarQ8_K(px + 256 * b, pw + 292 * b);
                }
            }
            Assert.Equal(want, got);
        }
    }

    private static void ScalarQ8_K(float* x, byte* y)
    {
        float max = 0, amax = 0;
        for (int j = 0; j < 256; j++)
        {
            float ax = MathF.Abs(x[j]);
            if (ax > amax)
            {
                amax = ax;
                max = x[j];
            }
        }
        sbyte* qs = (sbyte*)(y + 4);
        short* bsums = (short*)(y + 4 + 256);
        if (amax == 0)
        {
            *(float*)y = 0;
            new Span<byte>(qs, 256 + 32).Clear();
            return;
        }
        float iscale = -127f / max;
        for (int j = 0; j < 256; j++)
        {
            qs[j] = (sbyte)Math.Min(127, (int)MathF.Round(iscale * x[j], MidpointRounding.ToEven));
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

    [Trait("Category", "Model")]
    [SkippableFact]
    public void EmbeddingRowsMatchLlamaCpp()
    {
        using GgufFile f = GgufFile.Open(TestModels.Require(TestModels.Qwen3_06B));
        var w = WeightRef.From(f, f.GetTensor("token_embd.weight"));
        // llama-eval-callback, prompt "The capital of France is": embd sum -0.663643, row 0 starts -0.0025, 0.0166, -0.0440.
        int[] tokens = [785, 6722, 315, 9625, 374];
        double sum = 0;
        var row = new float[w.Cols];
        fixed (float* p = row)
        {
            foreach (int t in tokens)
            {
                Dequant.Row(w.Type, w.Row(t), p, w.Cols);
                sum += row.Sum(v => (double)v);
                if (t == 785)
                {
                    Assert.Equal(-0.0025, row[0], 4);
                    Assert.Equal(0.0166, row[1], 4);
                    Assert.Equal(-0.0440, row[2], 4);
                }
            }
        }
        Assert.Equal(-0.663643, sum, 5);
    }
}
