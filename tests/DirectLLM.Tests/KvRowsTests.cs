using DirectLLM.Cpu;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Tests;

/// <summary>The heads of quantized KV rows (<see cref="KvRows"/>).</summary>
public unsafe class KvRowsTests
{
    private static readonly KvFormats Q8 = KvFormats.Q8Head;

    /// <summary>A head of values up to 1; with <paramref name="outlier"/> one is 50 times the others.</summary>
    private static float[] Head(int hd, int seed, bool outlier = false)
    {
        float[] x = QuantRandom.Floats(hd, new Random(seed));
        if (outlier)
        {
            x[hd / 3] = 50;
        }
        return x;
    }

    public static TheoryData<int, bool, bool> Heads
    {
        get
        {
            var data = new TheoryData<int, bool, bool>();
            foreach (int hd in new[] { 48, 64, 128, 192, 256 })
            {
                foreach (bool k in new[] { true, false })
                {
                    data.Add(hd, k, false);
                    data.Add(hd, k, true);
                }
            }
            return data;
        }
    }

    [Theory]
    [InlineData(48, 0, 0)]
    [InlineData(64, 64, 64)]
    [InlineData(128, 128, 64)]
    [InlineData(192, 64, 64)]
    [InlineData(256, 256, 64)]
    public void TheRotationFollowsTheHead(int hd, int k, int v)
    {
        Assert.Equal((k, v), (Q8.K.RotationBlock(hd), Q8.V.RotationBlock(hd)));
        Assert.Equal(0, KvFormat.F16.RotationBlock(hd));
    }

    /// <summary>The transform against its matrix, (-1)^popcount(i and j) / sqrt(block), and twice over.</summary>
    [Theory]
    [InlineData(64, 64)]
    [InlineData(128, 64)]
    [InlineData(256, 256)]
    public void TheRotationIsItsOwnInverse(int hd, int block)
    {
        float[] x = Head(hd, 1), y = [.. x];
        fixed (float* p = y)
        {
            KvRows.FwhtScalar(p, hd, block);
            for (int i = 0; i < hd; i++)
            {
                int start = i / block * block;
                double sum = 0;
                for (int j = 0; j < block; j++)
                {
                    sum += (int.PopCount((i - start) & j) % 2 == 0 ? 1 : -1) * (double)x[start + j];
                }
                Assert.Equal(sum / Math.Sqrt(block), y[i], 1e-5);
            }
            KvRows.FwhtScalar(p, hd, block);
        }
        Assert.All(Enumerable.Range(0, hd), i => Assert.Equal(x[i], y[i], 1e-5));
    }

    /// <summary>Each rotated value comes back within half a step, the largest at +-127, and the head within the same
    /// error once rotated back.</summary>
    [Theory]
    [MemberData(nameof(Heads))]
    public void AHeadComesBackWithinHalfAStep(int hd, bool k, bool outlier)
    {
        KvFormat f = k ? Q8.K : Q8.V;
        float[] x = Head(hd, hd + 1, outlier), rotated = [.. x.Select(v => (float)(Half)v)];
        float[] widened = new float[hd], back = new float[hd];
        var head = new byte[f.HeadBytes(hd) + 1];
        head[^1] = 0xAB;
        fixed (float* px = x, pr = rotated, pw = widened, pb = back)
        fixed (byte* ph = head)
        {
            KvRows.FwhtScalar(pr, hd, f.RotationBlock(hd));
            KvRows.PackScalar(px, ph, hd, f);
            KvRows.WidenScalar(ph, pw, hd, f);
            KvRows.UnpackScalar(ph, pb, hd, f);
        }
        float scale = Fp16.ToFloat(BitConverter.ToUInt16(head, 0));
        Assert.Equal((0, 0xAB), (BitConverter.ToUInt16(head, 2), head[^1]));
        Assert.Equal(127, head.AsSpan(4, hd).ToArray().Max(b => Math.Abs((int)(sbyte)b)));
        // The fp16 rounding of the scale can put the largest value a little past 127 steps, where it is cut.
        float half = scale * 0.57f;
        Assert.All(Enumerable.Range(0, hd), i => Assert.InRange(widened[i] - rotated[i], -half, half));
        double error = Math.Sqrt(Enumerable.Range(0, hd).Sum(i => Math.Pow(back[i] - (float)(Half)x[i], 2)) / hd);
        Assert.InRange(error, 0, half);
    }

    /// <summary>The vector transform, pack and widening give the scalar ones' bits, in a head of ordinary, tiny and
    /// huge values.</summary>
    [Theory]
    [InlineData(64)]
    [InlineData(128)]
    [InlineData(192)]
    [InlineData(256)]
    public void VectorsGiveTheScalarBits(int hd)
    {
        foreach (float magnitude in new[] { 0f, 1e-7f, 1e-5f, 1f, 300f, 60000f })
        {
            Check([.. Head(hd, hd).Select(v => v * magnitude)], finite: true);
        }
        // The last three are infinite in fp16: the largest exponents, and the first value fp16 rounds up.
        foreach (float special in new[] { float.NaN, -float.NaN, float.PositiveInfinity, float.NegativeInfinity, 5e34f, 65520f })
        {
            foreach (int at in new[] { 0, 7, hd / 2 + 3, hd - 1 })
            {
                float[] x = Head(hd, hd);
                x[at] = special;
                Check(x, finite: false);
            }
        }

        void Check(float[] x, bool finite)
        {
            foreach (KvFormat f in new[] { Q8.K, Q8.V })
            {
                float[] a = [.. x], b = [.. x];
                float[] wa = new float[hd], wb = new float[hd];
                byte[] pa = new byte[f.HeadBytes(hd)], pb = new byte[f.HeadBytes(hd)];
                fixed (float* px = x, qa = a, qb = b, ra = wa, rb = wb)
                fixed (byte* ha = pa, hb = pb)
                {
                    KvRows.FwhtScalar(qa, hd, f.RotationBlock(hd));
                    KvRows.Fwht(qb, hd, f.RotationBlock(hd));
                    KvRows.PackScalar(px, ha, hd, f);
                    KvRows.Pack(px, hb, hd, f);
                    KvRows.WidenScalar(ha, ra, hd, f);
                    float scale = KvRows.Widen(hb, rb, hd, f);
                    for (int i = 0; i < hd; i++)
                    {
                        rb[i] *= scale;
                    }
                }
                if (finite)
                {
                    Assert.Equal(a.Select(BitConverter.SingleToInt32Bits), b.Select(BitConverter.SingleToInt32Bits));
                }
                Assert.Equal(pa, pb);
                Assert.Equal(wa, wb);
                Assert.All(wb, v => Assert.Equal(finite, float.IsFinite(v)));
            }
        }
    }

    /// <summary>Every fp16 value, the points halfway to the next one and their neighbours.</summary>
    [Fact]
    public void RoundsToFp16AsACastDoes()
    {
        float* x = stackalloc float[8];
        for (int h = 0; h < 0x7c00; h++)
        {
            float v = Fp16.ToFloat((ushort)h), next = h == 0x7bff ? 65519f : Fp16.ToFloat((ushort)(h + 1));
            float half = v + (next - v) / 2;
            x[0] = v;
            x[1] = half;
            x[2] = MathF.BitDecrement(half);
            x[3] = MathF.BitIncrement(half);
            for (int i = 0; i < 4; i++)
            {
                x[4 + i] = -x[i];
            }
            var got = KvRows.RoundToFp16(System.Runtime.Intrinsics.Vector256.Load(x));
            for (int i = 0; i < 8; i++)
            {
                float want = (float)(Half)x[i];
                if (BitConverter.SingleToInt32Bits(want) != BitConverter.SingleToInt32Bits(got[i]))
                {
                    Assert.Fail($"{x[i]:R}: {got[i]:R}, not {want:R}");
                }
            }
        }
    }

    [Fact]
    public void AZeroHeadStaysZero()
    {
        const int hd = 128;
        float[] x = new float[hd], back = Head(hd, 1);
        x[5] = 1e-6f; // its scale rounds to 0 in fp16
        byte[] head = [.. Enumerable.Repeat((byte)0xCD, Q8.K.HeadBytes(hd))];
        fixed (float* px = x, pb = back)
        fixed (byte* ph = head)
        {
            KvRows.PackScalar(px, ph, hd, Q8.K);
            KvRows.UnpackScalar(ph, pb, hd, Q8.K);
        }
        Assert.Equal(new byte[head.Length], head);
        Assert.Equal(new float[hd], back);
    }
}
