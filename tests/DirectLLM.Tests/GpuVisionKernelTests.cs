using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Quant;
using DirectLLM.Vision;

namespace DirectLLM.Tests;

/// <summary>The vision encoder's GPU kernels (<see cref="GpuKernels.LayerNorm"/>, <see cref="GpuKernels.BiasAdd"/>,
/// <see cref="GpuKernels.RoundToQ8"/>, <see cref="GpuKernels.VisionAttention"/>) against the CPU encoder's
/// arithmetic, on random data.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public unsafe class GpuVisionKernelTests(GpuFixture fixture)
{
    private static GpuBuffer Upload(GpuDevice gpu, float[] data, string name)
    {
        GpuBuffer b = gpu.CreateBuffer((ulong)data.Length * 4 + 16, GpuBufferKind.Device, name);
        gpu.Upload<float>(b, data);
        return b;
    }

    private static float[] Read(GpuDevice gpu, GpuBuffer b, int count)
    {
        gpu.Flush();
        return gpu.Readback<float>(b, count);
    }

    [SkippableFact]
    public void LayerNormMatchesCpu()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(1);
        int rows = 37, dim = 1152;
        float[] x = QuantRandom.Floats(rows * dim, rng, 3f);
        for (int i = 0; i < x.Length; i++)
        {
            x[i] += 5f; // an offset the mean must remove
        }
        float[] w = QuantRandom.Floats(dim, rng), b = QuantRandom.Floats(dim, rng);
        float[] expected = new float[x.Length];
        fixed (float* px = x, pw = w, pb = b, py = expected)
        {
            for (int r = 0; r < rows; r++)
            {
                CpuVisionEncoder.LayerNorm(px + r * dim, pw, pb, py + r * dim, dim, 1e-6f);
            }
        }
        using GpuBuffer xb = Upload(gpu, x, "x"), wb = Upload(gpu, w, "w"), bb = Upload(gpu, b, "b");
        using GpuBuffer yb = gpu.CreateBuffer((ulong)x.Length * 4, GpuBufferKind.Device, "y");
        kernels.LayerNorm(xb.Slice(0, (ulong)x.Length * 4), wb.Slice(0, (ulong)dim * 4), bb.Slice(0, (ulong)dim * 4),
            yb.Slice(0), rows, dim, 1e-6f);
        double err = QuantRandom.RelError(Read(gpu, yb, x.Length), expected);
        Assert.True(err < 1e-5, $"rel err {err}");
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void BiasAndGeluMatchCpu(bool gelu)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(2);
        int rows = 29, cols = 4320;
        float[] y = QuantRandom.Floats(rows * cols, rng, 8f), b = QuantRandom.Floats(cols, rng);
        float[] expected = new float[y.Length];
        for (int i = 0; i < y.Length; i++)
        {
            float v = y[i] + b[i % cols];
            expected[i] = gelu ? CpuVisionEncoder.Gelu(v) : v;
        }
        using GpuBuffer yb = Upload(gpu, y, "y"), bb = Upload(gpu, b, "b");
        kernels.BiasAdd(yb.Slice(0, (ulong)y.Length * 4), bb.Slice(0, (ulong)cols * 4), rows, cols, gelu);
        double err = QuantRandom.RelError(Read(gpu, yb, y.Length), expected);
        Assert.True(err < 1e-6, $"rel err {err}");
    }

    /// <summary>The rounding is ggml's Q8_0 quantization followed by its dequantization.</summary>
    [SkippableFact]
    public void RoundToQ8MatchesActivationQuant()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(3);
        int n = 32 * 1000;
        float[] x = QuantRandom.Floats(n, rng, 4f);
        x.AsSpan(64, 32).Clear(); // an all-zero block
        byte[] q = new byte[ActivationQuant.RowBytes(GgmlType.Q8_0, n)];
        float[] expected = new float[n];
        fixed (float* px = x, pe = expected)
        fixed (byte* pq = q)
        {
            ActivationQuant.QuantizeRow(GgmlType.Q8_0, px, pq, n);
            Dequant.Row(GgmlType.Q8_0, pq, pe, n);
        }
        using GpuBuffer xb = Upload(gpu, x, "x");
        kernels.RoundToQ8(xb.Slice(0, (ulong)n * 4), n);
        float[] got = Read(gpu, xb, n);
        int differ = 0;
        for (int i = 0; i < n; i++)
        {
            // A quotient on a .5 tie may round the other way: one step of the block's scale at most.
            if (got[i] != expected[i])
            {
                differ++;
                Assert.True(MathF.Abs(got[i] - expected[i]) <= MathF.Abs(expected[i]) / 64 + 1e-3f, $"{i}: {got[i]} vs {expected[i]}");
            }
        }
        Assert.True(differ < n / 1000, $"{differ} of {n} values differ");
    }

    /// <summary>Full attention with the 2D RoPE fused in, against the CPU encoder's steps (RopeNeox on q and k, then
    /// softmax(q k^T / sqrt(d)) v per head), for the head dims of the Qwen3.5-0.8B (64) and the Qwen4 (72) towers and
    /// patch counts that do not fill the last query block or key tile.</summary>
    [SkippableTheory]
    [InlineData(64, 12, 100)]
    [InlineData(72, 16, 263)]
    [InlineData(72, 2, 5)]
    public void VisionAttentionMatchesCpu(int hd, int heads, int n)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(hd * 1000 + n);
        int d = heads * hd;
        float[] qkv = QuantRandom.Floats(n * 3 * d, rng, 2f);
        float[] rope = new float[n * hd];
        for (int t = 0; t < n; t++)
        {
            for (int i = 0; i < hd / 2; i++)
            {
                float a = (float)(rng.NextDouble() * 2 * Math.PI);
                rope[t * hd + 2 * i] = MathF.Cos(a);
                rope[t * hd + 2 * i + 1] = MathF.Sin(a);
            }
        }
        float[] rotated = (float[])qkv.Clone();
        fixed (float* p = rotated, r = rope)
        {
            for (int t = 0; t < n; t++)
            {
                for (int h = 0; h < heads; h++)
                {
                    CpuOps.RopeNeox(p + (long)t * 3 * d + h * hd, r + t * hd, hd);
                    CpuOps.RopeNeox(p + (long)t * 3 * d + d + h * hd, r + t * hd, hd);
                }
            }
        }
        float[] expected = new float[n * d];
        double scale = 1.0 / Math.Sqrt(hd);
        double[] s = new double[n];
        for (int h = 0; h < heads; h++)
        {
            for (int t = 0; t < n; t++)
            {
                double max = double.NegativeInfinity;
                for (int j = 0; j < n; j++)
                {
                    double dot = 0;
                    for (int i = 0; i < hd; i++)
                    {
                        dot += rotated[t * 3 * d + h * hd + i] * (double)rotated[j * 3 * d + d + h * hd + i];
                    }
                    s[j] = dot * scale;
                    max = Math.Max(max, s[j]);
                }
                double sum = 0;
                for (int j = 0; j < n; j++)
                {
                    s[j] = Math.Exp(s[j] - max);
                    sum += s[j];
                }
                for (int i = 0; i < hd; i++)
                {
                    double o = 0;
                    for (int j = 0; j < n; j++)
                    {
                        o += s[j] * rotated[j * 3 * d + 2 * d + h * hd + i];
                    }
                    expected[t * d + h * hd + i] = (float)(o / sum);
                }
            }
        }
        using GpuBuffer qb = Upload(gpu, qkv, "qkv"), rb = Upload(gpu, rope, "rope");
        using GpuBuffer ob = gpu.CreateBuffer((ulong)n * (ulong)d * 4, GpuBufferKind.Device, "out");
        kernels.VisionAttention(qb.Slice(0, (ulong)qkv.Length * 4), rb.Slice(0, (ulong)rope.Length * 4), ob.Slice(0), n,
            heads, hd);
        double err = QuantRandom.RelError(Read(gpu, ob, n * d), expected);
        Assert.True(err < 1e-5, $"rel err {err}");
    }
}
