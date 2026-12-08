using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Quant;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>One GPU device shared by the GPU tests; null (tests skip) without a hardware D3D12 adapter.</summary>
public sealed class GpuFixture : IDisposable
{
    public GpuDevice? Device { get; }
    public string? Error { get; }

    public GpuFixture()
    {
        if (Environment.GetEnvironmentVariable("DLLM_NO_GPU") == "1")
        {
            Error = "DLLM_NO_GPU=1";
            return;
        }
        try
        {
            Device = new GpuDevice(new GpuDeviceOptions());
        }
        catch (Exception e)
        {
            Error = e.Message;
        }
    }

    public GpuDevice Require()
    {
        Skip.If(Device is null, $"no D3D12 GPU: {Error}");
        return Device!;
    }

    public void Dispose() => Device?.Dispose();
}

/// <summary>GPU tests run one at a time (one desktop GPU, VRAM-heavy models).</summary>
[CollectionDefinition("gpu")]
public sealed class GpuCollection : ICollectionFixture<GpuFixture>
{
}

/// <summary>Random but valid GGUF quant blocks and helpers.</summary>
internal static unsafe class QuantRandom
{
    private static ushort H(float f) => BitConverter.HalfToUInt16Bits((Half)f);

    public static byte[] Weights(GgmlType type, int nIn, int nOut, Random rng)
    {
        long rowBytes = GgmlTypeInfo.RowSize(type, nIn);
        var data = new byte[rowBytes * nOut];
        rng.NextBytes(data);
        int bs = GgmlTypeInfo.BlockSize(type), ts = GgmlTypeInfo.TypeSize(type);
        int blocks = (int)(data.Length / ts);
        Span<byte> span = data;
        switch (type)
        {
            case GgmlType.F32:
                for (int i = 0; i < data.Length / 4; i++)
                {
                    MemoryMarshal.Write(span.Slice(i * 4), (float)(rng.NextDouble() * 2 - 1));
                }
                break;
            case GgmlType.F16:
                for (int i = 0; i < data.Length / 2; i++)
                {
                    MemoryMarshal.Write(span.Slice(i * 2), H((float)(rng.NextDouble() * 2 - 1)));
                }
                break;
            case GgmlType.Q8_0:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts), H((float)(rng.NextDouble() * 0.02)));
                }
                break;
            case GgmlType.Q4_K:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts), H((float)(rng.NextDouble() * 0.01)));
                    MemoryMarshal.Write(span.Slice(b * ts + 2), H((float)(rng.NextDouble() * 0.01)));
                }
                break;
            case GgmlType.Q6_K:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts + 208), H((float)(rng.NextDouble() * 0.01)));
                }
                break;
            default:
                throw new NotSupportedException(type.ToString());
        }
        _ = bs;
        return data;
    }

    public static float[] Dequantize(GgmlType type, byte[] w, int nIn, int nOut)
    {
        var y = new float[(long)nIn * nOut];
        long rowBytes = GgmlTypeInfo.RowSize(type, nIn);
        fixed (byte* p = w)
        fixed (float* q = y)
        {
            for (int r = 0; r < nOut; r++)
            {
                Dequant.Row(type, p + r * rowBytes, q + (long)r * nIn, nIn);
            }
        }
        return y;
    }

    public static float[] Floats(int n, Random rng, float scale = 1f)
    {
        var x = new float[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        }
        return x;
    }

    /// <summary>sqrt(sum (a - b)^2 / sum b^2).</summary>
    public static double RmsRelError(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double num = 0, den = 1e-30;
        for (int i = 0; i < a.Length; i++)
        {
            double d = (double)a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / den);
    }

    /// <summary>max |a - b| / max |b|.</summary>
    public static double RelError(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double maxErr = 0, maxRef = 1e-30;
        for (int i = 0; i < a.Length; i++)
        {
            maxErr = Math.Max(maxErr, Math.Abs((double)a[i] - b[i]));
            maxRef = Math.Max(maxRef, Math.Abs((double)b[i]));
        }
        return maxErr / maxRef;
    }
}

[Collection("gpu")]
public unsafe class GpuKernelTests(GpuFixture fixture, ITestOutputHelper output)
{
    private GpuBuffer Buffer<T>(GpuDevice gpu, ReadOnlySpan<T> data, string name, ulong extra = 16) where T : unmanaged
    {
        ulong bytes = (ulong)(data.Length * sizeof(T));
        GpuBuffer b = gpu.CreateBuffer(bytes + extra, GpuBufferKind.Device, name);
        gpu.Upload(b, data);
        return b;
    }

    private static float[] Read(GpuDevice gpu, GpuBuffer b, int count)
    {
        gpu.Flush();
        return gpu.Readback<float>(b, count);
    }

    public static TheoryData<GgmlType> MatTypes => new() { GgmlType.F32, GgmlType.F16, GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q6_K };

    [SkippableTheory]
    [MemberData(nameof(MatTypes))]
    public void MatVecMatchesCpu(GgmlType type)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(1 + (int)type);
        foreach ((int nIn, int nOut) in new[] { (1024, 301), (4096, 64), (512, 1000), (12288, 37) })
        {
            byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
            float[] wf = QuantRandom.Dequantize(type, w, nIn, nOut);
            float[] x = QuantRandom.Floats(nIn, rng);
            float[] y0 = QuantRandom.Floats(nOut, rng);
            var expected = new float[nOut];
            for (int r = 0; r < nOut; r++)
            {
                double s = 0;
                for (int i = 0; i < nIn; i++)
                {
                    s += (double)wf[(long)r * nIn + i] * x[i];
                }
                expected[r] = (float)s;
            }
            using GpuBuffer wb = Buffer<byte>(gpu, w, "w");
            using GpuBuffer xb = Buffer<float>(gpu, x, "x");
            using GpuBuffer yb = Buffer<float>(gpu, y0, "y");
            kernels.MatVec(type, wb, nIn, nOut, xb, yb);
            float[] y = Read(gpu, yb, nOut);
            double err = QuantRandom.RelError(y, expected);
            output.WriteLine($"{type} {nIn}x{nOut}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"{type} {nIn}x{nOut}: rel err {err}");

            // Accumulate mode adds to y.
            gpu.Upload(yb, y0.AsSpan());
            kernels.MatVec(type, wb, nIn, nOut, xb, yb, accumulate: true);
            float[] ya = Read(gpu, yb, nOut);
            var expectedAcc = expected.Select((e, i) => e + y0[i]).ToArray();
            Assert.True(QuantRandom.RelError(ya, expectedAcc) < 1e-5, $"{type} accumulate");
        }
    }

    [SkippableTheory]
    [MemberData(nameof(MatTypes))]
    public void GemmMatchesCpu(GgmlType type)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(7 + (int)type);
        int nIn = 512, nOut = 200;
        byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
        float[] wf = QuantRandom.Dequantize(type, w, nIn, nOut);
        using GpuBuffer wb = Buffer<byte>(gpu, w, "w");
        foreach (int m in new[] { 2, 17, 33, 100 })
        {
            float[] x = QuantRandom.Floats(m * nIn, rng);
            float[] y0 = QuantRandom.Floats(m * nOut, rng);
            var expected = new float[m * nOut];
            for (int t = 0; t < m; t++)
            {
                for (int r = 0; r < nOut; r++)
                {
                    double s = 0;
                    for (int i = 0; i < nIn; i++)
                    {
                        s += (double)wf[(long)r * nIn + i] * x[t * nIn + i];
                    }
                    expected[t * nOut + r] = (float)s + y0[t * nOut + r];
                }
            }
            using GpuBuffer xb = Buffer<float>(gpu, x, "x");
            using GpuBuffer yb = Buffer<float>(gpu, y0, "y");
            kernels.Gemm(type, wb, nIn, nOut, xb, m, yb, accumulate: true);
            float[] y = Read(gpu, yb, m * nOut);
            double err = QuantRandom.RelError(y, expected);
            output.WriteLine($"{type} m={m}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"{type} m={m}: rel err {err}");
        }
    }

    [SkippableFact]
    public void RmsNormMatchesCpu()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(3);
        int dim = 1024, rows = 5, row0 = 2;
        float[] x = QuantRandom.Floats((rows + row0) * dim, rng, 3f);
        float[] w = QuantRandom.Floats(dim, rng);
        var expected = new float[rows * dim];
        fixed (float* px = x, pw = w, pe = expected)
        {
            for (int r = 0; r < rows; r++)
            {
                CpuOps.RmsNorm(px + (r + row0) * dim, pw, pe + r * dim, dim, 1e-6f);
            }
        }
        using GpuBuffer xb = Buffer<float>(gpu, x, "x");
        using GpuBuffer wb = Buffer<float>(gpu, w, "w");
        using GpuBuffer yb = gpu.CreateBuffer((ulong)(rows * dim * 4), GpuBufferKind.Device, "y");
        kernels.RmsNorm(xb, wb, yb, rows, dim, 1e-6f, row0);
        double err = QuantRandom.RelError(Read(gpu, yb, rows * dim), expected);
        Assert.True(err < 1e-6, $"rel err {err}");
    }

    [SkippableFact]
    public void SiluMulMatchesCpu()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(4);
        int n = 3 * 1024 + 8;
        float[] g = QuantRandom.Floats(n, rng, 6f);
        float[] u = QuantRandom.Floats(n, rng, 2f);
        float[] expected = (float[])g.Clone();
        fixed (float* pe = expected, pu = u)
        {
            CpuOps.SiluMul(pe, pu, n);
        }
        using GpuBuffer gb = Buffer<float>(gpu, g, "g");
        using GpuBuffer ub = Buffer<float>(gpu, u, "u");
        kernels.SiluMul(gb, ub, n);
        double err = QuantRandom.RelError(Read(gpu, gb, n), expected);
        Assert.True(err < 1e-6, $"rel err {err}");
    }

    /// <summary>QK-norm + RoPE + KV store, then attention, against a straightforward CPU computation that mirrors
    /// CpuAttnBlock (CpuOps.RmsNorm, CpuOps.RopeNeox, fp16 cache, optional fp16 rounding of Q).</summary>
    [SkippableTheory]
    [InlineData(1, 0, 64)]
    [InlineData(1, 700, 128)]
    [InlineData(7, 0, 128)]
    [InlineData(70, 300, 128)]
    public void AttentionMatchesCpu(int n, int pos0, int hd)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(n * 1000 + pos0 + hd);
        int nHead = 8, nKv = 2, qDim = nHead * hd, kvDim = nKv * hd, slots = pos0 + n;
        float eps = 1e-6f, freqBase = 1e6f;
        bool roundQ = n < 64;
        float[] q = QuantRandom.Floats(n * qDim, rng, 2f);
        float[] k = QuantRandom.Floats(n * kvDim, rng, 2f);
        float[] v = QuantRandom.Floats(n * kvDim, rng);
        float[] norms = QuantRandom.Floats(2 * hd, rng);
        var rope = new float[slots * hd];
        fixed (float* pr = rope)
        {
            for (int p = 0; p < slots; p++)
            {
                CpuOps.RopeCache(p, hd, freqBase, pr + p * hd);
            }
        }
        // Earlier cache slots: random fp16 contents.
        var kCache = new ushort[slots * kvDim];
        var vCache = new ushort[slots * kvDim];
        for (int i = 0; i < pos0 * kvDim; i++)
        {
            kCache[i] = Fp16.FromFloat((float)(rng.NextDouble() * 2 - 1));
            vCache[i] = Fp16.FromFloat((float)(rng.NextDouble() * 2 - 1));
        }

        using GpuBuffer qb = Buffer<float>(gpu, q, "q");
        using GpuBuffer kb = Buffer<float>(gpu, k, "k");
        using GpuBuffer vb = Buffer<float>(gpu, v, "v");
        using GpuBuffer nb = Buffer<float>(gpu, norms, "norms");
        using GpuBuffer rb = Buffer<float>(gpu, rope, "rope");
        using GpuBuffer kcb = Buffer<ushort>(gpu, kCache, "kc");
        using GpuBuffer vcb = Buffer<ushort>(gpu, vCache, "vc");
        using GpuBuffer ob = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o");
        int maxSlots = 4096;
        using GpuBuffer pb = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(maxSlots, hd), GpuBufferKind.Device, "partials");
        kernels.QkNormRope(qb, kb, vb, nb, rb, kcb, vcb, n, pos0, nHead, nKv, hd, eps, roundQ);
        kernels.Attention(qb, kcb, vcb, ob, pb, maxSlots, n, pos0, nHead, nKv, hd);
        float[] got = Read(gpu, ob, n * qDim);
        ushort[] gotK = gpu.Readback<ushort>(kcb, slots * kvDim);
        ushort[] gotV = gpu.Readback<ushort>(vcb, slots * kvDim);
        float[] gotQ = gpu.Readback<float>(qb, n * qDim);

        // CPU reference.
        fixed (float* pq = q, pk = k, pn = norms, pr = rope)
        {
            for (int t = 0; t < n; t++)
            {
                for (int h = 0; h < nHead + nKv; h++)
                {
                    float* head = h < nHead ? pq + t * qDim + h * hd : pk + t * kvDim + (h - nHead) * hd;
                    CpuOps.RmsNorm(head, h < nHead ? pn : pn + hd, head, hd, eps);
                    CpuOps.RopeNeox(head, pr + (pos0 + t) * hd, hd);
                    if (h < nHead && roundQ)
                    {
                        for (int d = 0; d < hd; d++)
                        {
                            head[d] = (float)(Half)head[d];
                        }
                    }
                }
            }
        }
        for (int t = 0; t < n; t++)
        {
            for (int i = 0; i < kvDim; i++)
            {
                kCache[(pos0 + t) * kvDim + i] = Fp16.FromFloat(k[t * kvDim + i]);
                vCache[(pos0 + t) * kvDim + i] = Fp16.FromFloat(v[t * kvDim + i]);
            }
        }
        int kMismatch = 0;
        for (int i = 0; i < kCache.Length; i++)
        {
            if (Math.Abs(Fp16.ToFloat(kCache[i]) - Fp16.ToFloat(gotK[i])) > 2e-3f)
            {
                kMismatch++;
            }
        }
        Assert.Equal(0, kMismatch);
        Assert.Equal(vCache, gotV);
        // Q: fp32 differences only, plus occasional one-ulp fp16 rounding flips when rounded.
        double qErr = QuantRandom.RelError(gotQ, q);
        output.WriteLine($"Q rel err {qErr:E2}");
        Assert.True(qErr < (roundQ ? 1e-3 : 1e-5), $"Q rel err {qErr}");

        // Attention itself, on exactly the inputs the GPU used.
        q = gotQ;
        kCache = gotK;
        vCache = gotV;

        var expected = new float[n * qDim];
        float scale = 1f / MathF.Sqrt(hd);
        for (int t = 0; t < n; t++)
        {
            int len = pos0 + t + 1;
            for (int h = 0; h < nHead; h++)
            {
                int kvh = h / (nHead / nKv);
                var s = new double[len];
                double max = double.NegativeInfinity;
                for (int j = 0; j < len; j++)
                {
                    double dot = 0;
                    for (int d = 0; d < hd; d++)
                    {
                        dot += q[t * qDim + h * hd + d] * Fp16.ToFloat(kCache[j * kvDim + kvh * hd + d]);
                    }
                    s[j] = dot * scale;
                    max = Math.Max(max, s[j]);
                }
                double sum = 0;
                for (int j = 0; j < len; j++)
                {
                    s[j] = Math.Exp(s[j] - max);
                    sum += s[j];
                }
                for (int d = 0; d < hd; d++)
                {
                    double o = 0;
                    for (int j = 0; j < len; j++)
                    {
                        o += s[j] * Fp16.ToFloat(vCache[j * kvDim + kvh * hd + d]);
                    }
                    expected[t * qDim + h * hd + d] = (float)(o / sum);
                }
            }
        }
        double err = QuantRandom.RelError(got, expected);
        output.WriteLine($"n {n} pos0 {pos0} hd {hd}: rel err {err:E2}");
        Assert.True(err < 1e-5, $"rel err {err}");
    }

    [SkippableFact]
    public void BindingsAreChecked()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        using GpuBuffer a = gpu.CreateBuffer(1024, GpuBufferKind.Device, "a");
        using GpuBuffer b = gpu.CreateBuffer(64, GpuBufferKind.Device, "b");
        // Too short output range.
        Assert.ThrowsAny<ArgumentException>(() => kernels.SiluMul(b, a, 32));
        // Same buffer as SRV and UAV.
        Assert.ThrowsAny<ArgumentException>(() => kernels.SiluMul(a.Slice(0, 512), a.Slice(512, 512), 64));
        // Wrong constant count straight through Dispatch.
        Assert.ThrowsAny<ArgumentException>(() =>
            gpu.Dispatch(gpu.GetKernel("silu_mul.hlsl"), 1, 1, 1, [1u], [a], [b]));
        gpu.DiscardPendingWork();
    }

    [SkippableFact]
    public void TransfersDoNotFlushTheOpenList()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        float[] g = Enumerable.Repeat(1f, 64).ToArray();
        float[] u = Enumerable.Repeat(2f, 64).ToArray();
        using GpuBuffer gb = Buffer<float>(gpu, g, "g");
        using GpuBuffer ub = Buffer<float>(gpu, u, "u");
        using GpuBuffer other = Buffer<float>(gpu, u, "other");
        kernels.SiluMul(gb, ub, 64);
        Assert.True(gpu.HasPendingWork);
        // Reading a buffer the open list writes must fail rather than return stale data.
        Assert.Throws<InvalidOperationException>(() => gpu.Readback<float>(gb, 64));
        // Transfers of unrelated buffers leave the open list alone.
        float[] o = gpu.Readback<float>(other, 64);
        Assert.Equal(2f, o[0]);
        Assert.True(gpu.HasPendingWork);
        ulong fence = gpu.Submit();
        gpu.Wait(fence);
        float[] r = gpu.Readback<float>(gb, 64);
        Assert.Equal(1f / (1f + MathF.Exp(-1f)) * 2f, r[0], 5);
    }

    [SkippableFact]
    public void DisposedBufferIsReleasedAfterUse()
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        GpuBuffer g = gpu.CreateBuffer(1024, GpuBufferKind.Device, "g");
        using GpuBuffer u = gpu.CreateBuffer(1024, GpuBufferKind.Device, "u");
        kernels.SiluMul(g, u, 256);
        g.Dispose(); // recorded but not submitted: must survive until the work completes
        Assert.Throws<ObjectDisposedException>(() => kernels.SiluMul(g, u, 256));
        gpu.Flush();
    }
}
