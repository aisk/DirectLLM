using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.TestSupport;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.GpuTestData;

namespace DirectLLM.Tests;

/// <summary>The int8 prefill GEMMs (gemm_q8.hlsl, gemm_q8_expert.hlsl over quant_q8_1.hlsl). On activations that
/// already lie on the int8 grid of the type's activation blocks (<see cref="GpuKernels.ActivationBlock"/>) the
/// quantization is exact, so every tile, split and weight unpacking must
/// match a double-precision reference as closely as the fp32 GEMM does; on random activations they must stay within
/// the int8 rounding of the fp32 GEMM.</summary>
public abstract class Int8GemmChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    public static TheoryData<Enum> Types => new()
    {
        GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.IQ4_NL,
    };

    /// <summary>Activations exactly representable per block of <paramref name="block"/> as d * q with max |q| = 127
    /// and d an fp16 value (the Q8_0 scales are stored as fp16).</summary>
    private static float[] GridFloats(int n, Random rng, int block)
    {
        var x = new float[n];
        for (int b = 0; b < n / block; b++)
        {
            float d = (float)(Half)(0.002 + rng.NextDouble() * 0.03);
            int peak = rng.Next(block);
            for (int i = 0; i < block; i++)
            {
                int q = i == peak ? (rng.Next(2) == 0 ? 127 : -127) : rng.Next(-127, 128);
                x[b * block + i] = q * d;
            }
        }
        return x;
    }

    private static float[] Reference(float[] wf, float[] x, int m, int nIn, int nOut) =>
        Array.ConvertAll(Fp64Reference.MatMul(x, wf, m, nIn, nOut), s => (float)s);

    private GpuDevice Require()
    {
        GpuDevice gpu = fixture.Require();
        Skip.IfNot(gpu.SupportsInt8Dot, $"shader model {gpu.ShaderModel}: no int8 dot products");
        return gpu;
    }

    /// <summary>Every tile and split-K factor on odd shapes, plain and accumulating, against the exact product.</summary>
    [SkippableTheory]
    [MemberData(nameof(Types))]
    public void Int8GemmTilesMatchCpuOnGridActivations(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        GpuDevice gpu = Require();
        using GpuBuffer scratch = gpu.CreateBuffer(8UL << 20, GpuBufferKind.Device, "gemm-scratch");
        using GpuBuffer quant = gpu.CreateBuffer(4UL << 20, GpuBufferKind.Device, "gemm-q8");
        var kernels = new GpuKernels(gpu) { GemmScratch = scratch, QuantScratch = quant };
        Assert.True(kernels.Int8Gemm);
        var rng = new Random(21 + (int)type);
        int g = GpuKernels.RowGranularity(type);
        foreach ((int nIn, int nOut, int m) in new[] { (5 * Math.Max(g, 256), 200, 37), (3 * g, 67, 130), (7 * g, 130, 9) })
        {
            byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
            float[] wf = QuantRandom.Dequantize(type, w, nIn, nOut);
            float[] x = GridFloats(m * nIn, rng, GpuKernels.ActivationBlock(type));
            float[] y0 = QuantRandom.Floats(m * nOut, rng);
            float[] expected = Reference(wf, x, m, nIn, nOut);
            float[] expectedAcc = expected.Select((e, i) => e + y0[i]).ToArray();
            using GpuBuffer wb = Buffer<byte>(gpu, w, "w");
            using GpuBuffer xb = Buffer<float>(gpu, x, "x");
            float[] yInit = [.. y0, 1f, 2f, 3f, 4f];
            using GpuBuffer yb = Buffer<float>(gpu, yInit, "y");
            void Check(GemmTile tile, float[] want, string what)
            {
                float[] got = Read(gpu, yb, yInit.Length);
                double err = ErrorMetrics.MaxRel(got.AsSpan(0, m * nOut), want);
                Assert.True(err < 1e-5, $"{type} {nIn}x{nOut} m={m} {tile} {what}: rel err {err}");
                Assert.True(got.AsSpan(m * nOut).SequenceEqual(yInit.AsSpan(m * nOut)), $"{tile} {what}: wrote past Y");
                gpu.Upload(yb, yInit.AsSpan());
            }
            foreach (int bm in new[] { 16, 32, 64, 128 })
            {
                foreach (int bn in new[] { 64, 128 })
                {
                    foreach (int split in new[] { 1, 3 })
                    {
                        var tile = new GemmTile(bm, bn, split);
                        kernels.GemmTileOverride = (_, _, _) => tile;
                        kernels.Gemm(type, wb, nIn, nOut, xb, m, yb);
                        Check(tile, expected, "store");
                        kernels.Gemm(type, wb, nIn, nOut, xb, m, yb, accumulate: true);
                        Check(tile, expectedAcc, "accumulate");
                    }
                }
            }
            output.WriteLine($"{type} {nIn}x{nOut} m={m}: ok");
        }
    }

    /// <summary>On random activations the int8 GEMM stays within int8 rounding of the fp32 dequant GEMM.</summary>
    [SkippableTheory]
    [MemberData(nameof(Types))]
    public void Int8GemmIsCloseToFp32Gemm(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        GpuDevice gpu = Require();
        using GpuBuffer scratch = gpu.CreateBuffer(16UL << 20, GpuBufferKind.Device, "gemm-scratch");
        using GpuBuffer quant = gpu.CreateBuffer(4UL << 20, GpuBufferKind.Device, "gemm-q8");
        var kernels = new GpuKernels(gpu) { GemmScratch = scratch, QuantScratch = quant };
        var rng = new Random(31 + (int)type);
        const int nIn = 2048, nOut = 384, m = 160;
        byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
        float[] x = QuantRandom.Floats(m * nIn, rng);
        using GpuBuffer wb = Buffer<byte>(gpu, w, "w");
        using GpuBuffer xb = Buffer<float>(gpu, x, "x");
        using GpuBuffer yf = gpu.CreateBuffer((ulong)m * nOut * 4, GpuBufferKind.Device, "y-fp32");
        using GpuBuffer yq = gpu.CreateBuffer((ulong)m * nOut * 4, GpuBufferKind.Device, "y-int8");
        kernels.With(kernels.Paths with { Int8Classes = Int8GemmClass.None }).Gemm(type, wb, nIn, nOut, xb, m, yf);
        kernels.With(kernels.Paths with { Int8Classes = Int8GemmClass.All }).Gemm(type, wb, nIn, nOut, xb, m, yq);
        double err = ErrorMetrics.L2Rel(Read(gpu, yq, m * nOut), Read(gpu, yf, m * nOut));
        output.WriteLine($"{type}: rms rel err int8 vs fp32 {err:E2}");
        Assert.True(err < 1e-2, $"{type}: rms rel err {err}");
    }

    /// <summary>Back-to-back GEMMs over one X reuse its quantized copy; a write to X in between (an upload, a
    /// dispatch, or the previous GEMM's Y overlapping X), or dropped work, quantizes it again.</summary>
    [SkippableFact]
    public void QuantizedActivationsAreReusedOnlyWhileXIsUnchanged()
    {
        GpuDevice gpu = Require();
        using GpuBuffer scratch = gpu.CreateBuffer(8UL << 20, GpuBufferKind.Device, "gemm-scratch");
        using GpuBuffer quant = gpu.CreateBuffer(4UL << 20, GpuBufferKind.Device, "gemm-q8");
        var kernels = new GpuKernels(gpu) { GemmScratch = scratch, QuantScratch = quant };
        var rng = new Random(41);
        const GgmlType type = GgmlType.Q8_0;
        const int nIn = 256, nOut = 64, m = 32;
        byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
        float[] wf = QuantRandom.Dequantize(type, w, nIn, nOut);
        float[] x1 = GridFloats(m * nIn, rng, 32), x2 = GridFloats(m * nIn, rng, 32);
        using GpuBuffer wb = Buffer<byte>(gpu, w, "w");
        // X, and a Y beside it in the same buffer.
        using GpuBuffer xy = gpu.CreateBuffer((ulong)m * (nIn + nOut) * 4, GpuBufferKind.Device, "xy");
        GpuBufferRange xr = xy.Slice(0, (ulong)m * nIn * 4);
        GpuBufferRange beside = xy.Slice((ulong)m * nIn * 4, (ulong)m * nOut * 4);
        GpuBufferRange over = xy.Slice(0, (ulong)m * nOut * 4);
        using GpuBuffer yb = gpu.CreateBuffer((ulong)m * nOut * 4, GpuBufferKind.Device, "y");
        float[] Get(GpuBuffer b, ulong offset)
        {
            gpu.Flush();
            return gpu.Readback<float>(b, m * nOut, offset);
        }
        void Expect(float[] got, float[] x, string what)
        {
            double err = ErrorMetrics.MaxRel(got, Reference(wf, x, m, nIn, nOut));
            Assert.True(err < 1e-5, $"{what}: rel err {err}");
        }

        gpu.Upload(xy, x1.AsSpan());
        kernels.Gemm(type, wb, nIn, nOut, xr, m, yb);
        kernels.Gemm(type, wb, nIn, nOut, xr, m, yb, accumulate: true);
        Expect(Get(yb, 0).Select(v => v / 2).ToArray(), x1, "reused");
        gpu.Upload(xy, x2.AsSpan());
        kernels.Gemm(type, wb, nIn, nOut, xr, m, yb);
        Expect(Get(yb, 0), x2, "after an upload to X");
        // Dropped work never quantized X: the next GEMM must quantize it again.
        gpu.Upload(xy, x1.AsSpan());
        kernels.Gemm(type, wb, nIn, nOut, xr, m, yb);
        gpu.DiscardPendingWork();
        kernels.Gemm(type, wb, nIn, nOut, xr, m, yb);
        Expect(Get(yb, 0), x1, "after discarded work");
        gpu.Upload(xy, x2.AsSpan());
        // Y beside X in one buffer leaves X as it is.
        kernels.Gemm(type, wb, nIn, nOut, xr, m, beside);
        kernels.Gemm(type, wb, nIn, nOut, xr, m, yb);
        Expect(Get(xy, (ulong)m * nIn * 4), x2, "Y beside X");
        Expect(Get(yb, 0), x2, "after Y beside X");
        // Y over X: the next GEMM must see the new X (compare with the fp32 GEMM of the same X).
        kernels.Gemm(type, wb, nIn, nOut, xr, m, over);
        kernels.Gemm(type, wb, nIn, nOut, xr, m, yb);
        float[] int8 = Get(yb, 0);
        kernels.With(kernels.Paths with { Int8Classes = Int8GemmClass.None }).Gemm(type, wb, nIn, nOut, xr, m, yb);
        double err = ErrorMetrics.L2Rel(int8, Get(yb, 0));
        Assert.True(err < 2e-2, $"after Y over X: rms rel err {err} against the fp32 GEMM of the new X");
    }

    public static TheoryData<Enum> ExpertTypes => new()
    {
        GgmlType.Q4_0, GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.IQ4_NL,
    };

    /// <summary>The grouped expert GEMM over a tile table, on grid activations, against the exact product.</summary>
    [SkippableTheory]
    [MemberData(nameof(ExpertTypes))]
    public void Int8ExpertGemmMatchesReference(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        GpuDevice gpu = Require();
        const int nIn = 512, nOut = 72, experts = 3, pairs = 6;
        var rng = new Random(51 + (int)type);
        ulong matBytes = GpuKernels.WeightBytes(type, nIn, nOut);
        ulong stride = (matBytes + GpuKernels.WeightTailPadding + 255) & ~255UL;
        var slots = new byte[stride * experts];
        var wf = new float[experts][];
        for (int e = 0; e < experts; e++)
        {
            byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
            w.CopyTo(slots, (long)stride * e);
            wf[e] = QuantRandom.Dequantize(type, w, nIn, nOut);
        }
        float[] x = GridFloats(pairs * nIn, rng, GpuKernels.ActivationBlock(type));
        uint[] slotOf = [2, 0, ExpertPages.Skip, 1, 2, 2];
        uint[] order = [1, 3, 0, 4, 5];
        uint[] tiles = [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 4, 1];
        const ulong orderOffset = 64;
        var tableData = new uint[64];
        tiles.CopyTo(tableData, 0);
        order.CopyTo(tableData, (int)(orderOffset / 4));
        using GpuBuffer page = gpu.CreateBuffer((ulong)slots.Length, GpuBufferKind.Device, "slots");
        using GpuBuffer xb = gpu.CreateBuffer((ulong)x.Length * 4, GpuBufferKind.Device, "x");
        using GpuBuffer tb = gpu.CreateBuffer(256, GpuBufferKind.Device, "table");
        using GpuBuffer yb = gpu.CreateBuffer((ulong)pairs * nOut * 4, GpuBufferKind.Device, "y");
        using GpuBuffer quant = gpu.CreateBuffer(1UL << 20, GpuBufferKind.Device, "gemm-q8");
        gpu.Upload(page, slots);
        gpu.Upload(xb, x.AsSpan());
        gpu.Upload(tb, tableData.AsSpan());
        var kr = new GpuKernels(gpu) { QuantScratch = quant };
        foreach (int bm in new[] { 16, 32, 64 })
        {
            kr.GemmExpert(type, ExpertPages.Single(page, stride), 0, nIn, nOut, xb, pairs, 1, tb, orderOffset,
                order.Length, tiles: 4, bm: bm, pairs, yb);
            gpu.Flush();
            float[] got = gpu.Readback<float>(yb, pairs * nOut);
            foreach (int p in new[] { 0, 1, 3, 4, 5 })
            {
                float[] want = Reference(wf[slotOf[p]], x[(p * nIn)..((p + 1) * nIn)], 1, nIn, nOut);
                double err = ErrorMetrics.L2Rel(got.AsSpan(p * nOut, nOut), want);
                Assert.True(err < 1e-5, $"{type} BM {bm} pair {p}: err {err}");
            }
        }
    }
}

/// <summary><see cref="Int8GemmChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class Int8GemmGpuTests(GpuFixture fixture, ITestOutputHelper output) : Int8GemmChecks(fixture, output);

/// <summary><see cref="Int8GemmChecks"/> on WARP: shader model 6.4, so the int8 dot products run
/// (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class Int8GemmWarpTests(WarpFixture fixture, ITestOutputHelper output) : Int8GemmChecks(fixture, output);
