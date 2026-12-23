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

    /// <summary>Every <see cref="Int8GemmTilePath"/> against the exact product on a shape where each takes another tile;
    /// the long stages give the bits of the default.</summary>
    [SkippableTheory]
    [MemberData(nameof(Types))]
    public void Int8GemmTilePathsMatchTheExactProduct(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        GpuDevice gpu = Require();
        using GpuBuffer scratch = gpu.CreateBuffer(8UL << 20, GpuBufferKind.Device, "gemm-scratch");
        using GpuBuffer quant = gpu.CreateBuffer(4UL << 20, GpuBufferKind.Device, "gemm-q8");
        var rng = new Random(81 + (int)type);
        const int nIn = 3072, nOut = 300, m = 65; // 300: the last 44 columns run the narrow tile
        byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
        float[] x = GridFloats(m * nIn, rng, GpuKernels.ActivationBlock(type));
        float[] expected = Reference(QuantRandom.Dequantize(type, w, nIn, nOut), x, m, nIn, nOut);
        using GpuBuffer wb = Buffer<byte>(gpu, w, "w");
        using GpuBuffer xb = Buffer<float>(gpu, x, "x");
        using GpuBuffer yb = gpu.CreateBuffer((ulong)m * nOut * 4, GpuBufferKind.Device, "y");
        var results = new Dictionary<Int8GemmTilePath, float[]>();
        foreach (Int8GemmTilePath path in Enum.GetValues<Int8GemmTilePath>())
        {
            var kernels = new GpuKernels(gpu, KernelPaths.Defaults(gpu.Caps) with { Int8GemmTiles = path, ComputeUnits = 1 })
            {
                GemmScratch = scratch, QuantScratch = quant,
            };
            kernels.Gemm(type, wb, nIn, nOut, xb, m, yb);
            results[path] = Read(gpu, yb, m * nOut);
            double err = ErrorMetrics.MaxRel(results[path], expected);
            output.WriteLine($"{type} {path}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"{type} {path}: rel err {err}");
        }
        Assert.Equal(results[Int8GemmTilePath.Split16], results[Int8GemmTilePath.Split16LongStages]);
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
        foreach (ExpertTileRun shape in from bm in new[] { 16, 32, 48, 64 }
                                        from bn in new[] { 64, 128 }
                                        from nb in new[] { 1, 2, 4 }
                                        select new ExpertTileRun(bm, bn, nb, 0, 1))
        {
            // Two runs, as the mixed tile paths record them.
            gpu.Upload(yb, new float[pairs * nOut].AsSpan());
            kr.GemmExpert(type, ExpertPages.Single(page, stride), 0, nIn, nOut, xb, pairs, 1, tb, orderOffset,
                order.Length, [shape, new ExpertTileRun(16, 64, 2, 1, 3)], pairs, yb);
            kr.GemmExpert(type, ExpertPages.Single(page, stride), 0, nIn, nOut, xb, pairs, 1, tb, orderOffset,
                order.Length, [shape with { Tile0 = 1, Tiles = 3 }], pairs, yb);
            gpu.Flush();
            float[] got = gpu.Readback<float>(yb, pairs * nOut);
            foreach (int p in new[] { 0, 1, 3, 4, 5 })
            {
                float[] want = Reference(wf[slotOf[p]], x[(p * nIn)..((p + 1) * nIn)], 1, nIn, nOut);
                double err = ErrorMetrics.L2Rel(got.AsSpan(p * nOut, nOut), want);
                Assert.True(err < 1e-5, $"{type} {shape} pair {p}: err {err}");
            }
        }
    }

    /// <summary>The SwiGLU over expert tiles gives the bits of the whole-batch SwiGLU, as fp32 rows and quantized (then
    /// the bits of quant_q8_1.hlsl), for the pairs of its tiles, and writes no other row; fused and split gate and up,
    /// with and without LoRA terms.</summary>
    [SkippableTheory]
    [InlineData(0, false, false)]
    [InlineData(32, false, false)]
    [InlineData(256, false, false)]
    [InlineData(0, true, true)]
    [InlineData(32, true, true)]
    [InlineData(256, true, false)]
    [InlineData(256, false, true)]
    public void SwigluOverTilesMatchesTheWholeBatch(int block, bool split, bool lora)
    {
        GpuDevice gpu = Require();
        const int nff = 768, pairs = 100;
        GgmlType type = block == 256 ? GgmlType.Q4_K : GgmlType.Q8_0;
        var rng = new Random(71 + block);
        float[] gu = QuantRandom.Floats(pairs * nff * 2, rng), terms = QuantRandom.Floats(pairs * nff * 2, rng);
        gu.AsSpan(5 * nff, 64).Clear(); // blocks whose largest magnitude is 0
        // Pairs 0..99 in a shuffled order; the last 7 of it are in no tile.
        uint[] order = [.. Enumerable.Range(0, pairs).Select(i => (uint)(i * 37 % pairs))];
        const int live = pairs - 7;
        uint[] tiles = [0, 0, 5, 0, 5, 24, 0, 29, 64];
        const ulong orderOffset = 9 * 4;
        ulong quantBytes = GpuKernels.QuantizedActivationBytes(pairs, nff);
        using GpuBuffer gb = Buffer<float>(gpu, gu, "gu");
        using GpuBuffer lb = Buffer<float>(gpu, terms, "terms");
        using GpuBuffer tb = Buffer<uint>(gpu, [.. tiles, .. order], "table");
        using GpuBuffer want = gpu.CreateBuffer((ulong)pairs * nff * 4, GpuBufferKind.Device, "want");
        using GpuBuffer got = Buffer<float>(gpu, new float[pairs * nff], "got");
        using GpuBuffer quant = gpu.CreateBuffer(2 * quantBytes, GpuBufferKind.Device, "gemm-q8");
        gpu.Upload(quant, new byte[2 * quantBytes]);
        var kr = new GpuKernels(gpu) { QuantScratch = quant };
        ExpertTileRun[] runs = [new(16, 0, 0, 0, 1), new(32, 0, 0, 1, 1), new(64, 0, 0, 2, 1)];
        GpuBufferRange? d = lora ? new GpuBufferRange?(lb) : new GpuBufferRange?();
        kr.MoeSwiglu(gb, want, pairs, nff, split, d);
        GpuKernels.QuantizedRows? a = block == 0 ? null : kr.QuantizedPlace(pairs, nff, type, 0);
        kr.MoeSwigluTiles(gb, got, a, pairs, nff, tb, orderOffset, runs, split, d);
        if (block != 0)
        {
            kr.Quantize(want, pairs, nff, kr.QuantizedPlace(pairs, nff, type, quantBytes)!.Value);
        }
        gpu.Flush();
        void SameRows<T>(T[] x, T[] y, int offset, int row, string what) where T : unmanaged, IEquatable<T>
        {
            for (int i = 0; i < pairs; i++)
            {
                int p = (int)order[i] * row + offset;
                Assert.True(x.AsSpan(p, row).SequenceEqual(i < live ? y.AsSpan(p, row) : new T[row]),
                    $"{what}: pair {order[i]} ({(i < live ? "in" : "outside")} the tiles)");
            }
        }
        if (block == 0)
        {
            SameRows(gpu.Readback<int>(got, pairs * nff), gpu.Readback<int>(want, pairs * nff), 0, nff, "fp32");
            return;
        }
        byte[] q = gpu.Readback<byte>(quant, (int)quantBytes), r = gpu.Readback<byte>(quant, (int)quantBytes, quantBytes);
        SameRows(q, r, 0, nff, "int8");
        SameRows(q, r, pairs * nff, nff / 4, "scales");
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
