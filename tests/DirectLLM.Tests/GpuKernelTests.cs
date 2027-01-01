using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.GpuTestData;

namespace DirectLLM.Tests;

public abstract unsafe class KernelChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    public static TheoryData<Enum> MatTypes => new()
    {
        GgmlType.F32, GgmlType.F16, GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.Q4_1, GgmlType.Q5_0,
        GgmlType.Q5_1, GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.IQ3_XXS, GgmlType.IQ3_S,
        GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S, GgmlType.MXFP4,
    };

    [SkippableTheory]
    [MemberData(nameof(MatTypes))]
    public void MatVecMatchesCpu(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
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
            double err = ErrorMetrics.MaxRel(y, expected);
            output.WriteLine($"{type} {nIn}x{nOut}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"{type} {nIn}x{nOut}: rel err {err}");

            // Accumulate mode adds to y.
            gpu.Upload(yb, y0.AsSpan());
            kernels.MatVec(type, wb, nIn, nOut, xb, yb, accumulate: true);
            float[] ya = Read(gpu, yb, nOut);
            var expectedAcc = expected.Select((e, i) => e + y0[i]).ToArray();
            Assert.True(ErrorMetrics.MaxRel(ya, expectedAcc) < 1e-5, $"{type} accumulate");
        }
    }

    [SkippableTheory]
    [MemberData(nameof(MatTypes))]
    public void GemmMatchesCpu(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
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
            double err = ErrorMetrics.MaxRel(y, expected);
            output.WriteLine($"{type} m={m}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"{type} m={m}: rel err {err}");
        }
    }

    public static TheoryData<Enum> GemmTileTypes => new()
    {
        GgmlType.F32, GgmlType.F16, GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.Q2_K, GgmlType.Q3_K,
        GgmlType.IQ2_XXS, GgmlType.MXFP4,
    };

    /// <summary>Every GEMM tile and split-K factor against a CPU reference on odd shapes (partial M and N tiles,
    /// split lengths that don't divide n_in), plain and accumulating.</summary>
    [SkippableTheory]
    [MemberData(nameof(GemmTileTypes))]
    public void GemmTilesAndSplitKMatchCpu(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        GpuDevice gpu = fixture.Require();
        using GpuBuffer scratch = gpu.CreateBuffer(4UL << 20, GpuBufferKind.Device, "gemm-scratch");
        var kernels = new GpuKernels(gpu) { GemmScratch = scratch };
        var rng = new Random(11 + (int)type);
        int g = GpuKernels.RowGranularity(type);
        foreach ((int nIn, int nOut, int m) in new[] { (5 * Math.Max(g, 256), 200, 37), (3 * g, 67, 130), (7 * g, 130, 9) })
        {
            byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
            float[] wf = QuantRandom.Dequantize(type, w, nIn, nOut);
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
                    expected[t * nOut + r] = (float)s;
                }
            }
            float[] expectedAcc = expected.Select((e, i) => e + y0[i]).ToArray();
            using GpuBuffer wb = Buffer<byte>(gpu, w, "w");
            using GpuBuffer xb = Buffer<float>(gpu, x, "x");
            // Y plus 4 guard floats right behind it: no variant may write past m x n_out.
            float[] yInit = [.. y0, 1f, 2f, 3f, 4f];
            using GpuBuffer yb = Buffer<float>(gpu, yInit, "y");
            void Check(GemmTile tile, float[] want, string what)
            {
                float[] got = Read(gpu, yb, yInit.Length);
                double err = ErrorMetrics.MaxRel(got.AsSpan(0, m * nOut).ToArray(), want);
                Assert.True(err < 1e-5, $"{type} {nIn}x{nOut} m={m} {tile} {what}: rel err {err}");
                Assert.True(got.AsSpan(m * nOut).SequenceEqual(yInit.AsSpan(m * nOut)), $"{tile} {what}: wrote past Y");
                gpu.Upload(yb, yInit.AsSpan());
            }
            foreach (int bm in new[] { 16, 32, 64, 128 })
            {
                foreach (int bn in new[] { 64, 128 })
                {
                    foreach (int split in new[] { 1, 2, 3, 5 })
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

    /// <summary>Split-K sums its parts in a fixed order: repeated runs give bitwise identical results.</summary>
    [SkippableFact]
    public void GemmSplitKIsDeterministic()
    {
        GpuDevice gpu = fixture.Require();
        using GpuBuffer scratch = gpu.CreateBuffer(16UL << 20, GpuBufferKind.Device, "gemm-scratch");
        var kernels = new GpuKernels(gpu)
        {
            GemmScratch = scratch, GemmTileOverride = (_, _, _) => new GemmTile(64, 64, 6),
        };
        var rng = new Random(5);
        int nIn = 4096, nOut = 512, m = 128;
        byte[] w = QuantRandom.Weights(GgmlType.Q4_K, nIn, nOut, rng);
        using GpuBuffer wb = Buffer<byte>(gpu, w, "w");
        using GpuBuffer xb = Buffer<float>(gpu, QuantRandom.Floats(m * nIn, rng), "x");
        using GpuBuffer yb = gpu.CreateBuffer((ulong)(m * nOut * 4), GpuBufferKind.Device, "y");
        float[]? first = null;
        for (int run = 0; run < 5; run++)
        {
            kernels.Gemm(GgmlType.Q4_K, wb, nIn, nOut, xb, m, yb);
            float[] y = Read(gpu, yb, m * nOut);
            first ??= y;
            Assert.True(first.AsSpan().SequenceEqual(y), $"run {run} differs");
        }
    }

    /// <summary>The built-in tile choice uses a kernel variant that exists and splits K only within the scratch.</summary>
    [Theory]
    [InlineData(16, 1024, 4096)]
    [InlineData(128, 1024, 4096)]
    [InlineData(128, 512, 2048)]
    [InlineData(512, 12288, 4096)]
    [InlineData(2048, 4096, 12288)]
    [InlineData(7, 100, 256)]
    [InlineData(16, 64, 65536)]     // long K, one output tile: would ask for 256 parts
    [InlineData(1, 128, 131072)]
    public void ChooseGemmTileStaysInBounds(int m, int nOut, int nIn)
    {
        foreach ((ulong scratch, int cus) in new[] { (0UL, 60), (1UL << 20, 60), (64UL << 20, 60), (64UL << 20, 132) })
        {
            GemmTile t = GpuKernels.ChooseGemmTile(m, nOut, nIn, 256, cus, scratch);
            Assert.Contains(t.Bm, new[] { 16, 32, 64, 128 });
            Assert.Contains(t.Bn, new[] { 64, 128 });
            Assert.InRange(t.SplitK, 1, Math.Max(1, Math.Min(GpuKernels.MaxGemmSplits, nIn / 256)));
            Assert.True(t.SplitK == 1 || (ulong)t.SplitK * (ulong)m * (ulong)nOut * 4 <= scratch, $"{t} scratch {scratch}");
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
        double err = ErrorMetrics.MaxRel(Read(gpu, yb, rows * dim), expected);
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
        double err = ErrorMetrics.MaxRel(Read(gpu, gb, n), expected);
        Assert.True(err < 1e-6, $"rel err {err}");
    }

    /// <summary>QK-norm + RoPE + KV store, then attention, against a straightforward CPU computation that mirrors
    /// CpuDenseAttention (CpuOps.RmsNorm, CpuOps.RopeNeox, fp16 cache).</summary>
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
        // The prologue reading Q from another buffer (a stacked projection) writes the same bits as in place.
        using GpuBuffer qIn = Buffer<float>(gpu, q, "q in");
        using GpuBuffer qOut = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "q out");
        using GpuBuffer kc2 = Buffer<ushort>(gpu, kCache, "kc2");
        using GpuBuffer vc2 = Buffer<ushort>(gpu, vCache, "vc2");
        kernels.QkNormRope(qOut, kb, vb, nb, rb, kc2, vc2, n, pos0, nHead, nKv, hd, eps, qIn: qIn);
        kernels.QkNormRope(qb, kb, vb, nb, rb, kcb, vcb, n, pos0, nHead, nKv, hd, eps);
        kernels.Attention(qb, kcb, vcb, ob, pb, maxSlots, n, pos0, nHead, nKv, hd);
        float[] got = Read(gpu, ob, n * qDim);
        ushort[] gotK = gpu.Readback<ushort>(kcb, slots * kvDim);
        ushort[] gotV = gpu.Readback<ushort>(vcb, slots * kvDim);
        float[] gotQ = gpu.Readback<float>(qb, n * qDim);
        Assert.Equal(gotQ.Select(BitConverter.SingleToInt32Bits), gpu.Readback<float>(qOut, n * qDim).Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(gotK, gpu.Readback<ushort>(kc2, slots * kvDim));
        Assert.Equal(gotV, gpu.Readback<ushort>(vc2, slots * kvDim));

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
        // Q: fp32 differences only.
        double qErr = ErrorMetrics.MaxRel(gotQ, q);
        output.WriteLine($"Q rel err {qErr:E2}");
        Assert.True(qErr < 1e-5, $"Q rel err {qErr}");

        // Attention itself, on exactly the inputs the GPU used.
        q = gotQ;
        kCache = gotK;
        vCache = gotV;

        float[] expected = Fp64Reference.CausalAttention(q, kCache, vCache, n, pos0, nHead, nKv, hd);
        double err = ErrorMetrics.MaxRel(got, expected);
        output.WriteLine($"n {n} pos0 {pos0} hd {hd}: rel err {err:E2}");
        Assert.True(err < 1e-5, $"rel err {err}");
    }

    /// <summary>attn_group.hlsl with every wave reduction the device runs (tree, pinned 32, pinned 64: its softmax's
    /// WaveActiveMax needs a wave to be one head's 32 consecutive cells), decode and a causal batch, every group size.</summary>
    [SkippableTheory]
    [InlineData(0)]
    [InlineData(32)]
    [InlineData(64)]
    public void GroupedAttentionMatchesPerHeadWithEveryWaveReduction(int wave)
    {
        GroupedAttentionMatchesPerHead(16, 2, 256, 1, 2049, wave);
        GroupedAttentionMatchesPerHead(32, 8, 128, 70, 300, wave);
        GroupedAttentionMatchesPerHead(32, 4, 128, 3, 600, wave);
        GroupedAttentionMatchesPerHead(32, 2, 128, 1, 1000, wave);
    }

    /// <summary>The per-GQA-group kernel (attn_group.hlsl) against the per-head one (attn.hlsl) on the same fp16
    /// cache: decode at key counts around its 32-key tiles and chunks up to a long context, and causal batches, for
    /// the group sizes and head dims of the Qwen3 and Qwen3.5 models. The summation order differs, so the outputs
    /// agree to fp32 rounding, not bit for bit.</summary>
    [SkippableTheory]
    [InlineData(32, 8, 128, 1, 0)]       // Qwen3-8B
    [InlineData(32, 8, 128, 1, 31)]
    [InlineData(32, 8, 128, 1, 32)]
    [InlineData(32, 8, 128, 1, 8191)]
    [InlineData(32, 8, 128, 1, 32767)]
    [InlineData(32, 4, 128, 1, 4100)]    // Qwen3-30B-A3B
    [InlineData(32, 4, 128, 1, 32767)]
    [InlineData(32, 2, 128, 1, 4095)]    // Muse Glimmer
    [InlineData(32, 2, 128, 1, 32767)]
    [InlineData(32, 2, 128, 3, 600)]
    [InlineData(16, 2, 256, 1, 2049)]    // Qwen3.5-35B-A3B, Qwen4
    [InlineData(16, 2, 256, 1, 40000)]
    [InlineData(16, 4, 256, 1, 9000)]    // Qwen3.5-9B
    [InlineData(32, 8, 128, 3, 600)]     // speculative verify batch
    [InlineData(32, 8, 128, 70, 300)]    // causal batch
    [InlineData(16, 2, 256, 40, 1000)]
    public void GroupedAttentionMatchesPerHead(int nHead, int nKv, int hd, int n, int pos0, int wave = -1)
    {
        GpuDevice gpu = fixture.Require();
        GpuKernels kernels = Kernels(gpu, wave);
        Assert.True(kernels.UsesGroupedAttention(nHead, nKv, hd));
        var rng = new Random(nHead * 7 + nKv * 131 + hd + n * 1000 + pos0);
        int qDim = nHead * hd, kvDim = nKv * hd, slots = pos0 + n;
        // Peaked scores (q x 3) so the softmax has both dominant and negligible keys.
        float[] q = QuantRandom.Floats(n * qDim, rng, 3f);
        var kCache = new ushort[slots * kvDim];
        var vCache = new ushort[slots * kvDim];
        for (int i = 0; i < kCache.Length; i++)
        {
            kCache[i] = Fp16.FromFloat((float)(rng.NextDouble() * 2 - 1));
            vCache[i] = Fp16.FromFloat((float)(rng.NextDouble() * 2 - 1));
        }
        using GpuBuffer qb = Buffer<float>(gpu, q, "q");
        using GpuBuffer kcb = Buffer<ushort>(gpu, kCache, "kc");
        using GpuBuffer vcb = Buffer<ushort>(gpu, vCache, "vc");
        using GpuBuffer oGroup = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o-group");
        using GpuBuffer oHead = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o-head");
        int maxSlots = 65536;
        using GpuBuffer pb = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(maxSlots, hd), GpuBufferKind.Device, "partials");
        kernels.Attention(qb, kcb, vcb, oGroup, pb, maxSlots, n, pos0, nHead, nKv, hd);
        GpuKernels perHeadKernels = kernels.With(kernels.Paths with { TiledAttention = TiledAttentionMode.PerHead });
        Assert.False(perHeadKernels.UsesGroupedAttention(nHead, nKv, hd));
        perHeadKernels.Attention(qb, kcb, vcb, oHead, pb, maxSlots, n, pos0, nHead, nKv, hd);
        float[] grouped = Read(gpu, oGroup, n * qDim);
        float[] perHead = Read(gpu, oHead, n * qDim);
        double err = ErrorMetrics.MaxRel(grouped, perHead);
        double maxDiff = grouped.Zip(perHead, (a, b) => Math.Abs(a - b)).Max();
        output.WriteLine($"heads {nHead}/{nKv} hd {hd} n {n} pos0 {pos0}: rel err {err:E2}, max |diff| {maxDiff:E2}");
        Assert.True(err < 1e-5, $"rel err {err}");
    }

    [Fact]
    public void GroupedDecodeChunksCoverTheKeys()
    {
        foreach (int len in new[] { 1, 31, 32, 33, 1000, 2048, 8192, 32768, 65536, 262144 })
        {
            foreach (int nKv in new[] { 2, 4, 8 })
            {
                (int chunkLen, int chunks) = GpuKernels.GroupedAttentionChunks(len, 1, 32, nKv, 65536);
                Assert.Equal(0, chunkLen % 32);
                Assert.True((long)chunkLen * chunks >= len, $"len {len}: {chunks} x {chunkLen}");
                Assert.True((long)chunkLen * (chunks - 1) < len, $"len {len}: empty chunk ({chunks} x {chunkLen})");
                Assert.True(32 * chunks <= 65536);
            }
        }
    }

    /// <summary>The simulated int8 KV rows (kv_quant_sim.hlsl) against the same round trip on the CPU, with one scale
    /// per head and per 32 values; the rows around the written ones stay as they were.</summary>
    [SkippableTheory]
    [InlineData("kv", 128)]
    [InlineData("kv-rot", 64)]
    [InlineData("kv-rot", 128)]
    [InlineData("kv-rot", 256)]
    [InlineData("kv-rot-b32", 64)]
    [InlineData("kv-rot-b32", 128)]
    [InlineData("kv-rot-b32", 256)]
    [InlineData("v-rot-b32", 128)]
    public void KvSimulationMatchesCpu(string variant, int hd)
    {
        GpuDevice gpu = fixture.Require();
        KvSimulation simulation = DebugKeys.Apply([$"kv-sim={variant}"]).KvSimulation;
        var kernels = new GpuKernels(gpu, KernelPaths.Defaults(gpu.Caps) with { KvSimulation = simulation });
        const int Heads = 3, Slots = 9, Pos0 = 2, Rows = 5;
        int kvDim = Heads * hd;
        var rng = new Random(hd);
        ushort[] k = QuantRandom.Floats(Slots * kvDim, rng).Select(Fp16.FromFloat).ToArray();
        ushort[] v = QuantRandom.Floats(Slots * kvDim, rng).Select(Fp16.FromFloat).ToArray();
        // An outlier in each. A rotation over the whole head (K, and V at head dim 64) spreads it over every value; V at
        // head dim 128 and 256 keeps it in its block of 64, so a scale per 32 spares the other blocks.
        k[Pos0 * kvDim + 5] = v[(Pos0 + 1) * kvDim + hd + 7] = Fp16.FromFloat(60);
        using GpuBuffer kb = Buffer<ushort>(gpu, k, "k");
        using GpuBuffer vb = Buffer<ushort>(gpu, v, "v");
        kernels.SimulateKv(kb, vb, Rows, Pos0, Heads, hd);
        gpu.Flush();

        bool rotate = simulation.HasFlag(KvSimulation.Rotate);
        int block = simulation.HasFlag(KvSimulation.Block32) ? 32 : hd;
        Check("K", k, kb, simulation.HasFlag(KvSimulation.K), hd);
        Check("V", v, vb, simulation.HasFlag(KvSimulation.V), 64);

        void Check(string name, ushort[] before, GpuBuffer buffer, bool simulated, int rot)
        {
            ushort[] after = gpu.Readback<ushort>(buffer, before.Length);
            int off = 0;
            for (int at = 0; at < before.Length; at += hd)
            {
                int slot = at / kvDim;
                if (!simulated || slot < Pos0 || slot >= Pos0 + Rows)
                {
                    Assert.Equal(before.AsSpan(at, hd).ToArray(), after.AsSpan(at, hd).ToArray());
                    continue;
                }
                float[] x = before.AsSpan(at, hd).ToArray().Select(Fp16.ToFloat).ToArray();
                float[] expected = RoundTrip(x, rotate ? rot : 0, block, out float maxScale);
                for (int i = 0; i < hd; i++)
                {
                    // A value on a rounding boundary may take the other int8 step, which moves the rotated-back
                    // values by at most a step; the rest differ by fp32 and fp16 rounding.
                    float actual = Fp16.ToFloat(after[at + i]), err = MathF.Abs(actual - expected[i]);
                    Assert.True(err <= maxScale, $"{name} row {slot} value {i}: {actual} against {expected[i]}");
                    off += err > 1e-3f * MathF.Max(1, MathF.Abs(expected[i])) ? 1 : 0;
                }
            }
            Assert.True(off <= before.Length / 50, $"{name}: {off} of {before.Length} values off");
        }
    }

    /// <summary>A head's int8 round trip: rotated over blocks of <paramref name="rot"/>, one fp16 scale per
    /// <paramref name="block"/> values.</summary>
    private static float[] RoundTrip(float[] x, int rot, int block, out float maxScale)
    {
        float[] y = Rotate(x, rot);
        maxScale = 0;
        for (int b = 0; b < y.Length; b += block)
        {
            float scale = Fp16.ToFloat(Fp16.FromFloat(y.Skip(b).Take(block).Max(MathF.Abs) / 127));
            maxScale = MathF.Max(maxScale, scale);
            for (int i = b; i < b + block; i++)
            {
                y[i] = scale > 0 ? Math.Clamp(MathF.Round(y[i] / scale), -127, 127) * scale : 0;
            }
        }
        return Rotate(y, rot);
    }

    /// <summary>The orthonormal Walsh-Hadamard transform over blocks of <paramref name="rot"/> values (0: none).</summary>
    private static float[] Rotate(float[] x, int rot)
    {
        float[] y = [.. x];
        for (int len = 1; len < rot; len *= 2)
        {
            for (int a = 0; a < y.Length; a++)
            {
                if ((a & len) == 0)
                {
                    (y[a], y[a + len]) = (y[a] + y[a + len], y[a] - y[a + len]);
                }
            }
        }
        float norm = rot > 1 ? 1 / MathF.Sqrt(rot) : 1;
        return y.Select(v => v * norm).ToArray();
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

/// <summary><see cref="KernelChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class KernelGpuTests(GpuFixture fixture, ITestOutputHelper output) : KernelChecks(fixture, output);

/// <summary><see cref="KernelChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class KernelWarpTests(WarpFixture fixture, ITestOutputHelper output) : KernelChecks(fixture, output);
