using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;
using R = DirectLLM.Tests.Qwen4Reference;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.GpuTestData;

namespace DirectLLM.Tests;

/// <summary>The Qwen4 GPU kernels on small random shapes against the double-precision references in
/// <see cref="Qwen4Reference"/>: every dispatch of the hyper-connection mixer and combine, the QSA indexer (raw keys,
/// pools, queries, scores, bit for bit the same in every score tile), the selection (top pools with ties, the dense
/// range, the incomplete pool, the cutoff's bin listed or not, past 32768 pools, the batch split),
/// sparse attention over the selected cells (the 2050/2051 boundary of Qwen4-35B-A3B, ties, fewer than top pools,
/// token slices), the PLE gate and the dilated conv with its history over several batches, and the sigmoid-gated norm
/// of the Gated DeltaNet output. Tolerances are relative to the largest reference value and follow from fp32
/// accumulation: about 1e-6 for element-wise math, 1e-5 for sums of up to a thousand products; fp16 results allow
/// one fp16 ulp.</summary>
public abstract unsafe class Qwen4KernelChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private const float Eps = 1e-6f;

    private static GpuBuffer Empty(GpuDevice gpu, long floats, string name) =>
        gpu.CreateBuffer((ulong)floats * 4 + 16, GpuBufferKind.Device, name);

    private void Check(string what, ReadOnlySpan<float> got, ReadOnlySpan<double> want, double tol)
    {
        double err = ErrorMetrics.MaxRel(got, want);
        output.WriteLine($"{what}: {err:E2} (tol {tol:E0})");
        Assert.True(err < tol, $"{what}: relative error {err:E2} >= {tol:E0}");
    }

    private static float[] Floats(int n, Random rng, float scale = 1f, float offset = 0f)
    {
        float[] x = QuantRandom.Floats(n, rng, scale);
        for (int i = 0; i < n; i++)
        {
            x[i] += offset;
        }
        return x;
    }

    private static float[] RopeTable(int slots, int ropeDims)
    {
        var rope = new float[slots * ropeDims];
        fixed (float* pr = rope)
        {
            for (int p = 0; p < slots; p++)
            {
                CpuOps.RopeCache(p, ropeDims, 1e7f, pr + p * ropeDims);
            }
        }
        return rope;
    }

    // ------------------------------------------------------------ hyper-connections

    /// <summary>Every dispatch of <see cref="GpuHcMixer"/>: the grouped per-stream norm (also from a token offset,
    /// as the head mixes its rows), the down (+ inject) projection, hc_lo, the up projection, hc_mix, and hc_combine
    /// with the inject rows merged into down or separate.</summary>
    [SkippableTheory]
    [InlineData(1, true)]
    [InlineData(7, true)]
    [InlineData(1, false)]
    [InlineData(7, false)]
    public void MixerAndCombineMatchTheReference(int n, bool merged)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(n * 2 + (merged ? 1 : 0));
        const int hc = 4, nEmbd = 256, lr = 32, hcDim = hc * nEmbd;
        int downRows = merged ? lr + hc : lr;
        float[] r = Floats(n * hcDim, rng, 2f);
        float[] gamma = Floats(hcDim, rng, 0.2f, 1f);
        float[] down = Floats(downRows * hcDim, rng, 0.1f);
        float[] inject = merged ? [] : Floats(hc * hcDim, rng, 0.1f);
        float[] up = Floats(hcDim * lr, rng, 0.3f);
        float[] y = Floats(n * nEmbd, rng);
        R.Mixer want = R.HcMix(r, gamma, down, merged ? null : inject, up, merged, n, hc, nEmbd, lr, Eps);
        double[] wantR = R.HcCombine(r, y, want.Weights, n, hc, nEmbd);

        using GpuBuffer rb = Buffer<float>(gpu, r, "r");
        using GpuBuffer gb = Buffer<float>(gpu, gamma, "gamma");
        using GpuBuffer db = Buffer<float>(gpu, down, "down");
        using GpuBuffer ib = Buffer<float>(gpu, merged ? new float[4] : inject, "inject");
        using GpuBuffer ub = Buffer<float>(gpu, up, "up");
        using GpuBuffer yb = Buffer<float>(gpu, y, "y");
        using GpuBuffer xn = Empty(gpu, n * hcDim, "xn");
        using GpuBuffer d = Empty(gpu, n * (lr + hc), "d");
        using GpuBuffer lo = Empty(gpu, n * lr, "lo");
        using GpuBuffer g = Empty(gpu, n * hcDim, "g");
        using GpuBuffer m = Empty(gpu, n * nEmbd, "m");
        kernels.RmsNormGrouped(rb, gb, xn, n * hc, nEmbd, Eps, row0: 0, groups: hc);
        kernels.MatMul(GgmlType.F32, db, hcDim, downRows, xn, n, d);
        if (!merged)
        {
            kernels.MatMul(GgmlType.F32, ib, hcDim, hc, xn, n, d.Slice((ulong)n * lr * 4));
        }
        kernels.HcLo(d, downRows, lo, n, lr, hc);
        kernels.MatMul(GgmlType.F32, ub, lr, hcDim, lo, n, g);
        kernels.HcMix(xn, g, m, n, nEmbd, hc);
        float[] gotXn = Read(gpu, xn, n * hcDim);
        float[] gotLo = Read(gpu, lo, n * lr);
        float[] gotG = Read(gpu, g, n * hcDim);
        float[] gotM = Read(gpu, m, n * nEmbd);
        if (merged)
        {
            kernels.HcCombine(yb, d, lr + hc, lr, rb, n, nEmbd, hc);
        }
        else
        {
            kernels.HcCombine(yb, d.Slice((ulong)n * lr * 4), hc, 0, rb, n, nEmbd, hc);
        }
        float[] gotR = Read(gpu, rb, n * hcDim);

        Check("xn", gotXn, want.Xn, 1e-6);
        Check("lo", gotLo, want.Lo, 1e-5);
        Check("gate", gotG, want.Gate, 1e-5);
        Check("mixed", gotM, want.Mixed, 1e-5);
        Check("combine", gotR, wantR, 1e-5);

        if (n > 1)
        {
            // The head normalizes rows [token, token + count) of the residual into HcXn from 0.
            using GpuBuffer rb2 = Buffer<float>(gpu, r, "r2");
            using GpuBuffer xn2 = Empty(gpu, (n - 1) * hcDim, "xn2");
            kernels.RmsNormGrouped(rb2, gb, xn2, (n - 1) * hc, nEmbd, Eps, row0: hc, groups: hc);
            Check("xn from token 1", Read(gpu, xn2, (n - 1) * hcDim), want.Xn.AsSpan(hcDim), 1e-6);
        }
    }

    /// <summary>hc_pre.hlsl with every wave reduction the device runs (tree, pinned 32, pinned 64): 36 sums per group
    /// (4 streams, 8 rows), so the tree's last pass is partial.</summary>
    [SkippableTheory]
    [InlineData(0)]
    [InlineData(32)]
    [InlineData(64)]
    public void FusedMixerMatchesTheReferenceWithEveryWaveReduction(int wave)
    {
        FusedMixerMatchesTheReference(1, GgmlType.F32, 32, false, wave);
        FusedMixerMatchesTheReference(4, GgmlType.Q8_0, 64, true, wave);
    }

    /// <summary>The fused mixer (hc_pre.hlsl + hc_mixf.hlsl) with F32 and Q8_0 matrices, a low rank split over one
    /// thread per up row (32) and over eight (256, as Qwen4-35B-A3B), and with a pending combine of the previous
    /// block applied on the way (stored back into R): the mixed input, the inject rows and the residual against the
    /// reference of the unfused mixer.</summary>
    [SkippableTheory]
    [InlineData(1, GgmlType.F32, 32, false)]
    [InlineData(3, GgmlType.F32, 32, true)]
    [InlineData(1, GgmlType.Q8_0, 256, false)]
    [InlineData(1, GgmlType.Q8_0, 256, true)]
    [InlineData(4, GgmlType.Q8_0, 64, true)]
    public void FusedMixerMatchesTheReference(int n, Enum typeArg, int lr, bool pending, int wave = -1)
    {
        GgmlType type = (GgmlType)typeArg;
        GpuDevice gpu = fixture.Require();
        GpuKernels kernels = Kernels(gpu, wave);
        var rng = new Random(n * 31 + lr + (pending ? 1 : 0) + (int)type);
        const int hc = 4, nEmbd = 256, hcDim = hc * nEmbd;
        int rows = lr + hc;
        Assert.True(GpuKernels.HcFusedSupports(type, type, nEmbd, hc, lr));
        float[] r = Floats(n * hcDim, rng, 2f);
        float[] gamma = Floats(hcDim, rng, 0.2f, 1f);
        byte[] downW = QuantRandom.Weights(type, hcDim, rows, rng), upW = QuantRandom.Weights(type, lr, hcDim, rng);
        float[] down = QuantRandom.Dequantize(type, downW, hcDim, rows), up = QuantRandom.Dequantize(type, upW, lr, hcDim);
        float[] yPrev = Floats(n * nEmbd, rng);
        float[] injPrev = Floats(n * rows, rng, 3f);
        var wPrev = new double[n * hc];
        for (int t = 0; t < n; t++)
        {
            for (int s = 0; s < hc; s++)
            {
                wPrev[t * hc + s] = 2 * R.Sigmoid(injPrev[t * rows + lr + s] / (double)hc);
            }
        }
        double[] wantR = pending ? R.HcCombine(r, yPrev, wPrev, n, hc, nEmbd) : R.ToDouble(r);
        R.Mixer want = R.HcMix(wantR.Select(v => (float)v).ToArray(), gamma, down, null, up, merged: true, n, hc,
            nEmbd, lr, Eps);

        using GpuBuffer rb = Buffer<float>(gpu, r, "r");
        using GpuBuffer gb = Buffer<float>(gpu, gamma, "gamma");
        using GpuBuffer db = Buffer<byte>(gpu, downW, "down");
        using GpuBuffer ub = Buffer<byte>(gpu, upW, "up");
        using GpuBuffer yb = Buffer<float>(gpu, yPrev, "y");
        using GpuBuffer ib = Buffer<float>(gpu, injPrev, "inj");
        using GpuBuffer d = Empty(gpu, n * rows, "d");
        using GpuBuffer scale = Empty(gpu, n * hc, "scale");
        using GpuBuffer m = Empty(gpu, n * nEmbd, "m");
        HcPendingCombine? p = pending ? new HcPendingCombine(yb, ib, rows, lr, 0, n) : null;
        kernels.HcPre(rb, gb, type, db, rows, d, scale, n, nEmbd, hc, Eps, p);
        kernels.HcMixFused(d, rows, type, ub, gb, scale, m, rb, n, nEmbd, hc, lr, p);
        float[] gotD = Read(gpu, d, n * rows);
        var gotLo = new float[n * lr];
        var gotW = new float[n * hc];
        for (int t = 0; t < n; t++)
        {
            for (int j = 0; j < lr; j++)
            {
                gotLo[t * lr + j] = (float)R.Silu(gotD[t * rows + j] / (double)hc);
            }
            for (int s = 0; s < hc; s++)
            {
                gotW[t * hc + s] = (float)(2 * R.Sigmoid(gotD[t * rows + lr + s] / (double)hc));
            }
        }
        Check("lo (from D)", gotLo, want.Lo, 1e-5);
        Check("combine weights (from D)", gotW, want.Weights, 1e-5);
        Check("mixed", Read(gpu, m, n * nEmbd), want.Mixed, 1e-5);
        Check("residual", Read(gpu, rb, n * hcDim), wantR, 1e-6);
    }

    /// <summary>The routed experts' combine with the hyper-connection combine fused in (moe_combine.hlsl HC): skipped
    /// (CPU) pairs, the CPU experts' sum and the shared expert's Y, added into every stream with the inject
    /// weights.</summary>
    [SkippableTheory]
    [InlineData(1, true)]
    [InlineData(5, false)]
    public void FusedExpertCombineMatchesTheReference(int n, bool extra)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(n + (extra ? 100 : 0));
        const int hc = 4, nEmbd = 256, k = 3, stride = 36, offset = 32;
        float[] r = Floats(n * hc * nEmbd, rng, 2f);
        float[] down = Floats(n * k * nEmbd, rng);
        float[] weights = Floats(n * k, rng, 0.5f, 0.5f);
        var table = new uint[n * k];
        for (int p = 0; p < table.Length; p++)
        {
            table[p] = p % 4 == 1 ? ExpertPages.Skip : (uint)p;
        }
        float[] e = Floats(n * nEmbd, rng);
        float[] y = Floats(n * nEmbd, rng);
        float[] inj = Floats(n * stride, rng, 3f);
        var v = new float[n * nEmbd];
        var w = new double[n * hc];
        for (int t = 0; t < n; t++)
        {
            for (int i = 0; i < nEmbd; i++)
            {
                double acc = y[t * nEmbd + i] + (extra ? e[t * nEmbd + i] : 0);
                for (int j = 0; j < k; j++)
                {
                    int p = t * k + j;
                    acc += table[p] == ExpertPages.Skip ? 0 : (double)weights[p] * down[p * nEmbd + i];
                }
                v[t * nEmbd + i] = (float)acc;
            }
            for (int s = 0; s < hc; s++)
            {
                w[t * hc + s] = 2 * R.Sigmoid(inj[t * stride + offset + s] / (double)hc);
            }
        }
        double[] want = R.HcCombine(r, v, w, n, hc, nEmbd);

        using GpuBuffer rb = Buffer<float>(gpu, r, "r");
        using GpuBuffer db = Buffer<float>(gpu, down, "down");
        using GpuBuffer wb = Buffer<float>(gpu, weights, "weights");
        using GpuBuffer tb = Buffer<uint>(gpu, table, "table");
        using GpuBuffer eb = Buffer<float>(gpu, e, "extra");
        using GpuBuffer yb = Buffer<float>(gpu, y, "y");
        using GpuBuffer ib = Buffer<float>(gpu, inj, "inj");
        kernels.MoeCombineHc(db, wb, tb, extra ? eb : (GpuBufferRange?)null, yb, ib, stride, offset, rb, n, nEmbd, k, hc);
        Check("residual", Read(gpu, rb, n * hc * nEmbd), want, 1e-6);
        Assert.Equal(y, Read(gpu, yb, n * nEmbd));
    }

    // ------------------------------------------------------------ QSA indexer

    /// <summary>The indexer over two batches: the raw keys (fp16, exact), the pools each batch completes (one pool
    /// spanning the batch boundary), the queries of the second batch, and their scores, which leave the cells of pools
    /// a token does not see untouched.</summary>
    [SkippableTheory]
    [InlineData(37, 30, 4, 64)]
    [InlineData(8, 1, 8, 32)]
    [InlineData(40, 101, 1, 128)]
    public void IndexerMatchesTheReference(int n1, int n2, int heads, int dim)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(n1 * 31 + n2);
        const int ratio = 4;
        int ropeDims = Math.Min(dim, 64) / 2, capacity = n1 + n2, pools = capacity / ratio;
        float[] keys = Floats(capacity * dim, rng, 2f);
        float[] kNorm = Floats(dim, rng, 0.2f, 1f);
        float[] qNorm = Floats(dim, rng, 0.2f, 1f);
        float[] rope = RopeTable(capacity, ropeDims);
        float[] q = Floats(n2 * heads * dim, rng, 2f);

        using GpuBuffer kn = Buffer<float>(gpu, kNorm, "k_norm");
        using GpuBuffer qn = Buffer<float>(gpu, qNorm, "q_norm");
        using GpuBuffer rb = Buffer<float>(gpu, rope, "rope");
        using GpuBuffer raw = gpu.CreateBuffer((ulong)capacity * (ulong)dim * 2 + 16, GpuBufferKind.Device, "raw");
        using GpuBuffer pooled = gpu.CreateBuffer((ulong)(pools + 1) * (ulong)dim * 2 + 16, GpuBufferKind.Device,
            "pooled");
        foreach ((int pos0, int n) in new[] { (0, n1), (n1, n2) })
        {
            using GpuBuffer kb = Buffer<float>(gpu, keys.AsSpan(pos0 * dim, n * dim), "k");
            kernels.QsaStore(kb, raw, n, pos0, dim);
            int first = pos0 / ratio, last = (pos0 + n) / ratio;
            if (last > first)
            {
                kernels.QsaPool(raw, kn, rb, pooled, first, last - first, ratio, dim, ropeDims, Eps);
            }
        }
        gpu.Flush();
        float[] gotRaw = gpu.Readback<ushort>(raw, capacity * dim).Select(Fp16.ToFloat).ToArray();
        float[] gotPooled = gpu.Readback<ushort>(pooled, pools * dim).Select(Fp16.ToFloat).ToArray();
        for (int i = 0; i < capacity * dim; i++)
        {
            Assert.Equal((float)(Half)keys[i], gotRaw[i]);
        }
        double poolErr = 0;
        for (int p = 0; p < pools; p++)
        {
            double[] want = R.PooledKey(gotRaw, p, ratio, dim, kNorm, rope, ropeDims, Eps);
            for (int i = 0; i < dim; i++)
            {
                // One fp16 ulp of the reference (the kernel rounds its fp32 result).
                double ulp = Math.Max(Math.Abs(want[i]), 6.1e-5) / 1024;
                poolErr = Math.Max(poolErr, Math.Abs(gotPooled[p * dim + i] - want[i]) / ulp);
            }
        }
        output.WriteLine($"pools: {poolErr:F2} fp16 ulp");
        Assert.True(poolErr <= 1.0, $"pooled keys: {poolErr:F2} fp16 ulp");

        using GpuBuffer qb = Buffer<float>(gpu, q, "q");
        kernels.QsaQuery(qb, qn, rb, n2, n1, heads, dim, ropeDims, Eps);
        float[] gotQ = Read(gpu, qb, n2 * heads * dim);
        var wantQ = new double[n2 * heads * dim];
        for (int t = 0; t < n2; t++)
        {
            for (int h = 0; h < heads; h++)
            {
                int at = (t * heads + h) * dim;
                R.IndexerQuery(q.AsSpan(at, dim), qNorm, rope, n1 + t, ropeDims, Eps).CopyTo(wantQ, at);
            }
        }
        Check("queries", gotQ, wantQ, 1e-6);

        const float poison = 12345f;
        int stride = pools + 3;
        float scale = 1.0f / MathF.Sqrt(dim);
        using GpuBuffer sb = Buffer<float>(gpu, Enumerable.Repeat(poison, n2 * stride).ToArray(), "s");
        kernels.QsaScore(qb, pooled, sb, n2, n1, ratio, heads, dim, stride, scale);
        float[] gotS = Read(gpu, sb, n2 * stride);
        double scoreErr = 0;
        for (int t = 0; t < n2; t++)
        {
            int visible = (n1 + t + 1) / ratio;
            double[] want = R.Scores(gotQ.AsSpan(t * heads * dim, heads * dim), gotPooled, visible, heads, dim, scale);
            if (visible > 0)
            {
                scoreErr = Math.Max(scoreErr, ErrorMetrics.MaxRel(gotS.AsSpan(t * stride, visible), want));
            }
            for (int p = visible; p < stride; p++)
            {
                Assert.Equal(poison, gotS[t * stride + p]);
            }
        }
        output.WriteLine($"scores: {scoreErr:E2}");
        Assert.True(scoreErr < 1e-5, $"scores: {scoreErr:E2}");
    }

    /// <summary>qsa_score.hlsl's token tiles give every score bit for bit what one token per group gives (also with a
    /// tile's last tokens missing), so the selection does not depend on the tile shape or on how a prompt is split
    /// into batches.</summary>
    [SkippableTheory]
    [InlineData(3000, 37, 4, 128)]
    [InlineData(5, 70, 8, 64)]
    [InlineData(200, 9, 1, 512)]
    public void ScoresDoNotDependOnTheTile(int pos0, int n, int heads, int dim)
    {
        GpuDevice gpu = fixture.Require();
        var rng = new Random(pos0 + n);
        const int ratio = 4;
        int pools = (pos0 + n) / ratio, stride = pools + 1;
        ushort[] pooled = Floats(pools * dim, rng, 1f).Select(x => BitConverter.HalfToUInt16Bits((Half)x)).ToArray();
        float[] q = Floats(n * heads * dim, rng, 1f);
        using GpuBuffer pb = Buffer<ushort>(gpu, pooled, "pooled");
        using GpuBuffer qb = Buffer<float>(gpu, q, "q");
        uint[]? want = null;
        foreach ((int tt, int pt) in new[] { (1, 1), (4, 2), (8, 2), (8, 4), (2, 3) })
        {
            var kernels = new GpuKernels(gpu) { QsaScoreTokens = tt, QsaScorePools = pt };
            using GpuBuffer sb = Buffer<float>(gpu, new float[n * stride], "s");
            kernels.QsaScore(qb, pb, sb, n, pos0, ratio, heads, dim, stride, 1.0f / MathF.Sqrt(dim));
            gpu.Flush();
            uint[] got = gpu.Readback<uint>(sb, n * stride);
            output.WriteLine($"tile {kernels.QsaScoreTile(n, heads)}");
            want ??= got;
            Assert.Equal(want, got);
        }
    }

    // ------------------------------------------------------------ QSA selection

    /// <summary>Scores [n][stride] for tokens from <paramref name="pos0"/>: few distinct values (many ties) or
    /// continuous ones, the cells past each token's visible pools poisoned so a kernel reading them shows.</summary>
    private static float[] Scores(int n, int pos0, int ratio, int stride, bool ties, Random rng)
    {
        var s = new float[n * stride];
        for (int t = 0; t < n; t++)
        {
            int nVis = (pos0 + t + 1) / ratio;
            for (int j = 0; j < stride; j++)
            {
                s[t * stride + j] = j >= nVis ? 1e30f
                    : ties ? rng.Next(0, 6) * 0.25f
                    : (float)rng.NextDouble() * 4;
            }
        }
        return s;
    }

    private static (int[] Sel, int[] Cnt) Select(GpuDevice gpu, float[] scores, int n, int pos0, int ratio, int top,
        int stride)
    {
        var kernels = new GpuKernels(gpu);
        int selStride = GpuKernels.QsaSelectionStride(top, ratio);
        using GpuBuffer s = Buffer<float>(gpu, scores, "s");
        using GpuBuffer sel = gpu.CreateBuffer((ulong)n * (ulong)selStride * 4, GpuBufferKind.Device, "sel");
        using GpuBuffer cnt = gpu.CreateBuffer((ulong)n * 4, GpuBufferKind.Device, "cnt");
        kernels.QsaSelect(s, sel, cnt, n, pos0, ratio, top, stride, selStride);
        gpu.Flush();
        return (gpu.Readback<int>(sel, n * selStride), gpu.Readback<int>(cnt, n));
    }

    public static TheoryData<int, int, int, bool> SelectCases => new()
    {
        // top, ratio, pos0, ties
        { 16, 4, 0, true },       // dense, then sparse from position 67
        { 16, 4, 100, true },
        { 16, 4, 100, false },
        { 512, 4, 2040, true },   // Qwen4-35B-A3B: dense to 2050, sparse after
        { 512, 4, 4000, false },
        { 512, 4, 9000, true },
        { 512, 4, 60000, false }, // the cutoff's bin listed in groupshared memory
        { 512, 4, 60000, true },  // too many in the cutoff's bin: the radix passes read every score
        { 512, 4, 140000, false }, // past 32768 pools: two bitmap segments
        { 64, 4, 140000, true },  // tied pools kept in both segments
        { 3, 2, 0, true },
    };

    /// <summary>The selection of every token of a batch against the CPU path's rule.</summary>
    [SkippableTheory]
    [MemberData(nameof(SelectCases))]
    public void SelectionMatchesTheCpuRule(int top, int ratio, int pos0, bool ties)
    {
        GpuDevice gpu = fixture.Require();
        const int n = 96;
        int stride = (pos0 + n) / ratio + 3, selStride = GpuKernels.QsaSelectionStride(top, ratio);
        var rng = new Random(top * 7919 + pos0);
        float[] scores = Scores(n, pos0, ratio, stride, ties, rng);
        (int[] sel, int[] cnt) = Select(gpu, scores, n, pos0, ratio, top, stride);
        int sparse = 0;
        for (int t = 0; t < n; t++)
        {
            List<int> expected = R.Selection(scores.AsSpan(t * stride, stride), pos0 + t, ratio, top);
            sparse += (pos0 + t + 1) / ratio > top ? 1 : 0;
            Assert.Equal(expected.Count, cnt[t]);
            Assert.Equal(expected, sel.AsSpan(t * selStride, cnt[t]).ToArray());
        }
        output.WriteLine($"{n} tokens from {pos0}: {sparse} sparse");
    }

    /// <summary>A batch selects what its tokens select one at a time (or in other splits): llama.cpp's per-ubatch
    /// top-k does not (ggml-org/llama.cpp#33751).</summary>
    [SkippableFact]
    public void SelectionDoesNotDependOnTheBatchSplit()
    {
        GpuDevice gpu = fixture.Require();
        const int top = 512, ratio = 4, pos0 = 3000, n = 64;
        int stride = (pos0 + n) / ratio, selStride = GpuKernels.QsaSelectionStride(top, ratio);
        float[] scores = Scores(n, pos0, ratio, stride, ties: true, new Random(5));
        (int[] whole, int[] wholeCnt) = Select(gpu, scores, n, pos0, ratio, top, stride);
        foreach (int split in new[] { 1, 7, 32 })
        {
            for (int t0 = 0; t0 < n; t0 += split)
            {
                int m = Math.Min(split, n - t0);
                (int[] part, int[] partCnt) = Select(gpu, scores[(t0 * stride)..((t0 + m) * stride)], m, pos0 + t0, ratio,
                    top, stride);
                for (int t = 0; t < m; t++)
                {
                    Assert.Equal(wholeCnt[t0 + t], partCnt[t]);
                    Assert.Equal(whole.AsSpan((t0 + t) * selStride, wholeCnt[t0 + t]).ToArray(),
                        part.AsSpan(t * selStride, partCnt[t]).ToArray());
                }
            }
        }
    }

    // ------------------------------------------------------------ sparse attention

    public static TheoryData<int, int, int, int, bool, bool, int, int, int, bool> SparseCases => new()
    {
        // top, ratio, pos0, n, ties, sliced, heads, KV heads, head dim, per query head (attn.hlsl for batches)
        { 512, 4, 2040, 20, true, false, 4, 2, 64, false },     // Qwen4-35B-A3B: dense to 2050, sparse from 2051
        { 512, 4, 2040, 20, true, false, 4, 2, 64, true },
        { 512, 4, 2046, 9, false, true, 4, 2, 64, false },     // the same boundary in token slices
        { 16, 4, 0, 40, true, false, 4, 2, 64, false },        // fewer than top pools: every cell, most chunks empty
        { 16, 4, 60, 16, true, false, 4, 2, 64, false },       // sparse from 67, tied scores
        { 3, 2, 100, 1, true, false, 4, 2, 64, false },        // decode, sparse
        { 3, 2, 4, 1, false, false, 4, 2, 64, false },         // decode, fewer than top pools
        // attn_group.hlsl SPARSE: Qwen4-35B-A3B's heads (16 over 2 KV heads of 256), and the other group sizes
        { 512, 4, 2030, 40, false, false, 16, 2, 256, false },
        { 512, 4, 2030, 1, false, false, 16, 2, 256, false },  // decode
        { 512, 4, 9000, 1, true, false, 16, 2, 256, false },
        { 512, 4, 9000, 1, true, false, 16, 2, 256, true },
        { 64, 4, 300, 1, false, false, 8, 2, 128, false },
        { 64, 4, 300, 32, true, true, 16, 2, 256, false },     // token slices
        { 64, 4, 300, 17, false, false, 8, 2, 128, false },
        { 64, 4, 300, 16, true, false, 8, 1, 128, false },
        { 64, 4, 300, 20, false, false, 16, 4, 256, false },
    };

    /// <summary>attn_group.hlsl SPARSE with every wave reduction the device runs (tree, pinned 32, pinned 64).</summary>
    [SkippableTheory]
    [InlineData(0)]
    [InlineData(32)]
    [InlineData(64)]
    public void SparseAttentionMatchesTheReferenceWithEveryWaveReduction(int wave)
    {
        SparseAttentionMatchesTheReference(512, 4, 2030, 40, false, false, 16, 2, 256, false, wave);
        SparseAttentionMatchesTheReference(64, 4, 300, 1, false, false, 8, 2, 128, false, wave);
    }

    /// <summary>Selection (qsa_select) then attention over the selected cells (attn_group.hlsl SPARSE where the
    /// shape allows, else attn.hlsl SPARSE), against softmax attention over the CPU rule's cells
    /// in double precision.</summary>
    [SkippableTheory]
    [MemberData(nameof(SparseCases))]
    public void SparseAttentionMatchesTheReference(int top, int ratio, int pos0, int n, bool ties, bool sliced,
        int nHead, int nKv, int hd, bool perHead, int wave = -1)
    {
        GpuDevice gpu = fixture.Require();
        GpuKernels kernels = Kernels(gpu, wave);
        kernels.SparseGroupAttention = !perHead;
        var rng = new Random(top + pos0 * 3 + n);
        int qDim = nHead * hd, kvDim = nKv * hd;
        int capacity = pos0 + n, stride = capacity / ratio + 1, selStride = GpuKernels.QsaSelectionStride(top, ratio);
        float[] scores = Scores(n, pos0, ratio, stride, ties, rng);
        float[] q = Floats(n * qDim, rng, 3f);
        ushort[] kh = Floats(capacity * kvDim, rng).Select(x => BitConverter.HalfToUInt16Bits((Half)x)).ToArray();
        ushort[] vh = Floats(capacity * kvDim, rng).Select(x => BitConverter.HalfToUInt16Bits((Half)x)).ToArray();
        float[] k = kh.Select(Fp16.ToFloat).ToArray(), v = vh.Select(Fp16.ToFloat).ToArray();
        int maxSlots = n * nHead * 16;
        if (sliced)
        {
            kernels = kernels.With(kernels.Paths with { AttentionWorkBudget = (long)selStride * nHead * 3 });
        }

        using GpuBuffer sb = Buffer<float>(gpu, scores, "s");
        using GpuBuffer sel = gpu.CreateBuffer((ulong)n * (ulong)selStride * 4, GpuBufferKind.Device, "sel");
        using GpuBuffer cnt = gpu.CreateBuffer((ulong)n * 4, GpuBufferKind.Device, "cnt");
        using GpuBuffer qb = Buffer<float>(gpu, q, "q");
        using GpuBuffer kb = Buffer<ushort>(gpu, kh, "k");
        using GpuBuffer vb = Buffer<ushort>(gpu, vh, "v");
        using GpuBuffer ob = Empty(gpu, n * qDim, "o");
        using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(maxSlots, hd), GpuBufferKind.Device,
            "partials");
        kernels.QsaSelect(sb, sel, cnt, n, pos0, ratio, top, stride, selStride);
        kernels.SparseAttention(qb, kb, vb, sel, cnt, selStride, ob, part, maxSlots, n, nHead, nKv, hd, capacity);
        float[] got = Read(gpu, ob, n * qDim);
        int[] gotCnt = gpu.Readback<int>(cnt, n);
        if (sliced)
        {
            Assert.True(kernels.LastAttentionPasses > 1, $"{kernels.LastAttentionPasses} passes");
        }

        var want = new double[n * qDim];
        int sparse = 0;
        for (int t = 0; t < n; t++)
        {
            int pos = pos0 + t;
            List<int> cells = R.Selection(scores.AsSpan(t * stride, stride), pos, ratio, top);
            Assert.Equal(cells.Count, gotCnt[t]);
            if (top == 512 && ratio == 4 && pos is 2050 or 2051)
            {
                // Position 2050 sees 512 pools and keeps all 2051 cells; 2051 sees 513 and drops one pool.
                Assert.Equal(pos == 2050 ? 2051 : 2048, gotCnt[t]);
            }
            sparse += cells.Count < pos + 1 ? 1 : 0;
            Fp64Reference.Attention(q.AsSpan(t * qDim, qDim), k, v, cells, nHead, nKv, hd).CopyTo(want, t * qDim);
        }
        output.WriteLine($"{n} tokens from {pos0}: {sparse} sparse, {kernels.LastAttentionPasses} passes");
        Check("sparse attention", got, want, 2e-5);
    }

    // ------------------------------------------------------------ PLE n-gram embedding

    private static Qwen4Config PleConfig() => new()
    {
        HcCount = 4,
        HcLowRank = 32,
        CompressRatios = [],
        PleLayer = 0,
        PleNgramSize = 3,
        PleHeadsPerNgram = 2,
        PleConvKernel = 4,
        PleEosToken = 7,
        PleHeadDim = 16,
        PleMultipliers = [0x9E3779B97F4A7C15UL, 0xC2B2AE3D27D4EB4FUL, 0x165667B19E3779F9UL],
        PleHeadVocab = [1009, 997, 1013, 991],
        PleHeadOffsets = [0, 1009, 2006, 3019],
    };

    /// <summary>The table rows the PLE gathers (<see cref="PleTable.HashRows"/>, used by both devices) against the
    /// n-gram windows of the whole token stream: EOS and missing predecessors cut the window, and a stream hashed in
    /// batches with the last ngram_size - 1 tokens carried over gives the rows of the whole stream.</summary>
    [Fact]
    public void PleRowsMatchTheReference()
    {
        Qwen4Config q = PleConfig();
        var rng = new Random(11);
        int[] stream = Enumerable.Range(0, 60).Select(_ => rng.Next(0, 12)).ToArray();
        Assert.Contains(q.PleEosToken, stream);
        int heads = q.PleHeads, nPrev = q.PleNgramSize - 1;
        int[][] want = Enumerable.Range(0, stream.Length).Select(p => R.PleRows(q, stream, p)).ToArray();
        foreach (int split in new[] { stream.Length, 1, 2, 7 })
        {
            for (int t0 = 0; t0 < stream.Length; t0 += split)
            {
                int m = Math.Min(split, stream.Length - t0);
                int[] prev = Enumerable.Range(t0 - nPrev, nPrev).Select(p => p >= 0 ? stream[p] : -1).ToArray();
                var rows = new int[m * heads];
                PleTable.HashRows(q, stream.AsSpan(t0, m), prev, rows);
                for (int t = 0; t < m; t++)
                {
                    Assert.Equal(want[t0 + t], rows.AsSpan(t * heads, heads).ToArray());
                }
            }
        }
    }

    /// <summary>The PLE gate per (token, stream) and the normalized conv input, below and above the kernel's
    /// 1024 floats per pass.</summary>
    [SkippableTheory]
    [InlineData(3, 256)]
    [InlineData(2, 1280)]
    public void PleGateMatchesTheReference(int n, int nEmbd)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(nEmbd + n);
        const int hc = 4;
        int hcDim = hc * nEmbd;
        float[] r = Floats(n * hcDim, rng, 2f);
        float[] key = Floats(n * hcDim, rng);
        float[] value = Floats(n * nEmbd, rng);
        float[] gammas = Floats(3 * hcDim, rng, 0.3f, 1f);
        // Correlate the key with the residual on some streams so the gate covers both signs and |sc| > 1.
        for (int i = 0; i < n * hcDim; i += 3)
        {
            key[i] += (i / nEmbd % 2 == 0 ? 1 : -1) * r[i];
        }
        using GpuBuffer rb = Buffer<float>(gpu, r, "r");
        using GpuBuffer kb = Buffer<float>(gpu, key, "key");
        using GpuBuffer vb = Buffer<float>(gpu, value, "value");
        using GpuBuffer gb = Buffer<float>(gpu, gammas, "gammas");
        using GpuBuffer gated = Empty(gpu, n * hcDim, "gated");
        using GpuBuffer normed = Empty(gpu, n * hcDim, "normed");
        kernels.PleGate(rb, kb, vb, gb, gated, normed, n, nEmbd, hc, Eps);
        float[] gotG = Read(gpu, gated, n * hcDim);
        float[] gotN = Read(gpu, normed, n * hcDim);
        var wantG = new double[n * hcDim];
        var wantN = new double[n * hcDim];
        for (int t = 0; t < n; t++)
        {
            for (int s = 0; s < hc; s++)
            {
                int at = (t * hc + s) * nEmbd;
                (double[] g, double[] nm) = R.PleGate(r.AsSpan(at, nEmbd), key.AsSpan(at, nEmbd),
                    value.AsSpan(t * nEmbd, nEmbd), gammas.AsSpan(s * nEmbd, nEmbd),
                    gammas.AsSpan(hcDim + s * nEmbd, nEmbd), gammas.AsSpan(2 * hcDim + s * nEmbd, nEmbd), Eps);
                g.CopyTo(wantG, at);
                nm.CopyTo(wantN, at);
            }
        }
        Check("gated", gotG, wantG, 1e-5);
        Check("normed", gotN, wantN, 1e-5);
    }

    /// <summary>The dilated conv and residual add over batches of 5, 1, 2 and 9 tokens with the history kept in VRAM
    /// between them (fp32 and fp16-rounded inputs); the history must hold exactly the last inputs.</summary>
    [SkippableTheory]
    [InlineData(4, 3, false)]
    [InlineData(4, 3, true)]
    [InlineData(2, 1, false)]
    [InlineData(8, 9, true)]
    public void PleConvAndHistoryMatchTheReference(int kernel, int dilation, bool round)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(kernel * 10 + dilation + (round ? 100 : 0));
        const int channels = 300;
        int hist = (kernel - 1) * dilation;
        float[] taps = Floats(channels * kernel, rng, 0.5f);
        if (round)
        {
            taps = taps.Select(x => (float)(Half)x).ToArray(); // an F16 kernel, uploaded as F32
        }
        float[] history = Floats(hist * channels, rng);
        using GpuBuffer tb = Buffer<float>(gpu, taps, "taps");
        using GpuBuffer hb = Buffer<float>(gpu, history, "history");
        foreach (int n in new[] { 5, 1, 2, 9 })
        {
            float[] normed = Floats(n * channels, rng, 2f);
            float[] gated = Floats(n * channels, rng);
            float[] r = Floats(n * channels, rng);
            (double[] wantR, float[] wantH) = R.PleConv(normed, gated, taps, r, history, n, channels, kernel, dilation,
                round);
            using GpuBuffer nb = Buffer<float>(gpu, normed, "normed");
            using GpuBuffer gb = Buffer<float>(gpu, gated, "gated");
            using GpuBuffer rb = Buffer<float>(gpu, r, "r");
            kernels.PleConv(nb, gb, tb, rb, hb, n, channels, kernel, dilation, round);
            Check($"conv n {n}", Read(gpu, rb, n * channels), wantR, 1e-6);
            float[] gotH = Read(gpu, hb, hist * channels);
            Assert.Equal(wantH, gotH);
            history = wantH;
        }
    }

    // ------------------------------------------------------------ Gated DeltaNet output gate

    /// <summary>The gated RMSNorm of the Gated DeltaNet output (gdn_norm_gate.hlsl) with Qwen4's sigmoid gate and
    /// Qwen3.5's silu gate, the gate rows read at a stride and offset as from the fused projection.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void DeltaNetNormGateMatchesTheReference(bool sigmoid)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(sigmoid ? 21 : 22);
        const int n = 3, hv = 4, d = 128, valueDim = hv * d, zStride = valueDim + 64, zOffset = 32;
        float[] o = Floats(n * valueDim, rng, 2f);
        float[] z = Floats(zOffset + n * zStride, rng, 4f);
        float[] norm = Floats(d, rng, 0.2f, 1f);
        using GpuBuffer zb = Buffer<float>(gpu, z, "z");
        using GpuBuffer nb = Buffer<float>(gpu, norm, "norm");
        using GpuBuffer ob = Buffer<float>(gpu, o, "o");
        kernels.GdnNormGate(zb, zStride, zOffset, nb, ob, n, hv, d, Eps, sigmoid);
        float[] got = Read(gpu, ob, n * valueDim);
        var want = new double[n * valueDim];
        for (int t = 0; t < n; t++)
        {
            for (int h = 0; h < hv; h++)
            {
                R.NormGate(o.AsSpan(t * valueDim + h * d, d), z.AsSpan(zOffset + t * zStride + h * d, d), norm, Eps,
                    sigmoid).CopyTo(want, t * valueDim + h * d);
            }
        }
        Check(sigmoid ? "sigmoid gate" : "silu gate", got, want, 1e-6);
    }
}

/// <summary><see cref="Qwen4KernelChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class Qwen4KernelGpuTests(GpuFixture fixture, ITestOutputHelper output) : Qwen4KernelChecks(fixture, output);

/// <summary><see cref="Qwen4KernelChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class Qwen4KernelWarpTests(WarpFixture fixture, ITestOutputHelper output) : Qwen4KernelChecks(fixture, output);
