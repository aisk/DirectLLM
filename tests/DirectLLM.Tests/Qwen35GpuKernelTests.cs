using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Quant;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.GpuTestData;

namespace DirectLLM.Tests;

/// <summary>The Qwen3.5 GPU kernels (Gated DeltaNet conv, prologue, delta rule, chunked delta rule, gated norm;
/// gated attention prologue and output gate) against the CPU kernels and the double-precision references, on random
/// data, with the recurrent state carried across batches.</summary>
public abstract unsafe class Qwen35KernelChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    /// <summary>Conv output rows [n x channels] of hk q heads, hk k heads (each L2-normalized) and hv v heads, and
    /// GB = [n x hv] g, then [n x hv] beta, shaped like a real layer's.</summary>
    private static (float[] Conv, float[] Gb) DeltaInputs(int n, int hk, int hv, int d, Random rng)
    {
        int channels = (2 * hk + hv) * d;
        var conv = new float[n * channels];
        for (int t = 0; t < n; t++)
        {
            for (int h = 0; h < 2 * hk + hv; h++)
            {
                double s = 0;
                for (int i = 0; i < d; i++)
                {
                    float x = (float)(rng.NextDouble() * 2 - 1);
                    conv[t * channels + h * d + i] = x;
                    s += x * x;
                }
                if (h < 2 * hk)
                {
                    for (int i = 0; i < d; i++)
                    {
                        conv[t * channels + h * d + i] /= (float)Math.Sqrt(s);
                    }
                }
            }
        }
        var gb = new float[2 * n * hv];
        for (int i = 0; i < n * hv; i++)
        {
            gb[i] = -DeltaNet.Softplus((float)(rng.NextDouble() * 6 - 3)) * 0.5f;
            gb[n * hv + i] = DeltaNet.Sigmoid((float)(rng.NextDouble() * 6 - 3));
        }
        return (conv, gb);
    }

    /// <summary>The double-precision recurrence of value head h over one batch (state [d x d], S[i, j]).</summary>
    private static double[] ReferenceHead(double[] state, float[] conv, float[] gb, int n, int hk, int hv, int d, int h)
    {
        int channels = (2 * hk + hv) * d, kh = h % hk;
        float[] Pick(int offset) => Enumerable.Range(0, n * d).Select(x => conv[x / d * channels + offset + x % d]).ToArray();
        float[] q = Pick(kh * d), k = Pick(hk * d + kh * d), v = Pick(2 * hk * d + h * d);
        float[] g = Enumerable.Range(0, n).Select(t => gb[t * hv + h]).ToArray();
        float[] beta = Enumerable.Range(0, n).Select(t => gb[n * hv + t * hv + h]).ToArray();
        var o = new double[n * d];
        DeltaNetReference.Sequential(state, d, q, k, v, g, beta, n, o);
        return o;
    }

    public static TheoryData<int, int> RecurrentShapes => new() { { 128, 8 }, { 128, 4 }, { 128, 2 }, { 128, 1 }, { 64, 8 }, { 64, 4 } };

    /// <summary>The recurrent kernel (decode and token-by-token prefill) against the double-precision recurrence
    /// over batches of 5, 1, 1 and 40 tokens, the state staying in VRAM between them; value heads over key heads
    /// (h % hk).</summary>
    [SkippableTheory]
    [MemberData(nameof(RecurrentShapes))]
    public void RecurrentMatchesReference(int d, int lanes)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu, KernelPaths.Defaults(gpu.Caps) with { GdnLanes = lanes });
        RunDeltaRule(gpu, d, (conv, gb, state, o, n, hk, hv, channels) =>
            kernels.GdnRecurrent(conv, gb, state, o, n, hk, hv, d, channels), $"recurrent lanes {lanes}");
    }

    /// <summary>A batch leaves bit for bit the state and the outputs of its tokens run one by one or in parts (the
    /// kernel is token by token), so a session that continues from decode or verify steps sees the recurrence of a
    /// fresh prefill.</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(4)]
    [InlineData(8)]
    public void RecurrentDoesNotDependOnTheBatchSplit(int lanes)
    {
        const int n = 67, hk = 2, hv = 4, d = 128, channels = (2 * hk + hv) * d;
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu, KernelPaths.Defaults(gpu.Caps) with { GdnLanes = lanes });
        var rng = new Random(lanes);
        float[] initial = QuantRandom.Floats(hv * d * d, rng);
        (float[] conv, float[] gb) = DeltaInputs(n, hk, hv, d, rng);
        using GpuBuffer cb = Buffer<float>(gpu, conv, "conv");
        using GpuBuffer gbb = Buffer<float>(gpu, gb, "gb");
        (float[] O, float[] State) Run(int part)
        {
            using GpuBuffer sb = Buffer<float>(gpu, initial, "state");
            using GpuBuffer ob = gpu.CreateBuffer(n * hv * d * 4, GpuBufferKind.Device, "o");
            for (int t = 0; t < n; t += part)
            {
                int rows = Math.Min(part, n - t);
                GpuBufferRange Part(GpuBuffer b, int stride, int offset, int count) =>
                    ((GpuBufferRange)b).Slice((ulong)(t * stride) * 4, (ulong)(offset + count * stride) * 4);
                // beta stays n * hv floats after the first token's g.
                kernels.GdnRecurrent(Part(cb, channels, 0, rows), Part(gbb, hv, n * hv, rows), sb,
                    Part(ob, hv * d, 0, rows), rows, hk, hv, d, channels, n * hv);
            }
            return (Read(gpu, ob, n * hv * d), Read(gpu, sb, hv * d * d));
        }
        (float[] o, float[] state) = Run(n);
        foreach (int part in new[] { 1, 2, 4, 64 })
        {
            (float[] po, float[] ps) = Run(part);
            Assert.True(o.AsSpan().SequenceEqual(po), $"outputs differ in parts of {part}");
            Assert.True(state.AsSpan().SequenceEqual(ps), $"states differ in parts of {part}");
        }
    }

    private delegate void DeltaRule(GpuBuffer conv, GpuBuffer gb, GpuBuffer state, GpuBuffer o, int n, int hk, int hv,
        int channels);

    private void RunDeltaRule(GpuDevice gpu, int d, DeltaRule run, string what)
    {
        int hk = 2, hv = 4, channels = (2 * hk + hv) * d;
        var rng = new Random(d);
        // Initial state: random, S[i, j] per head (the GPU stores row j = S[:, j]).
        var refState = new double[hv][];
        var gpuState = new float[hv * d * d];
        for (int h = 0; h < hv; h++)
        {
            refState[h] = Enumerable.Range(0, d * d).Select(_ => (rng.NextDouble() - 0.5) * 0.5).ToArray();
            for (int i = 0; i < d; i++)
            {
                for (int j = 0; j < d; j++)
                {
                    gpuState[h * d * d + j * d + i] = (float)refState[h][i * d + j];
                    refState[h][i * d + j] = gpuState[h * d * d + j * d + i];
                }
            }
        }
        using GpuBuffer sb = Buffer<float>(gpu, gpuState, "state");
        foreach (int n in new[] { 5, 1, 1, 40, 130 })
        {
            (float[] conv, float[] gb) = DeltaInputs(n, hk, hv, d, rng);
            using GpuBuffer cb = Buffer<float>(gpu, conv, "conv");
            using GpuBuffer gbb = Buffer<float>(gpu, gb, "gb");
            using GpuBuffer ob = gpu.CreateBuffer((ulong)(n * hv * d * 4), GpuBufferKind.Device, "o");
            run(cb, gbb, sb, ob, n, hk, hv, channels);
            float[] got = Read(gpu, ob, n * hv * d);
            double err = 0;
            for (int h = 0; h < hv; h++)
            {
                double[] o = ReferenceHead(refState[h], conv, gb, n, hk, hv, d, h);
                for (int t = 0; t < n; t++)
                {
                    for (int j = 0; j < d; j++)
                    {
                        err = Math.Max(err, Math.Abs(got[t * hv * d + h * d + j] - o[t * d + j]));
                    }
                }
            }
            float[] st = Read(gpu, sb, hv * d * d);
            double stErr = 0;
            for (int h = 0; h < hv; h++)
            {
                for (int i = 0; i < d; i++)
                {
                    for (int j = 0; j < d; j++)
                    {
                        stErr = Math.Max(stErr, Math.Abs(st[h * d * d + j * d + i] - refState[h][i * d + j]));
                    }
                }
            }
            output.WriteLine($"{what} d {d} n {n}: max |out err| {err:E2}, max |state err| {stErr:E2}");
            Assert.True(err < 2e-4, $"{what} n {n}: output error {err}");
            Assert.True(stErr < 2e-4, $"{what} n {n}: state error {stErr}");
        }
    }

    /// <summary>Conv + SiLU with the history carried over two batches, the L2 norms and gates, and the gated
    /// RMSNorm, against the CPU kernels (separate and fused projection layouts).</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void ConvPrepNormGateMatchCpu(bool fused)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(fused ? 3 : 4);
        int hk = 2, hv = 4, d = 128, kernel = 4, channels = (2 * hk + hv) * d, valueDim = hv * d;
        int xStride = fused ? channels + valueDim : channels;
        float eps = 1e-6f;
        float[] taps = QuantRandom.Floats(channels * kernel, rng);
        var tapsT = new float[kernel * channels];
        for (int c = 0; c < channels; c++)
        {
            for (int i = 0; i < kernel; i++)
            {
                tapsT[i * channels + c] = taps[c * kernel + i];
            }
        }
        float[] hist = QuantRandom.Floats((kernel - 1) * channels, rng);
        float[] cpuHist = (float[])hist.Clone();
        float[] parms = QuantRandom.Floats(2 * hv, rng);
        float[] ssmNorm = QuantRandom.Floats(d, rng);
        using GpuBuffer tb = Buffer<float>(gpu, taps, "taps");
        using GpuBuffer hb = Buffer<float>(gpu, hist, "hist");
        using GpuBuffer pb = Buffer<float>(gpu, parms, "params");
        using GpuBuffer nb = Buffer<float>(gpu, ssmNorm, "ssm_norm");
        foreach (int n in new[] { 2, 1, 9 })
        {
            float[] x = QuantRandom.Floats(n * (channels + valueDim), rng);
            float[] ba = QuantRandom.Floats(2 * n * hv, rng, 3f);
            float[] core = QuantRandom.Floats(n * valueDim, rng);
            int zStride = fused ? xStride : valueDim, zOffset = fused ? channels : n * channels;
            using GpuBuffer xb = Buffer<float>(gpu, x, "x");
            using GpuBuffer bab = Buffer<float>(gpu, ba, "ba");
            using GpuBuffer yb = gpu.CreateBuffer((ulong)(n * channels * 4), GpuBufferKind.Device, "y");
            using GpuBuffer gbb = gpu.CreateBuffer((ulong)(2 * n * hv * 4), GpuBufferKind.Device, "gb");
            using GpuBuffer ob = Buffer<float>(gpu, core, "core");
            kernels.GdnConv(xb, xStride, tb, hb, yb, n, channels, kernel);
            kernels.GdnPrep(bab, fused, pb, yb, gbb, n, hk, hv, d, channels, eps);
            kernels.GdnNormGate(xb, zStride, zOffset, nb, ob, n, hv, d, eps);
            float[] y = Read(gpu, yb, n * channels);
            float[] gb = Read(gpu, gbb, 2 * n * hv);
            float[] o = Read(gpu, ob, n * valueDim);
            float[] h = Read(gpu, hb, (kernel - 1) * channels);

            var yc = new float[n * channels];
            var gbc = new float[2 * n * hv];
            fixed (float* px = x, ph = cpuHist, pt = tapsT, py = yc, pc = core, pn = ssmNorm)
            {
                DeltaNet.ConvSilu(px, xStride, n, channels, ph, pt, kernel, py, 0, channels);
                DeltaNet.ConvShift(px, xStride, n, channels, ph, kernel);
                for (int t = 0; t < n; t++)
                {
                    for (int head = 0; head < 2 * hk; head++)
                    {
                        DeltaNet.L2Norm(py + t * channels + head * d, d, eps);
                    }
                    for (int j = 0; j < hv; j++)
                    {
                        float b = fused ? ba[t * 2 * hv + j] : ba[t * hv + j];
                        float a = fused ? ba[t * 2 * hv + hv + j] : ba[n * hv + t * hv + j];
                        gbc[t * hv + j] = DeltaNet.Softplus(a + parms[j]) * parms[hv + j];
                        gbc[n * hv + t * hv + j] = DeltaNet.Sigmoid(b);
                    }
                    for (int j = 0; j < hv; j++)
                    {
                        float* oh = pc + t * valueDim + j * d;
                        CpuOps.RmsNorm(oh, pn, oh, d, eps);
                        for (int i = 0; i < d; i++)
                        {
                            float z = px[zOffset + t * zStride + j * d + i];
                            oh[i] *= z / (1 + MathF.Exp(-z));
                        }
                    }
                }
            }
            output.WriteLine($"n {n}: conv {ErrorMetrics.MaxAbs(y, yc):E2}, hist {ErrorMetrics.MaxAbs(h, cpuHist):E2}, gates {ErrorMetrics.MaxAbs(gb, gbc):E2}, norm {ErrorMetrics.MaxAbs(o, core):E2}");
            Assert.True(ErrorMetrics.MaxAbs(y, yc) < 1e-5, "conv + l2 norm");
            Assert.True(ErrorMetrics.MaxAbs(h, cpuHist) == 0, "conv history");
            Assert.True(ErrorMetrics.MaxAbs(gb, gbc) < 1e-5, "gates");
            Assert.True(ErrorMetrics.MaxAbs(o, core) < 1e-4, "gated norm");
        }
    }

    /// <summary>Gated attention prologue (Q from [q | gate], QK norm, partial RoPE, fp16 KV store) and the output
    /// gate against the CPU block's operations.</summary>
    [SkippableTheory]
    [InlineData(1, 0, false)]
    [InlineData(9, 37, true)]
    public void GatedAttentionPrologueMatchesCpu(int n, int pos0, bool roundQ)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(n + pos0);
        int nHead = 4, nKv = 2, hd = 256, ropeDims = 64, qDim = nHead * hd, kvDim = nKv * hd, slots = pos0 + n;
        float eps = 1e-6f;
        float[] qg = QuantRandom.Floats(n * 2 * qDim, rng, 2f);
        float[] k = QuantRandom.Floats(n * kvDim, rng, 2f);
        float[] v = QuantRandom.Floats(n * kvDim, rng);
        float[] norms = QuantRandom.Floats(2 * hd, rng);
        float[] att = QuantRandom.Floats(n * qDim, rng);
        var rope = new float[slots * ropeDims];
        fixed (float* pr = rope)
        {
            for (int p = 0; p < slots; p++)
            {
                CpuOps.RopeCache(p, ropeDims, 1e7f, pr + p * ropeDims);
            }
        }
        using GpuBuffer qgb = Buffer<float>(gpu, qg, "qg");
        using GpuBuffer qb = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "q");
        using GpuBuffer kb = Buffer<float>(gpu, k, "k");
        using GpuBuffer vb = Buffer<float>(gpu, v, "v");
        using GpuBuffer nb = Buffer<float>(gpu, norms, "norms");
        using GpuBuffer rb = Buffer<float>(gpu, rope, "rope");
        using GpuBuffer kcb = gpu.CreateBuffer((ulong)(slots * kvDim * 2), GpuBufferKind.Device, "kc");
        using GpuBuffer vcb = gpu.CreateBuffer((ulong)(slots * kvDim * 2), GpuBufferKind.Device, "vc");
        using GpuBuffer ab = Buffer<float>(gpu, att, "att");
        kernels.GatedQkNormRope(qgb, qb, kb, vb, nb, rb, kcb, vcb, n, pos0, nHead, nKv, hd, ropeDims, eps, roundQ);
        kernels.SigmoidGate(qgb, ab, n, qDim, hd);
        float[] gotQ = Read(gpu, qb, n * qDim);
        float[] gotA = Read(gpu, ab, n * qDim);
        ushort[] gotK = gpu.Readback<ushort>(kcb, slots * kvDim);
        ushort[] gotV = gpu.Readback<ushort>(vcb, slots * kvDim);

        var q = new float[n * qDim];
        double qErr = 0, kErr = 0, vErr = 0, aErr = 0;
        fixed (float* pqg = qg, pq = q, pk = k, pn = norms, pr = rope)
        {
            for (int t = 0; t < n; t++)
            {
                float* r = pr + (pos0 + t) * ropeDims;
                for (int h = 0; h < nHead; h++)
                {
                    float* head = pq + t * qDim + h * hd;
                    System.Buffer.MemoryCopy(pqg + t * 2 * qDim + h * 2 * hd, head, hd * 4, hd * 4);
                    CpuOps.RmsNorm(head, pn, head, hd, eps);
                    CpuOps.RopeNeox(head, r, ropeDims);
                    for (int j = 0; j < hd; j++)
                    {
                        float want = roundQ ? (float)(Half)head[j] : head[j];
                        qErr = Math.Max(qErr, Math.Abs(gotQ[t * qDim + h * hd + j] - want));
                        float a = att[t * qDim + h * hd + j] * DeltaNet.Sigmoid(qg[t * 2 * qDim + h * 2 * hd + hd + j]);
                        aErr = Math.Max(aErr, Math.Abs(gotA[t * qDim + h * hd + j] - a));
                    }
                }
                for (int h = 0; h < nKv; h++)
                {
                    float* head = pk + t * kvDim + h * hd;
                    CpuOps.RmsNorm(head, pn + hd, head, hd, eps);
                    CpuOps.RopeNeox(head, r, ropeDims);
                    for (int j = 0; j < hd; j++)
                    {
                        int at = (pos0 + t) * kvDim + h * hd + j;
                        kErr = Math.Max(kErr, Math.Abs(Fp16.ToFloat(gotK[at]) - (float)(Half)head[j]));
                        vErr = Math.Max(vErr, Math.Abs(Fp16.ToFloat(gotV[at]) - (float)(Half)v[t * kvDim + h * hd + j]));
                    }
                }
            }
        }
        output.WriteLine($"q {qErr:E2}, k {kErr:E2}, v {vErr:E2}, gate {aErr:E2}");
        Assert.True(qErr < 2e-3 && kErr < 2e-3 && vErr == 0 && aErr < 1e-5, $"q {qErr}, k {kErr}, v {vErr}, gate {aErr}");
    }

    /// <summary>Shared-expert gate of Qwen3.5 MoE: g[t] *= sigmoid(x[t] . w) against a double reference.</summary>
    [SkippableTheory]
    [InlineData(1, 2048, 512)]
    [InlineData(7, 1024, 96)]
    public void ShexpScaleMatchesReference(int n, int dim, int cols)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(n * dim + cols);
        float[] x = QuantRandom.Floats(n * dim, rng);
        float[] w = QuantRandom.Floats(dim, rng, 0.05f);
        float[] g = QuantRandom.Floats(n * cols, rng);
        using GpuBuffer xb = Buffer<float>(gpu, x, "x");
        using GpuBuffer wb = Buffer<float>(gpu, w, "w");
        using GpuBuffer gb = Buffer<float>(gpu, g, "g");
        kernels.ShexpScale(xb, wb, gb, n, dim, cols);
        float[] got = Read(gpu, gb, n * cols);
        double err = 0;
        for (int t = 0; t < n; t++)
        {
            double dot = 0;
            for (int i = 0; i < dim; i++)
            {
                dot += (double)x[t * dim + i] * w[i];
            }
            double s = 1 / (1 + Math.Exp(-dot));
            for (int j = 0; j < cols; j++)
            {
                err = Math.Max(err, Math.Abs(got[t * cols + j] - g[t * cols + j] * s));
            }
        }
        output.WriteLine($"max |err| {err:E2}");
        Assert.True(err < 1e-5, $"{err}");
    }

    /// <summary>The fused shared-expert SwiGLU over a stacked [gate | up] projection gives the bits of silu_mul
    /// followed by shexp_scale (the decode path it replaces), for one token and a verify batch, with a column count
    /// past one group's 1024.</summary>
    [SkippableTheory]
    [InlineData(1, 2048, 512)]
    [InlineData(4, 1024, 1536)]
    public void ShexpSwigluMatchesSiluMulThenScale(int n, int dim, int cols)
    {
        GpuDevice gpu = fixture.Require();
        var kernels = new GpuKernels(gpu);
        var rng = new Random(n * dim + cols);
        float[] x = QuantRandom.Floats(n * dim, rng);
        float[] w = QuantRandom.Floats(dim, rng, 0.05f);
        float[] gu = QuantRandom.Floats(n * 2 * cols, rng, 4f);
        float[] gate = new float[n * cols], up = new float[n * cols];
        for (int t = 0; t < n; t++)
        {
            Array.Copy(gu, t * 2 * cols, gate, t * cols, cols);
            Array.Copy(gu, t * 2 * cols + cols, up, t * cols, cols);
        }
        using GpuBuffer xb = Buffer<float>(gpu, x, "x");
        using GpuBuffer wb = Buffer<float>(gpu, w, "w");
        using GpuBuffer gub = Buffer<float>(gpu, gu, "gu");
        using GpuBuffer gb = Buffer<float>(gpu, gate, "g");
        using GpuBuffer ub = Buffer<float>(gpu, up, "u");
        using GpuBuffer fused = gpu.CreateBuffer((ulong)(n * cols * 4), GpuBufferKind.Device, "fused");
        kernels.SiluMul(gb, ub, n * cols);
        kernels.ShexpScale(xb, wb, gb, n, dim, cols);
        kernels.ShexpSwiglu(xb, wb, gub, fused, n, dim, cols);
        float[] want = Read(gpu, gb, n * cols), got = Read(gpu, fused, n * cols);
        Assert.Equal(want.Select(BitConverter.SingleToInt32Bits), got.Select(BitConverter.SingleToInt32Bits));
    }
}

/// <summary><see cref="Qwen35KernelChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class Qwen35KernelGpuTests(GpuFixture fixture, ITestOutputHelper output) : Qwen35KernelChecks(fixture, output);

/// <summary><see cref="Qwen35KernelChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class Qwen35KernelWarpTests(WarpFixture fixture, ITestOutputHelper output) : Qwen35KernelChecks(fixture, output);
