using DirectLLM.Adapters;
using DirectLLM.Gpu;
using static DirectLLM.TestSupport.GpuTestData;

namespace DirectLLM.Tests;

/// <summary>lora.hlsl against a CPU computation: a matmul's term (rows of X, outputs at an offset of a wider Y) and
/// the routed experts' term (per pair, A and B of its expert, the input row of its token, CPU pairs skipped).</summary>
public abstract unsafe class LoraGpuKernelChecks(DeviceFixture fixture)
{
    private static LoraTensor Random(int rank, int nIn, int nOut, int experts, float scale, Random rng)
    {
        var t = new LoraTensor("t", rank, nIn, nOut, experts, false, scale);
        for (long i = 0; i < t.ALength; i++)
        {
            t.A()[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        for (long i = 0; i < t.BLength; i++)
        {
            t.B()[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        return t;
    }

    /// <summary>Y[r][off + o] += scale · Σ_j B_e[o][j] Σ_i A_e[j][i] X[r][i], in double.</summary>
    private static void Reference(LoraTensor t, int e, float[] x, int xRow, float[] y, int yRow, int ldy, int off)
    {
        var tv = new double[t.Rank];
        for (int j = 0; j < t.Rank; j++)
        {
            for (int i = 0; i < t.NIn; i++)
            {
                tv[j] += (double)t.A(e)[(long)j * t.NIn + i] * x[(long)xRow * t.NIn + i];
            }
        }
        for (int o = 0; o < t.NOut; o++)
        {
            double s = 0;
            for (int j = 0; j < t.Rank; j++)
            {
                s += (double)t.B(e)[(long)o * t.Rank + j] * tv[j];
            }
            y[(long)yRow * ldy + off + o] += (float)(t.Scale * s);
        }
    }

    /// <summary>lora.hlsl with every wave reduction the device runs (tree, pinned 32, pinned 64): ranks 1, 16 and
    /// 256 (the tree's 16-rank passes partial, one, and all sixteen) and the expert form.</summary>
    [SkippableTheory]
    [InlineData(0)]
    [InlineData(32)]
    [InlineData(64)]
    public void TermsMatchCpuWithEveryWaveReduction(int wave)
    {
        MatmulTermMatchesCpu(1, 2048, 4096, 1, wave);
        MatmulTermMatchesCpu(16, 512, 300, 5, wave);
        MatmulTermMatchesCpu(256, 128, 64, 2, wave);
        ExpertTermMatchesCpu(4, 256, 128, 32, 4, 5, true, wave);
    }

    [SkippableTheory]
    [InlineData(1, 2048, 248320, 1)] // the Repair LoRA's output head: rank 8 in the real file, 1 here and below
    [InlineData(8, 2048, 4096, 3)]
    [InlineData(16, 512, 300, 5)]
    [InlineData(256, 128, 64, 2)]
    public void MatmulTermMatchesCpu(int rank, int nIn, int nOut, int rows, int wave = -1)
    {
        GpuDevice gpu = fixture.Require();
        GpuKernels kernels = Kernels(gpu, wave);
        var rng = new Random(rank + nOut);
        using LoraTensor t = Random(rank, nIn, nOut, 1, 0.37f, rng);
        using var set = new LoraSetStub(t);
        using GpuLoraSet lora = set.Gpu(gpu);
        GpuLoraPair pair = lora.Parts("t")![0].Pair;
        const int off = 7;
        int ldy = nOut + off + 3;
        float[] x = QuantRandom.Floats(rows * nIn, rng, 1f);
        float[] y = QuantRandom.Floats(rows * ldy, rng, 1f);
        float[] expected = (float[])y.Clone();
        for (int r = 0; r < rows; r++)
        {
            Reference(t, 0, x, r, expected, r, ldy, off);
        }
        using GpuBuffer xb = Buffer<float>(gpu, x, "x");
        using GpuBuffer yb = Buffer<float>(gpu, y, "y");
        kernels.Lora(pair, xb, nIn, rows, yb, ldy, off);
        double err = QuantRandom.RelError(Read(gpu, yb, y.Length), expected);
        Assert.True(err < 1e-5, $"rel err {err}");
    }

    [SkippableTheory]
    [InlineData(1, 512, 2048, 256, 8, 3, false)] // Qwen4-35B's down LoRA: rank 1, 512 -> 2048, 256 experts, top-8
    [InlineData(4, 256, 128, 32, 4, 5, true)]
    public void ExpertTermMatchesCpu(int rank, int nIn, int nOut, int experts, int k, int tokens, bool skips,
        int wave = -1)
    {
        GpuDevice gpu = fixture.Require();
        GpuKernels kernels = Kernels(gpu, wave);
        var rng = new Random(rank * 7 + experts);
        using LoraTensor t = Random(rank, nIn, nOut, experts, -0.8f, rng);
        using var set = new LoraSetStub(t);
        using GpuLoraSet lora = set.Gpu(gpu);
        GpuLoraPair pair = lora.Parts("t")![0].Pair;
        int pairs = tokens * k;
        var ids = new uint[pairs];
        var table = new uint[pairs];
        for (int p = 0; p < pairs; p++)
        {
            ids[p] = (uint)rng.Next(experts);
            table[p] = skips && p % 3 == 1 ? ExpertPages.Skip : (uint)p;
        }
        // The gate/up layout: Y [pairs][2 nOut], this term at offset nOut (up).
        int ldy = 2 * nOut;
        float[] x = QuantRandom.Floats(tokens * nIn, rng, 1f);
        float[] y = QuantRandom.Floats(pairs * ldy, rng, 1f);
        float[] expected = (float[])y.Clone();
        for (int p = 0; p < pairs; p++)
        {
            if (table[p] != ExpertPages.Skip)
            {
                Reference(t, (int)ids[p], x, p / k, expected, p, ldy, nOut);
            }
        }
        using GpuBuffer xb = Buffer<float>(gpu, x, "x");
        using GpuBuffer yb = Buffer<float>(gpu, y, "y");
        using GpuBuffer ib = Buffer<uint>(gpu, ids, "ids");
        using GpuBuffer tb = Buffer<uint>(gpu, table, "table");
        kernels.LoraExperts(pair, xb, k, ib, tb, pairs, yb, ldy, nOut);
        double err = QuantRandom.RelError(Read(gpu, yb, y.Length), expected);
        Assert.True(err < 1e-5, $"rel err {err}");
    }

    /// <summary>A <see cref="LoraSet"/> of one pair, named "t".</summary>
    private sealed class LoraSetStub(LoraTensor t) : IDisposable
    {
        private readonly LoraSet _set = LoraSet.FromTensors([t]);

        public GpuLoraSet Gpu(GpuDevice gpu) => new(gpu, _set);

        public void Dispose()
        {
        }
    }
}

/// <summary><see cref="LoraGpuKernelChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class LoraGpuKernelTests(GpuFixture fixture) : LoraGpuKernelChecks(fixture);

/// <summary><see cref="LoraGpuKernelChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class LoraKernelWarpTests(WarpFixture fixture) : LoraGpuKernelChecks(fixture);
