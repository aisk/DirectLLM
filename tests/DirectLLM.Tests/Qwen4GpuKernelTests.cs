using DirectLLM.Gpu;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The Qwen4 GPU kernels with exact references: the QSA selection (top pools with ties, the dense range, the
/// incomplete pool) and its independence from the batch split. The rest of the Qwen4 kernels (hyper-connection mixer,
/// pools, scores, sparse attention, n-gram gate and conv) are covered end to end against the CPU path in
/// <see cref="Qwen4GpuTests"/>.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public unsafe class Qwen4GpuKernelTests(GpuFixture fixture, ITestOutputHelper output)
{
    private static GpuBuffer Buffer<T>(GpuDevice gpu, ReadOnlySpan<T> data, string name) where T : unmanaged
    {
        GpuBuffer b = gpu.CreateBuffer((ulong)(data.Length * sizeof(T)) + 16, GpuBufferKind.Device, name);
        gpu.Upload(b, data);
        return b;
    }

    /// <summary>The CPU path's selection (CpuQsaAttention.RunSparse) for the token at <paramref name="pos"/>.</summary>
    private static List<int> Reference(ReadOnlySpan<float> scores, int pos, int ratio, int top)
    {
        int nVis = (pos + 1) / ratio, nTail = (pos + 1) % ratio;
        var sel = new List<int>();
        if (nVis <= top)
        {
            sel.AddRange(Enumerable.Range(0, nVis * ratio));
        }
        else
        {
            float[] sorted = scores[..nVis].ToArray();
            Array.Sort(sorted);
            float cut = sorted[nVis - top];
            int ties = top - scores[..nVis].ToArray().Count(s => s > cut);
            for (int j = 0; j < nVis; j++)
            {
                if (scores[j] > cut || (scores[j] == cut && ties-- > 0))
                {
                    sel.AddRange(Enumerable.Range(j * ratio, ratio));
                }
            }
        }
        for (int m = nTail - 1; m >= 0; m--)
        {
            sel.Add(pos - m);
        }
        return sel;
    }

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

    private (int[] Sel, int[] Cnt) Select(GpuDevice gpu, float[] scores, int n, int pos0, int ratio, int top, int stride)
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
            List<int> expected = Reference(scores.AsSpan(t * stride, stride), pos0 + t, ratio, top);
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
}
