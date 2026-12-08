using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>GPU blocks against CPU blocks on real Qwen3-0.6B weights: a prefill batch followed by a decode step, so
/// the GPU KV cache is written and read back through attention. The CPU path quantizes activations to Q8_0 for its dot
/// products (like llama.cpp); the GPU path keeps them fp32, so the blocks agree to about 1e-2 (RMS relative): Q8_0 quantization of a
/// random activation vector alone has ~0.4% RMS error, and random inputs make dot products small relative to the
/// norms of their factors, which amplifies it. The kernels themselves are checked against exact references in
/// GpuKernelTests; these tests catch wiring mistakes (wrong tensor, order, cache slot), which show up as O(1) errors.</summary>
[Collection("gpu")]
public class GpuBlockTests(GpuFixture fixture, ITestOutputHelper output)
{
    private static HiddenState RandomHidden(int n, int nEmbd, int seed)
    {
        var h = new HiddenState(n, nEmbd);
        h.Resize(n);
        var rng = new Random(seed);
        Span<float> s = h.Span;
        for (int i = 0; i < s.Length; i++)
        {
            s[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        return h;
    }

    private static HiddenState Copy(HiddenState h)
    {
        var c = new HiddenState(h.NTokens, h.NEmbd);
        c.Resize(h.NTokens);
        h.Span.CopyTo(c.Span);
        return c;
    }

    [SkippableTheory]
    [InlineData(0)]
    [InlineData(17)]
    public void BlocksMatchCpu(int layer)
    {
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen3_06B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_06B);
        ModelConfig c = ModelConfig.FromGguf(f);
        using var cpu = new CpuBackend(c, 4);
        using var gpu = new GpuBackend(device, c, 32, ownsDevice: false);
        var cpuAttn = new CpuAttnBlock(cpu, f, layer);
        var gpuAttn = new GpuAttnBlock(gpu, f, layer);
        var cpuFfn = new CpuFfnBlock(cpu, f, layer);
        var gpuFfn = new GpuFfnBlock(gpu, f, layer);
        // KvCache indexes layers by Layer: pad the list with the block itself.
        IAttentionBlock[] Pad(IAttentionBlock b) => Enumerable.Repeat(b, layer + 1).ToArray();
        using var cpuKv = new KvCache(Pad(cpuAttn), 64);
        using var gpuKv = new KvCache(Pad(gpuAttn), 64);

        int pos0 = 0;
        foreach (int n in new[] { 20, 1, 1 })
        {
            HiddenState hc = RandomHidden(n, c.EmbeddingLength, 100 * layer + pos0);
            HiddenState hg = Copy(hc);
            cpuAttn.Run(hc, new BlockContext(pos0, cpuKv, default));
            gpuAttn.Run(hg, new BlockContext(pos0, gpuKv, default));
            Assert.Same(gpu, hg.DeviceOwner);
            double attnErr = QuantRandom.RmsRelError(hg.Span, hc.Span); // downloads from the GPU
            Assert.Null(hg.DeviceOwner);

            cpuFfn.Run(hc, new BlockContext(pos0, cpuKv, default));
            gpuFfn.Run(hg, new BlockContext(pos0, gpuKv, default));
            double ffnErr = QuantRandom.RmsRelError(hg.Span, hc.Span);
            output.WriteLine($"layer {layer}, n {n} at {pos0}: attention rel err {attnErr:E2}, ffn rel err {ffnErr:E2}");
            Assert.True(attnErr < 3e-2, $"attention rel err {attnErr}");
            Assert.True(ffnErr < 3e-2, $"ffn rel err {ffnErr}");
            pos0 += n;
        }
    }

    [SkippableFact]
    public void OutputHeadMatchesCpu()
    {
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen3_06B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_06B);
        ModelConfig c = ModelConfig.FromGguf(f);
        using var cpu = new CpuBackend(c, 4);
        using var gpu = new GpuBackend(device, c, 40, ownsDevice: false);
        using var cpuHead = new CpuOutputHead(cpu, f);
        using var gpuHead = new GpuOutputHead(gpu, f);
        HiddenState h = RandomHidden(40, c.EmbeddingLength, 5);
        int[] rows = [39, 0, 1, 2, 7, 8, 30, 31, 32, 33, 34, 35, 36, 37, 38, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23];
        var expected = new float[rows.Length * c.VocabSize];
        var got = new float[rows.Length * c.VocabSize];
        cpuHead.Logits(h, rows, expected);
        gpuHead.Logits(h, rows, got);
        double err = QuantRandom.RmsRelError(got, expected);
        output.WriteLine($"head rms rel err {err:E2}");
        Assert.True(err < 2e-2, $"rel err {err}");
    }
}
