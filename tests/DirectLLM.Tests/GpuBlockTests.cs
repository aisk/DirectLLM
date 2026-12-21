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
/// KernelGpuTests; these tests catch wiring mistakes (wrong tensor, order, cache slot), which show up as O(1) errors.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class GpuBlockTests(GpuFixture fixture, ITestOutputHelper output)
{
    // No WARP lane: every test runs blocks of the real Qwen3-0.6B, minutes on WARP; SyntheticModelWarpTests runs the blocks there.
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
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 4);
        using var gpu = new GpuBackend(device, c, 32, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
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
            double attnErr = ErrorMetrics.L2Rel(hg.Span, hc.Span); // downloads from the GPU
            Assert.Null(hg.DeviceOwner);

            cpuFfn.Run(hc, new BlockContext(pos0, cpuKv, default));
            gpuFfn.Run(hg, new BlockContext(pos0, gpuKv, default));
            double ffnErr = ErrorMetrics.L2Rel(hg.Span, hc.Span);
            output.WriteLine($"layer {layer}, n {n} at {pos0}: attention rel err {attnErr:E2}, ffn rel err {ffnErr:E2}");
            Assert.True(attnErr < 3e-2, $"attention rel err {attnErr}");
            Assert.True(ffnErr < 3e-2, $"ffn rel err {ffnErr}");
            pos0 += n;
        }
    }

    /// <summary>Two CPU layers whose prefill batches stream their weights to the GPU (<see cref="GpuLayerStream"/>),
    /// against the same two layers as GPU blocks: a first batch, a second one that reads the KV prefix back from the
    /// host cache, then CPU steps over the KV the GPU wrote. Streamed batches run the GPU blocks' kernels on the same
    /// inputs, so they match them exactly; CPU steps match to the usual CPU-vs-GPU error (a wrong KV write-back would
    /// be an O(1) error). Also checks that small batches stay on the CPU and that the second layer's weights are staged
    /// by the first. With <paramref name="oneLayerKvOut"/> the K/V readback buffer holds one layer's rows, so the
    /// second layer flushes the first one's rows into the host cache mid-batch.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void StreamedLayersMatchGpuBlocks(bool oneLayerKvOut)
    {
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen3_06B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_06B);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        const int first = 20, capacity = 128;
        using var cpu = new CpuBackend(c, 4);
        using var gpu = new GpuBackend(device, c, 64, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        using var stream = new GpuLayerStream(gpu, cpu.Pool, f, [first, first + 1], capacity,
            oneLayerKvOut ? 1 : GpuLayerStream.MaxKvOutBytes);
        Assert.Equal(oneLayerKvOut ? 1 : 2, stream.KvOutLayers);
        var gpuAttn = new GpuAttnBlock[] { new(gpu, f, first), new(gpu, f, first + 1) };
        var gpuFfn = new GpuFfnBlock[] { new(gpu, f, first), new(gpu, f, first + 1) };
        var attn = new IAttentionBlock[2];
        var ffn = new IBlockExecutor[2];
        for (int i = 0; i < 2; i++)
        {
            attn[i] = new StreamedAttnBlock(new CpuAttnBlock(cpu, f, first + i), stream);
            ffn[i] = new StreamedFfnBlock(new CpuFfnBlock(cpu, f, first + i), stream);
        }
        // KvCache indexes layers by Layer: pad the lists with the first layer's block.
        IAttentionBlock[] Pad(IAttentionBlock[] b) => Enumerable.Repeat(b[0], first).Concat(b).ToArray();
        using var refKv = new KvCache(Pad(gpuAttn), capacity);
        using var kv = new KvCache(Pad(attn), capacity);

        int pos0 = 0;
        long streamed = 0;
        foreach (int n in new[] { 48, 40, 1, 1, 8 })
        {
            HiddenState got = RandomHidden(n, c.EmbeddingLength, 7 + pos0);
            HiddenState expected = Copy(got);
            for (int i = 0; i < 2; i++)
            {
                attn[i].Run(got, new BlockContext(pos0, kv, default));
                ffn[i].Run(got, new BlockContext(pos0, kv, default));
            }
            bool streams = n >= stream.MinTokens;
            Assert.Equal(streams, ReferenceEquals(got.DeviceOwner, gpu));
            stream.CompleteBatch();
            streamed += streams ? 2 : 0;
            Assert.Equal(streamed, stream.LayersStreamed);
            float[] result = got.Span.ToArray(); // downloads: the reference blocks use the same device buffers
            for (int i = 0; i < 2; i++)
            {
                gpuAttn[i].Run(expected, new BlockContext(pos0, refKv, default));
                gpuFfn[i].Run(expected, new BlockContext(pos0, refKv, default));
            }
            double err = ErrorMetrics.L2Rel(result, expected.Span);
            output.WriteLine($"n {n} at {pos0}: rel err {err:E2} ({(streams ? "streamed" : "cpu")})");
            if (streams)
            {
                Assert.Equal(expected.Span.ToArray(), result); // the same kernels on the same inputs: bitwise
            }
            else
            {
                Assert.True(err < 3e-2, $"n {n} at {pos0}: rel err {err}");
            }
            refKv.Advance(n);
            kv.Advance(n);
            pos0 += n;
        }
        // Each streamed layer's weights were copied once per batch (the second layer's staged by the first).
        ulong layerBytes = 0;
        for (int layer = first; layer < first + 2; layer++)
        {
            foreach (string t in new[] { "attn_norm", "attn_q_norm", "attn_k_norm", "attn_q", "attn_k", "attn_v",
                         "attn_output", "ffn_norm", "ffn_gate", "ffn_up", "ffn_down" })
            {
                layerBytes += (ulong)f.GetTensor($"blk.{layer}.{t}.weight").ByteSize;
            }
        }
        Assert.InRange((ulong)stream.BytesStreamed, 2 * layerBytes, 2 * layerBytes + 4 * 11 * 512);
        foreach (IDisposable d in gpuAttn.Concat<IDisposable>(gpuFfn).Concat(attn).Concat(ffn))
        {
            d.Dispose();
        }
    }

    /// <summary>A stream whose VRAM KV buffer is smaller than the session's cache: batches that would end past it
    /// run on the CPU blocks (over the KV the stream wrote), and a batch that fits again streams.</summary>
    [SkippableFact]
    public void StreamFallsBackToTheCpuPastItsCapacity()
    {
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen3_06B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_06B);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        const int layer = 5, streamCapacity = 64, capacity = 160;
        using var cpu = new CpuBackend(c, 4);
        using var gpu = new GpuBackend(device, c, 64, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        using var stream = new GpuLayerStream(gpu, cpu.Pool, f, [layer], streamCapacity);
        using var gpuAttn = new GpuAttnBlock(gpu, f, layer);
        using var gpuFfn = new GpuFfnBlock(gpu, f, layer);
        using var attn = new StreamedAttnBlock(new CpuAttnBlock(cpu, f, layer), stream);
        using var ffn = new StreamedFfnBlock(new CpuFfnBlock(cpu, f, layer), stream);
        using var refKv = new KvCache(Enumerable.Repeat<IAttentionBlock>(gpuAttn, layer + 1).ToArray(), capacity);
        using var kv = new KvCache(Enumerable.Repeat<IAttentionBlock>(attn, layer + 1).ToArray(), capacity);
        int pos0 = 0;
        foreach ((int n, bool streams) in new[] { (48, true), (40, false), (40, false) })
        {
            Assert.Equal(streams, stream.Streams(layer, n, pos0));
            long before = stream.LayersStreamed;
            HiddenState got = RandomHidden(n, c.EmbeddingLength, 11 + pos0);
            HiddenState expected = Copy(got);
            attn.Run(got, new BlockContext(pos0, kv, default));
            ffn.Run(got, new BlockContext(pos0, kv, default));
            stream.CompleteBatch();
            Assert.Equal(before + (streams ? 1 : 0), stream.LayersStreamed);
            float[] result = got.Span.ToArray();
            gpuAttn.Run(expected, new BlockContext(pos0, refKv, default));
            gpuFfn.Run(expected, new BlockContext(pos0, refKv, default));
            double err = ErrorMetrics.L2Rel(result, expected.Span);
            output.WriteLine($"n {n} at {pos0}: rel err {err:E2} ({(streams ? "streamed" : "cpu, past the stream capacity")})");
            Assert.True(err < 3e-2, $"n {n} at {pos0}: rel err {err}");
            refKv.Advance(n);
            kv.Advance(n);
            pos0 += n;
        }
        // Back within the capacity after a truncate: streams again.
        kv.Truncate(8);
        Assert.True(stream.Streams(layer, 48, 8));
    }

    [SkippableFact]
    public void OutputHeadMatchesCpu()
    {
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen3_06B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen3_06B);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 4);
        using var gpu = new GpuBackend(device, c, 40, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        using var cpuHead = new CpuOutputHead(cpu, f);
        using var gpuHead = new GpuOutputHead(gpu, f);
        HiddenState h = RandomHidden(40, c.EmbeddingLength, 5);
        int[] rows = [39, 0, 1, 2, 7, 8, 30, 31, 32, 33, 34, 35, 36, 37, 38, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23];
        var expected = new float[rows.Length * c.VocabSize];
        var got = new float[rows.Length * c.VocabSize];
        cpuHead.Logits(h, rows, expected);
        gpuHead.Logits(h, rows, got);
        double err = ErrorMetrics.L2Rel(got, expected);
        output.WriteLine($"head rms rel err {err:E2}");
        Assert.True(err < 2e-2, $"rel err {err}");
    }
}
