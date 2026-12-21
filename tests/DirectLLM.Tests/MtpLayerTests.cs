using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The multi-token-prediction (nextn) layer after the trunk: the config keeps it
/// (<see cref="ModelConfig.NextnLayers"/>, per-layer kinds for its index), and its attention and FFN blocks build at
/// layer n_layer from blk.{n_layer}.* through the architecture's factories, with a KV cache indexed by that layer
/// (<see cref="KvCache.FirstLayer"/>). The CPU and GPU attention blocks agree on it like on a trunk layer. Running the
/// MTP head itself (eh_proj, enorm, hnorm) is not part of this.</summary>
[Collection("gpu")]
[Trait("Category", "Model")]
public class MtpLayerTests(GpuFixture fixture, ITestOutputHelper output)
{
    private static HiddenState RandomHidden(int n, int width, int seed)
    {
        var h = new HiddenState(n, width);
        h.Resize(n);
        var rng = new Random(seed);
        foreach (ref float v in h.Span)
        {
            v = (float)(rng.NextDouble() * 2 - 1);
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

    public static TheoryData<string> Models => new() { "qwen35-0.8b", "qwen4-tiny", "qwen4-wide" };

    private static string PathOf(string model) => model switch
    {
        "qwen35-0.8b" => TestModels.Qwen35_08B,
        "qwen4-tiny" => TestModels.Qwen4Tiny,
        _ => TestModels.Qwen4Wide,
    };

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void ConfigKeepsTheNextnLayer(string model)
    {
        string path = PathOf(model);
        TestModels.Require(path);
        using GgufFile f = GgufFile.Open(path);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        Assert.Equal(1, c.NextnLayers);
        Assert.Equal(f.GetInt32(c.Architecture + ".block_count"), c.BlockCount);
        Assert.Equal(c.BlockCount, c.Linear!.RecurrentLayers.Length);
        Assert.False(c.Linear.IsRecurrent(c.LayerCount)); // the MTP layer is full attention
        if (c.Qwen4 is { } q)
        {
            Assert.Equal(c.BlockCount, q.CompressRatios.Length);
        }
        Assert.NotNull(f.FindTensor($"blk.{c.LayerCount}.nextn.eh_proj.weight"));
    }

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void MtpBlocksBuildAtTheirLayer(string model)
    {
        string path = PathOf(model);
        TestModels.Require(path);
        using GgufFile f = GgufFile.Open(path);
        (IModelArchitecture arch, ModelConfig c) = ModelArchitectures.Resolve(f);
        int layer = c.LayerCount;
        using var cpu = new CpuBackend(c, 4);
        var build = new BlockBuild { File = f, Config = c, Cpu = cpu };
        IAttentionBlock attn = arch.CreateAttention(build, layer, onGpu: false);
        IBlockExecutor ffn = arch.CreateFfn(build, layer, onGpu: false);
        try
        {
            Assert.Equal(layer, attn.Layer);
            Assert.Equal(layer, ffn.Layer);
            using var kv = new KvCache([attn], 32, firstLayer: layer);
            int pos0 = 0;
            foreach (int n in new[] { 5, 1 })
            {
                HiddenState h = RandomHidden(n, c.HiddenWidth, pos0);
                float[] before = h.Span.ToArray();
                var ctx = new BlockContext(pos0, kv, default) { Tokens = kv.Stage(new int[n]) };
                attn.Run(h, ctx);
                ffn.Run(h, ctx);
                kv.Advance(n);
                Assert.All(h.Span.ToArray(), v => Assert.True(float.IsFinite(v)));
                Assert.False(before.AsSpan().SequenceEqual(h.Span), "the MTP layer left the hidden state unchanged");
                pos0 += n;
            }
        }
        finally
        {
            attn.Dispose();
            ffn.Dispose();
        }
    }

    /// <summary>The MTP layer's attention on the GPU against the CPU (a prompt batch, then a decode step over the KV it
    /// wrote): the wiring of a layer built at n_layer, to the usual CPU-vs-GPU error.</summary>
    [SkippableTheory]
    [MemberData(nameof(Models))]
    [Trait("Category", "Gpu")]
    public void MtpAttentionMatchesOnTheGpu(string model)
    {
        GpuDevice device = fixture.Require();
        string path = PathOf(model);
        TestModels.Require(path);
        using GgufFile f = GgufFile.Open(path);
        (IModelArchitecture arch, ModelConfig c) = ModelArchitectures.Resolve(f);
        Skip.If(model == "qwen4-tiny", "the tiny Qwen4 model's shapes have no GPU kernels");
        int layer = c.LayerCount;
        using var cpu = new CpuBackend(c, 4);
        using var gpu = new GpuBackend(device, c, 32, arch.GpuScratch(c), ownsDevice: false);
        var cpuBuild = new BlockBuild { File = f, Config = c, Cpu = cpu };
        var gpuBuild = new BlockBuild { File = f, Config = c, Cpu = cpu, Gpu = gpu };
        using IAttentionBlock cpuAttn = arch.CreateAttention(cpuBuild, layer, onGpu: false);
        using IAttentionBlock gpuAttn = arch.CreateAttention(gpuBuild, layer, onGpu: true);
        using var cpuKv = new KvCache([cpuAttn], 32, firstLayer: layer);
        using var gpuKv = new KvCache([gpuAttn], 32, firstLayer: layer);
        int pos0 = 0;
        foreach (int n in new[] { 9, 1 })
        {
            HiddenState hc = RandomHidden(n, c.HiddenWidth, 7 + pos0);
            HiddenState hg = Copy(hc);
            int[] ids = new int[n];
            cpuAttn.Run(hc, new BlockContext(pos0, cpuKv, default) { Tokens = cpuKv.Stage(ids) });
            gpuAttn.Run(hg, new BlockContext(pos0, gpuKv, default) { Tokens = gpuKv.Stage(ids) });
            double err = ErrorMetrics.L2Rel(hg.Span, hc.Span); // downloads (and combines) on the GPU
            output.WriteLine($"{model} layer {layer}, n {n} at {pos0}: rel err {err:E2}");
            Assert.True(err < 3e-2, $"rel err {err}");
            cpuKv.Advance(n);
            gpuKv.Advance(n);
            pos0 += n;
        }
    }

    /// <summary>Qwen4-35B-A3B's MTP FFN on the GPU against the CPU: its routed experts are Q4_0, resident in VRAM
    /// (the Q4_0 expert matvec for decode and verify batches, the grouped GEMM's Q4_0 dequantization for a prompt
    /// batch), its shared expert's Q4_0 matrices converted to Q8_0 on upload.</summary>
    /// <remarks>The trunk's last layer (K-quant experts through the slot cache) is the yardstick: random hidden states
    /// route near ties, so a few rows pick other experts on the CPU than on the GPU, on both layers.</remarks>
    [SkippableTheory]
    [InlineData(39)]
    [InlineData(40)]
    [Trait("Category", "Gpu")]
    [Trait("Category", "Slow")]
    [Trait("Category", "Huge")]
    [Trait(HugeModel.Trait, HugeModel.Qwen4)]
    public void Qwen4MtpFfnMatchesOnTheGpu(int layer)
    {
        Slow.Require();
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen4_35B_A3B);
        using GgufFile f = GgufFile.Open(TestModels.Qwen4_35B_A3B);
        (IModelArchitecture arch, ModelConfig c) = ModelArchitectures.Resolve(f);
        Assert.Equal(layer == c.LayerCount, f.GetTensor($"blk.{layer}.ffn_gate_exps.weight").Type == GgmlType.Q4_0);
        using var cpu = new CpuBackend(c, 8);
        using var gpu = new GpuBackend(device, c, 32, arch.GpuScratch(c), ownsDevice: false);
        using var shared = new GpuMoeShared(gpu, cpu, f, new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = 256,
            DecodeMissPolicy = ExpertMissPolicy.Upload,
            PrefillMissPolicy = ExpertMissPolicy.Upload,
        }, c.LayerCount, routerInput: arch.CreateRouterInput(f, c));
        var cpuBuild = new BlockBuild { File = f, Config = c, Cpu = cpu };
        var gpuBuild = new BlockBuild { File = f, Config = c, Cpu = cpu, Gpu = gpu, Moe = shared };
        using IBlockExecutor cpuFfn = arch.CreateFfn(cpuBuild, layer, onGpu: false);
        using IBlockExecutor gpuFfn = arch.CreateFfn(gpuBuild, layer, onGpu: true);
        using var kv = new KvCache([], 0);
        int rows = 0, close = 0;
        foreach ((int n, bool decode) in new[] { (1, true), (1, true), (2, true), (4, true), (20, false) })
        {
            HiddenState hc = RandomHidden(n, c.HiddenWidth, 31 + rows);
            HiddenState hg = Copy(hc);
            float[] x0 = hc.Span.ToArray();
            cpuFfn.Run(hc, new BlockContext(0, kv, default, decode));
            gpuFfn.Run(hg, new BlockContext(0, kv, default, decode));
            float[] dc = hc.Span.ToArray(), dg = hg.Span.ToArray(); // downloads (and combines) on the GPU
            int w = c.HiddenWidth;
            var errs = new double[n];
            for (int t = 0; t < n; t++)
            {
                float[] gt = new float[w], ct = new float[w];
                for (int i = 0; i < w; i++)
                {
                    gt[i] = dg[t * w + i] - x0[t * w + i];
                    ct[i] = dc[t * w + i] - x0[t * w + i];
                }
                errs[t] = ErrorMetrics.L2Rel(gt, ct);
            }
            rows += n;
            close += errs.Count(e => e < 3e-2);
            output.WriteLine($"layer {layer}, n {n}: rel err of the rows' updates " +
                string.Join(" ", errs.Select(e => e.ToString("E1"))));
        }
        // A row whose random state routes a near tie picks another expert on one side; the rest agree closely.
        Assert.True(close >= rows * 3 / 4, $"{close} of {rows} rows within 3e-2");
    }
}
