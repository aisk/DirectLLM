using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The GPU's grouped attention kernel (attn_group.hlsl) end to end, past 256 keys, on the synthetic model of
/// its shape (<see cref="SyntheticModels.Qwen3Grouped"/>; the small downloaded models all take the per-head kernel):
/// prefill batches and decode steps (each chunks the key range its own way) give the logits of the per-head kernel
/// (attn.hlsl) on the same engine, and of the CPU.</summary>
public abstract class GroupedAttentionChecks(DeviceFixture gpu, ITestOutputHelper output)
{
    private const int Prefill = 320, Decode = 24;

    /// <summary>Options of a load on <paramref name="device"/>; <paramref name="wave"/> forces the wave reduction
    /// (0 tree, 32, 64; -1 the device's choice), <paramref name="attention"/> the kernel.</summary>
    private EngineOptions Options(ComputeDevice device, int wave = -1, TiledAttentionMode attention = TiledAttentionMode.Auto,
        bool q8 = false) => new EngineOptions
    {
        Context = 512,
        Device = device,
        AdapterIndex = device == ComputeDevice.Gpu ? gpu.AdapterIndex : null,
        Log = _ => { },
        // The own kernels only: DirectML would take the long prefill batches. Fp32 GEMMs: the int8 GEMMs' rounding
        // turns the kernels' different order of summation into a difference of about 4e-3.
        Debug = new DebugOptions
        {
            PrefillBatch = 64,
            TiledAttention = attention,
            Kernels = wave < 0
                ? [.. KernelSelectors.Parse("gemm-*:fp32"), new KernelForce(AttnPrefillSelector.SelectorId, AttnPrefillSelector.Own)]
                :
                [
                    .. KernelSelectors.Parse("gemm-*:fp32"),
                    new KernelForce(AttnPrefillSelector.SelectorId, AttnPrefillSelector.Own),
                    new KernelForce(WaveReductionSelector.SelectorId, WaveReductionSelector.ToCandidate((WaveReduction)wave)),
                ],
        },
    }.WithKv(q8 ? KvFormats.Q8Head : KvFormats.F16);

    /// <summary>The logits of the prompt's positions from 256 keys on (prefill batches of 64), then of
    /// <see cref="Decode"/> decode steps.</summary>
    private static float[] Run(Engine engine, int[] tokens)
    {
        int vocab = engine.Config.VocabSize;
        using Session s = engine.CreateSession();
        float[] prompt = s.EvalAll(tokens.AsSpan(0, Prefill));
        var logits = new List<float>(prompt.AsSpan(256 * vocab).ToArray());
        for (int i = Prefill; i < tokens.Length; i++)
        {
            logits.AddRange(s.Eval(tokens.AsSpan(i, 1)));
        }
        return [.. logits];
    }

    [SkippableTheory]
    [InlineData(-1)] // the device's prior
    [InlineData(0)]
    [InlineData(32)]
    [InlineData(64)]
    [InlineData(-1, true)]
    [InlineData(-1, true, 8)]
    [InlineData(-1, true, 16)]
    public void GroupedKernelMatchesPerHeadAndCpuPast256Keys(int wave, bool q8 = false, int group = 4)
    {
        GpuDevice device = gpu.Require();
        if (wave >= 0)
        {
            string? reason = WaveReductions.Unsupported(device.Caps, (WaveReduction)wave);
            Skip.If(reason is not null, reason);
        }
        string path = group switch
        {
            4 => SyntheticModels.Qwen3Grouped,
            8 => SyntheticModels.Qwen3GroupsOf8,
            _ => SyntheticModels.Qwen3GroupsOf16,
        };
        var rng = new Random(256);
        int[] tokens = Enumerable.Range(0, Prefill + Decode).Select(_ => rng.Next(256)).ToArray();

        float[] OnGpu(TiledAttentionMode attention)
        {
            using Engine engine = Engine.Load(path, Options(ComputeDevice.Gpu, wave, attention, q8));
            Assert.Equal(ComputeDevice.Gpu, engine.Backend);
            Assert.Equal(engine.Config.LayerCount, engine.Placement!.GpuLayers);
            Assert.Equal((2 * group, 2, 128), (engine.Config.HeadCount, engine.Config.HeadCountKv, engine.Config.HeadDim));
            GpuKernels kernels = engine.Model.Owned.OfType<GpuBackend>().Single().Kernels;
            Assert.Equal(attention != TiledAttentionMode.PerHead, kernels.UsesGroupedAttention(2 * group, 2, 128));
            if (wave >= 0)
            {
                Assert.Equal((WaveReduction)wave, kernels.Paths.WaveReduction);
            }
            return Run(engine, tokens);
        }
        float[] grouped = OnGpu(TiledAttentionMode.Off), perHead = OnGpu(TiledAttentionMode.PerHead);

        if (wave < 0)
        {
            double tiledErr = ErrorMetrics.L2Rel(OnGpu(TiledAttentionMode.On), perHead);
            output.WriteLine($"rms rel err: tiled vs per-head {tiledErr:E2}");
            Assert.True(tiledErr < (q8 ? 1e-3 : 1e-4), $"tiled vs per-head: {tiledErr}");
        }

        float[] cpu;
        using (Engine c = Engine.Load(path, Options(ComputeDevice.Cpu, q8: q8)))
        {
            cpu = Run(c, tokens);
        }
        Assert.All(grouped, v => Assert.True(float.IsFinite(v)));
        double kernelsErr = ErrorMetrics.L2Rel(grouped, perHead);
        double groupedErr = ErrorMetrics.L2Rel(grouped, cpu), perHeadErr = ErrorMetrics.L2Rel(perHead, cpu);
        output.WriteLine($"rms rel err: grouped vs per-head {kernelsErr:E2}, grouped vs CPU {groupedErr:E2}, " +
            $"per-head vs CPU {perHeadErr:E2}");
        // The two kernels differ only in their order of summation.
        Assert.True(kernelsErr < 1e-4, $"grouped vs per-head: {kernelsErr}");
        // The CPU quantizes activations to Q8_K, the GPU does not (SyntheticModelGpuTests: 2e-2 to 4e-2).
        Assert.True(groupedErr < 8e-2, $"grouped vs CPU: {groupedErr}");
    }
}

/// <summary><see cref="GroupedAttentionChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class GroupedAttentionGpuTests(GpuFixture gpu, ITestOutputHelper output) : GroupedAttentionChecks(gpu, output);

/// <summary><see cref="GroupedAttentionChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class GroupedAttentionWarpTests(WarpFixture gpu, ITestOutputHelper output) : GroupedAttentionChecks(gpu, output);
