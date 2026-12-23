using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Vortice.Direct3D12;

namespace DirectLLM.Tests;

/// <summary>The real selectors' defaults, priors and gates (wave reduction, int8 GEMM, GDN lanes, weight buffers)
/// and the cost model's GEMM path scale and timestamp trust.</summary>
[Collection(KernelSelectionHarness.Collection)]
public class KernelSelectorPriorTests : KernelSelectionHarness
{
    /// <summary>Each candidate of every selector is a different <see cref="KernelPaths"/> (a candidate that changed no
    /// path would run the default silently), and a resolved load's paths are the selectors' choices applied in turn.</summary>
    [Fact]
    public void EveryCandidateIsItsOwnKernelPaths()
    {
        DeviceCaps caps = Rx6800 with { Uma = true };
        KernelPaths defaults = KernelPaths.Defaults(caps);
        foreach (IKernelSelector s in KernelSelectors.All)
        {
            KernelPaths[] paths = s.Candidates.Select(c => s.Apply(defaults, caps, c)).ToArray();
            Assert.Equal(paths.Length, paths.Distinct().Count());
        }
        DebugOptions forced = DebugKeys.Apply(["kernel=wave-reduction:tree", "kernel=gemm-q6k:fp32", "kernel=gdn-lanes:lanes8",
            "kernel=attn-tile-shape:fp32-half-tq", "kernel=weight-buffers:direct", "kernel=expert-tiles:mixed-small"]);
        KernelPaths p = KernelChoices.Resolve(caps, "x", "x", forced, null, s => KernelSelectors.Stamp(s)).Paths;
        Assert.Equal(defaults with
        {
            WaveReduction = WaveReduction.Tree, Int8Classes = Int8GemmClass.KQuant | Int8GemmClass.Block32, GdnLanes = 8,
            AttnTileShape = AttnTileShape.Fp32HalfTq, WeightKind = GpuBufferKind.HostVisible,
            ExpertTiles = ExpertTilePath.MixedSmall,
        }, p);
        Assert.False(p.UsesDmlGemm);
    }

    [Fact]
    public void WaveReductionKeepsTheRoundZeroChoiceAsDefaultAndPrior()
    {
        var w = new WaveReductionSelector();
        Assert.Equal("wave32", w.Default(Rx6800));
        Assert.Equal("wave32", w.Prior(Rx6800));
        Assert.All(w.Candidates, c => Assert.Null(w.Gate(Rx6800, c)));
        DeviceCaps warp = Rx6800 with { VendorId = DeviceCaps.Microsoft, Software = true, WaveLaneCountMin = 4, WaveLaneCountMax = 4 };
        Assert.Equal("tree", w.Default(warp));
        Assert.NotNull(w.Gate(warp, "wave32"));
        DeviceCaps arc = Rx6800 with { VendorId = DeviceCaps.Intel, WaveLaneCountMin = 8, WaveLaneCountMax = 32 };
        Assert.Equal("tree", w.Prior(arc)); // llama.cpp's evidence against pinning on Intel
        // The RX 6800 with nothing measured resolves to today's value.
        KernelChoices t = KernelChoices.Resolve(Rx6800, Rx6800.AdapterName, "1002:73bf:00000000:c3", new DebugOptions(), null,
            s => KernelSelectors.Stamp(s));
        Assert.Equal(WaveReduction.Wave32, t.Paths.WaveReduction);
        Assert.Equal(WaveReduction.Wave64, KernelChoices.Resolve(Rx6800, "x", "x",
            DebugKeys.Apply(["kernel=wave-reduction:wave64"]), null, s => KernelSelectors.Stamp(s)).Paths.WaveReduction);
        Assert.Throws<ArgumentException>(() => KernelChoices.Resolve(warp, "x", "x",
            DebugKeys.Apply(["kernel=wave-reduction:wave32"]), null, s => KernelSelectors.Stamp(s)));
    }

    [Fact]
    public void Int8GemmKeepsTheShaderModelRuleAsDefaultAndPrior()
    {
        Assert.Equal(["gemm-q4k", "gemm-q6k", "gemm-q8"], Int8GemmSelector.All.Select(s => s.Id));
        foreach (Int8GemmSelector s in Int8GemmSelector.All)
        {
            Assert.Equal("int8", s.Default(Rx6800));
            Assert.Equal("int8", s.Prior(Rx6800));
            Assert.Equal("fp32", s.Safe);
            Assert.All(s.Candidates, c => Assert.Null(s.Gate(Rx6800, c)));
            DeviceCaps sm62 = Rx6800 with { ShaderModel = ShaderModel.Model6_2 };
            Assert.Contains("shader model 6.4", s.Gate(sm62, "int8"));
            Assert.Equal("fp32", s.Default(sm62));
            Assert.All(s.Types, t => Assert.Equal(s.Class, GpuKernels.ClassOf(t)));
        }
        Assert.Equal(Int8GemmClass.None, GpuKernels.ClassOf(Gguf.GgmlType.F16));
        Assert.All(Enum.GetValues<Gguf.GgmlType>().Where(GpuKernels.SupportsInt8Gemm),
            t => Assert.NotEqual(Int8GemmClass.None, GpuKernels.ClassOf(t)));
        // Nothing measured on the RX 6800: int8 everywhere, the planner's GEMM rate unchanged.
        KernelChoices t = KernelChoices.Resolve(Rx6800, Rx6800.AdapterName, "1002:73bf:00000000:c3", new DebugOptions(), null,
            s => KernelSelectors.Stamp(s));
        Assert.Equal(Int8GemmClass.All, t.Paths.Int8Classes);
        Assert.Equal(1.0, t.GemmPathScale);
        // Unresolved: the defaults of a device below shader model 6.4, the fp32 GEMMs.
        Assert.Equal(Int8GemmClass.None, KernelChoices.None.Paths.Int8Classes);
        // A class forced to fp32 leaves the others on int8; fp32 on the K-quants lowers the planner's rate.
        t = KernelChoices.Resolve(Rx6800, "x", "x", DebugKeys.Apply(["kernel=gemm-q6k:fp32", "kernel=gemm-q4k:fp32"]), null,
            s => KernelSelectors.Stamp(s));
        Assert.Equal(Int8GemmClass.Block32, t.Paths.Int8Classes);
        Assert.Equal(1 / KernelChoices.Rx6800Int8Speedup, t.GemmPathScale, 9);
        // gemm-*:fp32 forces each int8 GEMM selector, not the DirectML GEMM ones.
        Assert.Equal(Int8GemmSelector.All.Select(s => new KernelForce(s.Id, "fp32")), KernelSelectors.Parse("gemm-*:fp32"));
        t = KernelChoices.Resolve(Rx6800, "x", "x", DebugKeys.Apply(["kernel=gemm-*:fp32"]), null, s => KernelSelectors.Stamp(s));
        Assert.Equal(Int8GemmClass.None, t.Paths.Int8Classes);
        Assert.All(t.Choices.Where(c => c.Selector.StartsWith("gemm-")), c => Assert.Equal(ChoiceSource.Forced, c.Source));
        Assert.Equal(1 / KernelChoices.Rx6800Int8Speedup, t.GemmPathScale, 9);
        Assert.Throws<FormatException>(() => KernelSelectors.Parse("gemm-*:int9"));
        Assert.Throws<FormatException>(() => KernelSelectors.Parse("nothing-*:fp32"));
    }

    [Fact]
    public void TheGemmPathScaleDependsOnlyOnTheChosenPath()
    {
        KernelChoices Measured(string candidate, double? speedup) => new()
        {
            Choices = [new KernelChoice("gemm-q4k", candidate, ChoiceSource.Measured, "") { SpeedOverSafe = speedup }],
            Paths = Int8GemmSelector.KQuant.Apply(KernelPaths.Defaults(Rx6800), Rx6800, candidate),
        };
        // A measured int8 speed-up does not move the plan (the same before and after the calibration).
        Assert.Equal(1, Measured("int8", 2).GemmPathScale);
        Assert.Equal(1, Measured("int8", null).GemmPathScale);
        Assert.Equal(1 / KernelChoices.Rx6800Int8Speedup, Measured("fp32", 1).GemmPathScale, 9);
        var m = new CostModel { GpuGemmFlops = 8e12, GpuGemmPathScale = 0.5 };
        Assert.Equal(4e12, m.GpuMatmulFlops);
        Assert.Equal(CostModel.DefaultGpuGemmFlops, new CostModel().GpuMatmulFlops);
        Assert.DoesNotContain("PathScale", System.Text.Json.JsonSerializer.Serialize(m));
    }

    [Fact]
    public void Int8GemmCheckDataIsValid()
    {
        var rng = new Random(5);
        foreach (Gguf.GgmlType type in Int8GemmSelector.All.SelectMany(s => s.Types))
        {
            byte[] w = CheckData.QuantWeights(type, 512, 3, rng);
            float[] row = Quant.Dequant.Row(type, w, 512);
            Assert.All(row, v => Assert.True(float.IsFinite(v) && Math.Abs(v) < 100, $"{type}: {v}"));
        }
        float[] x = CheckData.GridActivations(512, 256, rng);
        for (int b = 0; b < 2; b++)
        {
            float max = x.Skip(b * 256).Take(256).Max(Math.Abs);
            float d = max / 127;
            Assert.All(x.Skip(b * 256).Take(256), v => Assert.Equal(Math.Round(v / d), v / d, 3));
        }
    }

    [Fact]
    public void GdnLanesKeepsFourAsDefaultAndPrior()
    {
        var g = new GdnLanesSelector();
        Assert.Equal("lanes4", g.Default(Rx6800));
        Assert.Equal("lanes4", g.Prior(Rx6800));
        Assert.Equal("lanes4", g.Safe);
        Assert.Equal([2, 4, 8], g.Candidates.Select(GdnLanesSelector.ToLanes));
        Assert.Equal(4, KernelChoices.Resolve(Rx6800, "x", "x", new DebugOptions(), null, s => KernelSelectors.Stamp(s)).Paths.GdnLanes);
        Assert.Equal(8, KernelChoices.Resolve(Rx6800, "x", "x", DebugKeys.Apply(["kernel=gdn-lanes:lanes8"]), null,
            s => KernelSelectors.Stamp(s)).Paths.GdnLanes);
        Assert.Equal(4, KernelChoices.None.Paths.GdnLanes);
    }

    [Fact]
    public void ExpertTilesKeepMixedAsDefaultAndPrior()
    {
        var s = new ExpertTilesSelector();
        Assert.Equal("mixed", s.Default(Rx6800));
        Assert.Equal("mixed", s.Prior(Rx6800));
        Assert.Equal("uniform", s.Safe);
        Assert.All(s.Candidates, c => Assert.Null(s.Gate(Rx6800, c)));
        Assert.Equal(ExpertTilePath.Uniform, KernelChoices.Resolve(Rx6800, "x", "x",
            DebugKeys.Apply(["kernel=expert-tiles:uniform"]), null, k => KernelSelectors.Stamp(k)).Paths.ExpertTiles);
        // Every pair of the workload is in one tile, whatever the path.
        int[] counts = ExpertTilesSelector.WorkloadPairs();
        foreach (ExpertTilePath path in Enum.GetValues<ExpertTilePath>())
        {
            (uint[] table, ulong order, ExpertTileRun[] runs) = ExpertTilesSelector.Tiles(path, GgmlType.Q4_K, counts);
            var seen = new List<int>();
            foreach (ExpertTileRun r in runs)
            {
                for (int t = r.Tile0; t < r.Tile0 + r.Tiles; t++)
                {
                    Assert.InRange((int)table[t * 3 + 2], 1, r.Bm);
                    seen.AddRange(Enumerable.Range((int)table[t * 3 + 1], (int)table[t * 3 + 2]));
                }
            }
            Assert.Equal(Enumerable.Range(0, counts.Sum()), seen.Order());
            Assert.Equal((ulong)runs.Sum(r => r.Tiles) * 12, order);
        }
    }

    [Fact]
    public void WeightBuffersStageOnDiscreteCardsAndMayGoDirectOnUma()
    {
        var w = new WeightBufferSelector();
        DeviceCaps igpu = Rx6800 with { AdapterName = "AMD Radeon(TM) Graphics", Uma = true };
        DeviceCaps coherent = igpu with { CacheCoherentUma = true };
        Assert.Equal("staging", w.Safe);
        Assert.Equal("staging", w.Default(Rx6800));
        Assert.Equal("staging", w.Prior(Rx6800));
        Assert.Equal("staging", w.Prior(coherent));
        Assert.Contains("UMA", w.Gate(Rx6800, "direct"));
        Assert.Null(w.Gate(igpu, "direct"));
        Assert.Equal(GpuBufferKind.Device, WeightBufferSelector.KindOf("staging", coherent));
        Assert.Equal(GpuBufferKind.HostVisible, WeightBufferSelector.KindOf("direct", igpu));
        Assert.Equal(GpuBufferKind.HostCached, WeightBufferSelector.KindOf("direct", coherent));

        // The RX 6800 runs one candidate; a UMA adapter starts on the prior; the key forces direct only where it runs.
        KernelChoices discrete = KernelChoices.Resolve(Rx6800, "x", "x", new DebugOptions(), null, s => KernelSelectors.Stamp(s));
        Assert.Equal(GpuBufferKind.Device, discrete.Paths.WeightKind);
        Assert.Equal(ChoiceSource.OnlyCandidate, discrete.Choices.Single(c => c.Selector == "weight-buffers").Source);
        Assert.Equal(GpuBufferKind.Device, KernelChoices.Resolve(coherent, "x", "x", new DebugOptions(), null, s => KernelSelectors.Stamp(s)).Paths.WeightKind);
        DebugOptions direct = DebugKeys.Apply(["kernel=weight-buffers:direct"]);
        Assert.Equal(GpuBufferKind.HostCached, KernelChoices.Resolve(coherent, "x", "x", direct, null, s => KernelSelectors.Stamp(s)).Paths.WeightKind);
        Assert.Throws<ArgumentException>(() => KernelChoices.Resolve(Rx6800, "x", "x", direct, null, s => KernelSelectors.Stamp(s)));
        Assert.Equal(GpuBufferKind.Device, KernelChoices.None.Paths.WeightKind);

        // WARP reports cache-coherent UMA: direct is never chosen there, but the key still forces it (the WARP tests).
        DeviceCaps warp = coherent with { AdapterName = "Microsoft Basic Render Driver", Software = true };
        Assert.Contains("software", w.Gate(warp, "direct"));
        Assert.Null(w.ForceGate(warp, "direct"));
        KernelChoices onWarp = KernelChoices.Resolve(warp, "x", "x", new DebugOptions(), null, s => KernelSelectors.Stamp(s));
        Assert.Equal(ChoiceSource.OnlyCandidate, onWarp.Choices.Single(c => c.Selector == "weight-buffers").Source);
        Assert.Equal(GpuBufferKind.HostCached, KernelChoices.Resolve(warp, "x", "x", direct, null, s => KernelSelectors.Stamp(s)).Paths.WeightKind);
    }

    [Fact]
    public void SingleDispatchTimestampsAreTrustedUnlessMeasuredOff()
    {
        Assert.True(new CostModel().SingleDispatchTimestamps);
        Assert.True(new CostModel { TimestampError = 0.05 }.SingleDispatchTimestamps);
        Assert.False(new CostModel { TimestampError = 0.5 }.SingleDispatchTimestamps);
        string json = System.Text.Json.JsonSerializer.Serialize(new CostModel());
        Assert.Null(System.Text.Json.JsonSerializer.Deserialize<CostModel>(json)!.TimestampError);
    }
}
