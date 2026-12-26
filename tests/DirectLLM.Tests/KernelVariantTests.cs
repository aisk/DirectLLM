using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using DirectLLM.TestSupport;
using Vortice.Direct3D12;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The matvec shapes and wave pins and the attention wave pins on a device, each forced through its
/// selector's <see cref="IKernelSelector.Apply"/> on more shapes and types than the known-answer checks run, against
/// fp64 references. Candidates the automatic choice skips on the device run too, where the device can
/// (<see cref="IKernelSelector.ForceGate"/>).</summary>
public abstract class KernelVariantChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    public static TheoryData<string> CandidatesOf(string selector)
    {
        var data = new TheoryData<string>();
        foreach (string c in KernelSelectors.Find(selector)!.Candidates)
        {
            data.Add(c);
        }
        return data;
    }

    private GpuKernels Forced(GpuDevice device, string selector, string candidate, KernelPaths? paths = null)
    {
        IKernelSelector s = KernelSelectors.Find(selector)!;
        string? gate = s.ForceGate(device.Caps, candidate);
        Skip.If(gate is not null, gate);
        return new GpuKernels(device, s.Apply(paths ?? KernelPaths.Defaults(device.Caps), device.Caps, candidate));
    }

    /// <summary>Every quantized type on rows long and short enough for each branch of the built-in shapes, for one
    /// token and a 3-token verify batch, written and accumulated.</summary>
    [SkippableTheory]
    [MemberData(nameof(CandidatesOf), MatVecShapeSelector.SelectorId)]
    public void MatVecShapesMatchTheReference(string candidate) =>
        CheckMatVec(Forced(fixture.Require(), MatVecShapeSelector.SelectorId, candidate), candidate);

    [SkippableTheory]
    [MemberData(nameof(CandidatesOf), MatVecWaveSelector.SelectorId)]
    public void MatVecWavePinsMatchTheReference(string candidate) =>
        CheckMatVec(Forced(fixture.Require(), MatVecWaveSelector.SelectorId, candidate), candidate);

    /// <summary>The fp32 GEMMs of every type of the wave path (and F16, which stays on the tiles), on row and column
    /// counts below, at and past a group's 16, with guard values behind Y.</summary>
    [SkippableTheory]
    [MemberData(nameof(CandidatesOf), Fp32GemmTilesSelector.SelectorId)]
    public void Fp32GemmTilesMatchTheReference(string candidate)
    {
        GpuDevice gpu = fixture.Require();
        GpuKernels kernels = Forced(gpu, Fp32GemmTilesSelector.SelectorId, candidate,
            KernelPaths.Defaults(gpu.Caps) with { Int8Classes = Int8GemmClass.None });
        foreach (GgmlType type in GpuKernels.WaveGemmTypes.Append(GgmlType.F16))
        {
            var rng = new Random(90 + (int)type);
            foreach ((int nIn, int nOut, int m) in new[] { (256, 5, 5), (1024, 64, 16), (2048, 131, 33), (4096, 1000, 70) })
            {
                byte[] w = type == GgmlType.F16
                    ? System.Runtime.InteropServices.MemoryMarshal.AsBytes(
                        QuantRandom.Floats(nIn * nOut, rng).Select(v => (Half)v).ToArray().AsSpan()).ToArray()
                    : QuantRandom.Weights(type, nIn, nOut, rng);
                float[] x = QuantRandom.Floats(m * nIn, rng);
                float[] y0 = [.. QuantRandom.Floats(m * nOut, rng), 1f, 2f, 3f, 4f];
                double[] expected = Reference.Gemm(type, w, x, m, nIn, nOut);
                using GpuBuffer wb = GpuTestData.Buffer<byte>(gpu, w, "w");
                using GpuBuffer xb = GpuTestData.Buffer<float>(gpu, x, "x");
                using GpuBuffer yb = GpuTestData.Buffer<float>(gpu, y0, "y");
                kernels.Gemm(type, wb, nIn, nOut, xb, m, yb, accumulate: true);
                float[] added = GpuTestData.Read(gpu, yb, y0.Length);
                kernels.Gemm(type, wb, nIn, nOut, xb, m, yb);
                float[] stored = GpuTestData.Read(gpu, yb, y0.Length);
                double e1 = CheckData.RelError(stored.AsSpan(0, m * nOut), expected);
                double e2 = CheckData.RelError(added.AsSpan(0, m * nOut), expected.Select((e, i) => e + y0[i]).ToArray());
                Assert.True(e1 < 2e-5 && e2 < 2e-5, $"{candidate} {type} {nIn}x{nOut} m={m}: {e1:E1} stored, {e2:E1} accumulated");
                Assert.Equal([1f, 2f, 3f, 4f], stored[^4..]);
                Assert.Equal([1f, 2f, 3f, 4f], added[^4..]);
            }
        }
    }

    /// <summary>The quantized types in GGUF layout, then planar Q4_0, whose matvec takes the same shapes and pins.</summary>
    private void CheckMatVec(GpuKernels kernels, string candidate)
    {
        GpuDevice gpu = kernels.Device;
        foreach (GgmlType type in KernelVariantTests.QuantTypes)
        {
            var rng = new Random(80 + (int)type);
            foreach ((int nIn, int nOut) in new[] { (512, 130), (2048, 67), (4096, 61), (12288, 9) })
            {
                byte[] w = QuantRandom.Weights(type, nIn, nOut, rng);
                float[] x = QuantRandom.Floats(3 * nIn, rng);
                float[] y0 = QuantRandom.Floats(3 * nOut, rng);
                double[] expected = Reference.Gemm(type, w, x, 3, nIn, nOut);
                using GpuBuffer wb = GpuTestData.Buffer<byte>(gpu, w, "w");
                using GpuBuffer xb = GpuTestData.Buffer<float>(gpu, x, "x");
                using GpuBuffer yb = GpuTestData.Buffer<float>(gpu, y0, "y");
                kernels.MatVec(type, wb, nIn, nOut, xb, yb);
                float[] one = GpuTestData.Read(gpu, yb, nOut);
                gpu.Upload(yb, y0.AsSpan());
                kernels.MatVec(type, wb, nIn, nOut, xb, yb, accumulate: true, m: 3);
                float[] three = GpuTestData.Read(gpu, yb, 3 * nOut);
                double e1 = CheckData.RelError(one, expected.AsSpan(0, nOut));
                double e3 = CheckData.RelError(three, expected.Select((e, i) => e + y0[i]).ToArray());
                output.WriteLine($"{candidate} {type} {nIn}x{nOut}: rel err {e1:E2}, 3 rows accumulated {e3:E2}");
                Assert.True(e1 < 1e-5 && e3 < 1e-5, $"{candidate} {type} {nIn}x{nOut}: rel err {e1:E2}, {e3:E2}");
            }
        }
        CheckPlanar(kernels, candidate);
        Assert.False(kernels.PinRejected);
    }

    private void CheckPlanar(GpuKernels kernels, string candidate)
    {
        GpuDevice gpu = kernels.Device;
        var rng = new Random(79);
        foreach ((int nIn, int nOut) in new[] { (512, 130), (2048, 67), (4096, 61) })
        {
            byte[] w = CheckData.QuantWeights(GgmlType.Q4_0, nIn, nOut, rng);
            float[] x = QuantRandom.Floats(3 * nIn, rng);
            float[] y0 = QuantRandom.Floats(3 * nOut, rng);
            double[] expected = Reference.Gemm(GgmlType.Q4_0, w, x, 3, nIn, nOut);
            using GpuBuffer wb = GpuTestData.Buffer<byte>(gpu, Planar(w, nIn, nOut), "w");
            using GpuBuffer xb = GpuTestData.Buffer<float>(gpu, x, "x");
            using GpuBuffer yb = GpuTestData.Buffer<float>(gpu, y0, "y");
            kernels.MatVecQ4Planar(wb, nIn, nOut, xb, yb);
            float[] one = GpuTestData.Read(gpu, yb, nOut);
            gpu.Upload(yb, y0.AsSpan());
            kernels.MatVecQ4Planar(wb, nIn, nOut, xb, yb, accumulate: true, m: 3);
            float[] three = GpuTestData.Read(gpu, yb, 3 * nOut);
            double e1 = CheckData.RelError(one, expected.AsSpan(0, nOut));
            double e3 = CheckData.RelError(three, expected.Select((e, i) => e + y0[i]).ToArray());
            output.WriteLine($"{candidate} planar Q4_0 {nIn}x{nOut}: rel err {e1:E2}, 3 rows accumulated {e3:E2}");
            Assert.True(e1 < 1e-5 && e3 < 1e-5, $"{candidate} planar Q4_0 {nIn}x{nOut}: rel err {e1:E2}, {e3:E2}");
        }
    }

    private static unsafe byte[] Planar(byte[] w, int nIn, int nOut)
    {
        var planar = new byte[GpuKernels.Q4PlanarBytes(nIn, nOut) + 16];
        fixed (byte* src = w)
        fixed (byte* dst = planar)
        {
            GpuKernels.Q4_0ToPlanar(src, dst, nIn, nOut, 0, nOut);
        }
        return planar;
    }

    /// <summary>Tiled and grouped attention, a batch and a decode token, over both softmax forms the grouped kernel
    /// can be asked for.</summary>
    [SkippableTheory]
    [MemberData(nameof(CandidatesOf), AttnWaveSelector.SelectorId)]
    public void AttentionWavePinsMatchTheReference(string candidate)
    {
        GpuDevice device = fixture.Require();
        KernelPaths defaults = KernelPaths.Defaults(device.Caps);
        foreach ((int heads, int kv, int hd) in new[] { (8, 2, 128), (16, 2, 256) })
        {
            foreach ((int n, int pos0) in new[] { (1, 700), (37, 100) })
            {
                using var c = new AttentionCase(device, n, pos0, heads, kv, hd, new Random(81));
                double[] expected = c.Expected();
                foreach (WaveReduction reduction in new[] { WaveReduction.Tree, defaults.WaveReduction }.Distinct())
                {
                    foreach (TiledAttentionMode mode in new[] { TiledAttentionMode.On, TiledAttentionMode.Off })
                    {
                        GpuKernels k = Forced(device, AttnWaveSelector.SelectorId, candidate,
                            defaults with { WaveReduction = reduction, TiledAttention = mode });
                        CheckResult r = c.Check(k, expected, 1e-4, $"{candidate} {reduction} tiled {mode} {heads}/{kv}x{hd} n {n}");
                        output.WriteLine($"{candidate} {reduction} tiled {mode} {heads}/{kv}x{hd} n {n}: rel err {r.Error:E2}");
                        Assert.True(r.Passed, r.Reason);
                        Assert.False(k.PinRejected);
                    }
                }
            }
        }
    }
}

[Collection("gpu")]
[Trait("Category", "Gpu")]
public class KernelVariantGpuTests(GpuFixture fixture, ITestOutputHelper output) : KernelVariantChecks(fixture, output);

/// <summary><see cref="KernelVariantChecks"/> on WARP (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class KernelVariantWarpTests(WarpFixture fixture, ITestOutputHelper output) : KernelVariantChecks(fixture, output);

/// <summary>The same candidates without a device: which hardware checks, compiles and times them, what a load
/// resolves, and that every weight type compiles in every shape (DXC only).</summary>
public class KernelVariantTests
{
    /// <summary>The types with a dense quantized matvec.</summary>
    internal static readonly GgmlType[] QuantTypes =
        [.. Enum.GetValues<GgmlType>().Distinct().Where(t => GpuKernels.SupportsMatMul(t) &&
            t is not (GgmlType.F32 or GgmlType.F16 or GgmlType.BF16))];

    private static DeviceCaps Caps(uint vendor, int min, int max, ShaderModel sm = ShaderModel.Model6_8,
        bool software = false) => new()
    {
        AdapterName = "test", VendorId = vendor, WaveOps = true, WaveLaneCountMin = min, WaveLaneCountMax = max,
        ShaderModel = sm, Software = software, Native16BitShaderOps = true,
    };

    private static readonly DeviceCaps Rdna = Caps(DeviceCaps.Amd, 32, 64), Gcn = Caps(DeviceCaps.Amd, 64, 64),
        Nvidia = Caps(DeviceCaps.Nvidia, 32, 32), Alchemist = Caps(DeviceCaps.Intel, 8, 32),
        Xe2 = Caps(DeviceCaps.Intel, 16, 32), Warp = Caps(DeviceCaps.Microsoft, 4, 4, software: true),
        OldIntel = Caps(DeviceCaps.Intel, 8, 32, ShaderModel.Model6_5);

    private static string[] Automatic(IKernelSelector s, DeviceCaps caps) =>
        [.. s.Candidates.Where(c => s.Gate(caps, c) is null)];

    [Fact]
    public void CandidatesAreTimedOnlyWhereTheyMayWin()
    {
        var shape = new MatVecShapeSelector();
        Assert.Equal(["rows4"], Automatic(shape, Rdna));
        Assert.Equal(["rows4"], Automatic(shape, Gcn));
        Assert.Equal(["rows4"], Automatic(shape, Warp));
        Assert.Equal(["rows4", "rows2", "lanes32"], Automatic(shape, Nvidia));
        Assert.Equal(["rows4", "rows2", "lanes16-rows2", "sliced"], Automatic(shape, Alchemist));
        Assert.Equal(["rows4", "rows2", "lanes16-rows2", "sliced"], Automatic(shape, Xe2));
        Assert.Equal(["rows4", "rows2", "lanes16-rows2", "sliced"], Automatic(shape, OldIntel));

        var wave = new MatVecWaveSelector();
        Assert.Equal(["driver", "wave32", "wave64"], Automatic(wave, Rdna));
        Assert.Equal(["driver"], Automatic(wave, Gcn));
        Assert.Equal(["driver"], Automatic(wave, Nvidia));
        Assert.Equal(["driver"], Automatic(wave, Warp));
        Assert.Equal(["driver", "wave8", "wave16"], Automatic(wave, Alchemist));
        Assert.Equal(["driver", "wave16"], Automatic(wave, Xe2));
        Assert.Equal(["driver"], Automatic(wave, OldIntel)); // [WaveSize] needs 6.6

        var attention = new AttnWaveSelector();
        Assert.Equal(["shared", "wave32", "wave64"], Automatic(attention, Rdna));
        Assert.Equal(["shared"], Automatic(attention, Nvidia));
        Assert.Equal(["shared"], Automatic(attention, Warp));
        Assert.Equal(["shared", "wave8", "wave16"], Automatic(attention, Alchemist));
        Assert.Equal(["shared", "wave16"], Automatic(attention, Xe2));
    }

    /// <summary>A pin is not timed where it runs the kernels of <c>shared</c>, which follows the reduction the
    /// calibration chose, not the prior.</summary>
    [Fact]
    public void AnAttentionPinIsTimedUnlessItIsWhatSharedRuns()
    {
        Assert.True(AttnWaveSelector.SameAsShared(32, WaveReduction.Wave32));
        Assert.False(AttnWaveSelector.SameAsShared(64, WaveReduction.Wave32));
        Assert.False(AttnWaveSelector.SameAsShared(32, WaveReduction.Wave64));
        Assert.False(AttnWaveSelector.SameAsShared(64, WaveReduction.Wave64)); // shared leaves attn_group unpinned
        Assert.False(AttnWaveSelector.SameAsShared(32, WaveReduction.Tree));
        // The same rule on the kernels: under the prior (wave32) the pin adds the grouped kernel of the check only.
        var s = new AttnWaveSelector();
        KernelSpec extra = Assert.Single(s.Kernels(Rdna, "wave32").Except(s.Kernels(Rdna, "shared")),
            k => k.File == "attn_group.hlsl");
        Assert.Equal("32", extra.Defines!["PIN"]);
    }

    /// <summary>A selector whose measurement uses another's choice runs after it.</summary>
    [Fact]
    public void SelectorsRunAfterTheOnesTheyDependOn()
    {
        List<string> order = KernelSelectors.All.Select(s => s.Id).ToList();
        foreach (IKernelSelector s in KernelSelectors.All)
        {
            Assert.All(s.DependsOn, id => Assert.InRange(order.IndexOf(id), 0, order.IndexOf(s.Id) - 1));
        }
        Assert.Equal(["matvec-shape", "matvec-wave", "int8-gemm-tiles", "fp32-gemm-tiles", "decode-readback"], order.TakeLast(5));
    }

    [Fact]
    public void EveryDeviceStartsOnTheChoicesOfBefore()
    {
        foreach (DeviceCaps caps in new[] { Rdna, Gcn, Nvidia, Alchemist, Xe2, Warp, OldIntel })
        {
            KernelPaths p = KernelChoices.Resolve(caps, "x", "x", new DebugOptions(), null, s => KernelSelectors.Stamp(s)).Paths;
            Assert.Equal((MatVecShapeKind.Rows4, 0, (int?)null), (p.MatVecShape, p.MatVecWave, p.AttentionWave));
        }
    }

    [Fact]
    public void TheDebugKeyForcesWhatTheDeviceCanRun()
    {
        KernelPaths Force(DeviceCaps caps, params string[] keys) => KernelChoices.Resolve(caps, "x", "x",
            DebugKeys.Apply(keys), null, s => KernelSelectors.Stamp(s)).Paths;
        // Past the automatic gates: any shape anywhere, and a pin the lane range contains.
        Assert.Equal(MatVecShapeKind.Lanes16Rows2, Force(Rdna, "kernel=matvec-shape:lanes16-rows2").MatVecShape);
        Assert.Equal(32, Force(Alchemist, "kernel=matvec-wave:wave32").MatVecWave);
        Assert.Equal(32, Force(Rdna, "kernel=attn-wave:wave32").AttentionWave);
        Assert.Contains("lanes 32..64",
            Assert.Throws<ArgumentException>(() => Force(Rdna, "kernel=matvec-wave:wave16")).Message);
        Assert.Throws<ArgumentException>(() => Force(OldIntel, "kernel=attn-wave:wave16"));
    }

    /// <summary>wave16 gives wrong products on any wave size but 16, so not even the debug key reaches it elsewhere.</summary>
    [Fact]
    public void TheWaveGemmRunsOnlyOnWavesOfExactly16Lanes()
    {
        IKernelSelector s = new Fp32GemmTilesSelector();
        DeviceCaps uhd = Caps(DeviceCaps.Intel, 16, 16, ShaderModel.Model6_5);
        Assert.Equal(["groupshared", "wave16"], Automatic(s, uhd));
        foreach (DeviceCaps caps in new[] { Rdna, Gcn, Nvidia, Alchemist, Xe2, Warp, OldIntel, uhd with { WaveOps = false } })
        {
            Assert.Equal(["groupshared"], Automatic(s, caps));
            Assert.NotNull(s.ForceGate(caps, "wave16"));
        }
        KernelChoices Forced(DeviceCaps caps) => KernelChoices.Resolve(caps, "x", "x",
            DebugKeys.Apply(["kernel=fp32-gemm-tiles:wave16", "kernel=gemm-*:fp32"]), null, k => KernelSelectors.Stamp(k));
        KernelChoices forced = Forced(uhd);
        Assert.Equal(Fp32GemmTilePath.Wave16, forced.Paths.Fp32GemmTiles);
        Assert.Equal(KernelChoices.Wave16Speedup / KernelChoices.Rx6800Int8Speedup, forced.GemmPathScale, 9);
        Assert.Throws<ArgumentException>(() => Forced(Nvidia));
        string? Nothing(string choice) => s.NothingToTime(new CalibrationContext(null) { Chosen = _ => choice });
        Assert.NotNull(Nothing("int8"));
        Assert.Null(Nothing("fp32"));
        var compiler = new ShaderCompiler(cacheDirectory: "");
        Assert.Equal(8, s.Kernels(uhd, "wave16").Count());
        Assert.True(GpuKernels.TakesWaveGemm(GgmlType.Q6_K, 32) && GpuKernels.TakesWaveGemm(GgmlType.Q4_K, 512));
        Assert.False(GpuKernels.TakesWaveGemm(GgmlType.Q6_K, 33) || GpuKernels.TakesWaveGemm(GgmlType.F16, 16));
        Assert.All(s.Kernels(uhd, "wave16"), k => Assert.Equal((4, 2, 1),
            compiler.CompileShader(k.File, k.EntryPoint, k.Profile, k.Defines) is var c ? (c.ConstantCount, c.SrvCount, c.UavCount) : default));
    }

    [Fact]
    public void ShapesChangeOnlyQuantizedRows()
    {
        (int, int, int) Shape(MatVecShapeKind kind, GgmlType type, int units) => GpuKernels.MatVecShape(kind, type, units);
        Assert.Equal((64, 4, 1), Shape(MatVecShapeKind.Rows4, GgmlType.Q4_K, 64));
        Assert.Equal((64, 2, 1), Shape(MatVecShapeKind.Rows2, GgmlType.Q4_K, 64));
        Assert.Equal((32, 4, 2), Shape(MatVecShapeKind.Lanes32, GgmlType.Q4_K, 64));
        Assert.Equal((16, 2, 4), Shape(MatVecShapeKind.Lanes16Rows2, GgmlType.Q4_K, 64));
        Assert.Equal((16, 4, 4), Shape(MatVecShapeKind.Lanes32, GgmlType.Q4_K, 16)); // already a wave's rows
        Assert.Equal((16, 4, 4), Shape(MatVecShapeKind.Sliced, GgmlType.Q4_K, 64));
        Assert.Equal((64, 4, 1), Shape(MatVecShapeKind.Sliced, GgmlType.Q8_0, 128)); // only Q4_K has sliced rows
        Assert.Equal("matvec_q4_k_sliced.hlsl", GpuKernels.MatVecKernelSpec(GgmlType.Q4_K, 4096, MatVecShapeKind.Sliced, 0).File);
        Assert.Equal(GpuKernels.MatVecKernelSpec(GgmlType.Q6_K, 4096, MatVecShapeKind.Rows4, 0),
            GpuKernels.MatVecKernelSpec(GgmlType.Q6_K, 4096, MatVecShapeKind.Sliced, 0));
        foreach (MatVecShapeKind kind in Enum.GetValues<MatVecShapeKind>())
        {
            Assert.Equal((128, 1, 1), Shape(kind, GgmlType.F16, 128));
            Assert.Equal((64, 4, 1), Shape(kind, GgmlType.F32, 128));
        }
    }

    [Fact]
    public void EveryTypeCompilesInEveryShape()
    {
        var compiler = new ShaderCompiler(cacheDirectory: "");
        foreach (GgmlType type in QuantTypes)
        {
            foreach (MatVecShapeKind kind in new[] { MatVecShapeKind.Rows2, MatVecShapeKind.Lanes32, MatVecShapeKind.Lanes16Rows2, MatVecShapeKind.Sliced })
            {
                KernelSpec k = GpuKernels.MatVecKernelSpec(type, 4096, kind, 0);
                Assert.Equal((4, 2, 1), Bindings(compiler.CompileShader(k.File, k.EntryPoint, k.Profile, k.Defines)));
            }
        }
        foreach (MatVecShapeKind kind in Enum.GetValues<MatVecShapeKind>())
        {
            KernelSpec k = GpuKernels.MatVecQ4PlanarKernelSpec(4096, kind, 0);
            Assert.Equal("matvec_q4_0p.hlsl", k.File);
            Assert.Equal((4, 2, 1), Bindings(compiler.CompileShader(k.File, k.EntryPoint, k.Profile, k.Defines)));
        }
        static (int, int, int) Bindings(CompiledShader s) => (s.ConstantCount, s.SrvCount, s.UavCount);
    }

    /// <summary>The compiled kernels carry the wave size the driver reads: a define the shader does not know would
    /// compile to an unpinned kernel with the right results. Through <see cref="GpuKernels.PinnedSpec"/>, which the
    /// kernels of a load use too.</summary>
    [Fact]
    public void EveryPinReachesTheCompiledKernel()
    {
        var compiler = new ShaderCompiler(cacheDirectory: "");
        (uint, uint) Lanes(KernelSpec k) =>
            WaveLanes(compiler.CompileShader(k.File, k.EntryPoint, k.Profile, k.Defines).Bytecode);
        foreach (int wave in WavePins.Sizes)
        {
            var pinned = new List<KernelSpec>();
            foreach (DeviceCaps caps in new[] { Rdna, Alchemist }) // wave32 and tree as the prior reduction
            {
                pinned.AddRange(new MatVecWaveSelector().Kernels(caps, $"wave{wave}"));
                pinned.AddRange(new AttnWaveSelector().Kernels(caps, $"wave{wave}"));
            }
            pinned.AddRange(QuantTypes.Select(t => GpuKernels.MatVecKernelSpec(t, 4096, MatVecShapeKind.Rows4, wave)));
            pinned.Add(GpuKernels.MatVecKernelSpec(GgmlType.Q4_K, 4096, MatVecShapeKind.Sliced, wave));
            pinned.AddRange(Enum.GetValues<MatVecShapeKind>().Select(kind =>
                GpuKernels.MatVecQ4PlanarKernelSpec(4096, kind, wave)));
            pinned.Add(GpuKernels.PinnedSpec("attn_group.hlsl",
                new Dictionary<string, string> { ["HD"] = "256", ["G"] = "8", ["SPARSE"] = "1" }, wave, pin: "PIN"));
            Assert.All(pinned.Distinct(), k => Assert.Equal(((uint)wave, (uint)wave), Lanes(k)));
        }
        Assert.All(new MatVecWaveSelector().Kernels(Rdna, "driver")
                .Concat(new AttnWaveSelector().Kernels(Alchemist, "shared")),
            k => Assert.Equal((0u, uint.MaxValue), Lanes(k)));
    }

    /// <summary>The least and most lanes a DXIL container's pipeline state part declares (PSVRuntimeInfo0, after its
    /// size and a 16-byte union of per-stage data).</summary>
    private static (uint Min, uint Max) WaveLanes(ReadOnlySpan<byte> dxil)
    {
        static uint U32(ReadOnlySpan<byte> data, int at) =>
            System.Buffers.Binary.BinaryPrimitives.ReadUInt32LittleEndian(data[at..]);
        Assert.True(dxil.StartsWith("DXBC"u8));
        int parts = (int)U32(dxil, 28);
        for (int i = 0; i < parts; i++)
        {
            int part = (int)U32(dxil, 32 + 4 * i);
            if (dxil[part..].StartsWith("PSV0"u8))
            {
                ReadOnlySpan<byte> info = dxil[(part + 8 + 4)..];
                return (U32(info, 16), U32(info, 20));
            }
        }
        throw new InvalidDataException("no PSV0 part");
    }

    [Fact]
    public void APinCompilesOnlyForKnownSizesAndNotOverTheWaveIntrinsics()
    {
        var compiler = new ShaderCompiler(cacheDirectory: "");
        KernelSpec k = GpuKernels.MatVecKernelSpec(GgmlType.Q4_K, 4096, MatVecShapeKind.Rows4, 12);
        Assert.Equal(WaveReductions.Profile, k.Profile);
        Assert.Throws<InvalidOperationException>(() => compiler.CompileShader(k.File, k.EntryPoint, k.Profile, k.Defines));
        var group = new Dictionary<string, string>
        {
            ["HD"] = "128", ["G"] = "4", ["SPARSE"] = "0", ["WAVE"] = "32", ["PIN"] = "16",
        };
        Assert.Throws<InvalidOperationException>(() =>
            compiler.CompileShader("attn_group.hlsl", profile: WaveReductions.Profile, defines: group));
        // Qwen4's sparse form takes a pin too.
        (group["SPARSE"], group["WAVE"]) = ("1", "0");
        Assert.Equal(5, compiler.CompileShader("attn_group.hlsl", profile: WaveReductions.Profile, defines: group).SrvCount);
    }
}
