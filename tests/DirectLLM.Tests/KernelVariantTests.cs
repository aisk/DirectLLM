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
        Assert.False(kernels.PinRejected);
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
        Assert.Equal(["rows4", "rows2", "lanes16-rows2"], Automatic(shape, Alchemist));
        Assert.Equal(["rows4", "rows2", "lanes16-rows2"], Automatic(shape, Xe2));

        var wave = new MatVecWaveSelector();
        Assert.Equal(["driver", "wave32", "wave64"], Automatic(wave, Rdna));
        Assert.Equal(["driver"], Automatic(wave, Gcn));
        Assert.Equal(["driver"], Automatic(wave, Nvidia));
        Assert.Equal(["driver"], Automatic(wave, Warp));
        Assert.Equal(["driver", "wave8", "wave16"], Automatic(wave, Alchemist));
        Assert.Equal(["driver", "wave16"], Automatic(wave, Xe2));
        Assert.Equal(["driver"], Automatic(wave, OldIntel)); // [WaveSize] needs 6.6

        var attention = new AttnWaveSelector();
        Assert.Equal(["shared", "wave64"], Automatic(attention, Rdna));
        Assert.Equal(["shared"], Automatic(attention, Nvidia));
        Assert.Equal(["shared"], Automatic(attention, Warp));
        Assert.Equal(["shared", "wave8", "wave16"], Automatic(attention, Alchemist));
        Assert.Equal(["shared", "wave16"], Automatic(attention, Xe2));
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

    [Fact]
    public void ShapesChangeOnlyQuantizedRows()
    {
        (int, int, int) Shape(MatVecShapeKind kind, GgmlType type, int units) => GpuKernels.MatVecShape(kind, type, units);
        Assert.Equal((64, 4, 1), Shape(MatVecShapeKind.Rows4, GgmlType.Q4_K, 64));
        Assert.Equal((64, 2, 1), Shape(MatVecShapeKind.Rows2, GgmlType.Q4_K, 64));
        Assert.Equal((32, 4, 2), Shape(MatVecShapeKind.Lanes32, GgmlType.Q4_K, 64));
        Assert.Equal((16, 2, 4), Shape(MatVecShapeKind.Lanes16Rows2, GgmlType.Q4_K, 64));
        Assert.Equal((16, 4, 4), Shape(MatVecShapeKind.Lanes32, GgmlType.Q4_K, 16)); // already a wave's rows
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
            foreach (MatVecShapeKind kind in new[] { MatVecShapeKind.Rows2, MatVecShapeKind.Lanes32, MatVecShapeKind.Lanes16Rows2 })
            {
                KernelSpec k = GpuKernels.MatVecKernelSpec(type, 4096, kind, 0);
                Assert.Equal((4, 2, 1), Bindings(compiler.CompileShader(k.File, k.EntryPoint, k.Profile, k.Defines)));
            }
        }
        static (int, int, int) Bindings(CompiledShader s) => (s.ConstantCount, s.SrvCount, s.UavCount);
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
