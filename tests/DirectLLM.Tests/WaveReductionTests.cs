using DirectLLM.Gpu;
using DirectLLM.Runtime;
using Vortice.Direct3D12;

namespace DirectLLM.Tests;

/// <summary>The wave-reduction candidates without a device: every candidate of hc_pre, lora and attn_group compiles
/// (DXC only) with the binding layout of the default one, and the prior and feature checks per hardware class. The
/// candidates' results are checked on devices by the kernel tests' <c>...WithEveryWaveReduction</c> theories (GPU and
/// WARP).</summary>
public class WaveReductionTests
{
    private static readonly ShaderCompiler Compiler = new(cacheDirectory: "");

    public static TheoryData<string, string> Kernels => new()
    {
        { "hc_pre.hlsl", "WQ8=0,HC=4,BPT=1,RPG=8,PENDING=0" },
        { "hc_pre.hlsl", "WQ8=1,HC=8,BPT=2,RPG=8,PENDING=1" },
        { "lora.hlsl", "EXPERT=0" },
        { "lora.hlsl", "EXPERT=1" },
        { "attn_group.hlsl", "HD=128,G=4,SPARSE=0" },
        { "attn_group.hlsl", "HD=256,G=8,SPARSE=1" },
    };

    private static Dictionary<string, string> Parse(string defines) =>
        defines.Split(',').Select(d => d.Split('=')).ToDictionary(p => p[0], p => p[1]);

    [Theory]
    [MemberData(nameof(Kernels))]
    public void EveryWaveReductionCompilesWithTheSameBindings(string file, string defines)
    {
        CompiledShader tree = Compiler.CompileShader(file, defines: Parse(defines));
        int[] waves = file == "attn_group.hlsl" ? [32] : [32, 64];
        foreach (int wave in waves)
        {
            Dictionary<string, string> d = Parse(defines);
            d["WAVE"] = wave.ToString();
            CompiledShader pinned = Compiler.CompileShader(file, profile: WaveReductions.Profile, defines: d);
            Assert.Equal((tree.ConstantCount, tree.SrvCount, tree.UavCount),
                (pinned.ConstantCount, pinned.SrvCount, pinned.UavCount));
        }
    }

    [Fact]
    public void AnUnsupportedWaveDefineIsACompileError()
    {
        Assert.Throws<InvalidOperationException>(() => Compiler.CompileShader("attn_group.hlsl",
            profile: WaveReductions.Profile, defines: Parse("HD=128,G=4,SPARSE=0,WAVE=64")));
        Assert.Throws<InvalidOperationException>(() => Compiler.CompileShader("lora.hlsl",
            profile: WaveReductions.Profile, defines: Parse("EXPERT=0,WAVE=16")));
    }

    private static DeviceCaps Caps(uint vendor, int min, int max, ShaderModel sm = ShaderModel.Model6_8,
        int total = 0, bool software = false) => new()
    {
        AdapterName = "test",
        VendorId = vendor,
        WaveOps = true,
        WaveLaneCountMin = min,
        WaveLaneCountMax = max,
        TotalLaneCount = total,
        ShaderModel = sm,
        Software = software,
    };

    [Fact]
    public void PriorPinsWavesOnlyOnAmdAndNvidia()
    {
        DeviceCaps rx6800 = Caps(DeviceCaps.Amd, 32, 64, total: 3840);
        DeviceCaps warp = Caps(DeviceCaps.Microsoft, 4, 4, total: 64, software: true);
        DeviceCaps nvidia = Caps(DeviceCaps.Nvidia, 32, 32);
        DeviceCaps gcn = Caps(DeviceCaps.Amd, 64, 64);
        DeviceCaps arc = Caps(DeviceCaps.Intel, 8, 32);
        DeviceCaps xe16 = Caps(DeviceCaps.Intel, 8, 16);
        DeviceCaps sm65 = Caps(DeviceCaps.Amd, 32, 64, ShaderModel.Model6_5);

        Assert.Equal(WaveReduction.Wave32, WaveReductions.Prior(rx6800));
        Assert.Equal(WaveReduction.Tree, WaveReductions.Prior(warp));
        Assert.Equal(WaveReduction.Wave32, WaveReductions.Prior(nvidia));
        Assert.Equal(WaveReduction.Wave64, WaveReductions.Prior(gcn));
        Assert.Equal(WaveReduction.Tree, WaveReductions.Prior(arc)); // pinned compiles on Intel are unverified
        Assert.True(WaveReductions.Supports(arc, WaveReduction.Wave32));
        Assert.Equal(WaveReduction.Tree, WaveReductions.Prior(Caps(0x1234, 32, 32))); // unknown vendor
        Assert.Equal(WaveReduction.Tree, WaveReductions.Prior(xe16));
        Assert.Equal(WaveReduction.Tree, WaveReductions.Prior(sm65)); // [WaveSize] needs 6.6

        Assert.True(WaveReductions.Supports(rx6800, WaveReduction.Wave64));
        Assert.False(WaveReductions.Supports(nvidia, WaveReduction.Wave64));
        Assert.True(WaveReductions.Supports(warp, WaveReduction.Tree));
        Assert.Contains("lanes 4..4", WaveReductions.Unsupported(warp, WaveReduction.Wave32));
        Assert.Null(WaveReductions.Unsupported(rx6800, WaveReduction.Wave32));
        Assert.Equal(32, WaveReductions.AttentionWave(WaveReduction.Wave32));
        Assert.Equal(0, WaveReductions.AttentionWave(WaveReduction.Wave64));
        Assert.Equal(0, WaveReductions.AttentionWave(WaveReduction.Tree));
    }

    [Fact]
    public void CapsDeriveTheClassAndTheUnits()
    {
        DeviceCaps rx6800 = Caps(DeviceCaps.Amd, 32, 64, total: 3840);
        Assert.Equal(GpuClass.AmdRdna, rx6800.Class);
        Assert.Equal(60, rx6800.DerivedComputeUnits);
        Assert.Equal(GpuClass.Software, Caps(DeviceCaps.Microsoft, 4, 4, total: 64, software: true).Class);
        Assert.Equal(GpuClass.AmdGcn, Caps(DeviceCaps.Amd, 64, 64).Class);
        Assert.Equal(GpuClass.Nvidia, Caps(DeviceCaps.Nvidia, 32, 32).Class);
        Assert.Equal(GpuClass.IntelXe, Caps(DeviceCaps.Intel, 8, 32).Class);
        Assert.Equal(GpuClass.Intel, (Caps(DeviceCaps.Intel, 16, 16) with { ShaderModel = ShaderModel.Model6_5 }).Class); // UHD Graphics 630
        Assert.Equal(GpuClass.Unknown, Caps(0x1234, 32, 32).Class);
        Assert.Null(Caps(DeviceCaps.Nvidia, 32, 32, total: 32).DerivedComputeUnits); // no whole unit: not plausible
        Assert.Equal(20, Caps(DeviceCaps.Nvidia, 32, 32, total: 2560).DerivedComputeUnits); // GTX 1080: 20 SMs
        Assert.Equal(32, Caps(DeviceCaps.Intel, 8, 32, total: 4096).DerivedComputeUnits); // Arc A770: 32 Xe cores
        Assert.Null(Caps(DeviceCaps.Intel, 8, 32, total: 16384).DerivedComputeUnits); // 128 "cores": counted otherwise
        Assert.Equal(16, Caps(DeviceCaps.Microsoft, 4, 4, total: 64, software: true).DerivedComputeUnits);
        Assert.Equal("6.8", DeviceCaps.ShaderModelText(ShaderModel.Model6_8));
        Assert.Contains("lanes 32..64", rx6800.Describe());
    }

    [Fact]
    public void DebugKeySetsTheWaveReduction()
    {
        Assert.Empty(new DebugOptions().Kernels);
        Assert.Equal([new Runtime.Selection.KernelForce("wave-reduction", "tree")],
            DebugKeys.Apply(new DebugOptions(), "kernel=wave-reduction:tree").Kernels);
        Assert.Equal("wave64", DebugKeys.Apply(["kernel=wave-reduction:tree", "kernel=wave-reduction:wave64"]).Kernels[^1].Candidate);
        Assert.True(DebugKeys.Apply(new DebugOptions(), "kernel=default").KernelDefaults);
        Assert.Throws<ArgumentException>(() => DebugKeys.Apply(new DebugOptions(), "kernel=wave-reduction:wave16"));
        Assert.Throws<ArgumentException>(() => DebugKeys.Apply(new DebugOptions(), "kernel=no-such:tree"));
        Assert.Throws<ArgumentException>(() => DebugKeys.Apply(new DebugOptions(), "kernel=tree"));
    }
}
