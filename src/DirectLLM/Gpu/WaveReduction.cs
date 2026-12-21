namespace DirectLLM.Gpu;

/// <summary>How the kernels that reduce across a thread group with wave intrinsics are compiled: hc_pre.hlsl and
/// lora.hlsl (sums), attn_group.hlsl (the softmax tile maximum; it has only a 32-lane form). HLSL leaves the wave
/// size to the driver (4 on WARP, 8, 16 or 32 on Intel, 32 on NVIDIA, 32 or 64 on RDNA) and does not promise that a
/// wave is a run of consecutive <c>SV_GroupIndex</c> values, so the only candidate that assumes nothing is
/// <see cref="Tree"/>; the pinned ones need shader model 6.6 and a lane range that contains their size, and are
/// admitted on a device by the GPU tests (later by the calibration's known-answer check).</summary>
internal enum WaveReduction
{
    /// <summary>Groupshared memory and barriers only: correct on every device.</summary>
    Tree = 0,

    /// <summary><c>[WaveSize(32)]</c>, WaveActiveSum / WaveActiveMax, one groupshared slot per wave.</summary>
    Wave32 = 32,

    /// <summary><c>[WaveSize(64)]</c>; attn_group.hlsl takes its groupshared path.</summary>
    Wave64 = 64,
}

/// <summary>Which <see cref="WaveReduction"/> a device runs, and the choice used until a measurement makes one.</summary>
internal static class WaveReductions
{
    /// <summary>The profile <c>[WaveSize]</c> needs.</summary>
    public const string Profile = "cs_6_6";

    public static IReadOnlyList<WaveReduction> All { get; } = [WaveReduction.Tree, WaveReduction.Wave32, WaveReduction.Wave64];

    /// <summary>Whether <paramref name="caps"/> runs <paramref name="reduction"/> (feature check only).</summary>
    public static bool Supports(DeviceCaps caps, WaveReduction reduction) =>
        reduction == WaveReduction.Tree || caps.SupportsWaveSize((int)reduction);

    /// <summary>Why <paramref name="caps"/> cannot run <paramref name="reduction"/>, or null when it can.</summary>
    public static string? Unsupported(DeviceCaps caps, WaveReduction reduction) =>
        Supports(caps, reduction) ? null
        : $"{caps.AdapterName} cannot pin {(int)reduction}-lane waves (shader model {DeviceCaps.ShaderModelText(caps.ShaderModel)}, " +
          $"lanes {caps.WaveLaneCountMin}..{caps.WaveLaneCountMax}; [WaveSize] needs 6.6 and a lane range that contains it)";

    /// <summary>The candidate used until calibration checks and times them: 32 lanes on AMD RDNA and NVIDIA where the
    /// device can pin them (NVIDIA's only size, RDNA's native one, and the size the kernels took there before they
    /// were pinned), 64 on AMD GCN; everything else takes <see cref="WaveReduction.Tree"/>: Intel (whose drivers pick
    /// 8, 16 or 32 per shader and whose pinned compiles are unverified), unknown vendors, WARP, devices below shader
    /// model 6.6. Until a known-answer check admits a pinned candidate on a device, only the classes whose wave layout
    /// is known pin one.</summary>
    public static WaveReduction Prior(DeviceCaps caps) => caps.Class switch
    {
        GpuClass.AmdRdna or GpuClass.Nvidia when Supports(caps, WaveReduction.Wave32) => WaveReduction.Wave32,
        GpuClass.AmdGcn when Supports(caps, WaveReduction.Wave64) => WaveReduction.Wave64,
        _ => WaveReduction.Tree,
    };

    /// <summary>The WAVE define of attn_group.hlsl: 32 with <see cref="WaveReduction.Wave32"/>, else 0 (its
    /// groupshared path).</summary>
    public static int AttentionWave(WaveReduction reduction) => reduction == WaveReduction.Wave32 ? 32 : 0;

    /// <summary>Parses a debug key value: auto (null), tree, 32 or 64.</summary>
    public static WaveReduction? Parse(string value) => value switch
    {
        "auto" => null,
        "tree" or "0" => WaveReduction.Tree,
        "32" => WaveReduction.Wave32,
        "64" => WaveReduction.Wave64,
        _ => throw new FormatException($"'{value}' is not auto, tree, 32 or 64"),
    };
}
