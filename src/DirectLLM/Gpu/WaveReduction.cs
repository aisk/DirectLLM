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

/// <summary>Wave sizes a kernel without wave intrinsics is pinned to with <c>[WaveSize]</c>, for speed only (selectors
/// <c>matvec-wave</c>, <c>attn-wave</c>): the driver picks one per shader otherwise, by heuristics that know neither the
/// kernel's register use nor its memory pattern.</summary>
internal static class WavePins
{
    /// <summary>The sizes that are candidates somewhere (4 is WARP's only, 128 no desktop GPU's).</summary>
    public static IReadOnlyList<int> Sizes { get; } = [8, 16, 32, 64];

    /// <summary>Why <paramref name="caps"/> cannot pin <paramref name="lanes"/>, or null when it can.</summary>
    public static string? Unsupported(DeviceCaps caps, int lanes) => caps.SupportsWaveSize(lanes) ? null
        : $"{caps.AdapterName} cannot pin {lanes}-lane waves (shader model {DeviceCaps.ShaderModelText(caps.ShaderModel)}, " +
          $"lanes {caps.WaveLaneCountMin}..{caps.WaveLaneCountMax}; [WaveSize] needs 6.6 and a lane range that contains it)";

    /// <summary>Why timing a pin to <paramref name="lanes"/> is not worth it on <paramref name="caps"/> (or the device
    /// cannot), null when it may win:
    /// <list type="bullet">
    /// <item>A device with one wave size (NVIDIA: 32, GCN: 64) already runs it.</item>
    /// <item>Intel: 8 and 16. A hardware thread has 128 registers of 32 bytes on Xe-LP and Xe-HPG (64 floats a lane at
    /// SIMD16, 128 at SIMD8) and of 64 bytes on Xe2 (128 at SIMD16), and these kernels hold about 100: SIMD32 would
    /// have 32 or 64 a lane and spill.</item>
    /// <item>AMD RDNA: 32 (the native size, half the registers of a wave64 in flight) and 64 (RDNA3 and 4 issue a
    /// wave64's fp32 operations to both ALU sets, where a wave32 depends on the compiler pairing them).</item>
    /// <item>Other classes: no known reason.</item>
    /// </list></summary>
    public static string? Gate(DeviceCaps caps, int lanes) => Unsupported(caps, lanes) ?? (
        caps.WaveLaneCountMin == caps.WaveLaneCountMax ? $"every wave has {lanes} lanes on this device" :
        caps.Class switch
        {
            GpuClass.AmdRdna => null,
            GpuClass.IntelXe or GpuClass.Intel => lanes <= 16 ? null
                : $"{lanes}-lane waves leave an Intel thread too few registers a lane for these kernels",
            _ => $"no reason to expect a gain from pinning on {caps.Class}",
        });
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
