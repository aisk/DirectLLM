using DirectLLM.Gguf;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>The wave size of the dense matvecs: <c>driver</c> (unpinned: default, prior and safe) or a
/// <c>[WaveSize]</c> pin of 8, 16, 32 or 64 lanes where the device has a choice and a reason
/// (<see cref="WavePins.Gate"/>: 8 and 16 on Intel, 32 and 64 on AMD RDNA; NVIDIA runs one size, so nothing is compiled
/// or timed there). The kernels have no wave intrinsics: a pin changes registers and occupancy, never the result.
///
/// Check and workload: <see cref="MatVecWorkload"/> on Q4_K and Q8_0, in the shape <c>matvec-shape</c> chose (which
/// runs first). A pin the driver rejects fails the check; one it rejects only for a weight type outside the check
/// falls back to the unpinned kernel for that type in a load (<see cref="GpuKernels.PinRejected"/>).</summary>
internal sealed class MatVecWaveSelector : IKernelSelector
{
    public const string SelectorId = "matvec-wave";

    public const string Driver = "driver";

    private static readonly GgmlType[] Types = [GgmlType.Q4_K, GgmlType.Q8_0];

    public string Id => SelectorId;

    public string Description =>
        "wave size of the dense matvecs (decode): driver (its own choice) or pinned to 8, 16, 32 or 64 lanes ([WaveSize])";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Driver, .. WavePins.Sizes.Select(w => $"wave{w}")];

    public string Safe => Driver;

    public IReadOnlyList<string> ShaderFiles { get; } = ["matvec_q4_k.hlsl", "matvec_q8_0.hlsl", "matvec_q4_k_sliced.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 0.06;

    public IReadOnlyList<string> DependsOn { get; } = [MatVecShapeSelector.SelectorId];

    /// <summary>The lanes of a <c>wave8</c> .. <c>wave64</c> candidate.</summary>
    public static int ToLanes(string selector, string candidate) =>
        WavePins.Sizes.FirstOrDefault(w => candidate == $"wave{w}") is > 0 and var lanes ? lanes
            : throw new ArgumentException($"{selector} has no candidate '{candidate}'");

    private static int Wave(string candidate) => candidate == Driver ? 0 : ToLanes(SelectorId, candidate);

    public string? Gate(DeviceCaps caps, string candidate) =>
        candidate == Driver ? null : WavePins.Gate(caps, Wave(candidate));

    public string? ForceGate(DeviceCaps caps, string candidate) =>
        candidate == Driver ? null : WavePins.Unsupported(caps, Wave(candidate));

    public string Default(DeviceCaps caps) => Driver;

    public string Prior(DeviceCaps caps) => Driver;

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { MatVecWave = Wave(candidate) };

    /// <summary>In the default shape: another one <c>matvec-shape</c> chose compiles at its first use.</summary>
    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate) =>
        MatVecWorkload.Kernels(Types, MatVecShapeKind.Rows4, Wave(candidate));

    private GpuKernels KernelsFor(CalibrationContext context, string candidate)
    {
        string shape = context.Chosen?.Invoke(MatVecShapeSelector.SelectorId) ?? MatVecShapeSelector.Rows4;
        return new GpuKernels(context.Device,
            context.PathsFor(this, candidate) with { MatVecShape = MatVecShapeSelector.ToShape(shape) });
    }

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuKernels k = KernelsFor(context, candidate);
        CheckResult r = MatVecWorkload.Check(context, k, Types, SelectorId);
        return k.PinRejected
            ? new CheckResult(false, double.NaN, $"the driver rejected the [WaveSize] kernels of {candidate}")
            : r;
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GpuKernels k = KernelsFor(context, candidate);
        double seconds = MatVecWorkload.Seconds(d, k, Types, SelectorId,
            context.Shared(SelectorId, () => MatVecWorkload.Make(d, Types)).Value);
        return k.PinRejected ? double.NaN : seconds; // the unpinned fallback's time is not the candidate's
    }
}
