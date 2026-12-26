using DirectLLM.Gguf;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>Rows a thread and threads per row group of the dense quantized matvecs (<see cref="MatVecShapeKind"/>):
/// <c>rows4</c>, the shapes fitted on the RX 6800 (default, prior and safe: the reductions go through groupshared
/// memory in every candidate), and four for register files and wave widths unlike RDNA2's. A thread of the 4-row
/// Q4_K kernel holds 48 dwords of weights and 64 activations:
/// <list type="bullet">
/// <item><c>rows2</c> (NVIDIA, Intel): 24 dwords fewer. An Intel thread has 64 floats a lane at SIMD16 on Arc
/// Alchemist and spills past them; an NVIDIA SM runs fewer warps the more registers each holds. llama.cpp's Vulkan
/// backend runs K-quant matvecs with 2 rows on both.</item>
/// <item><c>lanes32</c> (NVIDIA): a warp is 32 lanes, so a 64-thread row group is two warps that wait for each other at
/// each reduction barrier; here each warp has its own rows.</item>
/// <item><c>lanes16-rows2</c> (Intel): the same for a SIMD16 thread, with 2 rows.</item>
/// <item><c>sliced</c> (Intel): Q4_K rows that load a unit in small pieces (matvec_q4_k_sliced.hlsl), so 4 rows a thread
/// fit the registers: twice the bandwidth of <c>rows4</c> on a UHD Graphics 630. The other types keep <c>rows4</c>, whose
/// kernels already read near the memory rate there.</item>
/// </list>
/// They are timed only on those vendors: on RDNA2 one row a thread halves the bandwidth and 32 threads per row tie or
/// lose on long rows (docs/decisions.md, "Decode matvec"). Any device can force them. The expert matvecs keep the
/// built-in shapes.
///
/// Check and workload: <see cref="MatVecWorkload"/> on Q4_K, Q8_0 and Q6_K.</summary>
internal sealed class MatVecShapeSelector : IKernelSelector
{
    public const string SelectorId = "matvec-shape";

    public const string Rows4 = "rows4", Rows2 = "rows2", Lanes32 = "lanes32", Lanes16Rows2 = "lanes16-rows2",
        Sliced = "sliced";

    private static readonly GgmlType[] Types = [GgmlType.Q4_K, GgmlType.Q8_0, GgmlType.Q6_K];

    public string Id => SelectorId;

    public string Description =>
        "rows a thread and threads per row of the dense quantized matvecs (decode): rows4 (64 threads, 4 rows), rows2, lanes32 (32 threads per row), lanes16-rows2 or sliced (Q4_K in small pieces)";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Rows4, Rows2, Lanes32, Lanes16Rows2, Sliced];

    public string Safe => Rows4;

    public IReadOnlyList<string> ShaderFiles { get; } = ["matvec_q4_k.hlsl", "matvec_q8_0.hlsl", "matvec_q6_k.hlsl", "matvec_q4_k_sliced.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 0.08;

    public static MatVecShapeKind ToShape(string candidate) => candidate switch
    {
        Rows4 => MatVecShapeKind.Rows4,
        Rows2 => MatVecShapeKind.Rows2,
        Lanes32 => MatVecShapeKind.Lanes32,
        Lanes16Rows2 => MatVecShapeKind.Lanes16Rows2,
        Sliced => MatVecShapeKind.Sliced,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public string? Gate(DeviceCaps caps, string candidate)
    {
        bool nvidia = caps.Class == GpuClass.Nvidia, intel = caps.Class is GpuClass.IntelXe or GpuClass.Intel;
        bool plausible = ToShape(candidate) switch
        {
            MatVecShapeKind.Rows4 => true,
            MatVecShapeKind.Rows2 => nvidia || intel,
            MatVecShapeKind.Lanes32 => nvidia,
            _ => intel,
        };
        return plausible ? null : $"no reason to expect a gain on {caps.Class}";
    }

    /// <summary>Every shape is correct on every device.</summary>
    public string? ForceGate(DeviceCaps caps, string candidate) => null;

    public string Default(DeviceCaps caps) => Rows4;

    public string Prior(DeviceCaps caps) => Rows4;

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { MatVecShape = ToShape(candidate) };

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate) =>
        MatVecWorkload.Kernels(Types, ToShape(candidate), wave: 0);

    private GpuKernels KernelsFor(CalibrationContext context, string candidate) =>
        new(context.Device, context.PathsFor(this, candidate));

    public CheckResult Check(CalibrationContext context, string candidate) =>
        MatVecWorkload.Check(context, KernelsFor(context, candidate), Types, SelectorId);

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        return MatVecWorkload.Seconds(d, KernelsFor(context, candidate), Types, SelectorId,
            context.Shared(SelectorId, () => MatVecWorkload.Make(d, Types)).Value);
    }
}
