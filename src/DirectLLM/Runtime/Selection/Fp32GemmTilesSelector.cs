using DirectLLM.Gguf;
using DirectLLM.Gpu;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>How the dense fp32 GEMMs of quantized weights hold their operands (<see cref="Fp32GemmTilePath"/>):
/// <c>groupshared</c> (gemm.hlsl: default, prior and safe) or <c>wave16</c> (gemm_wave16.hlsl: groups of one 16-lane wave
/// that pass operands from register to register, no groupshared memory and no barriers). An Intel lane has 64 floats at
/// SIMD16 before Xe2, where the 128 x 128 tile holds 80, and groupshared reads limit the smaller tiles.
///
/// <c>wave16</c> is wrong on any other wave size, so it runs, forced or not, only where the device reports 16 lanes and
/// nothing else. The id does not start with <c>gemm-</c>: <c>kernel=gemm-*:fp32</c> addresses the selectors that have an
/// fp32 candidate. No effect on a weight class that runs int8 GEMMs; those choices come first and are timed on
/// <c>groupshared</c>.
///
/// Check: every type of the path, stored and accumulated, with partial tiles both ways, against the fp64 product.
/// Workload: GEMMs of 8B shapes at 256 rows and at 24, a short prompt (Q6_K takes the path up to 32 rows only).</summary>
internal sealed class Fp32GemmTilesSelector : IKernelSelector
{
    public const string SelectorId = "fp32-gemm-tiles";

    public const string Groupshared = "groupshared", Wave16 = "wave16";

    private const int CheckRows = 29, CheckIn = 1280, CheckOut = 203;

    private const int MaxRows = 256, MaxIn = 4096, MaxOut = 4096;

    private static readonly (GgmlType Type, int NIn, int NOut, int Rows)[] Workload =
        [(GgmlType.Q4_K, 4096, 4096, 256), (GgmlType.Q8_0, 4096, 2048, 256), (GgmlType.Q4_K, 4096, 4096, 24),
            (GgmlType.Q6_K, 4096, 4096, 24)];

    private const ulong ScratchBytes = 32UL << 20;

    public string Id => SelectorId;

    public string Description =>
        "operands of the dense fp32 GEMMs in prefill: groupshared (tiles staged in groupshared memory) or wave16 (registers of one 16-lane wave)";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Groupshared, Wave16];

    public string Safe => Groupshared;

    public IReadOnlyList<string> ShaderFiles { get; } = ["gemm.hlsl", "gemm_reduce.hlsl", "gemm_wave16.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 0.1;

    public IReadOnlyList<string> DependsOn { get; } = [.. Int8GemmSelector.All.Select(c => c.Id)];

    public static Fp32GemmTilePath ToPath(string candidate) => candidate switch
    {
        Groupshared => Fp32GemmTilePath.Groupshared,
        Wave16 => Fp32GemmTilePath.Wave16,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public string? Gate(DeviceCaps caps, string candidate) =>
        candidate == Wave16 && caps is not { WaveOps: true, WaveLaneCountMin: 16, WaveLaneCountMax: 16 }
            ? $"needs waves of exactly 16 lanes; the device runs {caps.WaveLaneCountMin}..{caps.WaveLaneCountMax}"
            : null;

    public string Default(DeviceCaps caps) => Groupshared;

    public string Prior(DeviceCaps caps) => Groupshared;

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { Fp32GemmTiles = ToPath(candidate) };

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate)
    {
        if (ToPath(candidate) == Fp32GemmTilePath.Wave16)
        {
            return GpuKernels.WaveGemmTypes.SelectMany(t => new[] { false, true }.Select(acc => GpuKernels.WaveGemmSpec(t, acc)));
        }
        int units = Int8GemmSelector.ComputeUnits(caps);
        return GpuKernels.WaveGemmTypes
            .SelectMany(t => GpuKernels.GemmKernelSpecs(t, CheckRows, CheckOut, CheckIn, units, ScratchBytes, int8: false))
            .Concat(Workload.SelectMany(w => GpuKernels.GemmKernelSpecs(w.Type, w.Rows, w.NOut, w.NIn, units, ScratchBytes, int8: false)))
            .Distinct();
    }

    /// <summary>The candidate with every class on fp32, whatever the device's default.</summary>
    private GpuKernels KernelsFor(CalibrationContext context, string candidate, GpuBuffer scratch) =>
        new(context.Device, context.PathsFor(this, candidate) with { Int8Classes = Int8GemmClass.None })
        {
            GemmScratch = scratch,
        };

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        using GpuBuffer scratch = d.CreateBuffer(ScratchBytes, GpuBufferKind.Device, "calib-gemm-scratch");
        GpuKernels k = KernelsFor(context, candidate, scratch);
        var result = new CheckResult(true, 0, null);
        var rng = new Random(81);
        try
        {
            foreach (GgmlType type in GpuKernels.WaveGemmTypes)
            {
                byte[] w = QuantWeights(type, CheckIn, CheckOut, rng);
                float[] x = Floats(CheckRows * CheckIn, rng);
                using GpuBuffer wb = Buffer<byte>(d, w, "calib-gemm-w");
                using GpuBuffer xb = Buffer<float>(d, x, "calib-gemm-x");
                using GpuBuffer yb = d.CreateBuffer((ulong)CheckRows * CheckOut * 4 + 64, GpuBufferKind.Device, "calib-gemm-y");
                double[] expected = context.CachedReference($"{SelectorId}/check/{type}",
                    () => Reference.Gemm(type, w, x, CheckRows, CheckIn, CheckOut));
                k.Gemm(type, wb, CheckIn, CheckOut, xb, CheckRows, yb);
                float[] y = Read(d, yb, CheckRows * CheckOut);
                result = result.And(CheckResult.Within(RelError(y, expected), 2e-5, $"{type} GEMM"));
                k.Gemm(type, wb, CheckIn, CheckOut, xb, CheckRows, yb, accumulate: true);
                y = Read(d, yb, CheckRows * CheckOut);
                result = result.And(CheckResult.Within(RelError(y, [.. expected.Select(e => 2 * e)]), 2e-5,
                    $"{type} GEMM, accumulated"));
            }
        }
        finally
        {
            d.Flush("calibration");
        }
        return result;
    }

    /// <summary>With every weight class on int8 GEMMs the candidates run the same kernels.</summary>
    public string? NothingToTime(CalibrationContext context) =>
        Int8GemmSelector.All.All(c => context.Chosen?.Invoke(c.Id) == Int8GemmSelector.Int8)
            ? "every weight class runs int8 GEMMs" : null;

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        try
        {
            (GpuBuffer scratch, GpuBuffer[] w, GpuBuffer x, GpuBuffer y) = context.Shared(SelectorId, () =>
                CalibrationBuffers.Keep(owned =>
                {
                    var rng = new Random(82);
                    return (owned.Add(d.CreateBuffer(ScratchBytes, GpuBufferKind.Device, "calib-gemm-scratch")),
                        Workload.Select(g => owned.Add(PatternWeights(d, g.Type, g.NIn, g.NOut, rng, "calib-gemm-w"))).ToArray(),
                        owned.Add(Buffer<float>(d, Floats(MaxRows * MaxIn, rng), "calib-gemm-x")),
                        owned.Add(d.CreateBuffer((ulong)MaxRows * MaxOut * 4, GpuBufferKind.Device, "calib-gemm-y")));
                })).Value;
            GpuKernels k = KernelsFor(context, candidate, scratch);
            // The geometric mean over the GEMMs, a submission each, as the matvec selectors do: the short prompt counts as
            // much as the long one, and a gain on one type cannot hide a large loss on another.
            return AdaptiveTiming.SecondsPerPass((_, _) =>
            {
                double log = 0;
                for (int i = 0; i < Workload.Length; i++)
                {
                    (GgmlType type, int nIn, int nOut, int rows) = Workload[i];
                    GpuBuffer weights = w[i];
                    log += Math.Log(AdaptiveTiming.GpuSeconds(d, $"calibration {SelectorId}",
                        () => k.Gemm(type, weights, nIn, nOut, x, rows, y)));
                }
                return Math.Exp(log / Workload.Length);
            }, 1, 1, 9, AdaptiveTiming.Statistic.Median);
        }
        finally
        {
            d.Flush("calibration");
        }
    }
}
