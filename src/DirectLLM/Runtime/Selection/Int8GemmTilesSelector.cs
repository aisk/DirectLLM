using DirectLLM.Gguf;
using DirectLLM.Gpu;
using Vortice.Direct3D12;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>Split-K parts and blocks per stage of the dense int8 GEMMs (<see cref="Int8GemmTilePath"/>): <c>split16</c>
/// (default, prior and safe) and two others:
/// <list type="bullet">
/// <item><c>split16-long</c>: half the group barriers on long parts of K, the same bits. The prior of the RX 6000 series
/// (<see cref="AdapterDefaults"/>: 1-2% more prefill on dense models on the RX 6800). A barrier waits for all waves of
/// the 256 threads: 4 at RDNA's wave64, 8 on NVIDIA, 8 to 32 on Intel. It needs up to 31 KB of groupshared memory
/// per group. Timed on AMD, NVIDIA and Intel Xe.</item>
/// <item><c>split8</c>: half the partial sums to write and reduce. A core that holds fewer groups of 256 threads at once
/// than RDNA2's is busy with 8 of them, and a GPU with little memory bandwidth per core pays more for the
/// partials. Timed on NVIDIA and Intel Xe; no device has it as the prior: on the RX 6800
/// it gains on one dense model and loses on another.</item>
/// </list>
/// Any device with shader model 6.4 can force them. The id does not start with <c>gemm-</c>:
/// <c>kernel=gemm-*:fp32</c> addresses the selectors that have an fp32 candidate. No effect on a weight class that runs
/// fp32 GEMMs; <c>gemm-*</c> and <c>dml-gemm-q4</c> are timed before this choice, on <c>split16</c>.
///
/// Check: 65 x 3072 -> 330 on grid activations against the fp64 product, with the tiles of a one-unit GPU, where each
/// candidate takes another one. Not against <c>split16</c>: <c>split8</c> adds the parts in another order. Workload: four
/// GEMMs of 8B and MoE shapes at 1024 rows (<see cref="Rows"/>).</summary>
internal sealed class Int8GemmTilesSelector : IKernelSelector
{
    public const string SelectorId = "int8-gemm-tiles";

    public const string Split16 = "split16", Split16Long = "split16-long", Split8 = "split8";

    private const int CheckRows = 65, CheckIn = 3072, CheckOut = 330, CheckUnits = 1;

    /// <summary>Q4_K has a min per block, Q6_K two scales (the most groupshared memory).</summary>
    private static readonly GgmlType[] CheckTypes = [GgmlType.Q4_K, GgmlType.Q6_K];

    /// <summary>A prefill super-batch. Fewer rows split K further: at 512 only 4096 x 4096 keeps parts long enough for
    /// <c>split16-long</c> on 60 or more compute units, at 1024 also 4096 x 2048.</summary>
    private const int Rows = 1024;

    private const int MaxIn = 8192, MaxOut = 4096;

    private static readonly (GgmlType Type, int NIn, int NOut)[] Workload =
        [(GgmlType.Q4_K, 4096, 4096), (GgmlType.Q8_0, 4096, 2048), (GgmlType.Q8_0, 4096, 1024), (GgmlType.Q8_0, 8192, 256)];

    private const ulong ScratchBytes = 32UL << 20;

    /// <summary>The classes of the workload's weights.</summary>
    private static readonly Int8GemmSelector[] Classes = [Int8GemmSelector.KQuant, Int8GemmSelector.Block32];

    public string Id => SelectorId;

    public string Description =>
        "split-K and stages of the dense int8 GEMMs in prefill: split16 (up to 16 groups per compute unit), split16-long (four blocks per stage on long parts) or split8 (up to 8 groups)";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Split16, Split16Long, Split8];

    public string Safe => Split16;

    public IReadOnlyList<string> ShaderFiles { get; } = ["gemm_q8.hlsl", "quant_q8_1.hlsl", "gemm_reduce.hlsl"];

    /// <summary>Not less between <c>split16</c> and <c>split16-long</c>, though they give the same bits: the RX 6800
    /// runs about 6% slower once it has been loaded for some 0.2 s, so the order of the candidates moves their ratio by up
    /// to 4%.</summary>
    public double Margin => 1.05;

    public double EstimatedSeconds => 0.2;

    public int SettledLoops => 0;

    /// <summary>A class on fp32 GEMMs has no int8 tiles: its GEMMs are left out of the workload.</summary>
    public IReadOnlyList<string> DependsOn { get; } = [.. Classes.Select(c => c.Id)];

    public static Int8GemmTilePath ToPath(string candidate) => candidate switch
    {
        Split16 => Int8GemmTilePath.Split16,
        Split16Long => Int8GemmTilePath.Split16LongStages,
        Split8 => Int8GemmTilePath.Split8,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public string? Gate(DeviceCaps caps, string candidate) =>
        ForceGate(caps, candidate) ?? (candidate, caps.Class) switch
        {
            (Split16, _) or (_, GpuClass.Nvidia or GpuClass.IntelXe) => null,
            (Split16Long, GpuClass.AmdRdna or GpuClass.AmdGcn) => null,
            (Split8, GpuClass.AmdRdna or GpuClass.AmdGcn) =>
                "not timed on AMD: -0.2% to +2.5% of the prefill on the RX 6800, its accuracy checked on one model only",
            _ => $"not timed on {caps.Class}: never measured there",
        };

    public string? ForceGate(DeviceCaps caps, string candidate) =>
        candidate != Split16 && caps.ShaderModel < ShaderModel.Model6_4
            ? $"int8 dot products (dot4add_i8packed) need shader model 6.4; the device runs {DeviceCaps.ShaderModelText(caps.ShaderModel)}"
            : null;

    public string Default(DeviceCaps caps) => Split16;

    public string Prior(DeviceCaps caps) => Split16;

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { Int8GemmTiles = ToPath(candidate) };

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate)
    {
        Int8GemmTilePath path = ToPath(candidate);
        bool int8 = caps.ShaderModel >= ShaderModel.Model6_4;
        int units = Int8GemmSelector.ComputeUnits(caps);
        return CheckTypes
            .SelectMany(t => GpuKernels.GemmKernelSpecs(t, CheckRows, CheckOut, CheckIn, CheckUnits, ScratchBytes, int8, path))
            .Concat(Workload.SelectMany(w => GpuKernels.GemmKernelSpecs(w.Type, Rows, w.NOut, w.NIn, units, ScratchBytes, int8, path)))
            .Distinct();
    }

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        using GpuBuffer scratch = d.CreateBuffer(ScratchBytes, GpuBufferKind.Device, "calib-gemm-scratch");
        using GpuBuffer quant = d.CreateBuffer(GpuKernels.QuantizedActivationBytes(CheckRows, CheckIn), GpuBufferKind.Device,
            "calib-gemm-q8");
        var k = new GpuKernels(d, context.PathsFor(this, candidate) with { ComputeUnits = CheckUnits })
        {
            GemmScratch = scratch, QuantScratch = quant,
        };
        var result = new CheckResult(true, 0, null);
        var rng = new Random(64);
        try
        {
            foreach (GgmlType type in CheckTypes)
            {
                byte[] w = QuantWeights(type, CheckIn, CheckOut, rng);
                float[] x = GridActivations(CheckRows * CheckIn, GpuKernels.ActivationBlock(type), rng);
                using GpuBuffer wb = Buffer<byte>(d, w, "calib-gemm-w");
                using GpuBuffer xb = Buffer<float>(d, x, "calib-gemm-x");
                using GpuBuffer yb = d.CreateBuffer((ulong)CheckRows * CheckOut * 4 + 64, GpuBufferKind.Device, "calib-gemm-y");
                k.Gemm(type, wb, CheckIn, CheckOut, xb, CheckRows, yb);
                float[] y = Read(d, yb, CheckRows * CheckOut);
                double[] expected = context.CachedReference($"{SelectorId}/check/{type}",
                    () => Reference.Gemm(type, w, x, CheckRows, CheckIn, CheckOut));
                result = result.And(CheckResult.Within(RelError(y, expected), 2e-5, $"{type} GEMM"));
            }
        }
        finally
        {
            d.Flush("calibration");
        }
        return result;
    }

    /// <summary><paramref name="paths"/> with the GEMM paths chosen for the workload's classes.</summary>
    internal static KernelPaths MeasuredPaths(KernelPaths paths, DeviceCaps caps, Func<string, string?>? chosen) =>
        Classes.Aggregate(paths, (p, c) => c.ApplyChosen(p, caps, chosen));

    /// <summary>The GEMMs of the workload that run int8 on <paramref name="paths"/>.</summary>
    internal static int[] Timed(KernelPaths paths) => [.. Enumerable.Range(0, Workload.Length)
        .Where(i => (paths.Int8Classes & GpuKernels.ClassOf(Workload[i].Type)) != 0)];

    /// <summary>With every class of the workload on fp32 the candidates run the same kernels.</summary>
    public string? NothingToTime(CalibrationContext context) =>
        Classes.All(c => context.Chosen?.Invoke(c.Id) == Int8GemmSelector.Fp32)
            ? "the weight classes of the workload run fp32 GEMMs" : null;

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        try
        {
            (GpuBuffer scratch, GpuBuffer quant, GpuBuffer[] w, GpuBuffer x, GpuBuffer y) = context.Shared(SelectorId, () =>
                CalibrationBuffers.Keep(owned =>
                {
                    var rng = new Random(65);
                    return (owned.Add(d.CreateBuffer(ScratchBytes, GpuBufferKind.Device, "calib-gemm-scratch")),
                        owned.Add(d.CreateBuffer(GpuKernels.QuantizedActivationBytes(Rows, MaxIn), GpuBufferKind.Device, "calib-gemm-q8")),
                        Workload.Select(g => owned.Add(PatternWeights(d, g.Type, g.NIn, g.NOut, rng, "calib-gemm-w"))).ToArray(),
                        owned.Add(Buffer<float>(d, Floats(Rows * MaxIn, rng), "calib-gemm-x")),
                        owned.Add(d.CreateBuffer((ulong)Rows * MaxOut * 4, GpuBufferKind.Device, "calib-gemm-y")));
                })).Value;
            KernelPaths paths = MeasuredPaths(context.PathsFor(this, candidate), d.Caps, context.Chosen);
            int[] timed = Timed(paths);
            var k = new GpuKernels(d, paths) { GemmScratch = scratch, QuantScratch = quant };
            // About 64 GFLOP a repetition; as many repetitions per sample as fit the slice, so the spread of single passes
            // does not decide, nor the part of a dispatch a timestamp region can miss (docs/decisions.md, "Timing").
            return AdaptiveTiming.SecondsPerRep(reps => AdaptiveTiming.GpuSeconds(d, $"calibration {SelectorId}", () =>
            {
                for (int r = 0; r < reps; r++)
                {
                    foreach (int i in timed)
                    {
                        (GgmlType type, int nIn, int nOut) = Workload[i];
                        k.Gemm(type, w[i], nIn, nOut, x, Rows, y);
                    }
                }
            }), 16, 7, AdaptiveTiming.Statistic.Median);
        }
        finally
        {
            d.Flush("calibration");
        }
    }
}
