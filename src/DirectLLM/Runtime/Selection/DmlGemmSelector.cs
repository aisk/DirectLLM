using DirectLLM.Gguf;
using DirectLLM.Gpu;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>Whether the prefill GEMMs of a weight class run on the own kernels or through DirectML (docs/decisions.md,
/// "Matrix units"): on a GPU with matrix units the driver's metacommands may run DirectML's GEMM on them, which the own
/// HLSL cannot reach before shader model 6.10. Two classes, each reading the bits the model already stores (no second
/// copy of the weights):
/// <list type="bullet">
/// <item><c>dml-gemm</c>: F16 and F32 matrices, which DirectML reads in place; DirectML from
/// <see cref="GpuKernels.DmlDenseMinRows"/> rows.</item>
/// <item><c>dml-gemm-q4</c>: Q4_0 matrices, stored planar (uint4 nibbles and fp16 block scales,
/// <see cref="GpuKernels.Q4PlanarBytes"/>) for DirectML's Dequantize + GEMM instead of widened to the Q8_0 the own
/// kernels read; their decode runs the planar matvec (matvec_q4_0p.hlsl).</item>
/// </list>
/// Candidates: own (the safe one, the prior and the default everywhere), dml, and dml-nometa (DirectML with
/// <c>DML_EXECUTION_FLAG_DISABLE_META_COMMANDS</c>): their two times are the metacommand A/B of the hardware report, and
/// a DirectML that is not faster with its metacommands than without uses none here. DirectML must beat the own kernels
/// by <see cref="Margin"/> (1.3x, the decisions.md rule) with an error at the fp16 level (2e-3).
///
/// Check: 96 rows (two DirectML passes, 64 and 32) x 1280 -> 200 of each type of the class against the fp64 product,
/// accumulating into Y once, and for dml-gemm-q4 the planar matvec of 1 and 3 rows. Workload: 4096 -> 4096 and
/// 4096 -> 12288 (Qwen3-8B's q and gate/up shapes) at 256 and 512 rows, in F16 or Q4_0.</summary>
internal sealed class DmlGemmSelector : IKernelSelector
{
    public const string Own = "own", Dml = "dml", DmlNoMeta = "dml-nometa";

    public const string DenseId = "dml-gemm", Q4Id = "dml-gemm-q4";

    /// <summary>F16 and F32 weights.</summary>
    public static DmlGemmSelector Dense { get; } = new(false);

    /// <summary>Q4_0 weights.</summary>
    public static DmlGemmSelector Q4 { get; } = new(true);

    public static IReadOnlyList<DmlGemmSelector> All { get; } = [Dense, Q4];

    private readonly bool _q4;

    private DmlGemmSelector(bool q4)
    {
        _q4 = q4;
        Id = q4 ? Q4Id : DenseId;
        ShaderFiles = q4
            ? ["gemm.hlsl", "gemm_q8.hlsl", "quant_q8_1.hlsl", "gemm_reduce.hlsl", "matvec_q8_0.hlsl", "matvec_q4_0p.hlsl"]
            : ["gemm.hlsl", "gemm_reduce.hlsl"];
    }

    public string Id { get; }

    public string Description => _q4
        ? "prefill GEMMs of Q4_0 weights: own (widened to Q8_0), or DirectML Dequantize + GEMM over planar uint4 (dml, dml-nometa: without metacommands)"
        : "prefill GEMMs of F16 and F32 weights: own, or DirectML GEMM (dml, dml-nometa: without metacommands)";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Own, Dml, DmlNoMeta];

    public string Safe => Own;

    public IReadOnlyList<string> ShaderFiles { get; }

    /// <summary>decisions.md: DirectML GEMM only at 1.3x over the own GEMM.</summary>
    public double Margin => 1.3;

    public double EstimatedSeconds => 0.5;

    /// <summary>The DirectML weight format of the class.</summary>
    private DmlWeightFormat Format => _q4 ? DmlWeightFormat.Uint4Block32 : DmlWeightFormat.F16;

    public string? Gate(DeviceCaps caps, string candidate) =>
        candidate == Own ? null : DmlGemm.Unsupported(caps, Format);

    public string Default(DeviceCaps caps) => Own;

    /// <summary>Own everywhere until a measurement (or a hardware report's <see cref="AdapterDefaults"/> row) says
    /// otherwise: on the RX 6800 the own GEMM ties or beats DirectML for every format (decisions.md).</summary>
    public string Prior(DeviceCaps caps) => Own;

    /// <summary>The path of a candidate.</summary>
    public static DmlGemmPath ToPath(string candidate) => candidate switch
    {
        Own => DmlGemmPath.Own,
        Dml => DmlGemmPath.Dml,
        DmlNoMeta => DmlGemmPath.DmlNoMetaCommands,
        _ => throw new ArgumentException($"no DirectML GEMM candidate '{candidate}'"),
    };

    /// <summary>The metacommand A/B of a calibration: per DirectML GEMM selector whose dml and dml-nometa candidates
    /// were both timed, their seconds and the speed-up the metacommands give (dml-nometa's time over dml's; about 1
    /// when the driver has no metacommand for the graph).</summary>
    public static IEnumerable<(string Selector, double WithMetaCommands, double WithoutMetaCommands, double Speedup)>
        MetaCommandAB(GpuCalibration file)
    {
        foreach (DmlGemmSelector s in All)
        {
            if (file.Selector(s.Id) is { } rec && rec.Candidate(Dml)?.Seconds is double with && with > 0 &&
                rec.Candidate(DmlNoMeta)?.Seconds is double without && without > 0)
            {
                yield return (s.Id, with, without, without / with);
            }
        }
    }

    private const int CheckRows = 96, CheckIn = 1280, CheckOut = 200;

    /// <summary>(n_in, n_out) of the workload, each at <see cref="WorkloadRows"/>.</summary>
    private static readonly (int NIn, int NOut)[] Shapes = [(4096, 4096), (4096, 12288)];

    private static readonly int[] WorkloadRows = [256, 512];

    private const ulong ScratchBytes = 32UL << 20;

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate)
    {
        if (candidate != Own)
        {
            var specs0 = new List<KernelSpec>
            {
                new("gemm_reduce.hlsl", new Dictionary<string, string> { ["ACC"] = "0" }),
                new("gemm_reduce.hlsl", new Dictionary<string, string> { ["ACC"] = "1" }),
            };
            if (_q4)
            {
                // The planar matvec of the check: 1280 wide (32 threads per row, 2 row groups), one and three rows.
                foreach (string mc in (ReadOnlySpan<string>)["0", "1"])
                {
                    specs0.Add(new KernelSpec("matvec_q4_0p.hlsl", new Dictionary<string, string>
                    {
                        ["TPR"] = "32", ["NR"] = "4", ["RPG"] = "2", ["ACC"] = "0", ["MC"] = mc,
                    }));
                }
            }
            return specs0;
        }
        int units = Int8GemmSelector.ComputeUnits(caps);
        GgmlType type = _q4 ? GgmlType.Q8_0 : GgmlType.F16;
        bool int8 = _q4 && caps.ShaderModel >= Vortice.Direct3D12.ShaderModel.Model6_4;
        IEnumerable<KernelSpec> specs = GpuKernels.GemmKernelSpecs(type, CheckRows, CheckOut, CheckIn, units, ScratchBytes, int8);
        foreach ((int nIn, int nOut) in Shapes)
        {
            foreach (int m in WorkloadRows)
            {
                specs = specs.Concat(GpuKernels.GemmKernelSpecs(type, m, nOut, nIn, units, ScratchBytes, int8));
            }
        }
        return specs.Distinct();
    }

    /// <summary>Kernels on the candidate's path with what they need: split-K and int8 scratch for the own GEMMs, a
    /// <see cref="DmlGemm"/> (disposed with the returned scope) for DirectML.</summary>
    private sealed class Setup : IDisposable
    {
        public readonly GpuKernels Kernels;
        private readonly GpuBuffer _scratch, _quant;
        private readonly DmlGemm? _dml;

        public Setup(CalibrationContext context, string candidate, bool q4, int rows, int nIn)
        {
            GpuDevice d = context.Device;
            _scratch = d.CreateBuffer(ScratchBytes, GpuBufferKind.Device, "calib-dmlgemm-scratch");
            _quant = d.CreateBuffer(GpuKernels.QuantizedActivationBytes(rows, nIn), GpuBufferKind.Device, "calib-dmlgemm-q8");
            DmlGemmPath path = ToPath(candidate);
            _dml = path == DmlGemmPath.Own ? null : new DmlGemm(d);
            Kernels = new GpuKernels(d)
            {
                ComputeUnits = context.ComputeUnits ?? Int8GemmSelector.ComputeUnits(d.Caps),
                GemmScratch = _scratch,
                QuantScratch = _quant,
                DmlGemm = _dml,
                DenseGemmPath = q4 ? DmlGemmPath.Own : path,
                Q4GemmPath = q4 ? path : DmlGemmPath.Own,
            };
        }

        public void Dispose()
        {
            Kernels.Device.Flush("calibration");
            _dml?.Dispose();
            _quant.Dispose();
            _scratch.Dispose();
        }
    }

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        bool dml = candidate != Own;
        double tolerance = dml ? 2e-3 : 2e-5;
        using var setup = new Setup(context, candidate, _q4, CheckRows, CheckIn);
        GpuKernels k = setup.Kernels;
        var rng = new Random(_q4 ? 61 : 62);
        var result = new CheckResult(true, 0, null);
        var buffers = new List<GpuBuffer>();
        try
        {
            GpuBuffer Add(GpuBuffer b)
            {
                buffers.Add(b);
                return b;
            }
            // The int8 GEMM rounds the activations to int8: grid activations keep the own Q8_0 path exact.
            float[] x = _q4 ? Int8GemmSelector.GridActivations(CheckRows * CheckIn, 32, rng) : Floats(CheckRows * CheckIn, rng);
            GpuBuffer xb = Add(Buffer<float>(d, x, "calib-dmlgemm-x"));
            GpuBuffer yb = Add(d.CreateBuffer((ulong)CheckRows * CheckOut * 4 + 64, GpuBufferKind.Device, "calib-dmlgemm-y"));
            foreach ((GgmlType type, bool accumulate) in _q4
                         ? new[] { (GgmlType.Q4_0, false), (GgmlType.Q4_0, true) }
                         : [(GgmlType.F16, false), (GgmlType.F32, true)])
            {
                (float[] wf, GpuBuffer wb) = Weight(d, type, dml, CheckIn, CheckOut, rng);
                Add(wb);
                float[] y0 = accumulate ? Floats(CheckRows * CheckOut, rng) : new float[CheckRows * CheckOut];
                d.Upload(yb, (ReadOnlySpan<float>)y0);
                Run(k, type, dml, wb, CheckIn, CheckOut, xb, CheckRows, yb, accumulate);
                if (dml && !k.LastGemmUsedDml)
                {
                    return new CheckResult(false, double.NaN, $"the {type} GEMM did not run through DirectML" +
                        (k.DmlGemm?.DisabledReason is { } why ? $" ({why})" : ""));
                }
                float[] y = Read(d, yb, CheckRows * CheckOut);
                double[] expected = Product(wf, x, CheckRows, CheckIn, CheckOut);
                for (int i = 0; i < expected.Length; i++)
                {
                    expected[i] += y0[i];
                }
                result = result.And(CheckResult.Within(RelError(y, expected), tolerance,
                    $"{type} GEMM{(accumulate ? " (accumulating)" : "")}"));
                if (_q4 && !accumulate)
                {
                    // Decode: the planar matvec (dml) or the Q8_0 one (own), 1 and 3 rows.
                    foreach (int rows in (ReadOnlySpan<int>)[1, 3])
                    {
                        Run(k, type, dml, wb, CheckIn, CheckOut, xb, rows, yb, false);
                        float[] yv = Read(d, yb, rows * CheckOut);
                        result = result.And(CheckResult.Within(RelError(yv, Product(wf, x, rows, CheckIn, CheckOut)),
                            2e-5, $"{type} matvec of {rows} rows"));
                    }
                }
            }
        }
        finally
        {
            d.Flush("calibration");
            foreach (GpuBuffer b in buffers)
            {
                b.Dispose();
            }
        }
        return result;
    }

    /// <summary>One product on the candidate's path: Q4_0 as planar (DirectML) or widened to Q8_0 (own).</summary>
    private static void Run(GpuKernels k, GgmlType type, bool dml, GpuBuffer w, int nIn, int nOut, GpuBuffer x, int m,
        GpuBuffer y, bool accumulate)
    {
        if (type == GgmlType.Q4_0 && dml)
        {
            k.MatMulQ4Planar(w, nIn, nOut, x, m, y, accumulate);
        }
        else
        {
            k.MatMul(type == GgmlType.Q4_0 ? GgmlType.Q8_0 : type, w, nIn, nOut, x, m, y, accumulate);
        }
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        bool dml = candidate != Own;
        GgmlType type = _q4 ? GgmlType.Q4_0 : GgmlType.F16;
        int maxRows = WorkloadRows.Max();
        using var setup = new Setup(context, candidate, _q4, maxRows, Shapes.Max(s => s.NIn));
        GpuKernels k = setup.Kernels;
        var rng = new Random(63);
        var buffers = new List<GpuBuffer>();
        try
        {
            GpuBuffer[] w = Shapes.Select(s =>
            {
                GpuBuffer b = PatternWeight(d, type, dml, s.NIn, s.NOut, rng);
                buffers.Add(b);
                return b;
            }).ToArray();
            GpuBuffer x = Buffer<float>(d, Floats(maxRows * Shapes.Max(s => s.NIn), rng), "calib-dmlgemm-x");
            buffers.Add(x);
            GpuBuffer y = d.CreateBuffer((ulong)maxRows * (ulong)Shapes.Max(s => s.NOut) * 4, GpuBufferKind.Device,
                "calib-dmlgemm-y");
            buffers.Add(y);
            // One unit and one submission per (shape, rows).
            (int Shape, int Rows)[] units = Shapes.SelectMany((_, i) => WorkloadRows.Select(m => (i, m))).ToArray();
            double Flops((int Shape, int Rows) u) => 2.0 * Shapes[u.Shape].NIn * Shapes[u.Shape].NOut * u.Rows;
            double share = Flops(units[0]) / units.Sum(Flops);
            return AdaptiveTiming.SecondsPerPass((first, count) =>
            {
                double seconds = 0;
                for (int u = first; u < first + count; u++)
                {
                    (int s, int m) = units[u];
                    seconds += AdaptiveTiming.GpuSeconds(d, $"calibration {Id}",
                        () => Run(k, type, dml, w[s], Shapes[s].NIn, Shapes[s].NOut, x, m, y, false));
                }
                return seconds;
            }, units.Length, share, 5, AdaptiveTiming.Statistic.Median);
        }
        finally
        {
            d.Flush("calibration");
            foreach (GpuBuffer b in buffers)
            {
                b.Dispose();
            }
        }
    }

    // ------------------------------------------------------------------ data

    /// <summary>A random weight of <paramref name="type"/> as the candidate's path stores it, and its values.</summary>
    private static unsafe (float[] Values, GpuBuffer Buffer) Weight(GpuDevice d, GgmlType type, bool dml, int nIn, int nOut,
        Random rng)
    {
        if (type == GgmlType.F32)
        {
            float[] f = Floats(nIn * nOut, rng, 0.05f);
            return (f, Buffer<float>(d, f, "calib-dmlgemm-w"));
        }
        if (type == GgmlType.F16)
        {
            float[] f = Floats(nIn * nOut, rng, 0.05f);
            var h = new Half[f.Length];
            for (int i = 0; i < f.Length; i++)
            {
                h[i] = (Half)f[i];
                f[i] = (float)h[i];
            }
            return (f, Buffer<Half>(d, h, "calib-dmlgemm-w"));
        }
        byte[] q = Int8GemmSelector.Weights(GgmlType.Q4_0, nIn, nOut, rng);
        var values = new float[nIn * nOut];
        fixed (byte* src = q)
        fixed (float* dst = values)
        {
            for (int r = 0; r < nOut; r++)
            {
                Quant.Dequant.Row(GgmlType.Q4_0, src + (long)r * GgmlTypeInfo.RowSize(GgmlType.Q4_0, nIn), dst + (long)r * nIn, nIn);
            }
        }
        return (values, Buffer<byte>(d, Stored(q, dml, nIn, nOut), "calib-dmlgemm-w"));
    }

    /// <summary>Q4_0 blocks as the path stores them: planar (DirectML) or widened to Q8_0 (own).</summary>
    private static unsafe byte[] Stored(byte[] q4, bool dml, int nIn, int nOut)
    {
        byte[] stored = dml
            ? new byte[GpuKernels.Q4PlanarBytes(nIn, nOut) + 16]
            : new byte[GgmlTypeInfo.RowSize(GgmlType.Q8_0, nIn) * nOut + 16];
        fixed (byte* src = q4)
        fixed (byte* dst = stored)
        {
            if (dml)
            {
                GpuKernels.Q4_0ToPlanar(src, dst, nIn, nOut, 0, nOut);
            }
            else
            {
                GpuWeight.Q4_0ToQ8_0(src, dst, nOut * (nIn / 32));
            }
        }
        return stored;
    }

    /// <summary>Weights for timing: random blocks repeated (the values only need to be finite).</summary>
    private static GpuBuffer PatternWeight(GpuDevice d, GgmlType type, bool dml, int nIn, int nOut, Random rng)
    {
        if (type == GgmlType.F16)
        {
            var h = new Half[nIn * nOut];
            int pattern = Math.Min(h.Length, 1 << 16);
            for (int i = 0; i < pattern; i++)
            {
                h[i] = (Half)((rng.NextDouble() * 2 - 1) * 0.05);
            }
            for (int filled = pattern; filled < h.Length; filled *= 2)
            {
                h.AsSpan(0, Math.Min(filled, h.Length - filled)).CopyTo(h.AsSpan(filled));
            }
            return Buffer<Half>(d, h, "calib-dmlgemm-w");
        }
        // Q4_0: random blocks for 64 rows, repeated over the others (the values only need to be finite).
        int rows = Math.Min(nOut, 64);
        byte[] q = Int8GemmSelector.Weights(GgmlType.Q4_0, nIn, rows, rng);
        int rowBytes = checked((int)GgmlTypeInfo.RowSize(GgmlType.Q4_0, nIn));
        var all = new byte[rowBytes * nOut];
        for (int r = 0; r < nOut; r++)
        {
            Array.Copy(q, (r % rows) * rowBytes, all, r * rowBytes, rowBytes);
        }
        return Buffer<byte>(d, Stored(all, dml, nIn, nOut), "calib-dmlgemm-w");
    }

    /// <summary>X W^T in fp64 (W given as its values, row-major [n_out][n_in]).</summary>
    private static double[] Product(float[] w, float[] x, int m, int nIn, int nOut)
    {
        var y = new double[m * nOut];
        for (int r = 0; r < nOut; r++)
        {
            for (int t = 0; t < m; t++)
            {
                double s = 0;
                for (int i = 0; i < nIn; i++)
                {
                    s += (double)w[r * nIn + i] * x[t * nIn + i];
                }
                y[t * nOut + r] = s;
            }
        }
        return y;
    }
}
