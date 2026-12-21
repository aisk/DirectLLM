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
/// Check: 100 rows (two overlapping DirectML passes of 64) x 1280 -> 200 of each type of the class against the fp64
/// product, accumulating into Y once, ordinary random activations for DirectML (grid ones, exact in int8, for the own
/// path), one row scaled so its products reach 2e4 (near fp16's range, where the output projections of some models
/// run), checked on its own; for dml-gemm-q4 also the planar matvec of 1 and 3 rows.
///
/// Workload: 4096 -> 4096 and 4096 -> 12288 (Qwen3-8B's q and gate/up shapes) at 64, 256 and 512 rows, in F16 or
/// Q4_0, each GEMM followed by a one-row matvec on the same weight (as decode and the own kernels around a DirectML
/// GEMM read the arena, so the state changes of the shared buffer are counted), one submission per GEMM. The own
/// baseline runs the int8 GEMMs where the calibration chose them for Q8_0 (<c>gemm-q8</c>), as a load would. For
/// dml-gemm-q4 the planar matvec must also decode as fast as the Q8_0 one (within 3%): otherwise the DirectML
/// candidates' time is multiplied by <see cref="DecodeRegressionPenalty"/>, so they are never chosen (a prefill gain
/// does not pay for a slower decode).</summary>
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

    public string Version => "2";

    public IReadOnlyList<string> Candidates { get; } = [Own, Dml, DmlNoMeta];

    public string Safe => Own;

    public IReadOnlyList<string> ShaderFiles { get; }

    /// <summary>decisions.md: DirectML GEMM only at 1.3x over the own GEMM.</summary>
    public double Margin => 1.3;

    /// <summary>Per candidate: DirectML compiles a graph per (shape, rung) of the workload, up to a second on a
    /// slow driver, before the timed passes.</summary>
    public double EstimatedSeconds => 1.5;

    /// <summary>The factor on a DirectML candidate's time when the planar matvec decodes slower than the Q8_0 one
    /// (dml-gemm-q4).</summary>
    public const double DecodeRegressionPenalty = 1000;

    /// <summary>How much slower than the Q8_0 matvec the planar one may decode (timing noise).</summary>
    public const double DecodeTolerance = 1.03;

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

    /// <summary>The candidate's path for this selector's GEMMs (F16 and F32, or Q4_0).</summary>
    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        _q4 ? paths with { Q4Gemm = ToPath(candidate) } : paths with { DenseGemm = ToPath(candidate) };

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

    private const int CheckRows = 100, CheckIn = 1280, CheckOut = 200;

    /// <summary>The row of the check scaled to large magnitudes.</summary>
    private const int LargeRow = 7;

    /// <summary>Largest |y| of the check's large row: well inside fp16 (65504), as large as activations get.</summary>
    private const double LargeMagnitude = 2e4;

    /// <summary>(n_in, n_out) of the workload, each at <see cref="WorkloadRows"/>.</summary>
    private static readonly (int NIn, int NOut)[] Shapes = [(4096, 4096), (4096, 12288)];

    private static readonly int[] WorkloadRows = [64, 256, 512];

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
        if (!_q4)
        {
            // The check's accumulating F32 product.
            specs = specs.Concat(GpuKernels.GemmKernelSpecs(GgmlType.F32, CheckRows, CheckOut, CheckIn, units, ScratchBytes, false));
        }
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
            // The own Q4_0 path is the Q8_0 GEMM: int8 where the calibration chose it for that class (gemm-q8), as a
            // load runs it.
            string q8 = context.Chosen?.Invoke(Int8GemmSelector.Block32Id) ?? Int8GemmSelector.Block32.Default(d.Caps);
            IKernelSelector self = q4 ? Q4 : Dense;
            _scratch = d.CreateBuffer(ScratchBytes, GpuBufferKind.Device, "calib-dmlgemm-scratch");
            _quant = d.CreateBuffer(GpuKernels.QuantizedActivationBytes(rows, nIn), GpuBufferKind.Device, "calib-dmlgemm-q8");
            KernelPaths paths = self.Apply(Int8GemmSelector.Block32.Apply(context.BasePaths, d.Caps, q8), d.Caps, candidate);
            _dml = paths.UsesDmlGemm ? new DmlGemm(d) : null;
            Kernels = new GpuKernels(d, paths)
            {
                GemmScratch = _scratch,
                QuantScratch = _quant,
                DmlGemm = _dml,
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
            // The own int8 GEMM rounds the activations to int8: grid activations keep it exact. DirectML gets
            // ordinary ones.
            float[] x0 = _q4 && !dml ? Int8GemmSelector.GridActivations(CheckRows * CheckIn, 32, rng) : Floats(CheckRows * CheckIn, rng);
            GpuBuffer xb = Add(d.CreateBuffer((ulong)CheckRows * CheckIn * 4, GpuBufferKind.Device, "calib-dmlgemm-x"));
            GpuBuffer yb = Add(d.CreateBuffer((ulong)CheckRows * CheckOut * 4 + 64, GpuBufferKind.Device, "calib-dmlgemm-y"));
            foreach ((GgmlType type, bool accumulate) in _q4
                         ? new[] { (GgmlType.Q4_0, false), (GgmlType.Q4_0, true) }
                         : [(GgmlType.F16, false), (GgmlType.F32, true)])
            {
                (float[] wf, GpuBuffer wb) = Weight(d, type, dml, CheckIn, CheckOut, rng);
                Add(wb);
                float[] x = WithLargeRow(x0, wf);
                d.Upload(xb, (ReadOnlySpan<float>)x);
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
                string what = $"{type} GEMM{(accumulate ? " (accumulating)" : "")}";
                (float[] ys, double[] es) = SplitRow(y, expected, LargeRow, CheckOut);
                result = result.And(CheckResult.Within(RelError(ys, es), tolerance, what));
                (float[] yl, double[] el) = (y[(LargeRow * CheckOut)..((LargeRow + 1) * CheckOut)],
                    expected[(LargeRow * CheckOut)..((LargeRow + 1) * CheckOut)]);
                result = result.And(CheckResult.Within(RelError(yl, el), tolerance, what + " of a row near fp16's range"));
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

    /// <summary><paramref name="x"/> with row <see cref="LargeRow"/> scaled by a power of two (exact, also for the
    /// int8 grid) so the largest |product| of that row with <paramref name="w"/> is about
    /// <see cref="LargeMagnitude"/>.</summary>
    private static float[] WithLargeRow(float[] x, float[] w)
    {
        float[] scaled = (float[])x.Clone();
        double max = Product(w, x[(LargeRow * CheckIn)..((LargeRow + 1) * CheckIn)], 1, CheckIn, CheckOut).Max(Math.Abs);
        if (max > 0)
        {
            float factor = MathF.Pow(2, MathF.Floor(MathF.Log2((float)(LargeMagnitude / max))));
            for (int i = LargeRow * CheckIn; i < (LargeRow + 1) * CheckIn; i++)
            {
                scaled[i] *= factor;
            }
        }
        return scaled;
    }

    /// <summary>The rows of <paramref name="y"/> and <paramref name="expected"/> but <paramref name="row"/>.</summary>
    private static (float[] Y, double[] Expected) SplitRow(float[] y, double[] expected, int row, int width) =>
        ([.. y[..(row * width)], .. y[((row + 1) * width)..]], [.. expected[..(row * width)], .. expected[((row + 1) * width)..]]);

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
            k.MatMul(type == GgmlType.Q4_0 ? GgmlType.Q8_0 : type, w, nIn, nOut, x, m, y, accumulate, dml);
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
        // The weights as each path stores them (F16 is stored alike on both; Q4_0 planar for DirectML, widened to
        // Q8_0 for the own GEMM), and the activations, built once per selector (CalibrationContext.Shared).
        GpuBuffer[] Weights(bool planar) => context.Shared($"{Id}/w/{planar}", () => CalibrationBuffers.Keep(owned =>
        {
            var rng = new Random(planar ? 64 : 63);
            return Shapes.Select(s => owned.Add(PatternWeight(d, type, planar, s.NIn, s.NOut, rng))).ToArray();
        })).Value;
        try
        {
            GpuBuffer[] w = Weights(_q4 && dml);
            (GpuBuffer x, GpuBuffer y) = context.Shared($"{Id}/xy", () => CalibrationBuffers.Keep(owned =>
                (owned.Add(Buffer<float>(d, Floats(maxRows * Shapes.Max(s => s.NIn), new Random(65)), "calib-dmlgemm-x")),
                    owned.Add(d.CreateBuffer((ulong)maxRows * (ulong)Shapes.Max(s => s.NOut) * 4, GpuBufferKind.Device,
                        "calib-dmlgemm-y"))))).Value;
            double penalty = 1;
            if (_q4 && dml)
            {
                // Planar Q4_0 decodes on matvec_q4_0p instead of the Q8_0 matvec: no slower, or no DirectML.
                GpuBuffer[] widened = Weights(false);
                double planar = DecodeSeconds(d, k, w, true, x, y), q8 = DecodeSeconds(d, k, widened, false, x, y);
                if (planar > q8 * DecodeTolerance)
                {
                    penalty = DecodeRegressionPenalty;
                }
            }
            // One unit and one submission per (shape, rows): the GEMM, then a one-row matvec on the same weight.
            (int Shape, int Rows)[] units = Shapes.SelectMany((_, i) => WorkloadRows.Select(m => (i, m))).ToArray();
            double Flops((int Shape, int Rows) u) => 2.0 * Shapes[u.Shape].NIn * Shapes[u.Shape].NOut * u.Rows;
            double share = Flops(units[0]) / units.Sum(Flops);
            return penalty * AdaptiveTiming.SecondsPerPass((first, count) =>
            {
                double seconds = 0;
                for (int u = first; u < first + count; u++)
                {
                    (int s, int m) = units[u];
                    seconds += AdaptiveTiming.GpuSeconds(d, $"calibration {Id}", () =>
                    {
                        Run(k, type, dml, w[s], Shapes[s].NIn, Shapes[s].NOut, x, m, y, false);
                        Run(k, type, dml, w[s], Shapes[s].NIn, Shapes[s].NOut, x, 1, y, false);
                    });
                }
                return seconds;
            }, units.Length, share, 5, AdaptiveTiming.Statistic.Median);
        }
        finally
        {
            d.Flush("calibration");
        }
    }

    /// <summary>Seconds of 8 one-row matvecs over each workload matrix (planar or Q8_0), the fastest of 3.</summary>
    private double DecodeSeconds(GpuDevice d, GpuKernels k, GpuBuffer[] w, bool planar, GpuBuffer x, GpuBuffer y)
    {
        double best = double.MaxValue;
        for (int rep = 0; rep < 3; rep++)
        {
            best = Math.Min(best, AdaptiveTiming.GpuSeconds(d, $"calibration {Id} decode", () =>
            {
                for (int pass = 0; pass < 8; pass++)
                {
                    for (int s = 0; s < Shapes.Length; s++)
                    {
                        Run(k, GgmlType.Q4_0, planar, w[s], Shapes[s].NIn, Shapes[s].NOut, x, 1, y, false);
                    }
                }
            }));
        }
        return best;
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
            var h = new Half[Math.Min(nIn * nOut, 4 << 20)];
            int pattern = Math.Min(h.Length, 1 << 16);
            for (int i = 0; i < pattern; i++)
            {
                h[i] = (Half)((rng.NextDouble() * 2 - 1) * 0.05);
            }
            for (int filled = pattern; filled < h.Length; filled *= 2)
            {
                h.AsSpan(0, Math.Min(filled, h.Length - filled)).CopyTo(h.AsSpan(filled));
            }
            return Repeated(d, System.Runtime.InteropServices.MemoryMarshal.AsBytes(h.AsSpan()), (ulong)nIn * (ulong)nOut * 2,
                "calib-dmlgemm-w");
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
        // One output row per task: each check's references are 25 M multiply-adds, 50 ms on one thread.
        Parallel.For(0, nOut, r =>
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
        });
        return y;
    }
}
