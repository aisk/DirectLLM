using DirectLLM.Gguf;
using DirectLLM.Gpu;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>The known-answer check and the timed workload of the dense matvec selectors (<c>matvec-shape</c>,
/// <c>matvec-wave</c>), both on rows of 4096: the same kernels, so a candidate compiles one per weight type.</summary>
internal static class MatVecWorkload
{
    private const int NIn = 4096, CheckOut = 61, TimedOut = 12288;

    /// <summary>The kernels <see cref="Check"/> and <see cref="Seconds"/> compile for <paramref name="types"/>.</summary>
    public static IEnumerable<KernelSpec> Kernels(IReadOnlyList<GgmlType> types, MatVecShapeKind shape, int wave) =>
        types.Select(t => GpuKernels.MatVecKernelSpec(t, NIn, shape, wave));

    /// <summary>One token through 61 rows (a partial last thread group) of each type, against the fp64 product over the
    /// dequantized weights.</summary>
    public static CheckResult Check(CalibrationContext context, GpuKernels k, IReadOnlyList<GgmlType> types, string id)
    {
        GpuDevice d = context.Device;
        var result = new CheckResult(true, 0, null);
        var rng = new Random(71);
        try
        {
            foreach (GgmlType type in types)
            {
                byte[] w = QuantWeights(type, NIn, CheckOut, rng);
                float[] x = Floats(NIn, rng);
                using GpuBuffer wb = Buffer<byte>(d, w, "calib-matvec-w");
                using GpuBuffer xb = Buffer<float>(d, x, "calib-matvec-x");
                using GpuBuffer yb = d.CreateBuffer(CheckOut * 4 + 64, GpuBufferKind.Device, "calib-matvec-y");
                k.MatVec(type, wb, NIn, CheckOut, xb, yb);
                float[] y = Read(d, yb, CheckOut);
                double[] expected = context.CachedReference($"{id}/check/{type}",
                    () => Reference.Gemm(type, w, x, 1, NIn, CheckOut));
                result = result.And(CheckResult.Within(RelError(y, expected), 2e-5, $"{type} matvec"));
            }
        }
        finally
        {
            d.Flush("calibration");
        }
        return result;
    }

    /// <summary>The matrices of <paramref name="types"/> (4096 x 12288, an 8B model's FFN), its input and output. Three
    /// Q4_K matrices and two of each other type: about 190 MB for matvec-wave's Q4_K and Q8_0, 275 MB with
    /// matvec-shape's Q6_K. A pass visits them in turn, so no last-level cache known here (RX 6800 128 MiB) serves a
    /// whole pass and the matvecs read VRAM as decode does.</summary>
    public static Kept<(GpuBuffer[][] W, GpuBuffer X, GpuBuffer Y)> Make(GpuDevice d, IReadOnlyList<GgmlType> types) =>
        CalibrationBuffers.Keep(owned =>
        {
            var rng = new Random(72);
            GpuBuffer[][] w = types.Select(t => Enumerable.Range(0, t == GgmlType.Q4_K ? 3 : 2)
                .Select(_ => owned.Add(PatternWeights(d, t, NIn, TimedOut, rng, "calib-matvec-w"))).ToArray()).ToArray();
            return (w, owned.Add(Buffer<float>(d, Floats(NIn, rng), "calib-matvec-x")),
                owned.Add(d.CreateBuffer(TimedOut * 4 + 64, GpuBufferKind.Device, "calib-matvec-y")));
        });

    /// <summary>Seconds of a pass: the geometric mean over <paramref name="types"/> of the time of the type's matrices
    /// (one submission each), so a gain on one type cannot hide a large loss on another.</summary>
    public static double Seconds(GpuDevice d, GpuKernels k, IReadOnlyList<GgmlType> types, string id,
        (GpuBuffer[][] W, GpuBuffer X, GpuBuffer Y) work) =>
        AdaptiveTiming.SecondsPerPass((_, _) =>
        {
            double log = 0;
            for (int t = 0; t < types.Count; t++)
            {
                log += Math.Log(AdaptiveTiming.GpuSeconds(d, $"calibration {id}", () =>
                {
                    foreach (GpuBuffer w in work.W[t])
                    {
                        k.MatVec(types[t], w, NIn, TimedOut, work.X, work.Y);
                    }
                }));
            }
            return Math.Exp(log / types.Count);
        }, 1, 1, 9, AdaptiveTiming.Statistic.Median);
}
