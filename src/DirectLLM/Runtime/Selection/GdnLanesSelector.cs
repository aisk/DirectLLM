using DirectLLM.Gpu;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>Threads per state column of the Gated DeltaNet recurrence (gdn_recurrent.hlsl LANES, Qwen3.5 and Qwen4):
/// 2, 4 (the safe candidate) or 8 (the default and prior: the fastest on the RX 6800). More lanes per column means
/// fewer state registers per thread (D / LANES floats) and more groupshared traffic per token; which wins depends
/// on the register file and the LDS rate, so it is timed. Every candidate reduces through groupshared memory and
/// assumes nothing about waves.
///
/// Check: 5 tokens, 2 key heads, 4 value heads of 128 from a random state, against the delta rule in fp64. Workload:
/// one Qwen3.5-35B-A3B linear-attention layer (16 key heads, 32 value heads of 128) over a 256-token batch and over
/// 8 single decode tokens, timed apart; the result is the geometric mean of the two, so a candidate must win on both
/// together and a gain in one cannot hide a large loss in the other.</summary>
internal sealed class GdnLanesSelector : IKernelSelector
{
    public const string SelectorId = "gdn-lanes";

    public const string Lanes2 = "lanes2", Lanes4 = "lanes4", Lanes8 = "lanes8";

    public string Id => SelectorId;

    public string Description => "threads per state column of the Gated DeltaNet recurrence (gdn_recurrent.hlsl): lanes2, lanes4 or lanes8";

    public string Version => "2";

    public IReadOnlyList<string> Candidates { get; } = [Lanes2, Lanes4, Lanes8];

    public string Safe => Lanes4;

    public IReadOnlyList<string> ShaderFiles { get; } = ["gdn_recurrent.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 0.05;

    /// <summary>Prefill and decode.</summary>
    public int TimedLoops => 2;

    public static int ToLanes(string candidate) => candidate switch
    {
        Lanes2 => 2,
        Lanes4 => 4,
        Lanes8 => 8,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public string? Gate(DeviceCaps caps, string candidate) => null;

    public string Default(DeviceCaps caps) => Lanes8;

    /// <summary>8 on every class: measured on the RX 6800 only, where it is faster in prefill and decode; it also holds
    /// the fewest state registers per thread, and nothing known about another class speaks for fewer lanes.</summary>
    public string Prior(DeviceCaps caps) => Default(caps);

    private const int HeadDim = 128;

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate) =>
    [
        new KernelSpec("gdn_recurrent.hlsl", new Dictionary<string, string>
        {
            ["D"] = HeadDim.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ["LANES"] = ToLanes(candidate).ToString(System.Globalization.CultureInfo.InvariantCulture),
        }),
    ];

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { GdnLanes = ToLanes(candidate) };

    private GpuKernels KernelsFor(CalibrationContext context, string candidate) =>
        new(context.Device, context.PathsFor(this, candidate));

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        using var c = new RecurrenceCase(d, 5, 2, 4, new Random(51));
        return c.Check(KernelsFor(context, candidate), context.CachedReference($"{SelectorId}/check", c.Expected));
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GpuKernels k = KernelsFor(context, candidate);
        // The cases are the same for every candidate: built once per selector (CalibrationContext.Shared).
        (RecurrenceCase prefill, RecurrenceCase decode) = context.Shared(SelectorId, () => CalibrationBuffers.Keep(owned =>
        {
            var rng = new Random(52);
            return (owned.Add(new RecurrenceCase(d, 256, 16, 32, rng)), owned.Add(new RecurrenceCase(d, 1, 16, 32, rng)));
        })).Value;
        // Prefill and decode are timed apart and weigh equally (the geometric mean of the two): a 256-token batch is
        // about 90% of their summed time, so a sum would let a prefill gain hide a decode loss.
        // Each is one dispatch. A region around one reads next to nothing on the RX 6800, 6 us for a prefill of 360
        // (docs/decisions.md, "Timing"): many to a region.
        double Seconds(RecurrenceCase c, string what) => AdaptiveTiming.SecondsPerRep(reps =>
            AdaptiveTiming.GpuSeconds(d, $"calibration gdn-lanes {what}", () =>
            {
                for (int i = 0; i < reps; i++)
                {
                    c.Run(k);
                }
            }), 32, 7, AdaptiveTiming.Statistic.Median);
        double p = Seconds(prefill, "prefill"), t = Seconds(decode, "decode");
        return double.IsFinite(p) && double.IsFinite(t) ? Math.Sqrt(p * t) : double.NaN;
    }

    /// <summary>The delta rule of n tokens over hv value heads (hk key heads) of <see cref="HeadDim"/>.</summary>
    private sealed class RecurrenceCase : IDisposable
    {
        private readonly GpuDevice _d;
        private readonly int _n, _hk, _hv, _channels;
        private readonly float[] _conv, _gb, _state;
        private readonly GpuBuffer _convB, _gbB, _stateB, _oB;

        public RecurrenceCase(GpuDevice d, int n, int hk, int hv, Random rng)
        {
            (_d, _n, _hk, _hv) = (d, n, hk, hv);
            const int D = HeadDim;
            _channels = 2 * hk * D + hv * D;
            _conv = Floats(n * _channels, rng);
            // q and k L2-normalized per head, as gdn_prep leaves them.
            for (int t = 0; t < n; t++)
            {
                for (int h = 0; h < 2 * hk; h++)
                {
                    Span<float> v = _conv.AsSpan(t * _channels + h * D, D);
                    double ss = 0;
                    foreach (float f in v)
                    {
                        ss += f * f;
                    }
                    float inv = (float)(1 / Math.Sqrt(ss));
                    for (int i = 0; i < D; i++)
                    {
                        v[i] *= inv;
                    }
                }
            }
            _gb = new float[2 * n * hv];
            for (int i = 0; i < n * hv; i++)
            {
                _gb[i] = (float)(-0.5 * rng.NextDouble()); // log decay
                _gb[n * hv + i] = (float)rng.NextDouble(); // beta after the sigmoid
            }
            _state = Floats(hv * D * D, rng, 0.1f);
            _convB = Buffer<float>(d, _conv, "calib-gdn-conv");
            _gbB = Buffer<float>(d, _gb, "calib-gdn-gb");
            _stateB = Buffer<float>(d, _state, "calib-gdn-state");
            _oB = d.CreateBuffer((ulong)n * (ulong)hv * D * 4 + 64, GpuBufferKind.Device, "calib-gdn-o");
        }

        public void Run(GpuKernels k) => k.GdnRecurrent(_convB, _gbB, _stateB, _oB, _n, _hk, _hv, HeadDim, _channels);

        /// <summary>The fp64 outputs and final state (<see cref="Reference.DeltaNet"/>).</summary>
        public (double[] O, double[] State) Expected() =>
            Reference.DeltaNet(_conv, _gb, _state, _n, _hk, _hv, HeadDim, _channels);

        public CheckResult Check(GpuKernels k, (double[] O, double[] State) expected)
        {
            Run(k);
            const int D = HeadDim;
            float[] o = Read(_d, _oB, _n * _hv * D);
            float[] state = _d.Readback<float>(_stateB, _hv * D * D);
            return CheckResult.Within(RelError(o, expected.O), 2e-5, "gdn_recurrent O")
                .And(CheckResult.Within(RelError(state, expected.State), 2e-5, "gdn_recurrent state"));
        }

        public void Dispose()
        {
            _d.Flush("calibration");
            _convB.Dispose();
            _gbB.Dispose();
            _stateB.Dispose();
            _oB.Dispose();
        }
    }
}
