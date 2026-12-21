using System.Globalization;
using DirectLLM.Gpu;
using DirectLLM.Quant;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>The tile shapes of the tiled prefill attention kernel (attn_tile.hlsl, <see cref="AttnTileVariant"/>):
/// the default shape per head dim and GQA group with fp32 scores (the safe candidate: every K value converted to
/// fp32) or packed fp16 dot products on a split query (dot2: shader model 6.4 and native 16-bit ops; 7% faster on the
/// RX 6800), each also with half the tokens per tile (twice the groups in flight, fewer registers a thread: for GPUs
/// with more compute units than a 60-CU card fills or with a smaller register file), and dot2 with twice the keys per
/// tile (fewer barriers). Which wins depends on the register file, the LDS rate and the packed-math rate, so it is
/// timed. No candidate uses wave intrinsics.
///
/// Check: 37 queries after 40 cached positions of 8 heads over 2 KV heads at head dim 128 (G 4) and 64 (G 2), run
/// tiled against causal softmax attention in fp64 over the fp16 K/V. Workload: Qwen3-8B's attention (32 heads over 8
/// of 128) and Qwen3.5-9B's (16 over 4 of 256), 256 queries after 3840 keys, timed apart; the result is the geometric
/// mean of the two.</summary>
internal sealed class AttnTileShapeSelector : IKernelSelector
{
    public const string SelectorId = "attn-tile-shape";

    public const string Fp32 = "fp32", Fp32HalfTq = "fp32-half-tq", Dot2 = "dot2", Dot2HalfTq = "dot2-half-tq",
        Dot2DoubleTk = "dot2-double-tk";

    public string Id => SelectorId;

    public string Description =>
        "tile shapes of the tiled prefill attention kernel (attn_tile.hlsl): fp32 or dot2 scores, default shape, half the tokens per tile or twice the keys";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Fp32, Fp32HalfTq, Dot2, Dot2HalfTq, Dot2DoubleTk];

    public string Safe => Fp32;

    public IReadOnlyList<string> ShaderFiles { get; } = ["attn_tile.hlsl", "attn_combine.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 0.2;

    public static AttnTileVariant ToVariant(string candidate) => candidate switch
    {
        Fp32 => AttnTileVariant.Fp32,
        Fp32HalfTq => AttnTileVariant.Fp32HalfTq,
        Dot2 => AttnTileVariant.Dot2,
        Dot2HalfTq => AttnTileVariant.Dot2HalfTq,
        Dot2DoubleTk => AttnTileVariant.Dot2DoubleTk,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public string? Gate(DeviceCaps caps, string candidate) =>
        AttnTileConfig.NeedsDot2(ToVariant(candidate)) && !AttnTileConfig.SupportsDot2(caps)
            ? $"needs shader model 6.4 with native 16-bit ops (has {DeviceCaps.ShaderModelText(caps.ShaderModel)}, 16-bit ops {(caps.Native16BitShaderOps ? "yes" : "no")})"
            : null;

    public string Default(DeviceCaps caps) => AttnTileConfig.SupportsDot2(caps) ? Dot2 : Fp32;

    public string Prior(DeviceCaps caps) => Default(caps);

    /// <summary>The (heads, KV heads, head dim) of the check and the workload.</summary>
    private static readonly (int Heads, int Kv, int Hd)[] CheckShapes = [(8, 2, 128), (8, 4, 64)];

    private static readonly (int Heads, int Kv, int Hd)[] WorkShapes = [(32, 8, 128), (16, 4, 256)];

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate)
    {
        AttnTileVariant v = ToVariant(candidate);
        // The kernels pin the device's wave size as GpuKernels does with its default (prior) wave reduction.
        WaveReduction reduction = WaveReductions.Prior(caps);
        int wave = reduction == WaveReduction.Tree ? 0 : (int)reduction;
        foreach ((int heads, int kv, int hd) in CheckShapes.Concat(WorkShapes))
        {
            AttnTileConfig c = AttnTileConfig.For(hd, heads / kv, v);
            var defines = new Dictionary<string, string>
            {
                ["HD"] = Text(hd),
                ["G"] = Text(heads / kv),
                ["SPARSE"] = "0",
            };
            foreach ((string key, object value) in c.Defines())
            {
                defines[key] = Convert.ToString(value, CultureInfo.InvariantCulture)!;
            }
            if (wave != 0)
            {
                defines["WAVE"] = Text(wave);
            }
            yield return new KernelSpec("attn_tile.hlsl", defines, wave != 0 ? WaveReductions.Profile : c.Profile,
                CompileCost: 2); // 0.4-0.9 s
        }
    }

    private static string Text(int v) => v.ToString(CultureInfo.InvariantCulture);

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { AttnTileVariant = ToVariant(candidate) };

    /// <summary>The candidate's kernels with the tiled kernel on for every shape it covers.</summary>
    private GpuKernels KernelsFor(CalibrationContext context, string candidate) =>
        new(context.Device, context.PathsFor(this, candidate) with { TiledAttention = TiledAttentionMode.On });

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GpuKernels k = KernelsFor(context, candidate);
        var result = new CheckResult(true, 0, null);
        var rng = new Random(61);
        foreach ((int heads, int kv, int hd) in CheckShapes)
        {
            using var c = new AttentionCase(d, 37, 40, heads, kv, hd, rng);
            result = result.And(c.Check(k));
        }
        return result;
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GpuKernels k = KernelsFor(context, candidate);
        // The cases are the same for every candidate: built once per selector (CalibrationContext.Shared).
        AttentionCase[] cases = context.Shared(SelectorId, () => CalibrationBuffers.Keep(owned =>
        {
            var rng = new Random(62);
            return WorkShapes.Select(w => owned.Add(new AttentionCase(d, 256, 3840, w.Heads, w.Kv, w.Hd, rng))).ToArray();
        })).Value;
        double product = 1;
        foreach (AttentionCase c in cases)
        {
            int hd = c.HeadDim;
            double s = AdaptiveTiming.SecondsPerPass((_, _) => AdaptiveTiming.GpuSeconds(d, $"calibration {SelectorId} hd{hd}",
                () => c.Run(k)), 1, 1, 7, AdaptiveTiming.Statistic.Median);
            if (!double.IsFinite(s))
            {
                return double.NaN;
            }
            product *= s;
        }
        return Math.Sqrt(product);
    }

    /// <summary>The (heads, KV heads, head dim) of the workload (shared with <see cref="AttnPrefillSelector"/>).</summary>
    internal static IReadOnlyList<(int Heads, int Kv, int Hd)> WorkloadShapes => WorkShapes;

    /// <summary>Causal attention of n queries at positions [pos0, pos0 + n) over a fp16 cache of pos0 + n rows (also
    /// the check and workload of <see cref="AttnPrefillSelector"/>).</summary>
    internal sealed class AttentionCase : IDisposable
    {
        private readonly GpuDevice _d;
        private readonly int _n, _pos0, _heads, _kv, _hd, _maxSlots;
        private readonly float[] _q, _k, _v;
        private readonly GpuBuffer _qB, _kB, _vB, _oB, _partB;

        public AttentionCase(GpuDevice d, int n, int pos0, int heads, int kv, int hd, Random rng)
        {
            (_d, _n, _pos0, _heads, _kv, _hd) = (d, n, pos0, heads, kv, hd);
            int len = pos0 + n;
            _q = Floats(n * heads * hd, rng);
            // The cache holds fp16: the reference takes the rounded values.
            (_k, ushort[] kHalf) = HalfFloats(len * kv * hd, rng);
            (_v, ushort[] vHalf) = HalfFloats(len * kv * hd, rng);
            _qB = Buffer<float>(d, _q, "calib-attn-q");
            _kB = Buffer<ushort>(d, kHalf, "calib-attn-k");
            _vB = Buffer<ushort>(d, vHalf, "calib-attn-v");
            _oB = d.CreateBuffer((ulong)n * (ulong)heads * (ulong)hd * 4 + 64, GpuBufferKind.Device, "calib-attn-o");
            _maxSlots = n * heads * 64;
            _partB = d.CreateBuffer(GpuKernels.AttentionPartialBytes(_maxSlots, hd), GpuBufferKind.Device, "calib-attn-part");
        }

        public int HeadDim => _hd;

        public int Heads => _heads;

        public int KvHeads => _kv;

        public void Run(GpuKernels k) =>
            k.Attention(_qB, _kB, _vB, _oB, _partB, _maxSlots, _n, _pos0, _heads, _kv, _hd);

        /// <summary>Runs the case on <paramref name="k"/> and compares with the fp64 reference within
        /// <paramref name="tolerance"/> (fp32 accumulation; DirectML's fp16 needs more).</summary>
        public CheckResult Check(GpuKernels k, double tolerance = 1e-4, string kernel = "attn_tile")
        {
            Run(k);
            float[] o = Read(_d, _oB, _n * _heads * _hd);
            int g = _heads / _kv, qDim = _heads * _hd, kvDim = _kv * _hd;
            double scale = 1 / Math.Sqrt(_hd);
            var expect = new double[o.Length];
            var w = new double[_pos0 + _n];
            for (int t = 0; t < _n; t++)
            {
                int keys = _pos0 + t + 1;
                for (int h = 0; h < _heads; h++)
                {
                    int kvh = h / g;
                    double max = double.NegativeInfinity;
                    for (int j = 0; j < keys; j++)
                    {
                        double s = 0;
                        for (int i = 0; i < _hd; i++)
                        {
                            s += (double)_q[t * qDim + h * _hd + i] * _k[j * kvDim + kvh * _hd + i];
                        }
                        w[j] = s * scale;
                        max = Math.Max(max, w[j]);
                    }
                    double sum = 0;
                    for (int j = 0; j < keys; j++)
                    {
                        w[j] = Math.Exp(w[j] - max);
                        sum += w[j];
                    }
                    for (int i = 0; i < _hd; i++)
                    {
                        double acc = 0;
                        for (int j = 0; j < keys; j++)
                        {
                            acc += w[j] * _v[j * kvDim + kvh * _hd + i];
                        }
                        expect[t * qDim + h * _hd + i] = acc / sum;
                    }
                }
            }
            return CheckResult.Within(RelError(o, expect), tolerance, $"{kernel} head dim {_hd} group {g}");
        }

        public void Dispose()
        {
            _d.Flush("calibration");
            _qB.Dispose();
            _kB.Dispose();
            _vB.Dispose();
            _oB.Dispose();
            _partB.Dispose();
        }
    }
}
