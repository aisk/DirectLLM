using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>The tile shapes of the tiled prefill attention kernel (attn_tile.hlsl, <see cref="AttnTileShape"/>):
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

    /// <summary>One per shape.</summary>
    public int SettledLoops => WorkShapes.Length;

    public static AttnTileShape ToShape(string candidate) => candidate switch
    {
        Fp32 => AttnTileShape.Fp32,
        Fp32HalfTq => AttnTileShape.Fp32HalfTq,
        Dot2 => AttnTileShape.Dot2,
        Dot2HalfTq => AttnTileShape.Dot2HalfTq,
        Dot2DoubleTk => AttnTileShape.Dot2DoubleTk,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public string? Gate(DeviceCaps caps, string candidate) =>
        AttnTileConfig.NeedsDot2(ToShape(candidate)) && !AttnTileConfig.SupportsDot2(caps)
            ? $"needs shader model 6.4 with native 16-bit ops (has {DeviceCaps.ShaderModelText(caps.ShaderModel)}, 16-bit ops {(caps.Native16BitShaderOps ? "yes" : "no")})"
            : null;

    public string Default(DeviceCaps caps) => AttnTileConfig.SupportsDot2(caps) ? Dot2 : Fp32;

    public string Prior(DeviceCaps caps) => Default(caps);

    /// <summary>The (heads, KV heads, head dim) of the check and the workload.</summary>
    private static readonly (int Heads, int Kv, int Hd)[] CheckShapes = [(8, 2, 128), (8, 4, 64)];

    internal static readonly (int Heads, int Kv, int Hd)[] WorkShapes = [(32, 8, 128), (16, 4, 256)];

    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate)
    {
        AttnTileShape v = ToShape(candidate);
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
        paths with { AttnTileShape = ToShape(candidate) };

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
            result = result.And(c.Check(k, context.CachedReference($"{SelectorId}/check/{hd}", c.Expected), 1e-4,
                $"attn_tile head dim {hd} group {c.Group}"));
        }
        return result;
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        GpuKernels k = KernelsFor(context, candidate);
        // The cases are the same for every candidate: built once per selector (CalibrationContext.Shared).
        AttentionCase[] cases = context.Shared(SelectorId, () => Workload(d)).Value;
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

    /// <summary>The timed workload (also <see cref="AttnPrefillSelector"/>'s): Qwen3-8B's and Qwen3.5-9B's attention,
    /// 256 queries after 3840 keys.</summary>
    internal static Kept<AttentionCase[]> Workload(GpuDevice d) => CalibrationBuffers.Keep(owned =>
    {
        var rng = new Random(62);
        return WorkShapes.Select(w => owned.Add(new AttentionCase(d, 256, 3840, w.Heads, w.Kv, w.Hd, rng))).ToArray();
    });
}
