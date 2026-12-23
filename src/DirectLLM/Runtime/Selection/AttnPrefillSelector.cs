using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>The path of prefill attention (docs/decisions.md, "DirectML prefill attention"): the own kernels
/// (<c>own</c>: the tiled kernel above <see cref="PrefillAttention.TiledMinRows"/> rows and
/// <see cref="PrefillAttention.TiledMinKeys"/> keys, the grouped or per-head kernel below; the safe candidate, the
/// default and the prior everywhere), or DirectML MultiheadAttention (<c>dml</c>: batches of at least
/// <see cref="DmlAttention.MinQueries"/> rows over the adapter's <c>dml-attention-min-keys</c>, where the plan can
/// reserve its VRAM; gate: DirectML feature level 6.3). On the RX 6800 DirectML runs 2.4-3.5x slower than the tiled
/// kernel; a GPU whose matrix units DirectML's metacommands use may reverse that, which is what this selector
/// measures. DirectML must beat the own kernels by <see cref="Margin"/> (1.3x, the decisions.md rule for DirectML
/// paths) with an error at the fp16 level (2e-3).
///
/// Check: 128 queries after 128 cached positions of 8 heads over 2 KV heads at head dim 128 (G 4) and 64 (G 2), as a
/// load runs them (DirectML from the first key for the dml candidate), against causal softmax attention in fp64 over
/// the fp16 K/V. Workload: the one of <c>attn-tile-shape</c> (Qwen3-8B's and Qwen3.5-9B's attention, 256 queries after
/// 3840 keys), the own candidate on the tile shapes the calibration chose there; the geometric mean of the two shapes.
/// The DirectML graphs compile in an untimed first pass.</summary>
internal sealed class AttnPrefillSelector : IKernelSelector
{
    public const string SelectorId = "attn-prefill";

    public const string Own = "own", Dml = "dml";

    public string Id => SelectorId;

    public string Description =>
        "prefill attention: the own kernels (tiled for long batches, grouped or per-head below), or DirectML MultiheadAttention (dml) for batches over dml-attention-min-keys keys";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Own, Dml];

    public string Safe => Own;

    public IReadOnlyList<string> ShaderFiles { get; } =
        ["attn_tile.hlsl", "attn_group.hlsl", "attn.hlsl", "attn_combine.hlsl", "attn_mask.hlsl"];

    /// <summary>decisions.md: a DirectML path only at 1.3x over the own kernels.</summary>
    public double Margin => 1.3;

    /// <summary>Per candidate: two DirectML graphs compile (about half a second on the RX 6800) before the timed
    /// passes.</summary>
    public double EstimatedSeconds => 0.8;

    /// <summary>One per shape of <see cref="AttnTileShapeSelector"/>'s workload.</summary>
    public int SettledLoops => AttnTileShapeSelector.WorkShapes.Length;

    public IReadOnlyList<string> DependsOn { get; } = [AttnTileShapeSelector.SelectorId, AttnWaveSelector.SelectorId];

    /// <summary>DirectML more than 2x slower than the own kernels is not timed again for the same kernels, so
    /// <c>dllm calibrate</c> skips its graph compiles there. The RX 6800 times it at 0.69x (4.4 ms against 3.0 ms),
    /// above the cut, so a fresh calibration times it there again.</summary>
    public double SkipBelowRatio => 0.5;

    /// <summary>MultiheadAttention1 needs DirectML feature level 6.3.</summary>
    private const int MinMajor = 6, MinMinor = 3;

    public string? Gate(DeviceCaps caps, string candidate)
    {
        if (candidate == Own)
        {
            return null;
        }
        if (caps.DirectMLFeatureLevel is not { } level)
        {
            return "the device has no DirectML device (DirectML.dll missing, or the load turned DirectML off)";
        }
        string[] parts = level.Split('.');
        bool ok = parts.Length == 2 && int.TryParse(parts[0], CultureInfo.InvariantCulture, out int a) &&
                  int.TryParse(parts[1], CultureInfo.InvariantCulture, out int b) &&
                  (a > MinMajor || a == MinMajor && b >= MinMinor);
        return ok ? null : $"DirectML attention needs DirectML feature level {MinMajor}.{MinMinor}; the device has {level}";
    }

    public string Default(DeviceCaps caps) => Own;

    /// <summary>Own everywhere until a measurement (or a hardware report's <see cref="AdapterDefaults"/> row) says
    /// otherwise: on the RX 6800 the tiled kernel beats DirectML at every measured shape.</summary>
    public string Prior(DeviceCaps caps) => Own;

    public static PrefillAttentionPath ToPath(string candidate) => candidate switch
    {
        Own => PrefillAttentionPath.Own,
        Dml => PrefillAttentionPath.Dml,
        _ => throw new ArgumentException($"{SelectorId} has no candidate '{candidate}'"),
    };

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { PrefillAttention = ToPath(candidate) };

    /// <summary>The own candidate's tiled kernels are attn-tile-shape's (the shader cache has them after that
    /// selector); DirectML compiles its graphs and the mask kernel on first use.</summary>
    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate) => [];

    /// <summary>(heads, KV heads, head dim) of the check.</summary>
    private static readonly (int Heads, int Kv, int Hd)[] CheckShapes = [(8, 2, 128), (8, 4, 64)];

    private const int CheckRows = 128, CheckPos0 = 128;

    /// <summary>The paths of <paramref name="candidate"/> as a load runs them: the tiled kernel on auto with the tile
    /// shapes and wave size the calibration chose, DirectML (where chosen) from <paramref name="minKeys"/> keys.</summary>
    private KernelPaths PathsFor(CalibrationContext context, string candidate, int minKeys)
    {
        GpuDevice d = context.Device;
        var tile = new AttnTileShapeSelector();
        string shape = context.Chosen?.Invoke(AttnTileShapeSelector.SelectorId) ?? tile.Default(d.Caps);
        var wave = new AttnWaveSelector();
        string pin = context.Chosen?.Invoke(AttnWaveSelector.SelectorId) ?? wave.Default(d.Caps);
        return wave.Apply(tile.Apply(context.PathsFor(this, candidate), d.Caps, shape), d.Caps, pin) with
        {
            TiledAttention = TiledAttentionMode.Auto,
            DmlAttentionMinKeys = minKeys,
        };
    }

    /// <summary>Kernels on a candidate's paths for one attention shape, with a <see cref="DmlAttention"/> for it on
    /// the DirectML path (disposed with the setup, after the device finished the work).</summary>
    private sealed class Setup : IDisposable
    {
        public readonly GpuKernels Kernels;
        private readonly DmlAttention? _dml;

        public Setup(GpuDevice d, KernelPaths paths, int heads, int kv, int hd)
        {
            _dml = paths.PrefillAttention == PrefillAttentionPath.Dml
                ? new DmlAttention(d, heads, kv, hd, new DmlAttentionOptions
                {
                    MinKeys = paths.DmlAttentionMinKeys, BindingSets = 4, MaxShapes = 4,
                })
                : null;
            Kernels = new GpuKernels(d, paths) { DmlAttention = _dml };
        }

        /// <summary>Why the last attention call did not run the candidate's path, or null.</summary>
        public string? Missed(KernelPaths paths) =>
            paths.PrefillAttention == PrefillAttentionPath.Dml && !Kernels.LastAttentionUsedDml
                ? "the attention did not run through DirectML" + (_dml?.DisabledReason is { } why ? $" ({why})" : "")
                : null;

        public void Dispose()
        {
            Kernels.Device.Flush("calibration");
            _dml?.Dispose();
        }
    }

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        KernelPaths paths = PathsFor(context, candidate, minKeys: 1);
        bool dml = paths.PrefillAttention == PrefillAttentionPath.Dml;
        var result = new CheckResult(true, 0, null);
        var rng = new Random(63);
        foreach ((int heads, int kv, int hd) in CheckShapes)
        {
            using var c = new AttentionCase(d, CheckRows, CheckPos0, heads, kv, hd, rng);
            using var setup = new Setup(d, paths, heads, kv, hd);
            CheckResult r = c.Check(setup.Kernels, context.CachedReference($"{SelectorId}/check/{hd}", c.Expected),
                dml ? 2e-3 : 1e-4, $"{(dml ? "DirectML attention" : "own attention")} head dim {hd} group {c.Group}");
            if (setup.Missed(paths) is { } missed)
            {
                return new CheckResult(false, double.NaN, missed);
            }
            result = result.And(r);
        }
        return result;
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        KernelPaths paths = PathsFor(context, candidate, minKeys: 1);
        // The cases are the same for every candidate: built once per selector (CalibrationContext.Shared), as
        // attn-tile-shape's workload.
        AttentionCase[] cases = context.Shared(SelectorId, () => AttnTileShapeSelector.Workload(d)).Value;
        double product = 1;
        foreach (AttentionCase c in cases)
        {
            int hd = c.HeadDim;
            using var setup = new Setup(d, paths, c.Heads, c.KvHeads, hd);
            // Untimed: DirectML compiles and initializes its graphs on the first pass.
            c.Run(setup.Kernels);
            d.Flush("calibration");
            double s = AdaptiveTiming.SecondsPerPass((_, _) => AdaptiveTiming.GpuSeconds(d,
                $"calibration {SelectorId} hd{hd}", () => c.Run(setup.Kernels)), 1, 1, 7, AdaptiveTiming.Statistic.Median);
            if (!double.IsFinite(s) || setup.Missed(paths) is not null)
            {
                return double.NaN;
            }
            product *= s;
        }
        return Math.Sqrt(product);
    }
}
