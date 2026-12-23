using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>The wave size of the attention kernels (attn_tile.hlsl for prefill batches, attn_group.hlsl for decode and
/// Qwen4's sparse attention): <c>shared</c>, the size <c>wave-reduction</c> chose for hc_pre and lora too (default,
/// prior and safe; unpinned where that is the tree), or a <c>[WaveSize]</c> pin of their own. Attention holds more
/// registers a thread than those two and is bound by arithmetic, not by memory, so its best size may differ
/// (<see cref="WavePins.Gate"/> has the reasons per vendor): 8 and 16 on Intel, where <c>shared</c> leaves the size to
/// the driver, and on AMD RDNA the size <c>wave-reduction</c> does not pin by default (64, for RDNA3 and 4). NVIDIA runs
/// one size: nothing is compiled or timed there. A pin other than 32 runs attn_group.hlsl's groupshared path, so no
/// pin here relies on wave intrinsics.
///
/// Check: 37 queries after 40 positions of 8 heads over 2 KV heads of 128, tiled and grouped, against causal softmax in
/// fp64, over the tree reductions (the wave intrinsics of <c>shared</c> are <c>wave-reduction</c>'s to check, and a
/// device that fails them must not lose its safe candidate here). Workload: Qwen3-8B's attention, 256 queries after
/// 1792 keys on the tile shape chosen and a decode token over 4096 keys on the grouped kernel, timed apart; the result
/// is the geometric mean of the two.</summary>
internal sealed class AttnWaveSelector : IKernelSelector
{
    public const string SelectorId = "attn-wave";

    public const string Shared = "shared";

    public string Id => SelectorId;

    public string Description =>
        "wave size of the attention kernels (attn_tile.hlsl, attn_group.hlsl): shared (wave-reduction's) or pinned to 8, 16, 32 or 64 lanes ([WaveSize])";

    public string Version => "1";

    public IReadOnlyList<string> Candidates { get; } = [Shared, .. WavePins.Sizes.Select(w => $"wave{w}")];

    public string Safe => Shared;

    public IReadOnlyList<string> ShaderFiles { get; } = ["attn_tile.hlsl", "attn_group.hlsl", "attn_combine.hlsl"];

    public double Margin => 1.05;

    public double EstimatedSeconds => 0.1;

    private static int? Wave(string candidate) =>
        candidate == Shared ? null : MatVecWaveSelector.ToLanes(SelectorId, candidate);

    public string? Gate(DeviceCaps caps, string candidate) => Wave(candidate) is not int lanes ? null
        : WavePins.Gate(caps, lanes) ??
          (lanes == (int)WaveReductions.Prior(caps) ? $"{Shared} already pins {lanes} lanes here" : null);

    public string? ForceGate(DeviceCaps caps, string candidate) =>
        Wave(candidate) is int lanes ? WavePins.Unsupported(caps, lanes) : null;

    public string Default(DeviceCaps caps) => Shared;

    public string Prior(DeviceCaps caps) => Shared;

    public KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate) =>
        paths with { AttentionWave = Wave(candidate) };

    private const int Heads = 32, KvHeads = 8, HeadDim = 128;

    /// <summary>The tiled and grouped kernels at head dim 128, group 4, for the check (tree) and the workload (the
    /// prior reduction); a tile shape or reduction the calibration chose otherwise compiles at its first use.</summary>
    public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate)
    {
        AttnTileConfig config = AttnTileConfig.For(HeadDim, Heads / KvHeads,
            AttnTileShapeSelector.ToShape(new AttnTileShapeSelector().Default(caps)));
        int? pin = Wave(candidate);
        foreach (WaveReduction reduction in new[] { WaveReduction.Tree, WaveReductions.Prior(caps) }.Distinct())
        {
            var tile = new Dictionary<string, string> { ["HD"] = Text(HeadDim), ["G"] = Text(Heads / KvHeads) };
            foreach ((string key, object value) in config.Defines())
            {
                tile[key] = Convert.ToString(value, CultureInfo.InvariantCulture)!;
            }
            int wave = pin ?? (int)reduction;
            if (wave != 0)
            {
                tile["WAVE"] = Text(wave);
            }
            yield return new KernelSpec("attn_tile.hlsl", tile, wave != 0 ? WaveReductions.Profile : config.Profile,
                CompileCost: 2);
            var group = new Dictionary<string, string>
            {
                ["HD"] = Text(HeadDim), ["G"] = Text(Heads / KvHeads), ["SPARSE"] = "0",
            };
            int intrinsics = WaveReductions.AttentionWave(reduction);
            if (pin is int lanes && lanes != intrinsics)
            {
                group["PIN"] = Text(lanes);
            }
            else if (intrinsics != 0)
            {
                group["WAVE"] = Text(intrinsics);
            }
            yield return new KernelSpec("attn_group.hlsl", group, group.Count > 3 ? WaveReductions.Profile : "cs_6_0");
        }
    }

    private static string Text(int v) => v.ToString(CultureInfo.InvariantCulture);

    /// <summary>The candidate's kernels: the tiled one for every batch, or the grouped one.</summary>
    private GpuKernels KernelsFor(CalibrationContext context, string candidate, WaveReduction reduction, string tileShape,
        bool tiled) =>
        new(context.Device, context.PathsFor(this, candidate) with
        {
            WaveReduction = reduction,
            AttnTileShape = AttnTileShapeSelector.ToShape(tileShape),
            TiledAttention = tiled ? TiledAttentionMode.On : TiledAttentionMode.Off,
        });

    public CheckResult Check(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        string shape = new AttnTileShapeSelector().Default(d.Caps);
        GpuKernels tiled = KernelsFor(context, candidate, WaveReduction.Tree, shape, tiled: true);
        GpuKernels grouped = KernelsFor(context, candidate, WaveReduction.Tree, shape, tiled: false);
        using var c = new AttentionCase(d, 37, 40, 8, 2, HeadDim, new Random(73));
        double[] expected = context.CachedReference($"{SelectorId}/check", c.Expected);
        CheckResult r = c.Check(tiled, expected, 1e-4, "attn_tile").And(c.Check(grouped, expected, 1e-4, "attn_group"));
        return tiled.PinRejected || grouped.PinRejected
            ? new CheckResult(false, double.NaN, $"the driver rejected the [WaveSize] kernels of {candidate}")
            : r;
    }

    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        string shape = context.Chosen?.Invoke(AttnTileShapeSelector.SelectorId) ?? new AttnTileShapeSelector().Default(d.Caps);
        WaveReduction reduction = context.Chosen?.Invoke(WaveReductionSelector.SelectorId) is { } chosen
            ? WaveReductionSelector.ToReduction(chosen) : WaveReductions.Prior(d.Caps);
        GpuKernels tiled = KernelsFor(context, candidate, reduction, shape, tiled: true);
        GpuKernels grouped = KernelsFor(context, candidate, reduction, shape, tiled: false);
        // The cases are the same for every candidate: built once per selector (CalibrationContext.Shared).
        (AttentionCase prefill, AttentionCase decode) = context.Shared(SelectorId, () => CalibrationBuffers.Keep(owned =>
        {
            var rng = new Random(74);
            return (owned.Add(new AttentionCase(d, 256, 1792, Heads, KvHeads, HeadDim, rng)),
                owned.Add(new AttentionCase(d, 1, 4095, Heads, KvHeads, HeadDim, rng) { RequireGrouped = true }));
        })).Value;
        double p = AdaptiveTiming.SecondsPerPass((_, _) => AdaptiveTiming.GpuSeconds(d, $"calibration {SelectorId} prefill",
            () => prefill.Run(tiled)), 1, 1, 7, AdaptiveTiming.Statistic.Median);
        double t = AdaptiveTiming.SecondsPerPass((first, count) => AdaptiveTiming.GpuSeconds(d,
            $"calibration {SelectorId} decode", () =>
            {
                for (int u = first; u < first + count; u++)
                {
                    decode.Run(grouped);
                }
            }), 8, 1.0 / 8, 7, AdaptiveTiming.Statistic.Median);
        return double.IsFinite(p) && double.IsFinite(t) ? Math.Sqrt(p * t) : double.NaN;
    }
}
