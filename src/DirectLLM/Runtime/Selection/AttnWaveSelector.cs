using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>The wave size of the attention kernels (attn_tile.hlsl for prefill batches, attn_group.hlsl for decode and
/// Qwen4's sparse attention): <c>shared</c>, the size <c>wave-reduction</c> chose for hc_pre and lora too (default,
/// prior and safe; unpinned where that is the tree), or a <c>[WaveSize]</c> pin of their own. Attention holds more
/// registers a thread than those two and is bound by arithmetic, not by memory, so its best size may differ
/// (<see cref="WavePins.Gate"/> has the reasons per vendor): 8 and 16 on Intel, where <c>shared</c> leaves the size to
/// the driver, 32 and 64 on AMD RDNA. NVIDIA runs one size: nothing is compiled or timed there. A pin equal to what
/// <c>wave-reduction</c> chose may name the very kernels of <c>shared</c> (32 lanes): checked, but not timed twice
/// (<see cref="Measure"/>).
///
/// attn_group.hlsl has wave intrinsics only in its <c>WAVE=32</c> form, which 32 lanes under a wave32
/// <c>wave-reduction</c> run (the kernel of <c>shared</c>, checked by that selector); every other pin runs the
/// groupshared path. attn_tile.hlsl has none.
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

    public double EstimatedSeconds => 0.15;

    /// <summary>Prefill and decode.</summary>
    public int SettledLoops => 2;

    public IReadOnlyList<string> DependsOn { get; } = [WaveReductionSelector.SelectorId, AttnTileShapeSelector.SelectorId];

    private static int? Wave(string candidate) =>
        candidate == Shared ? null : MatVecWaveSelector.ToLanes(SelectorId, candidate);

    public string? Gate(DeviceCaps caps, string candidate) => Wave(candidate) is not int lanes ? null
        : WavePins.Gate(caps, lanes);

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
            yield return GpuKernels.PinnedSpec("attn_tile.hlsl", tile, pin ?? (int)reduction, config.Profile) with
            {
                CompileCost = 2,
            };
            var group = new Dictionary<string, string>
            {
                ["HD"] = Text(HeadDim), ["G"] = Text(Heads / KvHeads), ["SPARSE"] = "0",
            };
            int intrinsics = WaveReductions.AttentionWave(reduction);
            yield return pin is int lanes && lanes != intrinsics
                ? GpuKernels.PinnedSpec("attn_group.hlsl", group, lanes, pin: "PIN")
                : GpuKernels.PinnedSpec("attn_group.hlsl", group, intrinsics);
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

    /// <summary>Whether a pin of <paramref name="lanes"/> runs the kernels <c>shared</c> runs under
    /// <paramref name="reduction"/>: both kernels pinned to that size. Under wave64 the grouped kernel of <c>shared</c>
    /// is unpinned, so a pin of 64 differs.</summary>
    internal static bool SameAsShared(int lanes, WaveReduction reduction) =>
        lanes == (int)reduction && lanes == WaveReductions.AttentionWave(reduction);

    /// <summary>NaN (not timed) for a pin that is <c>shared</c> under the reduction chosen, and for one the driver
    /// rejected on a kernel the check did not run: the unpinned fallback's time is not the candidate's.</summary>
    public double Measure(CalibrationContext context, string candidate)
    {
        GpuDevice d = context.Device;
        string shape = context.Chosen?.Invoke(AttnTileShapeSelector.SelectorId) ?? new AttnTileShapeSelector().Default(d.Caps);
        WaveReduction reduction = context.Chosen?.Invoke(WaveReductionSelector.SelectorId) is { } chosen
            ? WaveReductionSelector.ToReduction(chosen) : WaveReductions.Prior(d.Caps);
        int? pin = Wave(candidate);
        if (pin is int lanes && SameAsShared(lanes, reduction))
        {
            return double.NaN;
        }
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
        return pin is not null && (tiled.PinRejected || grouped.PinRejected) || !double.IsFinite(p) || !double.IsFinite(t)
            ? double.NaN : Math.Sqrt(p * t);
    }
}
