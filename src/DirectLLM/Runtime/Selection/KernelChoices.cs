using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>Where a selector's choice came from, in the order <see cref="KernelChoices.Resolve"/> tries them.</summary>
internal enum ChoiceSource
{
    /// <summary>The debug key <c>kernel=&lt;selector&gt;:&lt;candidate&gt;</c>.</summary>
    Forced,

    /// <summary>The debug key <c>kernel=default</c>: the built-in choice.</summary>
    Defaults,

    /// <summary>The device runs one candidate (the others are gated, rejected or blacklisted).</summary>
    OnlyCandidate,

    /// <summary>The calibration's timed comparison on this adapter and driver.</summary>
    Measured,

    /// <summary>The adapter's row in <see cref="AdapterDefaults"/> (from a hardware report).</summary>
    AdapterRow,

    /// <summary>The hardware class's prior (<see cref="IKernelSelector.Prior"/>).</summary>
    Prior,

    /// <summary>The selector's default (<see cref="IKernelSelector.Default"/>), when the prior is excluded.</summary>
    Default,

    /// <summary>The safe candidate, when everything above is excluded.</summary>
    Safe,
}

/// <summary>One selector's resolved choice.</summary>
internal sealed record KernelChoice(string Selector, string Candidate, ChoiceSource Source, string Detail)
{
    /// <summary>Bounds of <see cref="SpeedOverSafe"/> (a ratio outside them is a disturbed measurement).</summary>
    public const double MinSpeedOverSafe = 0.5, MaxSpeedOverSafe = 4;

    /// <summary>How much faster the choice ran than the selector's safe candidate (the safe one's seconds over the
    /// choice's) in the calibration, when both were timed under the current source stamp, within
    /// [<see cref="MinSpeedOverSafe"/>, <see cref="MaxSpeedOverSafe"/>]; else null.</summary>
    public double? SpeedOverSafe { get; init; }

    /// <summary>Seconds of the selector's timed workload the candidate saves against the safe one (negative: it is
    /// slower), from the calibration under the current source stamp, for a forced candidate too; 0 when either was not
    /// timed.</summary>
    public double SavedSeconds { get; init; }

    /// <summary>"measured 1.23x over tree", "prior, not measured yet", "forced", "only candidate".</summary>
    public string SourceText => Detail.Length == 0 ? SourceName : $"{SourceName}, {Detail}";

    private string SourceName => Source switch
    {
        ChoiceSource.Forced => "forced",
        ChoiceSource.Defaults => "kernel=default",
        ChoiceSource.OnlyCandidate => "only candidate",
        ChoiceSource.Measured => "measured",
        ChoiceSource.AdapterRow => "adapter row",
        ChoiceSource.Prior => "prior",
        ChoiceSource.Default => "default",
        _ => "safe fallback",
    };
}

/// <summary>The kernel choices of one load: a choice per selector, resolved once per plan, typed as
/// <see cref="Paths"/> (each selector's <see cref="IKernelSelector.Apply"/> over <see cref="KernelPaths.Defaults"/>),
/// completed by <see cref="ToPaths"/> into what <see cref="ModelBuilder"/> hands to <see cref="GpuKernels"/>, and
/// printed by <c>dllm plan</c>.</summary>
internal sealed record KernelChoices
{
    /// <summary>No GPU, or nothing resolved: every kernel keeps its built-in choice.</summary>
    public static KernelChoices None { get; } = new();

    public IReadOnlyList<KernelChoice> Choices { get; init; } = [];

    /// <summary>The choices as kernel paths for the device they were resolved for, before the load's debug keys and
    /// cost model (<see cref="ToPaths"/>). The planner reads the DirectML GEMM paths and the int8 classes here.</summary>
    public KernelPaths Paths { get; init; } = KernelPaths.Defaults(new DeviceCaps());

    /// <summary>Why the GPU must not be used (a safe kernel gave a wrong result, or kept failing to run), or null.
    /// Only while the failing selector's source stamp is the one that failed.</summary>
    public string? Unusable { get; init; }

    /// <summary>The unusable verdict, when a <c>kernel=</c> debug key overrides it (the load goes on with a warning).</summary>
    public string? Warning { get; init; }

    /// <summary>The chosen candidate of <paramref name="selector"/>, or null when it was not resolved.</summary>
    public string? Candidate(string selector) => Choices.FirstOrDefault(c => c.Selector == selector)?.Candidate;

    /// <summary>The kernel paths a load on <paramref name="device"/> runs: <see cref="Paths"/>, the DirectML GEMM paths
    /// only where the device has DirectML, and the load-wide settings: the debug keys <c>dml-gemm-outputs</c>,
    /// <c>attn-tile</c>, <c>kv-sim</c>, <c>gpu-compute-units</c> (else the adapter's) and <c>gpu-attention-budget</c>
    /// (else <see cref="SubmissionLimits.AttentionPairs"/> of <paramref name="cost"/>).</summary>
    public KernelPaths ToPaths(GpuDevice device, DebugOptions debug, CostModel cost) => Paths with
    {
        DenseGemm = device.HasDml ? Paths.DenseGemm : DmlGemmPath.Own,
        Q4Gemm = device.HasDml ? Paths.Q4Gemm : DmlGemmPath.Own,
        DmlGemmOutputs = debug.DmlGemmOutputs,
        TiledAttention = debug.TiledAttention,
        ComputeUnits = debug.GpuComputeUnits ?? device.Defaults.ComputeUnits,
        AttentionWorkBudget = debug.GpuAttentionBudget ?? SubmissionLimits.AttentionPairs(cost, device.Caps.Software),
        KvSimulation = debug.KvSimulation,
    };

    /// <summary>The factor on the cost model's GEMM rate (<see cref="CostModel.GpuGemmFlops"/>, timed on the fp32
    /// kernel) for the K-quant prefill GEMMs (the bulk of a Q4_K_M model) of this load. The planner's prefill fit
    /// (<see cref="PrefillConstants.GemmScale"/>) was made on the RX 6800 running int8, so int8 is 1 and fp32
    /// 1 / <see cref="Rx6800Int8Speedup"/>, times <see cref="Wave16Speedup"/> on that path. The measured speed-up (<see cref="KernelChoice.SpeedOverSafe"/>) is not
    /// used yet: until hardware reports show how it relates to prefill elsewhere, a plan must not change between a
    /// load before and one after the calibration.</summary>
    public double GemmPathScale => Paths.Int8Classes.HasFlag(Int8GemmClass.KQuant) ? 1
        : (Paths.Fp32GemmTiles == Fp32GemmTilePath.Wave16 ? Wave16Speedup : 1) / Rx6800Int8Speedup;

    /// <summary>The Q4_K rate of <see cref="Fp32GemmTilePath.Wave16"/> over the tiles <see cref="CostModel.GpuGemmFlops"/> is
    /// timed on: 1.56 on a UHD Graphics 630 (GpuBench gemmwave, 256 and 512 rows), the one device measured.</summary>
    public const double Wave16Speedup = 1.5;

    /// <summary>What the decode readback of this load saves per layer against <see cref="DecodeReadbackSelector.Copies"/>,
    /// the selector's safe candidate and what the decode estimate was fitted to
    /// (<see cref="CostModel.ReadbackSavedSeconds"/>).</summary>
    public double ReadbackSavedSeconds =>
        Choices.FirstOrDefault(c => c.Selector == DecodeReadbackSelector.SelectorId)?.SavedSeconds ?? 0;

    /// <summary>The gemm-q4k workload's int8 speed-up over fp32 on the RX 6800, which the planner's prefill fit holds.
    /// Estimated from the prefill rates (Qwen3-8B 1082 tok/s int8 against 691 fp32, attention included) until a
    /// <c>dllm calibrate --full</c> on the RX 6800 measures it.</summary>
    public const double Rx6800Int8Speedup = 1.6;

    /// <summary>The choices for <paramref name="caps"/>, per selector, in this order: the debug key
    /// (<see cref="DebugOptions.Kernels"/>, then <see cref="DebugOptions.KernelDefaults"/>), the cached measurement
    /// (<paramref name="cache"/>, when its source stamp is current), the adapter's <see cref="AdapterDefaults"/> row,
    /// the class prior, the selector's default, the safe candidate. A candidate the device cannot run (gated), that
    /// failed its check (rejected, current stamp), whose unfinished check threw or crashed (current stamp) or that
    /// kept crashing (blacklisted, any stamp) is skipped at every step
    /// but the first; forcing one the device cannot run throws <see cref="ArgumentException"/> naming the feature.</summary>
    public static KernelChoices Resolve(DeviceCaps caps, string adapterName, string adapterId, DebugOptions debug,
        KernelFile? cache, Func<IKernelSelector, string> stamp, IReadOnlyList<IKernelSelector>? selectors = null,
        IReadOnlyList<AdapterRow>? rows = null)
    {
        var choices = new List<KernelChoice>();
        KernelPaths paths = KernelPaths.Defaults(caps);
        foreach (IKernelSelector s in selectors ?? KernelSelectors.All)
        {
            KernelChoice choice = ResolveOne(s, caps, adapterName, adapterId, debug, cache, stamp(s), rows);
            choices.Add(choice);
            paths = s.Apply(paths, caps, choice.Candidate);
        }
        string? unusable = cache?.Unusable is { } why && cache.UnusableSelector is { } failed &&
            (selectors ?? KernelSelectors.All).FirstOrDefault(s => s.Id == failed) is { } bad &&
            cache.UnusableStamp == stamp(bad)
            ? why : null;
        return debug.Kernels.Count > 0 && unusable is not null
            ? new KernelChoices { Choices = choices, Paths = paths, Warning = unusable }
            : new KernelChoices { Choices = choices, Paths = paths, Unusable = unusable };
    }

    private static KernelChoice ResolveOne(IKernelSelector s, DeviceCaps caps, string adapterName, string adapterId,
        DebugOptions debug, KernelFile? cache, string stamp, IReadOnlyList<AdapterRow>? rows)
    {
        SelectorRecord? rec = cache?.Selector(s.Id);
        bool current = rec is not null && rec.Stamp == stamp;
        double Saved(string c) => current && rec!.Candidate(s.Safe)?.Seconds is double safe &&
            rec.Candidate(c)?.Seconds is double t && double.IsFinite(safe - t) ? safe - t : 0;
        if (debug.Kernels.LastOrDefault(k => k.Selector == s.Id) is { } forced)
        {
            if (s.ForceGate(caps, forced.Candidate) is { } reason)
            {
                throw new ArgumentException($"debug key kernel={s.Id}:{forced.Candidate}: {reason}");
            }
            return new KernelChoice(s.Id, forced.Candidate, ChoiceSource.Forced, "") { SavedSeconds = Saved(forced.Candidate) };
        }
        string def = s.Default(caps);
        if (debug.KernelDefaults)
        {
            return new KernelChoice(s.Id, def, ChoiceSource.Defaults, "");
        }
        // Not yet checked and its last check threw or crashed: not used until a calibration passes it.
        bool Excluded(string c) =>
            rec?.Candidate(c) is { } r && (r.Status == CandidateStatus.Blacklisted ||
                current && (r.Status == CandidateStatus.Rejected ||
                    r.Status == CandidateStatus.Pending && (r.Failures > 0 || r.Crashes > 0)));
        List<string> available = s.Candidates.Where(c => s.Gate(caps, c) is null && !Excluded(c)).ToList();
        if (available.Count == 0)
        {
            return new KernelChoice(s.Id, s.Safe, ChoiceSource.Safe, "every candidate excluded");
        }
        if (available.Count == 1)
        {
            return new KernelChoice(s.Id, available[0], ChoiceSource.OnlyCandidate, "");
        }
        if (current && rec!.State == SelectorState.Measured && rec.Chosen is { } chosen && available.Contains(chosen))
        {
            return new KernelChoice(s.Id, chosen, ChoiceSource.Measured, MeasuredDetail(rec, chosen))
            {
                SpeedOverSafe = rec.Candidate(s.Safe)?.Seconds is double safe && rec.Candidate(chosen)?.Seconds is double t &&
                                t > 0 ? Math.Clamp(safe / t, KernelChoice.MinSpeedOverSafe, KernelChoice.MaxSpeedOverSafe) : null,
                SavedSeconds = Saved(chosen),
            };
        }
        string pending = !current ? "not measured yet"
            : rec!.State == SelectorState.Checked ? "checked, not timed yet" : "not measured yet";
        if (AdapterDefaults.KernelFor(s.Id, adapterName, adapterId, rows) is { } row && available.Contains(row))
        {
            return new KernelChoice(s.Id, row, ChoiceSource.AdapterRow, pending);
        }
        string prior = s.Prior(caps);
        if (available.Contains(prior))
        {
            return new KernelChoice(s.Id, prior, ChoiceSource.Prior, pending);
        }
        if (available.Contains(def))
        {
            return new KernelChoice(s.Id, def, ChoiceSource.Default, $"{prior} excluded");
        }
        return new KernelChoice(s.Id, available.Contains(s.Safe) ? s.Safe : available[0], ChoiceSource.Safe,
            $"{prior} and {def} excluded");
    }

    private static string MeasuredDetail(SelectorRecord rec, string chosen)
    {
        if (rec.Prior is not { } prior || prior == chosen)
        {
            return $"the prior, kept over {Others(rec, chosen)}";
        }
        double ratio = rec.Candidate(chosen)?.Ratio ?? double.NaN;
        return string.Create(CultureInfo.InvariantCulture, $"{ratio:F2}x over {prior}");
    }

    private static string Others(SelectorRecord rec, string chosen)
    {
        string[] others = rec.Candidates
            .Where(c => c.Name != chosen && c.Status is CandidateStatus.Measured)
            .Select(c => string.Create(CultureInfo.InvariantCulture, $"{c.Name} at {c.Ratio ?? double.NaN:F2}x"))
            .ToArray();
        return others.Length == 0 ? "no other timed candidate" : string.Join(", ", others);
    }

    /// <summary>The "Kernel paths" lines of <c>dllm plan</c>: one per selector.</summary>
    public IEnumerable<string> Lines()
    {
        if (Unusable is { } why)
        {
            yield return $"  GPU unusable: {why}";
        }
        if (Warning is { } warning)
        {
            yield return $"  GPU unusable, overridden by kernel=: {warning}";
        }
        foreach (KernelChoice c in Choices)
        {
            yield return $"  {c.Selector,-16} {c.Candidate,-10} {c.SourceText}";
        }
    }
}
