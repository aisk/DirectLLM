using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>Where a selector's choice came from, in the order <see cref="KernelTuning.Resolve"/> tries them.</summary>
internal enum ChoiceSource
{
    /// <summary>The debug key <c>kernel=&lt;selector&gt;:&lt;candidate&gt;</c>.</summary>
    Forced,

    /// <summary>The debug key <c>kernel=default</c>: the choice made before selection existed.</summary>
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

/// <summary>The kernel paths of one load: a choice per selector, resolved once per plan and handed by
/// <see cref="ModelBuilder"/> to <see cref="GpuKernels"/> (as <see cref="TuningOptions"/> and the
/// <see cref="AdapterDefaults"/> values travel), and printed by <c>dllm plan</c>.</summary>
internal sealed record KernelTuning
{
    /// <summary>No GPU, or nothing resolved: every kernel keeps its built-in choice.</summary>
    public static KernelTuning None { get; } = new();

    public IReadOnlyList<KernelChoice> Choices { get; init; } = [];

    /// <summary>Why the GPU must not be used (a safe kernel gave a wrong result, or kept failing to run), or null.
    /// Only while the failing selector's source stamp is the one that failed.</summary>
    public string? Unusable { get; init; }

    /// <summary>The unusable verdict, when a <c>kernel=</c> debug key overrides it (the load goes on with a warning).</summary>
    public string? Warning { get; init; }

    /// <summary>The chosen candidate of <paramref name="selector"/>, or null when it was not resolved.</summary>
    public string? Candidate(string selector) => Choices.FirstOrDefault(c => c.Selector == selector)?.Candidate;

    /// <summary>The wave reduction of hc_pre, lora and attn_group, or null (the kernels' own default).</summary>
    public WaveReduction? WaveReduction =>
        Candidate(WaveReductionSelector.SelectorId) is { } c ? WaveReductionSelector.ToReduction(c) : null;

    /// <summary>The choices for <paramref name="caps"/>, per selector, in this order: the debug key
    /// (<see cref="TuningOptions.Kernels"/>, then <see cref="TuningOptions.KernelDefaults"/>), the cached measurement
    /// (<paramref name="cache"/>, when its source stamp is current), the adapter's <see cref="AdapterDefaults"/> row,
    /// the class prior, the selector's default, the safe candidate. A candidate the device cannot run (gated), that
    /// failed its check (rejected, current stamp), whose unfinished check threw or crashed (current stamp) or that
    /// kept crashing (blacklisted, any stamp) is skipped at every step
    /// but the first; forcing one the device cannot run throws <see cref="ArgumentException"/> naming the feature.</summary>
    public static KernelTuning Resolve(DeviceCaps caps, string adapterName, string adapterId, TuningOptions tuning,
        GpuCalibration? cache, Func<IKernelSelector, string> stamp, IReadOnlyList<IKernelSelector>? selectors = null,
        IReadOnlyList<AdapterRow>? rows = null)
    {
        var choices = new List<KernelChoice>();
        foreach (IKernelSelector s in selectors ?? KernelSelectors.All)
        {
            choices.Add(ResolveOne(s, caps, adapterName, adapterId, tuning, cache, stamp(s), rows));
        }
        string? unusable = cache?.Unusable is { } why && cache.UnusableSelector is { } failed &&
            (selectors ?? KernelSelectors.All).FirstOrDefault(s => s.Id == failed) is { } bad &&
            cache.UnusableStamp == stamp(bad)
            ? why : null;
        return tuning.Kernels.Count > 0 && unusable is not null
            ? new KernelTuning { Choices = choices, Warning = unusable }
            : new KernelTuning { Choices = choices, Unusable = unusable };
    }

    private static KernelChoice ResolveOne(IKernelSelector s, DeviceCaps caps, string adapterName, string adapterId,
        TuningOptions tuning, GpuCalibration? cache, string stamp, IReadOnlyList<AdapterRow>? rows)
    {
        if (tuning.Kernels.LastOrDefault(k => k.Selector == s.Id) is { } forced)
        {
            if (s.Gate(caps, forced.Candidate) is { } reason)
            {
                throw new ArgumentException($"debug key kernel={s.Id}:{forced.Candidate}: {reason}");
            }
            return new KernelChoice(s.Id, forced.Candidate, ChoiceSource.Forced, "");
        }
        string def = s.Default(caps);
        if (tuning.KernelDefaults)
        {
            return new KernelChoice(s.Id, def, ChoiceSource.Defaults, "");
        }
        SelectorRecord? rec = cache?.Selector(s.Id);
        bool current = rec is not null && rec.Stamp == stamp;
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
            return new KernelChoice(s.Id, chosen, ChoiceSource.Measured, MeasuredDetail(rec, chosen));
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
