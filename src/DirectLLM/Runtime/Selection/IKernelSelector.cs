using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>The result of a candidate's known-answer check: whether it reproduced the CPU reference, its relative
/// error, and why it failed.</summary>
internal readonly record struct CheckResult(bool Passed, double Error, string? Reason)
{
    /// <summary>Passed when <paramref name="error"/> is finite and at most <paramref name="tolerance"/>.</summary>
    public static CheckResult Within(double error, double tolerance, string what) =>
        double.IsFinite(error) && error <= tolerance
            ? new CheckResult(true, error, null)
            : new CheckResult(false, error, $"wrong result: {what} relative error {error:E2} (tolerance {tolerance:E0})");

    /// <summary>The worse of two checks (the first failure wins).</summary>
    public CheckResult And(CheckResult other) =>
        !Passed ? this : !other.Passed ? other : new CheckResult(true, Math.Max(Error, other.Error), null);
}

/// <summary>What a selector's check and measurement run on: the device of the calibration. Selectors make their own
/// <see cref="GpuKernels"/> over <see cref="PathsFor"/>: the candidate applied as a load applies it.</summary>
internal sealed class CalibrationContext(GpuDevice? device, CancellationToken cancellation = default)
{
    /// <summary>The device; null only in tests whose selectors run nothing on a GPU.</summary>
    public GpuDevice Device => device ?? throw new InvalidOperationException("this calibration has no device");

    public GpuDevice? DeviceOrNull => device;

    public CancellationToken Cancellation { get; } = cancellation;

    /// <summary>The compute units the GEMM tiles assume when the debug key gpu-compute-units sets them (so a
    /// measurement times the tiles a load runs); null: the adapter's (<see cref="AdapterDefaults.ComputeUnitsOf"/>).</summary>
    public int? ComputeUnits { get; init; }

    /// <summary>The kernel paths <paramref name="candidate"/> of <paramref name="selector"/> runs in a check or a
    /// measurement: <see cref="KernelPaths.Defaults"/> for the device with the GEMM tiles' compute units
    /// (<see cref="ComputeUnits"/>, else the adapter's), then the selector's <see cref="IKernelSelector.Apply"/>, the
    /// same a load's <see cref="KernelChoices.Resolve"/> uses.</summary>
    public KernelPaths PathsFor(IKernelSelector selector, string candidate) =>
        selector.Apply(BasePaths, Device.Caps, candidate);

    /// <summary><see cref="KernelPaths.Defaults"/> for the device with the compute units a load would use.</summary>
    public KernelPaths BasePaths => KernelPaths.Defaults(Device.Caps) with
    {
        ComputeUnits = ComputeUnits ?? Int8GemmSelector.ComputeUnits(Device.Caps),
    };

    /// <summary>The choice the calibration has made so far for a selector id (null: none yet, or outside a
    /// calibration run): a selector timed later sets up its baseline as a load would run it.</summary>
    public Func<string, string?>? Chosen { get; set; }

    private readonly Dictionary<string, IDisposable> _shared = new(StringComparer.Ordinal);

    private readonly Dictionary<string, object> _references = new(StringComparer.Ordinal);

    /// <summary>The CPU reference of <paramref name="key"/>, computed by <paramref name="compute"/> at the first call and
    /// kept for the context (one calibration run, so one source stamp per selector): a check's data comes from fixed
    /// seeds and is the same for each candidate, so its fp64 reference is computed once per selector instead of once
    /// per candidate (the prior's and the safe candidate's checks run in every calibration, the others' in a full
    /// one). The key names the selector and everything the check data depends on. A few hundred KiB in all.</summary>
    public T CachedReference<T>(string key, Func<T> compute) where T : notnull
    {
        lock (_references)
        {
            if (_references.TryGetValue(key, out object? kept))
            {
                return (T)kept;
            }
        }
        T made = compute();
        lock (_references)
        {
            _references.TryAdd(key, made);
        }
        return made;
    }

    /// <summary>The object of <paramref name="key"/>, made by <paramref name="create"/> at the first call and kept until
    /// <see cref="ReleaseShared"/>: a selector's timed workload (weights, activations, their CPU-side generation and
    /// upload), which is the same for each of its candidates. The calibration times the prior and the safe candidate
    /// twice, so a workload built per measurement was built 4-7 times per selector: 130-243 MiB of weights generated
    /// and uploaded per GEMM measurement, 4 Mi fp16 conversions per attention one.</summary>
    public T Shared<T>(string key, Func<T> create) where T : class, IDisposable
    {
        if (_shared.TryGetValue(key, out IDisposable? kept))
        {
            return (T)kept;
        }
        T made = create();
        _shared[key] = made;
        return made;
    }

    /// <summary>Disposes what <see cref="Shared"/> kept, after the device finished the work using it (the calibration
    /// calls it when a selector's comparison ends, so one selector's workload is in memory at a time).</summary>
    public void ReleaseShared()
    {
        if (_shared.Count == 0)
        {
            return;
        }
        try
        {
            if (DeviceOrNull is { IsLost: false } d)
            {
                d.Flush("calibration");
            }
        }
        finally
        {
            foreach (IDisposable kept in _shared.Values)
            {
                kept.Dispose();
            }
            _shared.Clear();
        }
    }
}

/// <summary>A named hardware-dependent decision between kernel candidates or paths (docs/design.md, "Kernel paths"): a
/// default candidate (the built-in choice), other candidates, a feature gate per candidate, a
/// known-answer check against a CPU reference, and a timed workload. The calibration checks and times the candidates
/// a device runs and stores the winner; <see cref="KernelChoices.Resolve"/> turns that into the choice a load uses.
///
/// A candidate is chosen on a device only after it reproduced the reference there, and a candidate other than the
/// prior only when it is faster by its margin (<see cref="MarginFor"/>). A bad guess therefore costs nothing but calibration time.</summary>
internal interface IKernelSelector
{
    /// <summary>"wave-reduction": the name of the debug key <c>kernel=&lt;id&gt;:&lt;candidate&gt;</c> and of the cache entry.</summary>
    string Id { get; }

    /// <summary>One line for <c>dllm dev keys</c> and <c>dllm calibrate</c>.</summary>
    string Description { get; }

    /// <summary>Raised when the check, the workload or a candidate's meaning changes (part of the source stamp).</summary>
    string Version { get; }

    /// <summary>Every candidate, gated or not, in display order.</summary>
    IReadOnlyList<string> Candidates { get; }

    /// <summary>The candidate that assumes nothing about the hardware (the safe set). Checked first: when it fails,
    /// the GPU is reported unusable.</summary>
    string Safe { get; }

    /// <summary>The shader files the candidates compile: their sources are part of the source stamp, so editing a
    /// kernel measures this selector again.</summary>
    IReadOnlyList<string> ShaderFiles { get; }

    /// <summary>How much faster than the prior another candidate must be to be chosen (1.05 = 5%).</summary>
    double Margin { get; }

    /// <summary><see cref="Margin"/> for one candidate: higher where the workload is known to favor it, lower only where
    /// repeated calibrations agree well within it.</summary>
    double MarginFor(string candidate) => Margin;

    /// <summary>Seconds one candidate's check and measurement take on a discrete card, with its share of making and
    /// uploading the workload the candidates share (the stage budget scales it by the device's measured slowness), without the
    /// settling of its timed loops, which the budget adds (<see cref="SettledLoops"/>).</summary>
    double EstimatedSeconds { get; }

    /// <summary>Loops of one measurement that settle the device first (<see cref="AdaptiveTiming.SecondsPerPass"/>; not
    /// <see cref="AdaptiveTiming.SecondsPerRep"/>).</summary>
    int SettledLoops => 1;

    /// <summary>A candidate the last measurement under the same source stamp timed at less than this ratio to the
    /// prior (0.5: the prior was more than twice as fast) is not timed again by a fresh calibration of the same
    /// kernels: its earlier time stands. 0 (the default) times every candidate every time.</summary>
    double SkipBelowRatio => 0;

    /// <summary>The selectors (earlier in <see cref="KernelSelectors.All"/>) whose choice the measurement runs on
    /// (<see cref="CalibrationContext.Chosen"/>): when one of them chooses differently, this one is measured again.</summary>
    IReadOnlyList<string> DependsOn => [];

    /// <summary>Why the candidates need no timing on the choices made so far (<see cref="CalibrationContext.Chosen"/> of
    /// <see cref="DependsOn"/>: a path none of them runs on); null when they do. The prior then stands until one of
    /// those choices changes.</summary>
    string? NothingToTime(CalibrationContext context) => null;

    /// <summary>Why <paramref name="caps"/> cannot run <paramref name="candidate"/>, naming the feature; null when it can.</summary>
    string? Gate(DeviceCaps caps, string candidate);

    /// <summary>Why <paramref name="caps"/> cannot run <paramref name="candidate"/> when the debug key
    /// <c>kernel=</c> forces it; null when it can. <see cref="Gate"/> unless a selector keeps a candidate from automatic
    /// choice on hardware that can still run it (a test forcing it on WARP).</summary>
    string? ForceGate(DeviceCaps caps, string candidate) => Gate(caps, candidate);

    /// <summary>The built-in choice, without measurements or adapter rows (<c>kernel=default</c>): the best one known in
    /// general, not an older one kept for its output. Always runnable on <paramref name="caps"/>.</summary>
    string Default(DeviceCaps caps);

    /// <summary>The candidate used on this hardware class until a measurement says otherwise, runnable on
    /// <paramref name="caps"/>.</summary>
    string Prior(DeviceCaps caps);

    /// <summary><paramref name="paths"/> with <paramref name="candidate"/> chosen: the one place a candidate becomes
    /// kernel state, used by <see cref="KernelChoices.Resolve"/> for a load and by the selector's own check and
    /// measurement (<see cref="CalibrationContext.PathsFor"/>).</summary>
    KernelPaths Apply(KernelPaths paths, DeviceCaps caps, string candidate);

    /// <summary>The kernels <paramref name="candidate"/>'s check and measurement compile (compiled ahead on several
    /// threads, <see cref="ShaderCompiler.Precompile"/>).</summary>
    IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate);

    /// <summary>Runs the candidate on small shapes and compares with a CPU reference (fp64 accumulation).</summary>
    CheckResult Check(CalibrationContext context, string candidate);

    /// <summary>Seconds of the candidate's fixed workload (<see cref="AdaptiveTiming"/>: the median of passes).</summary>
    double Measure(CalibrationContext context, string candidate);
}
