using System.Diagnostics;
using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>The kernel-path calibration of one adapter (docs/design.md, "Kernel paths"), after the cost model:
/// <list type="number">
/// <item>Stage 1 (blocking): every selector's safe candidate, then its prior, runs its known-answer check. A safe
/// candidate with a wrong result marks the GPU unusable (loads go to the CPU with the reason); a prior with a wrong
/// result is rejected and the safe candidate is used.</item>
/// <item>Stage 2 (bounded by a wall-clock budget unless <see cref="CalibrationMode.Full"/>): per selector, every
/// other runnable candidate is checked, then every passing one is timed, the prior once before and once after the
/// others; another candidate replaces the prior only when faster than both of its runs by the selector's margin. A
/// selector whose estimate does not fit what is left of the budget stays pending and continues at the next load; the
/// first selector of a load always runs, so a selector larger than the whole budget still gets measured.</item>
/// </list>
/// A run holds the file's cross-process lock (<see cref="KernelStore.Lock"/>); another process that wants it skips
/// calibrating and loads with the cached or prior choices. Before each candidate's check or measurement the file
/// records it in <see cref="KernelFile.Trying"/> with this process's id (the crash guard): a process that dies
/// there counts a crash of the candidate at the next start, and <see cref="MaxCrashes"/> in a row blacklist it. A
/// normal end (Ctrl+C, process exit, cancellation) clears the marker. A candidate that throws is retried at later
/// loads, up to <see cref="MaxFailures"/> times; one during which the device is removed is blacklisted at once and
/// the calibration stops.</summary>
internal static class KernelCalibration
{
    /// <summary>Default budget of stage 2 per load, seconds.</summary>
    public const double DefaultBudgetSeconds = 10;

    /// <summary>Calibrations in a row that ended inside a candidate before it is blacklisted.</summary>
    public const int MaxCrashes = 2;

    /// <summary>Runs of a candidate that threw before it is rejected.</summary>
    public const int MaxFailures = 3;

    /// <summary>What a run does.</summary>
    internal sealed record Request
    {
        public CalibrationMode Mode { get; init; } = CalibrationMode.Auto;

        public double BudgetSeconds { get; init; } = DefaultBudgetSeconds;

        /// <summary>Only this selector (<c>dllm calibrate --selector</c>).</summary>
        public string? Selector { get; init; }

        /// <summary>Measure again what the file already holds (<c>dllm calibrate</c>): blacklisted candidates get one
        /// more try (a crash there blacklists them again), rejected ones are checked again.</summary>
        public bool Fresh { get; init; }

        /// <summary>How much slower than the RX 6800 the device measured (its matvec bandwidth against the fitted
        /// default), which scales the selectors' time estimates.</summary>
        public double Slowness { get; init; } = 1;

        /// <summary>How long to wait for another process's calibration of the adapter (zero: do not wait).</summary>
        public TimeSpan LockWait { get; init; }
    }

    /// <summary>Another process is calibrating the adapter (<see cref="KernelStore.Lock"/>).</summary>
    internal sealed class BusyException(string message) : Exception(message);

    /// <summary>Raised when the device is removed during a candidate (the candidate is blacklisted first).</summary>
    internal sealed class DeviceLostException(string message, Exception inner) : Exception(message, inner);

    /// <summary>The options of a device that calibrates kernel paths: with DirectML (optional, so a machine without it
    /// still calibrates the rest), so the DirectML GEMM candidates are checked and timed on the adapter.</summary>
    public static GpuDeviceOptions DeviceOptions(int adapterIndex = -1, string? shaderCacheDirectory = null) => new()
    {
        AdapterIndex = adapterIndex,
        ShaderCacheDirectory = shaderCacheDirectory,
        EnableDirectML = true,
        DirectMLOptional = true,
        DmlDescriptorCapacity = DmlGemm.DescriptorCapacity,
    };

    /// <summary>The device's slowness for <see cref="Request.Slowness"/> from its cost model.</summary>
    public static double SlownessOf(CostModel? cost) =>
        cost is { Calibrated: true, VramBandwidth: > 0 } ? Math.Max(1, CostModel.Default.VramBandwidth / cost.VramBandwidth) : 1;

    /// <summary>Whether a run with <paramref name="mode"/> has something to do for <paramref name="cached"/>: a
    /// missing file, a selector missing or of another source stamp, a crash-guard marker, or (unless quick) a
    /// selector not timed yet or timed on a choice that changed since (<see cref="IKernelSelector.DependsOn"/>).</summary>
    public static bool NeedsWork(KernelFile? cached, CalibrationMode mode, Func<IKernelSelector, string> stamp,
        IReadOnlyList<IKernelSelector>? selectors = null)
    {
        if (mode == CalibrationMode.Off)
        {
            return false;
        }
        if (cached is null || cached.Trying is not null)
        {
            return true;
        }
        selectors ??= KernelSelectors.All;
        if (selectors.Any(s => cached.Selector(s.Id) is not { } rec || rec.Stamp != stamp(s)))
        {
            return true;
        }
        if (cached.Unusable is not null)
        {
            return false; // nothing changed since the safe set failed
        }
        foreach (IKernelSelector s in selectors)
        {
            SelectorState state = cached.Selector(s.Id)!.State;
            if (state == SelectorState.Pending || (mode != CalibrationMode.Quick &&
                    (state != SelectorState.Measured || InputsChanged(s, cached))))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>The choices in <paramref name="file"/> that <paramref name="s"/> is timed on, as
    /// <see cref="SelectorRecord.Inputs"/> stores them; null when it depends on no other selector.</summary>
    private static string? InputsOf(IKernelSelector s, KernelFile file) => s.DependsOn.Count == 0 ? null
        : string.Join(", ", s.DependsOn.Select(id => $"{id}:{file.Selector(id)?.Chosen ?? "-"}"));

    /// <summary>Whether <paramref name="s"/> was timed on choices other than the file's current ones.</summary>
    private static bool InputsChanged(IKernelSelector s, KernelFile file) =>
        file.Selector(s.Id) is { State: SelectorState.Measured, Inputs: { } used } && used != InputsOf(s, file);

    /// <summary>Runs the stages <paramref name="request"/> asks for on <paramref name="context"/>'s device, continuing
    /// the file of <paramref name="key"/> in <paramref name="directory"/>, and saves it. <paramref name="caps"/>: the
    /// device's (also for tests without a device). Throws <see cref="BusyException"/> when another process is
    /// calibrating the adapter, <see cref="OperationCanceledException"/> when the context's token is cancelled (the
    /// results so far are kept).</summary>
    public static KernelFile Run(CalibrationContext context, DeviceCaps caps, string key, Request request,
        string? directory, Action<string> log, Func<IKernelSelector, string> stamp,
        IReadOnlyList<IKernelSelector>? selectors = null)
    {
        selectors ??= KernelSelectors.All;
        IKernelSelector[] chosen = selectors.Where(s => request.Selector is null || s.Id == request.Selector).ToArray();
        if (request.Selector is not null && chosen.Length == 0)
        {
            throw new ArgumentException($"no kernel selector '{request.Selector}' ({KernelSelectors.Listing(selectors)})");
        }
        using IDisposable held = KernelStore.Lock(key, directory, request.LockWait)
            ?? throw new BusyException("another process is calibrating this adapter");
        KernelFile file = KernelStore.Load(key, directory, log) ?? new KernelFile { Key = key };
        // The driver's metacommands go in the report (dllm calibrate, dllm dev env): listed here, not at every device
        // creation.
        file.Caps = context.DeviceOrNull is { } dev && caps.MetaCommands is null
            ? caps with { MetaCommands = string.Join(", ", dev.MetaCommands()) }
            : caps;
        // Selectors timed later compare against the choices made so far (the own GEMMs on the int8 classes chosen).
        context.Chosen = id => file.Selector(id)?.Chosen;
        var runner = new Runner(context, caps, file, directory, log);
        foreach (IKernelSelector s in chosen)
        {
            runner.Prepare(s, stamp(s), request.Fresh);
        }
        if (file.Unusable is not null &&
            (file.UnusableSelector is not { } failed || selectors.FirstOrDefault(s => s.Id == failed) is not { } bad ||
             file.Selector(failed)?.Stamp != file.UnusableStamp || stamp(bad) != file.UnusableStamp || runner.Reset))
        {
            (file.Unusable, file.UnusableSelector, file.UnusableStamp) = (null, null, null);
        }
        if (request.Mode == CalibrationMode.Off || file.Unusable is not null)
        {
            KernelStore.Save(file, directory);
            return file;
        }
        // A normal end of the process (Ctrl+C, closing the app) must not count as a crash of the running candidate.
        // The handlers run on another thread than the calibration: the marker changes under the file's lock, which
        // KernelStore.Save takes to serialize it.
        void ClearMarker()
        {
            lock (file)
            {
                if (file.Trying is null)
                {
                    return;
                }
                file.Trying = null;
            }
            try
            {
                KernelStore.Save(file, directory);
            }
            catch (InvalidOperationException)
            {
                // The calibration thread added a record while this one serialized: the marker stays, which costs
                // one retry of the candidate at the next load.
            }
        }
        void OnExit(object? sender, EventArgs e) => ClearMarker();
        void OnCancel(object? sender, ConsoleCancelEventArgs e) => ClearMarker();
        AppDomain.CurrentDomain.ProcessExit += OnExit;
        Console.CancelKeyPress += OnCancel;
        try
        {
            // Only the selectors with work left: a load that continues one pending selector compiles its kernels, not
            // every candidate's (with a cold shader cache, all 55 take 3-10 s).
            context.DeviceOrNull?.Compiler.Precompile(KernelsToCompile(caps, chosen, file, stamp),
                ct: context.Cancellation);
            // Stage 1: the safe set first, then the priors.
            foreach (IKernelSelector s in chosen)
            {
                if (!runner.CheckSafe(s, stamp(s)))
                {
                    return file;
                }
            }
            foreach (IKernelSelector s in chosen)
            {
                runner.CheckPrior(s);
            }
            if (request.Mode == CalibrationMode.Quick)
            {
                return file;
            }
            // Stage 2: timed comparisons within the budget.
            var clock = Stopwatch.StartNew();
            bool first = true;
            foreach (IKernelSelector s in chosen)
            {
                try
                {
                    first &= !runner.Compare(s, request, clock, first);
                }
                finally
                {
                    context.ReleaseShared();
                }
            }
            return file;
        }
        finally
        {
            context.ReleaseShared();
            AppDomain.CurrentDomain.ProcessExit -= OnExit;
            Console.CancelKeyPress -= OnCancel;
            lock (file)
            {
                file.Trying = null;
            }
            KernelStore.Save(file, directory);
        }
    }

    /// <summary>Seconds of comparing <paramref name="candidates"/> of a selector: their checks and passes, slower on a
    /// slow device, and the settling of the loops that do, which is bounded by time and not work. The prior, and the safe
    /// candidate when it is another, are timed twice.</summary>
    internal static double EstimateSeconds(IKernelSelector s, int candidates, string prior, double slowness)
    {
        int measurements = candidates + (s.Safe == prior ? 1 : 2);
        return s.EstimatedSeconds * candidates * slowness +
               measurements * s.SettledLoops * AdaptiveTiming.SettleEstimateSeconds;
    }

    /// <summary>The kernels a run compiles ahead (<see cref="ShaderCompiler.Precompile"/>): every runnable candidate
    /// (not gated, rejected or blacklisted in <paramref name="file"/>) of the selectors with work left, those whose
    /// record in <paramref name="file"/> is missing, of another stamp, not measured yet or timed on choices that
    /// changed since.</summary>
    internal static IEnumerable<KernelSpec> KernelsToCompile(DeviceCaps caps, IEnumerable<IKernelSelector> selectors,
        KernelFile? file, Func<IKernelSelector, string> stamp) =>
        selectors
            .Where(s => file?.Selector(s.Id) is not { State: SelectorState.Measured } rec || rec.Stamp != stamp(s) ||
                InputsChanged(s, file))
            .SelectMany(s => s.Candidates
                .Where(c => s.Gate(caps, c) is null && file?.Selector(s.Id)?.Excludes(c) != true)
                .SelectMany(c => s.Kernels(caps, c)));

    /// <summary>Starts compiling, on pool threads, the kernels a <see cref="Run"/> of <paramref name="request"/> on
    /// <paramref name="device"/> will compile, so the compiles overlap the cost model's GPU measurements (which are
    /// timed on the GPU, unlike its CPU and upload measurements, which must run first on an idle CPU). The run's own
    /// precompile then finds them in the cache or waits for the entry being compiled. Wait for the task before
    /// disposing the device; it does not throw (a failed compile is reported where the kernel is used).
    /// <paramref name="first"/> (the cost model's own GEMMs, which it waits for next) compile before the rest.</summary>
    public static Task PrecompileAsync(GpuDevice device, string key, string? directory, Request request,
        Func<IKernelSelector, string> stamp, IReadOnlyList<IKernelSelector>? selectors = null,
        IEnumerable<KernelSpec>? first = null, CancellationToken cancellation = default)
    {
        selectors ??= KernelSelectors.All;
        KernelFile? file = request.Fresh ? null : KernelStore.Read(key, directory);
        if (request.Mode == CalibrationMode.Off || file?.Unusable is not null && !request.Fresh)
        {
            return Task.CompletedTask;
        }
        KernelSpec[] kernels = (first ?? []).Select(k => k with { CompileCost = k.CompileCost + 1000 })
            .Concat(KernelsToCompile(device.Caps,
                selectors.Where(s => request.Selector is null || s.Id == request.Selector), file, stamp)).ToArray();
        return kernels.Length == 0 ? Task.CompletedTask : Task.Run(() =>
        {
            try
            {
                device.Compiler.Precompile(kernels, ct: cancellation);
            }
            catch (Exception)
            {
                // Cancelled, or a failure the compile at first use reports properly: waiting for this task must not
                // replace the caller's result or exception.
            }
        });
    }

    /// <summary>The known-answer check of every candidate of every selector the device runs, without reading or
    /// writing the cache (<c>dllm dev kernels</c>): (selector, candidate, result or gate reason).</summary>
    public static IEnumerable<(IKernelSelector Selector, string Candidate, CheckResult? Result, string? Gated)> CheckAll(
        CalibrationContext context, DeviceCaps caps, IReadOnlyList<IKernelSelector>? selectors = null)
    {
        foreach (IKernelSelector s in selectors ?? KernelSelectors.All)
        {
            foreach (string c in s.Candidates)
            {
                if (s.Gate(caps, c) is { } reason)
                {
                    yield return (s, c, null, reason);
                    continue;
                }
                CheckResult r;
                try
                {
                    r = s.Check(context, c);
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    r = new CheckResult(false, double.NaN, $"threw: {e.Message}");
                }
                yield return (s, c, r, null);
            }
        }
    }

    /// <summary>"1.05", or "1.015-1.05" when the candidates' margins differ.</summary>
    private static string MarginText(IKernelSelector s)
    {
        double low = s.Candidates.Min(c => s.MarginFor(c)), high = s.Candidates.Max(c => s.MarginFor(c));
        return low == high ? string.Create(CultureInfo.InvariantCulture, $"{low:0.00#}")
            : string.Create(CultureInfo.InvariantCulture, $"{low:0.00#}-{high:0.00#}");
    }

    /// <summary>The candidate table of <c>dllm calibrate</c>: per selector its state and choice, then one row per
    /// candidate (status, time, speed relative to the prior, check error, reason).</summary>
    public static IEnumerable<string> Table(KernelFile file, IReadOnlyList<IKernelSelector>? selectors = null)
    {
        if (file.Unusable is { } why)
        {
            yield return $"GPU unusable: {why}";
        }
        foreach (IKernelSelector s in selectors ?? KernelSelectors.All)
        {
            if (file.Selector(s.Id) is not { } rec)
            {
                yield return $"{s.Id}: not calibrated";
                continue;
            }
            string state = rec.State switch
            {
                SelectorState.Measured => "measured",
                SelectorState.Checked => "checked, timing pending",
                _ => "pending",
            };
            yield return $"{s.Id}: {rec.Chosen ?? "-"} ({state}; prior {rec.Prior ?? "-"}, margin {MarginText(s)}x)";
            yield return $"  {"candidate",-10} {"status",-12} {"time",10} {"vs prior",9} {"check",9}  note";
            foreach (string c in s.Candidates)
            {
                CandidateRecord r = rec.Candidate(c) ?? new CandidateRecord { Name = c };
                string time = r.Seconds is double t ? string.Create(CultureInfo.InvariantCulture, $"{t * 1e6:F1} us") : "-";
                string ratio = r.Ratio is double x ? string.Create(CultureInfo.InvariantCulture, $"{x:F2}x") : "-";
                string error = r.Error is double e ? string.Create(CultureInfo.InvariantCulture, $"{e:E1}") : "-";
                yield return $"  {c,-10} {r.Status.ToString().ToLowerInvariant(),-12} {time,10} {ratio,9} {error,9}  {r.Reason}";
            }
            foreach ((string id, double with, double without, double speedup) in DmlGemmSelector.MetaCommandAB(file))
            {
                if (id == s.Id)
                {
                    yield return string.Create(CultureInfo.InvariantCulture,
                        $"  metacommands: {with * 1e6:F1} us with, {without * 1e6:F1} us without ({speedup:F2}x; {file.Caps?.MetaCommandCount ?? 0} offered by the driver)");
                }
            }
        }
    }

    private sealed class Runner(CalibrationContext context, DeviceCaps caps, KernelFile file, string? directory,
        Action<string> log)
    {
        /// <summary>A selector was (re)initialized, so an earlier unusable verdict no longer stands.</summary>
        public bool Reset { get; private set; }

        private SelectorRecord Rec(IKernelSelector s) => file.Selectors[s.Id];

        /// <summary>Starts a selector's record again when it is missing, stale or <paramref name="fresh"/>, and marks
        /// the candidates the device cannot run. Blacklists stay, except that a fresh run (<c>dllm calibrate</c>) of
        /// the same stamp gives them one more try.</summary>
        public void Prepare(IKernelSelector s, string stamp, bool fresh)
        {
            SelectorRecord? old = file.Selector(s.Id);
            if (old is not null && old.Stamp == stamp && !fresh)
            {
                return;
            }
            if (old is not null && old.Stamp != stamp && old.Stamp.Length > 0)
            {
                log($"Kernel paths: {s.Id}: its kernels, candidates or prior changed; measuring it again");
            }
            var rec = new SelectorRecord { Stamp = stamp, State = SelectorState.Pending };
            foreach (string c in s.Candidates)
            {
                CandidateRecord r = rec.Get(c);
                if (s.Gate(caps, c) is { } reason)
                {
                    (r.Status, r.Reason) = (CandidateStatus.Gated, reason);
                }
                else if (old?.Candidate(c) is { Status: CandidateStatus.Blacklisted } b)
                {
                    if (fresh)
                    {
                        // One more try: a crash there blacklists it again at the next start.
                        (r.Crashes, r.Reason) = (MaxCrashes - 1, "blacklisted before; tried once more");
                    }
                    else
                    {
                        (r.Status, r.Reason, r.MeasuredUtc, r.Crashes) = (b.Status, b.Reason, b.MeasuredUtc, b.Crashes);
                    }
                }
                else if (old?.Candidate(c) is { } o)
                {
                    (r.Crashes, r.Failures) = (o.Crashes, fresh ? 0 : o.Failures);
                    if (old.Stamp == stamp && o is { Status: CandidateStatus.Measured, Ratio: double ratio } &&
                        ratio < s.SkipBelowRatio && c != s.Safe && c != (old.Prior ?? KernelSelectors.PriorOf(s, caps)))
                    {
                        // Far slower than the prior last time, with the same kernels: its time stands.
                        (r.Status, r.Seconds, r.Ratio, r.Error, r.MeasuredUtc) =
                            (CandidateStatus.Measured, o.Seconds, ratio, o.Error, o.MeasuredUtc);
                        r.Reason = string.Create(CultureInfo.InvariantCulture,
                            $"not timed again: {ratio:F2}x of the prior with the same kernels");
                    }
                }
            }
            file.Selectors[s.Id] = rec;
            Reset = true;
        }

        /// <summary>Runs <paramref name="what"/> for a candidate under the crash guard. False when it threw: a
        /// failure is counted (retried at later loads; rejected after <see cref="MaxFailures"/>). Throws
        /// <see cref="DeviceLostException"/> when the device was removed (the candidate is blacklisted).</summary>
        private bool Guarded(IKernelSelector s, string c, string what, Action run)
        {
            context.Cancellation.ThrowIfCancellationRequested();
            CandidateRecord r = Rec(s).Get(c);
            TryingMarker marker = TryingMarker.ForThisProcess(s.Id, c);
            lock (file)
            {
                file.Trying = marker;
            }
            KernelStore.Save(file, directory);
            try
            {
                run();
                r.Crashes = 0;
                return true;
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                r.Crashes = 0;
                r.MeasuredUtc = DateTime.UtcNow;
                if (context.DeviceOrNull?.IsLost == true)
                {
                    lock (file)
                    {
                        (r.Status, r.Reason) = (CandidateStatus.Blacklisted, $"the device was removed during its {what}: {e.Message}");
                        file.Trying = null;
                    }
                    KernelStore.Save(file, directory);
                    throw new DeviceLostException($"kernel calibration: {s.Id}:{c} removed the device ({e.Message})", e);
                }
                r.Failures++;
                string message = e.Message.Split('\n')[0].Trim();
                if (r.Failures >= MaxFailures)
                {
                    (r.Status, r.Reason) = (CandidateStatus.Rejected, $"its {what} threw {r.Failures} times: {message}");
                }
                else
                {
                    r.Reason = $"its {what} threw ({message}); tried again at a later load";
                }
                log($"Kernel paths: {s.Id}:{c}: {what} threw ({message})");
                return false;
            }
            finally
            {
                lock (file)
                {
                    file.Trying = null;
                }
            }
        }

        /// <summary>The known-answer check of <paramref name="c"/>, recorded. True when it passed.</summary>
        private bool Check(IKernelSelector s, string c)
        {
            CandidateRecord r = Rec(s).Get(c);
            if (r.Status is CandidateStatus.Checked or CandidateStatus.Measured or CandidateStatus.Chosen)
            {
                return true;
            }
            if (r.Status is CandidateStatus.Rejected or CandidateStatus.Blacklisted or CandidateStatus.Gated)
            {
                return false;
            }
            CheckResult result = default;
            if (!Guarded(s, c, "check", () => result = s.Check(context, c)))
            {
                return false;
            }
            (r.Error, r.MeasuredUtc) = (double.IsFinite(result.Error) ? result.Error : null, DateTime.UtcNow);
            if (!result.Passed)
            {
                (r.Status, r.Reason) = (CandidateStatus.Rejected, result.Reason);
                log($"Kernel paths: {s.Id}:{c} rejected ({result.Reason})");
                return false;
            }
            (r.Status, r.Reason) = (CandidateStatus.Checked, null);
            return true;
        }

        /// <summary>Stage 1, the safe set: false (and the GPU marked unusable) when the safe candidate gave a wrong
        /// result, or was rejected or blacklisted for throwing or crashing again and again. A safe candidate that
        /// threw or crashed once leaves the selector pending for the next load.</summary>
        public bool CheckSafe(IKernelSelector s, string stamp)
        {
            SelectorRecord rec = Rec(s);
            if (rec.State != SelectorState.Pending || Check(s, s.Safe))
            {
                return true;
            }
            CandidateRecord safe = rec.Get(s.Safe);
            if (safe.Status is not (CandidateStatus.Rejected or CandidateStatus.Blacklisted))
            {
                return true; // threw: retried at the next load (CheckPrior skips the selector until then)
            }
            string why = safe.Status == CandidateStatus.Blacklisted || safe.Failures >= MaxFailures
                ? $"{s.Id}:{s.Safe} does not run on this device ({safe.Reason})"
                : $"{s.Id}:{s.Safe} computes wrong results on this device ({safe.Reason})";
            (file.Unusable, file.UnusableSelector, file.UnusableStamp) = (why, s.Id, stamp);
            log($"warning: {why}; loads use the CPU");
            return false;
        }

        /// <summary>Stage 1, the prior: checked and made the choice (the safe candidate when it fails).</summary>
        public void CheckPrior(IKernelSelector s)
        {
            SelectorRecord rec = Rec(s);
            if (rec.State != SelectorState.Pending || rec.Get(s.Safe).Status != CandidateStatus.Checked)
            {
                return;
            }
            string prior = KernelSelectors.PriorOf(s, caps);
            bool ok = s.Gate(caps, prior) is null && !rec.Excludes(prior) && Check(s, prior);
            if (!ok && rec.Get(prior).Status is not (CandidateStatus.Rejected or CandidateStatus.Blacklisted or
                    CandidateStatus.Gated))
            {
                return; // the prior threw: stage 1 of this selector is retried at the next load
            }
            rec.Prior = ok ? prior : s.Safe;
            rec.Chosen = rec.Prior;
            rec.State = SelectorState.Checked;
            rec.MeasuredUtc = DateTime.UtcNow;
            KernelStore.Save(file, directory);
        }

        /// <summary>Back to stage 1's result for a selector timed on choices that changed since: the prior, checked,
        /// with the other candidates to check and time again on the new ones.</summary>
        private void Restart(IKernelSelector s, SelectorRecord rec)
        {
            log($"Kernel paths: {s.Id}: timed on {rec.Inputs}, now {InputsOf(s, file)}; measuring it again");
            string prior = rec.Prior is { } p && !rec.Excludes(p) ? p : s.Safe;
            foreach (CandidateRecord r in rec.Candidates.Where(r => r.Status is CandidateStatus.Chosen or
                         CandidateStatus.Measured or CandidateStatus.Checked))
            {
                r.Status = r.Name == prior || r.Name == s.Safe ? CandidateStatus.Checked : CandidateStatus.Pending;
                (r.Seconds, r.Ratio, r.Reason) = (null, null, null);
            }
            (rec.Prior, rec.Chosen, rec.State, rec.Inputs) = (prior, prior, SelectorState.Checked, null);
        }

        /// <summary>Stage 2 for one selector: check and time the other candidates when the estimate fits what is left
        /// of the budget, or when <paramref name="first"/> (nothing ran yet in this load). Returns whether it ran.</summary>
        public bool Compare(IKernelSelector s, Request request, Stopwatch clock, bool first)
        {
            SelectorRecord rec = Rec(s);
            if (InputsChanged(s, file))
            {
                Restart(s, rec);
            }
            if (rec.State != SelectorState.Checked)
            {
                return false;
            }
            string prior = rec.Prior ?? s.Safe;
            if (s.NothingToTime(context) is { } why)
            {
                Finish(rec, prior, []);
                rec.Inputs = InputsOf(s, file); // timed when one of these choices changes
                foreach (string c in s.Candidates.Where(c => rec.Get(c).Status == CandidateStatus.Pending))
                {
                    rec.Get(c).Reason = why;
                }
                log($"Kernel paths: {s.Id}: {rec.Chosen} (not timed: {why})");
                KernelStore.Save(file, directory);
                return false;
            }
            List<string> runnable = s.Candidates.Where(c => rec.Get(c).Status is not
                (CandidateStatus.Gated or CandidateStatus.Rejected or CandidateStatus.Blacklisted or
                 CandidateStatus.Measured)).ToList();
            if (runnable.Count <= 1)
            {
                Finish(rec, prior, []);
                return false;
            }
            double estimate = EstimateSeconds(s, runnable.Count, prior, request.Slowness);
            if (request.Mode != CalibrationMode.Full && !(first && request.BudgetSeconds > 0) &&
                clock.Elapsed.TotalSeconds + estimate > request.BudgetSeconds)
            {
                foreach (string c in runnable.Where(c => rec.Get(c).Status == CandidateStatus.Pending))
                {
                    rec.Get(c).Reason ??= "did not fit the calibration budget; the next load continues";
                }
                log(string.Create(CultureInfo.InvariantCulture,
                    $"Kernel paths: {s.Id} pending (about {estimate:F1} s, {Math.Max(0, request.BudgetSeconds - clock.Elapsed.TotalSeconds):F1} s of the budget left); the next load continues"));
                return false;
            }
            var seconds = new Dictionary<string, double>();
            double Time(string c)
            {
                double t = double.NaN;
                return Guarded(s, c, "measurement", () => t = s.Measure(context, c)) && double.IsFinite(t) && t > 0
                    ? t : double.NaN;
            }
            bool priorTimed = true;
            foreach (string c in runnable)
            {
                if (!Check(s, c))
                {
                    continue;
                }
                double t = Time(c);
                if (double.IsFinite(t))
                {
                    seconds[c] = t;
                    CandidateRecord r = rec.Get(c);
                    (r.Seconds, r.MeasuredUtc) = (t, DateTime.UtcNow);
                }
                else if (c == prior)
                {
                    priorTimed = false;
                }
                else
                {
                    rec.Get(c).Reason ??= "not timed: another candidate's kernels, or a kernel the driver rejected";
                }
            }
            // The prior a second time, after the others: a candidate must beat its faster run (noise is not a win).
            if (seconds.TryGetValue(prior, out double p1) && seconds.Count > 1 && Time(prior) is var p2 && double.IsFinite(p2))
            {
                seconds[prior] = Math.Min(p1, p2);
                rec.Get(prior).Seconds = seconds[prior];
            }
            // The safe candidate too, when it is not the prior: its time is the baseline of the choice's speed-up
            // (KernelChoice.SpeedOverSafe).
            if (s.Safe != prior && seconds.TryGetValue(s.Safe, out double s1) && Time(s.Safe) is var s2 &&
                double.IsFinite(s2))
            {
                seconds[s.Safe] = Math.Min(s1, s2);
                rec.Get(s.Safe).Seconds = seconds[s.Safe];
            }
            if (!priorTimed && rec.Get(prior).Status != CandidateStatus.Rejected)
            {
                log($"Kernel paths: {s.Id}: the prior {prior} could not be timed; the next load measures again");
                KernelStore.Save(file, directory);
                return true; // stays Checked with the prior chosen
            }
            Finish(rec, prior, seconds);
            log($"Kernel paths: {s.Id}: {rec.Chosen}" + (seconds.Count > 1
                ? $" ({string.Join(", ", seconds.OrderBy(p => p.Value).Select(p => string.Create(CultureInfo.InvariantCulture, $"{p.Key} {p.Value * 1e6:F0} us")))})"
                : ""));
            KernelStore.Save(file, directory);
            return true;

            void Finish(SelectorRecord r, string p, Dictionary<string, double> times)
            {
                string pick = p;
                if (times.TryGetValue(p, out double baseline))
                {
                    pick = times.Where(x => x.Key != p && baseline / x.Value >= s.MarginFor(x.Key))
                        .OrderBy(x => x.Value).Select(x => x.Key).FirstOrDefault(p);
                    foreach ((string c, double t) in times)
                    {
                        r.Get(c).Ratio = baseline / t;
                    }
                }
                else if (times.Count > 0)
                {
                    pick = times.MinBy(x => x.Value).Key; // the prior was rejected: the fastest checked one
                    r.Prior = pick;
                }
                foreach ((string c, _) in times)
                {
                    r.Get(c).Status = c == pick ? CandidateStatus.Chosen : CandidateStatus.Measured;
                }
                if (times.Count == 0 && r.Candidate(pick) is { Status: CandidateStatus.Checked } only)
                {
                    only.Status = CandidateStatus.Chosen;
                }
                (r.Chosen, r.State, r.MeasuredUtc) = (pick, SelectorState.Measured, DateTime.UtcNow);
                // With one usable candidate there is no comparison to repeat.
                r.Inputs = r.Candidates.Count(c => c.Status is CandidateStatus.Chosen or CandidateStatus.Measured or
                    CandidateStatus.Checked) > 1 ? InputsOf(s, file) : null;
            }
        }
    }
}
