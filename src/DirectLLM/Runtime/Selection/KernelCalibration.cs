using System.Diagnostics;
using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>What a calibration measures (debug key <c>calibration</c>).</summary>
internal enum CalibrationMode
{
    /// <summary>Stage 1 (cost model, the safe and prior candidates' checks), then stage 2 within the budget.</summary>
    Auto,

    /// <summary>Nothing at load (cached results are still used).</summary>
    Off,

    /// <summary>Stage 1 only.</summary>
    Quick,

    /// <summary>Both stages, stage 2 without a budget.</summary>
    Full,
}

/// <summary>The kernel-path calibration of one adapter (docs/design.md, "Kernel paths"), after the cost model:
/// <list type="number">
/// <item>Stage 1 (blocking): every selector's safe candidate, then its prior, runs its known-answer check. A failing
/// safe candidate marks the GPU unusable (loads go to the CPU with the reason); a failing prior is rejected and the
/// safe candidate is used.</item>
/// <item>Stage 2 (bounded by a wall-clock budget unless <see cref="CalibrationMode.Full"/>): per selector, every
/// other runnable candidate is checked, then every passing one is timed; another candidate replaces the prior only
/// when faster by the selector's margin. A selector whose estimate does not fit the budget left stays pending and
/// continues at the next load.</item>
/// </list>
/// Before each candidate's first compile, pipeline creation or dispatch, the file records it as
/// <see cref="GpuCalibration.Trying"/> (the crash guard): a process that dies there blacklists it at the next start.
/// A candidate during which the device is removed is blacklisted at once and the calibration stops.</summary>
internal static class KernelCalibration
{
    /// <summary>Default budget of stage 2 per load, seconds.</summary>
    public const double DefaultBudgetSeconds = 10;

    /// <summary>What a run does.</summary>
    internal sealed record Request
    {
        public CalibrationMode Mode { get; init; } = CalibrationMode.Auto;

        public double BudgetSeconds { get; init; } = DefaultBudgetSeconds;

        /// <summary>Only this selector (<c>dllm calibrate --selector</c>).</summary>
        public string? Selector { get; init; }

        /// <summary>Measure again what the file already holds (<c>dllm calibrate</c>); blacklists stay.</summary>
        public bool Fresh { get; init; }

        /// <summary>How much slower than the RX 6800 the device measured (its matvec bandwidth against the fitted
        /// default), which scales the selectors' time estimates.</summary>
        public double Slowness { get; init; } = 1;
    }

    /// <summary>The device's slowness for <see cref="Request.Slowness"/> from its cost model.</summary>
    public static double SlownessOf(CostModel? cost) =>
        cost is { Calibrated: true, VramBandwidth: > 0 } ? Math.Max(1, CostModel.Default.VramBandwidth / cost.VramBandwidth) : 1;

    /// <summary>Whether a run with <paramref name="mode"/> has something to do for <paramref name="cached"/>: a
    /// missing file, a selector missing or of another source stamp, a crash-guard marker, or (unless quick) a
    /// selector not timed yet.</summary>
    public static bool NeedsWork(GpuCalibration? cached, CalibrationMode mode, Func<IKernelSelector, string> stamp,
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
            if (state == SelectorState.Pending || (mode != CalibrationMode.Quick && state != SelectorState.Measured))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Runs the stages <paramref name="request"/> asks for on <paramref name="context"/>'s device, continuing
    /// the file of <paramref name="key"/> in <paramref name="directory"/>, and saves it. <paramref name="caps"/>: the
    /// device's (also for tests without a device).</summary>
    public static GpuCalibration Run(CalibrationContext context, DeviceCaps caps, string key, Request request,
        string? directory, Action<string> log, Func<IKernelSelector, string> stamp,
        IReadOnlyList<IKernelSelector>? selectors = null)
    {
        selectors ??= KernelSelectors.All;
        GpuCalibration file = KernelStore.Load(key, directory, log) ?? new GpuCalibration { Key = key };
        file.Caps = caps;
        IKernelSelector[] chosen = selectors.Where(s => request.Selector is null || s.Id == request.Selector).ToArray();
        if (request.Selector is not null && chosen.Length == 0)
        {
            throw new ArgumentException($"no kernel selector '{request.Selector}' ({KernelSelectors.Listing(selectors)})");
        }
        var runner = new Runner(context, caps, file, directory, log);
        foreach (IKernelSelector s in chosen)
        {
            runner.Prepare(s, stamp(s), request.Fresh);
        }
        if (runner.Reset)
        {
            file.Unusable = null;
        }
        if (request.Mode == CalibrationMode.Off || file.Unusable is not null)
        {
            KernelStore.Save(file, directory);
            return file;
        }
        context.DeviceOrNull?.Compiler.Precompile(chosen.SelectMany(s => s.Candidates
            .Where(c => s.Gate(caps, c) is null && file.Selector(s.Id)?.Excludes(c) != true)
            .SelectMany(c => s.Kernels(caps, c))), ct: context.Cancellation);
        try
        {
            // Stage 1: the safe set first, then the priors.
            foreach (IKernelSelector s in chosen)
            {
                if (!runner.CheckSafe(s))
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
            foreach (IKernelSelector s in chosen)
            {
                runner.Compare(s, request, clock);
            }
            return file;
        }
        finally
        {
            file.Trying = null;
            KernelStore.Save(file, directory);
        }
    }

    /// <summary>The known-answer check of every candidate of every selector the device runs, without reading or
    /// writing the cache (<c>dllm dev variants</c>): (selector, candidate, result or gate reason).</summary>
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

    /// <summary>The candidate table of <c>dllm calibrate</c>: per selector its state and choice, then one row per
    /// candidate (status, time, speed relative to the prior, check error, reason).</summary>
    public static IEnumerable<string> Table(GpuCalibration file, IReadOnlyList<IKernelSelector>? selectors = null)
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
            yield return $"{s.Id}: {rec.Chosen ?? "-"} ({state}; prior {rec.Prior ?? "-"}, margin {s.Margin:0.00}x)";
            yield return $"  {"candidate",-10} {"status",-12} {"time",10} {"vs prior",9} {"check",9}  note";
            foreach (string c in s.Candidates)
            {
                CandidateRecord r = rec.Candidate(c) ?? new CandidateRecord { Name = c };
                string time = r.Seconds is double t ? string.Create(CultureInfo.InvariantCulture, $"{t * 1e6:F1} us") : "-";
                string ratio = r.Ratio is double x ? string.Create(CultureInfo.InvariantCulture, $"{x:F2}x") : "-";
                string error = r.Error is double e ? string.Create(CultureInfo.InvariantCulture, $"{e:E1}") : "-";
                yield return $"  {c,-10} {r.Status.ToString().ToLowerInvariant(),-12} {time,10} {ratio,9} {error,9}  {r.Reason}";
            }
        }
    }

    /// <summary>Raised when the device is removed during a candidate (the candidate is blacklisted first).</summary>
    internal sealed class DeviceLostException(string message, Exception inner) : Exception(message, inner);

    private sealed class Runner(CalibrationContext context, DeviceCaps caps, GpuCalibration file, string? directory,
        Action<string> log)
    {
        /// <summary>A selector was (re)initialized, so an earlier unusable verdict no longer stands.</summary>
        public bool Reset { get; private set; }

        private SelectorRecord Rec(IKernelSelector s) => file.Selectors[s.Id];

        /// <summary>Starts a selector's record again when it is missing, stale or <paramref name="fresh"/> (blacklists
        /// stay), and marks the candidates the device cannot run.</summary>
        public void Prepare(IKernelSelector s, string stamp, bool fresh)
        {
            SelectorRecord? old = file.Selector(s.Id);
            if (old is not null && old.Stamp == stamp && !fresh)
            {
                return;
            }
            if (old is not null && old.Stamp != stamp && old.Stamp.Length > 0)
            {
                log($"Kernel paths: {s.Id}: its kernels or candidates changed; measuring it again");
            }
            var rec = new SelectorRecord { Stamp = stamp, State = SelectorState.Pending };
            foreach (string c in s.Candidates)
            {
                CandidateRecord r = rec.Get(c);
                if (old?.Candidate(c) is { Status: CandidateStatus.Blacklisted } b)
                {
                    (r.Status, r.Reason, r.MeasuredUtc) = (b.Status, b.Reason, b.MeasuredUtc);
                }
                else if (s.Gate(caps, c) is { } reason)
                {
                    (r.Status, r.Reason) = (CandidateStatus.Gated, reason);
                }
            }
            file.Selectors[s.Id] = rec;
            Reset = true;
        }

        /// <summary>Runs <paramref name="what"/> for a candidate under the crash guard. False when it threw (the
        /// candidate is rejected); throws <see cref="DeviceLostException"/> when the device was removed.</summary>
        private bool Guarded(IKernelSelector s, string c, Action what)
        {
            file.Trying = $"{s.Id}/{c}";
            KernelStore.Save(file, directory);
            try
            {
                what();
                return true;
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                CandidateRecord r = Rec(s).Get(c);
                r.MeasuredUtc = DateTime.UtcNow;
                if (context.DeviceOrNull?.IsLost == true)
                {
                    (r.Status, r.Reason) = (CandidateStatus.Blacklisted, $"the device was removed: {e.Message}");
                    file.Trying = null;
                    KernelStore.Save(file, directory);
                    throw new DeviceLostException($"kernel calibration: {s.Id}:{c} removed the device ({e.Message})", e);
                }
                (r.Status, r.Reason) = (CandidateStatus.Rejected, $"threw: {e.Message}");
                log($"Kernel paths: {s.Id}:{c} rejected ({e.Message})");
                return false;
            }
            finally
            {
                file.Trying = null;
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
            if (!Guarded(s, c, () => result = s.Check(context, c)))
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

        /// <summary>Stage 1, the safe set: false (and the GPU marked unusable) when the safe candidate fails.</summary>
        public bool CheckSafe(IKernelSelector s)
        {
            SelectorRecord rec = Rec(s);
            if (rec.State != SelectorState.Pending || Check(s, s.Safe))
            {
                return true;
            }
            file.Unusable = $"{s.Id}:{s.Safe} computes wrong results on this device ({rec.Candidate(s.Safe)?.Reason})";
            log($"warning: {file.Unusable}; loads use the CPU");
            return false;
        }

        /// <summary>Stage 1, the prior: checked and made the choice (the safe candidate when it fails).</summary>
        public void CheckPrior(IKernelSelector s)
        {
            SelectorRecord rec = Rec(s);
            if (rec.State != SelectorState.Pending)
            {
                return;
            }
            string prior = s.Prior(caps);
            bool ok = s.Gate(caps, prior) is null && !rec.Excludes(prior) && Check(s, prior);
            rec.Prior = ok ? prior : s.Safe;
            rec.Chosen = rec.Prior;
            rec.State = SelectorState.Checked;
            rec.MeasuredUtc = DateTime.UtcNow;
            KernelStore.Save(file, directory);
        }

        /// <summary>Stage 2 for one selector: check and time the other candidates when the estimate fits.</summary>
        public void Compare(IKernelSelector s, Request request, Stopwatch clock)
        {
            SelectorRecord rec = Rec(s);
            if (rec.State != SelectorState.Checked)
            {
                return;
            }
            string prior = rec.Prior ?? s.Safe;
            List<string> runnable = s.Candidates.Where(c => rec.Get(c).Status is not
                (CandidateStatus.Gated or CandidateStatus.Rejected or CandidateStatus.Blacklisted)).ToList();
            if (runnable.Count <= 1)
            {
                Finish(rec, prior, []);
                return;
            }
            double estimate = s.EstimatedSeconds * runnable.Count * request.Slowness;
            if (request.Mode != CalibrationMode.Full && clock.Elapsed.TotalSeconds + estimate > request.BudgetSeconds)
            {
                foreach (string c in runnable.Where(c => rec.Get(c).Status == CandidateStatus.Pending))
                {
                    rec.Get(c).Reason = "did not fit the calibration budget; the next load continues";
                }
                log(string.Create(CultureInfo.InvariantCulture,
                    $"Kernel paths: {s.Id} pending (about {estimate:F1} s, {Math.Max(0, request.BudgetSeconds - clock.Elapsed.TotalSeconds):F1} s of the budget left); the next load continues"));
                return;
            }
            var seconds = new Dictionary<string, double>();
            foreach (string c in runnable)
            {
                if (!Check(s, c))
                {
                    continue;
                }
                double t = double.NaN;
                if (Guarded(s, c, () => t = s.Measure(context, c)) && double.IsFinite(t) && t > 0)
                {
                    seconds[c] = t;
                    CandidateRecord r = rec.Get(c);
                    (r.Seconds, r.MeasuredUtc) = (t, DateTime.UtcNow);
                }
            }
            Finish(rec, prior, seconds);
            log($"Kernel paths: {s.Id}: {rec.Chosen}" + (seconds.Count > 1
                ? $" ({string.Join(", ", seconds.OrderBy(p => p.Value).Select(p => string.Create(CultureInfo.InvariantCulture, $"{p.Key} {p.Value * 1e6:F0} us")))})"
                : ""));
            KernelStore.Save(file, directory);

            void Finish(SelectorRecord r, string p, Dictionary<string, double> times)
            {
                string pick = p;
                if (times.TryGetValue(p, out double baseline))
                {
                    KeyValuePair<string, double> best = times.MinBy(x => x.Value);
                    if (best.Key != p && baseline / best.Value >= s.Margin)
                    {
                        pick = best.Key;
                    }
                    foreach ((string c, double t) in times)
                    {
                        r.Get(c).Ratio = baseline / t;
                    }
                }
                else if (times.Count > 0)
                {
                    pick = times.MinBy(x => x.Value).Key; // the prior could not be timed: the fastest checked one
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
            }
        }
    }
}
