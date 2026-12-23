using System.Globalization;
using System.Text;

namespace DirectLLM.Gpu;

/// <summary>One reading of a queue's GPU timestamp counter and of QueryPerformanceCounter, taken together.</summary>
internal readonly record struct ClockSample(ulong Gpu, long Cpu);

/// <summary>How far the GPU clock strayed from the CPU's over a window. <paramref name="OffsetMs"/>: gained or lost in
/// all against the nominal frequency. <paramref name="ChangeMs"/>: what is left of each pair of consecutive samples
/// at the window's mean rate, added up; <paramref name="MaxChangeMs"/>: the largest of them. Interpolation removes a
/// constant offset but not a change of rate between two samples.</summary>
internal readonly record struct ClockDrift(int Samples, double OffsetMs, double ChangeMs, double MaxChangeMs);

/// <summary>Converts a queue's timestamp ticks to QueryPerformanceCounter ticks, interpolating between the clock
/// samples around them. The GPU clock may stop while the GPU is idle (Microsoft Learn, "Timing (Direct3D 12
/// Graphics)"), so one sample does not do for a whole window.</summary>
internal sealed class QueueClock(double gpuFrequency, double cpuFrequency)
{
    private readonly List<ClockSample> _samples = [];

    /// <summary>The GPU counter went backwards between two samples: nothing can be converted.</summary>
    public bool Broken { get; private set; }

    public IReadOnlyList<ClockSample> Samples => _samples;

    public void Add(ClockSample sample)
    {
        if (_samples.Count > 0 && sample.Cpu <= _samples[^1].Cpu)
        {
            return;
        }
        Broken |= _samples.Count > 0 && sample.Gpu < _samples[^1].Gpu;
        _samples.Add(sample);
    }

    /// <summary>Drops the samples that no time from <paramref name="cpu"/> on needs.</summary>
    public void TrimBefore(long cpu)
    {
        int keep = _samples.FindLastIndex(s => s.Cpu <= cpu);
        if (keep > 0)
        {
            _samples.RemoveRange(0, keep);
        }
    }

    public QueueClock Copy()
    {
        var copy = new QueueClock(gpuFrequency, cpuFrequency) { Broken = Broken };
        copy._samples.AddRange(_samples);
        return copy;
    }

    /// <summary>The QPC time of <paramref name="ticks"/>, or null when it is missing (0) or there is no usable
    /// sample. Outside the samples it extrapolates at the nominal frequency.</summary>
    public double? ToCpu(ulong ticks)
    {
        if (ticks == 0 || Broken || _samples.Count == 0)
        {
            return null;
        }
        int lo = 0, hi = _samples.Count; // the first sample past ticks
        while (lo < hi)
        {
            int mid = (lo + hi) / 2;
            if (_samples[mid].Gpu > ticks)
            {
                hi = mid;
            }
            else
            {
                lo = mid + 1;
            }
        }
        if (lo == 0)
        {
            return _samples[0].Cpu - (_samples[0].Gpu - ticks) / gpuFrequency * cpuFrequency;
        }
        ClockSample a = _samples[lo - 1];
        if (lo == _samples.Count)
        {
            return a.Cpu + (ticks - a.Gpu) / gpuFrequency * cpuFrequency;
        }
        ClockSample b = _samples[lo];
        return a.Cpu + (double)(ticks - a.Gpu) / (b.Gpu - a.Gpu) * (b.Cpu - a.Cpu);
    }

    /// <summary>The disagreement of the sample pairs that overlap [<paramref name="from"/>, <paramref name="to"/>]
    /// (QPC).</summary>
    public ClockDrift Drift(long from, long to)
    {
        var pairs = new List<(double Cpu, double Offset)>();
        for (int i = 1; i < _samples.Count; i++)
        {
            ClockSample a = _samples[i - 1], b = _samples[i];
            if (b.Cpu < from || a.Cpu > to)
            {
                continue;
            }
            double cpu = (b.Cpu - a.Cpu) / cpuFrequency * 1e3;
            pairs.Add((cpu, ((double)b.Gpu - a.Gpu) / gpuFrequency * 1e3 - cpu));
        }
        if (pairs.Count == 0)
        {
            return default;
        }
        double offset = pairs.Sum(p => p.Offset), rate = offset / pairs.Sum(p => p.Cpu);
        double[] change = [.. pairs.Select(p => Math.Abs(p.Offset - rate * p.Cpu))];
        return new ClockDrift(pairs.Count + 1, offset, change.Sum(), change.Max());
    }
}

/// <summary>What the CPU and the timestamps say about one submitted command list. Times are QPC, ticks the queue's
/// own; 0 means not known.</summary>
internal sealed class QueueSubmission
{
    public required string Label { get; init; }

    public required ulong Fence { get; init; }

    /// <summary>Right before and right after ExecuteCommandLists: the GPU cannot start before the first.</summary>
    public required long Before { get; init; }

    public required long After { get; init; }

    /// <summary>The queue had completed everything before this submission.</summary>
    public bool Drained { get; init; }

    /// <summary>The other queue's fence value this submission waited for on the GPU (0: no wait).</summary>
    public ulong WaitFence { get; init; }

    /// <summary>Bytes its copies move (copy queue only).</summary>
    public ulong Bytes { get; init; }

    public ulong BeginTicks { get; set; }

    public ulong EndTicks { get; set; }

    /// <summary>When the CPU first saw its fence completed: no earlier than its end.</summary>
    public long SeenComplete { get; set; }
}

/// <summary>Whether a timestamp at the start of a list marks the list's start. D3D12 only says it is taken when the
/// preceding work is finished, which after an idle gap may as well be the end of the list before. Only stamps that come
/// too early are found: a late one looks like a list that started late (on the RX 6800 they come about one dispatch late
/// in lists of several), so <see cref="QueueTimeline.SchedulingMs"/> may hold busy time.</summary>
internal enum BeginStamps
{
    /// <summary>Too few idle gaps to tell.</summary>
    NotShown,
    MarkStart,
    DoNotMarkStart,
}

/// <summary>Begin stamps after a visible gap that fell at the start of their list, and that did not.</summary>
internal readonly record struct BeginEvidence(int AtStart, int Early)
{
    public BeginStamps Verdict => Early * 100 > AtStart + Early ? BeginStamps.DoNotMarkStart
        : AtStart >= 3 ? BeginStamps.MarkStart : BeginStamps.NotShown;

    public static BeginEvidence operator +(BeginEvidence a, BeginEvidence b) => new(a.AtStart + b.AtStart, a.Early + b.Early);
}

/// <summary>The submissions of one label in a window.</summary>
internal sealed class QueueLabel
{
    public int Count;

    /// <summary>Submissions that found the queue drained.</summary>
    public int Drained;

    /// <summary>Submissions that waited for the other queue.</summary>
    public int Waits;

    /// <summary>The queue had nothing to run until one of these was submitted, by the end stamp of the list before:
    /// an estimate, too high by as much as that stamp is early.</summary>
    public double IdleMs;

    /// <summary>The same from the moment the CPU saw the fence of the submission before completed: a lower bound,
    /// which needs no timestamp.</summary>
    public double SeenIdleMs;

    /// <summary>An upper bound of the same (<see cref="QueueTimeline.StarvedMostMs"/>).</summary>
    public double StarvedMostMs;

    /// <summary>For each of these lists whose fence was seen completed before the next submission: from its end stamp
    /// to that moment. It holds both the CPU's delay in looking and whatever the stamp is early, so the smallest
    /// ones limit an error every list has.</summary>
    public readonly List<double> EndToSeenMs = [];
}

/// <summary>Where the idle share of a window lies against <see cref="QueueTimeline.DecisionShare"/>.</summary>
internal enum IdleVerdict
{
    Undecided,
    Above,
    Below,
}

/// <summary>One queue's window split into busy, idle and unattributed time. The parts add up to the window by
/// construction, so their sum says nothing about their quality: <see cref="Distrust"/> does.</summary>
internal sealed class QueueTimeline
{
    /// <summary>A stamp may contradict what the CPU saw by this much before it counts: the two clocks are sampled
    /// "at nearly the same time" only.</summary>
    public const double ToleranceMs = 0.1;

    /// <summary>The shortest gap that tells whether a begin stamp marks the start.</summary>
    public const double EvidenceGapMs = 0.3;

    /// <summary>The idle share the decision on the upload and routing work turns on.</summary>
    public const double DecisionShare = 0.05;

    /// <summary>The label of the time after the window's last submission.</summary>
    public const string WindowEnd = "(window end)";

    public const string MissingEnd = "no-end-stamp", SubmitCall = "submit-call", BeforeFence = "end-stamp-before-fence", UnknownWait = "wait-end-unknown";

    public double WallMs { get; private set; }

    /// <summary>A list was running.</summary>
    public double BusyMs { get; private set; }

    /// <summary>A list was submitted, and running or held back: without a usable begin stamp the two look
    /// alike.</summary>
    public double BusyOrHeldMs { get; private set; }

    /// <summary>Submitted lists held back by a wait for the other queue's work.</summary>
    public double WaitMs { get; private set; }

    /// <summary>Submitted lists that had not started, with nothing they waited for (known from begin stamps only).</summary>
    public double SchedulingMs { get; private set; }

    /// <summary>Time that cannot be attributed, by reason.</summary>
    public SortedDictionary<string, double> Unattributed { get; } = new(StringComparer.Ordinal);

    public Dictionary<string, QueueLabel> Labels { get; } = new(StringComparer.Ordinal);

    public int Submissions { get; private set; }

    public int Waits { get; private set; }

    public ulong Bytes { get; private set; }

    public BeginEvidence Evidence { get; private set; }

    public ClockDrift Drift { get; private set; }

    /// <summary>End stamps that contradict what the CPU saw by more than <see cref="ToleranceMs"/>: before the submit,
    /// before the previous end, after the fence was seen completed, or so early that the queue would have been
    /// idle when its fence said it was not.</summary>
    public int Violations { get; private set; }

    public double ViolationMs { get; private set; }

    public double WorstViolationMs { get; private set; }

    /// <summary>The ends of the waited-for work contradict this queue's and were not used.</summary>
    public bool WaitEndsDropped { get; private set; }

    /// <summary>Why the split must not be used; empty when nothing speaks against it.</summary>
    public List<string> Distrust { get; } = [];

    /// <summary>The stamps convert to times that fit what the CPU saw, whatever share of the window they
    /// cover.</summary>
    public bool ClocksAgree { get; private set; }

    public double StarvedMs => Labels.Values.Sum(l => l.IdleMs);

    /// <summary>Idle time by the stamps: an estimate, not a bound (<see cref="QueueLabel.IdleMs"/>).</summary>
    public double IdleMs => StarvedMs + WaitMs + SchedulingMs;

    /// <summary>Idle time by the fences alone: a lower bound whatever the stamps are worth.</summary>
    public double FenceIdleMs => Labels.Values.Sum(l => l.SeenIdleMs);

    /// <summary>All the time not known to be busy; the whole window when the stamps are not trusted.</summary>
    public double MostIdleMs => Distrust.Count > 0 ? WallMs : IdleMs + BusyOrHeldMs + UnattributedMs;

    public IdleVerdict Verdict => Against(FenceIdleMs, MostIdleMs);

    /// <summary>How far a converted end stamp may be off through the clocks: the largest change of rate between two
    /// samples, and what a clock that stops in every interval would hide in one.</summary>
    public double ClockErrorMs => Drift.MaxChangeMs + Math.Abs(Drift.OffsetMs) / Math.Max(1, Drift.Samples - 1);

    /// <summary>An upper bound of the time the queue had nothing submitted: for each submission, from the end stamp
    /// before it (less <see cref="ClockErrorMs"/>, and no later than its fence was seen completed) to the return of
    /// its ExecuteCommandLists. An end stamp is taken once the list's work is finished or, wrongly, before, so it does
    /// not hide starved time; begin stamps play no part, and a missing end stamp counts as the moment of its list's
    /// submit. The whole window when the stamps are not trusted.</summary>
    public double StarvedMostMs => Distrust.Count > 0 ? WallMs : Math.Min(WallMs, Labels.Values.Sum(l => l.StarvedMostMs));

    public IdleVerdict StarvedVerdict => Against(FenceIdleMs, StarvedMostMs);

    /// <summary><see cref="StarvedVerdict"/> for the time before one label's submissions.</summary>
    public IdleVerdict VerdictOf(QueueLabel label) =>
        Against(label.SeenIdleMs, Distrust.Count > 0 ? WallMs : Math.Min(WallMs, label.StarvedMostMs));

    private IdleVerdict Against(double least, double most) => least >= DecisionShare * WallMs ? IdleVerdict.Above
        : most < DecisionShare * WallMs ? IdleVerdict.Below : IdleVerdict.Undecided;

    public double UnattributedMs => Unattributed.Values.Sum();

    /// <summary>Splits [<paramref name="from"/>, <paramref name="to"/>] (QPC) of a queue. <paramref name="submissions"/>:
    /// in submission order, from the last one completed before the window (or the queue's first) on.
    /// <paramref name="waitEnd"/>: the QPC end of the other queue's submission with a fence value, null when not
    /// known. <paramref name="prior"/>: begin-stamp evidence gathered on this queue before.</summary>
    public static QueueTimeline Analyze(IReadOnlyList<QueueSubmission> submissions, QueueClock clock, long from, long to,
        double cpuFrequency, Func<ulong, double?>? waitEnd = null, BeginEvidence prior = default)
    {
        var t = new QueueTimeline { Evidence = prior };
        double ms = 1e3 / cpuFrequency;
        int n = submissions.Count;
        var begin = new double?[n];
        var end = new double?[n];
        var wait = new double?[n];
        for (int i = 0; i < n; i++)
        {
            QueueSubmission s = submissions[i];
            begin[i] = clock.ToCpu(s.BeginTicks);
            end[i] = clock.ToCpu(s.EndTicks);
            wait[i] = s.WaitFence == 0 ? null : waitEnd?.Invoke(s.WaitFence);
        }

        // A list cannot end before the work it waited for: where it seems to, the other queue's clock is off.
        double early = 0;
        for (int i = 0; i < n; i++)
        {
            double by = ((wait[i] - end[i]) ?? 0) * ms;
            early += by > ToleranceMs ? by : 0;
        }
        if (early > 0.01 * (to - from) * ms)
        {
            Array.Clear(wait);
            t.WaitEndsDropped = true;
        }

        for (int i = 0; i < n; i++)
        {
            t.Check(submissions[i], end[i], i > 0 ? end[i - 1] : null, ms);
            if (i > 0 && end[i - 1] is { } last && submissions[i - 1] is { SeenComplete: > 0 } p &&
                p.SeenComplete <= submissions[i].Before && p.SeenComplete >= from && p.SeenComplete <= to)
            {
                t.LabelOf(p.Label).EndToSeenMs.Add((p.SeenComplete - last) * ms);
            }
            if (i > 0 && end[i - 1] is { } previous && begin[i] is { } b)
            {
                double release = Math.Max(submissions[i].Before, wait[i] ?? 0);
                if ((release - previous) * ms >= EvidenceGapMs)
                {
                    t.Evidence += (release - b) * ms <= ToleranceMs ? new BeginEvidence(1, 0) : new BeginEvidence(0, 1);
                }
            }
        }

        t.Drift = clock.Drift(from, to);
        double lastEnd = from, lastBefore = from;
        double StarvedUpTo(double until) =>
            Math.Max(0, Math.Min(until, to) - Math.Max(from, Math.Max(lastEnd - t.ClockErrorMs / ms, lastBefore))) * ms;

        bool useBegin = t.Evidence.Verdict == BeginStamps.MarkStart;
        double cursor = from;
        double Take(double until)
        {
            double next = Math.Clamp(until, cursor, to);
            double span = (next - cursor) * ms;
            cursor = next;
            return span;
        }
        void Unknown(string reason, double until)
        {
            double span = Take(until);
            if (span > 0)
            {
                t.Unattributed[reason] = t.Unattributed.GetValueOrDefault(reason) + span;
            }
        }
        bool endLost = false;
        for (int i = 0; i < n; i++)
        {
            QueueSubmission s = submissions[i];
            bool inWindow = s.Before >= from && s.Before <= to;
            QueueLabel? label = null;
            if (inWindow)
            {
                label = t.LabelOf(s.Label);
                label.Count++;
                label.Drained += s.Drained ? 1 : 0;
                label.Waits += s.WaitFence != 0 ? 1 : 0;
                t.Submissions++;
                t.Waits += s.WaitFence != 0 ? 1 : 0;
                t.Bytes += s.Bytes;
                if (i > 0 && submissions[i - 1].SeenComplete is > 0 and var seen)
                {
                    label.SeenIdleMs += Math.Max(0, s.Before - Math.Max(seen, from)) * ms;
                }
            }
            double starved = StarvedUpTo(s.After);
            if (starved > 0)
            {
                (label ?? t.LabelOf(s.Label)).StarvedMostMs += starved;
            }
            lastBefore = Math.Max(lastBefore, s.Before);
            if (end[i] is { } ended)
            {
                lastEnd = Math.Max(lastEnd, s.SeenComplete > 0 ? Math.Min(ended, s.SeenComplete) : ended);
            }
            if (!endLost && i > 0 && !s.Drained)
            {
                // The fence said the list before was not done: an end stamp that says so is early.
                Unknown(BeforeFence, Math.Min(s.Before, end[i] ?? double.MaxValue));
            }
            else if (!endLost)
            {
                double idle = Take(Math.Min(s.Before, end[i] ?? double.MaxValue));
                if (idle > 0)
                {
                    // A submission past the window still names what the queue waited for at its end.
                    (label ?? t.LabelOf(s.Label)).IdleMs += idle;
                }
            }
            if (end[i] is not { } e)
            {
                endLost = true; // nothing is known until the next end stamp
                continue;
            }
            if (endLost)
            {
                Unknown(MissingEnd, e);
                endLost = false;
                continue;
            }
            double? started = useBegin && begin[i] is { } x && (s.Before - x) * ms <= ToleranceMs && (x - e) * ms <= ToleranceMs
                ? Math.Min(x, e) : null;
            // Until the work it waits for ends, the list cannot run.
            t.WaitMs += Take(Math.Min(started ?? e, wait[i] ?? double.MinValue));
            if (started is { } start)
            {
                if (s.WaitFence != 0 && wait[i] is null)
                {
                    Unknown(UnknownWait, start);
                }
                else if (s.WaitFence == 0)
                {
                    // Still inside ExecuteCommandLists: the CPU's time too.
                    double call = Take(Math.Min(s.After, start));
                    if (call > 0)
                    {
                        (label ?? t.LabelOf(s.Label)).IdleMs += call;
                    }
                }
                t.SchedulingMs += Take(start);
                t.BusyMs += Take(e);
            }
            else
            {
                // During ExecuteCommandLists the list may or may not have reached the GPU.
                Unknown(SubmitCall, Math.Min(s.After, e));
                t.BusyOrHeldMs += Take(e);
            }
        }
        if (endLost)
        {
            Unknown(MissingEnd, to);
        }
        else
        {
            double tail = Take(to);
            if (tail > 0)
            {
                t.LabelOf(WindowEnd).IdleMs += tail;
            }
        }
        if (StarvedUpTo(to) is > 0 and var rest)
        {
            t.LabelOf(WindowEnd).StarvedMostMs += rest;
        }
        if (n == 0 || submissions[n - 1] is { SeenComplete: > 0 } final && final.SeenComplete < to)
        {
            t.LabelOf(WindowEnd).SeenIdleMs += (to - Math.Max(from, n == 0 ? from : submissions[n - 1].SeenComplete)) * ms;
        }
        t.WallMs = (to - from) * ms;
        t.Judge(clock);
        return t;
    }

    private QueueLabel LabelOf(string name)
    {
        if (!Labels.TryGetValue(name, out QueueLabel? label))
        {
            Labels[name] = label = new QueueLabel();
        }
        return label;
    }

    private void Check(QueueSubmission s, double? end, double? previousEnd, double ms)
    {
        if (end is not { } e)
        {
            return;
        }
        double by = s.Before - e;
        by = Math.Max(by, (previousEnd - e) ?? 0);
        by = Math.Max(by, s.Drained ? 0 : (s.Before - previousEnd) ?? 0);
        by = Math.Max(by, s.SeenComplete > 0 ? e - s.SeenComplete : 0);
        by *= ms;
        if (by > ToleranceMs)
        {
            Violations++;
            ViolationMs += by;
            WorstViolationMs = Math.Max(WorstViolationMs, by);
        }
    }

    private void Judge(QueueClock clock)
    {
        if (clock.Broken)
        {
            Distrust.Add("the GPU timestamp counter went backwards");
        }
        if (Drift.Samples < 2)
        {
            Distrust.Add("no clock calibration covers the window");
        }
        // The floors: reading two clocks "at nearly the same time" is off by some microseconds each time.
        if (Drift.ChangeMs > Math.Max(0.2, WallMs / 1e3))
        {
            Distrust.Add(string.Create(CultureInfo.InvariantCulture,
                $"the GPU clock's rate changed, by {Drift.ChangeMs:F2} ms in all (more than 1 ms a second)"));
        }
        // Interpolation removes a constant offset, but a clock that stops a little in every interval looks the same
        // and leaves its error inside the intervals. Oscillators are within some 0.01%, so 0.2% passes any of them.
        if (Math.Abs(Drift.OffsetMs) > Math.Max(0.2, WallMs / 500))
        {
            Distrust.Add(string.Create(CultureInfo.InvariantCulture,
                $"the GPU clock is off its nominal frequency by {Drift.OffsetMs:F2} ms (more than 2 ms a second): misreported, or stopping regularly"));
        }
        if (ViolationMs > 0.01 * WallMs || (Violations >= 3 && Violations * 100 > Submissions))
        {
            Distrust.Add(string.Create(CultureInfo.InvariantCulture,
                $"{Violations} end stamps contradict the CPU's view, by {ViolationMs:F2} ms in all"));
        }
        ClocksAgree = Distrust.Count == 0;
        if (UnattributedMs > 0.05 * WallMs)
        {
            Distrust.Add(string.Create(CultureInfo.InvariantCulture,
                $"{UnattributedMs / WallMs:P1} of the window cannot be attributed (more than 5%)"));
        }
    }

    /// <summary>The compute queue's lines of the report. A split that is not trusted is not printed: what is left are
    /// the counts and the lower bound the fence alone gives.</summary>
    public void Describe(StringBuilder sb)
    {
        void Line(string name, double ms, string note = "") => sb.AppendLine(string.Create(CultureInfo.InvariantCulture,
            $"  {name,-32} {ms,10:F1} ms {ms / Math.Max(WallMs, 1e-9) * 100,6:F1}%{(note.Length > 0 ? "  " + note : "")}"));
        sb.AppendLine(string.Create(CultureInfo.InvariantCulture,
            $"  compute queue, window {WallMs:F1} ms, {Submissions} submissions, {Waits} with a wait for the copy queue"));
        bool trusted = Distrust.Count == 0;
        if (trusted)
        {
            Line("gpu.busy", BusyMs);
            if (BusyOrHeldMs > 0)
            {
                Line("gpu.busy-or-held", BusyOrHeldMs, "submitted, no usable begin stamp: running, or waiting to start");
            }
            string partial = BusyOrHeldMs > 0 ? "without the lists that have no usable begin stamp" : "";
            Line("gpu.idle.copy-join", WaitMs, partial);
            Line("gpu.idle.sched", SchedulingMs, partial);
        }
        else
        {
            sb.AppendLine($"  NOT TRUSTED, busy and idle times withheld: {string.Join("; ", Distrust)}");
            sb.AppendLine("  per label, the idle time the fences alone show (the CPU does not always look):");
        }
        foreach ((string name, QueueLabel l) in Labels.OrderByDescending(kv => trusted ? kv.Value.IdleMs : kv.Value.SeenIdleMs)
                     .ThenBy(kv => kv.Key, StringComparer.Ordinal))
        {
            string counts = l.Count == 0 ? "" : string.Create(CultureInfo.InvariantCulture,
                $"{l.Count} submissions, {l.Drained} found the queue drained ({(double)l.Drained / l.Count * 100:F0}%)");
            if (trusted)
            {
                if (l.IdleMs > 0 || l.Count > 0)
                {
                    Line("gpu.idle." + name, l.IdleMs, string.Create(CultureInfo.InvariantCulture,
                        $"nothing submitted for {l.SeenIdleMs:F1} to {l.StarvedMostMs:F1} ms, {VerdictText(VerdictOf(l))}{(counts.Length > 0 ? "; " : "")}{counts}"));
                }
            }
            else if (l.Count > 0 || l.SeenIdleMs > 0)
            {
                Line("gpu.idle-by-fence." + name, l.SeenIdleMs, counts);
            }
        }
        if (trusted)
        {
            foreach ((string reason, double ms) in Unattributed)
            {
                Line("gpu.unattributed." + reason, ms);
            }
        }
        Line("idle in all, at least", FenceIdleMs, "by the fences alone");
        if (trusted)
        {
            Line("idle in all, estimate", IdleMs, "by the end stamps: too high if they are early");
            Line("idle in all, at most", MostIdleMs);
        }
        sb.AppendLine($"  idle in all: {VerdictText(Verdict)}");
        sb.AppendLine(string.Create(CultureInfo.InvariantCulture,
            $"  nothing submitted: {FenceIdleMs:F1} to {StarvedMostMs:F1} ms ({FenceIdleMs / Math.Max(WallMs, 1e-9) * 100:F1}% to {StarvedMostMs / Math.Max(WallMs, 1e-9) * 100:F1}%), {VerdictText(StarvedVerdict)}"));
        DescribeQuality(sb);
    }

    private static string VerdictText(IdleVerdict verdict) => verdict switch
    {
        IdleVerdict.Above => "over 5% of the window",
        IdleVerdict.Below => "under 5% of the window",
        _ => "UNDECIDED against 5% of the window",
    };

    private void DescribeQuality(StringBuilder sb)
    {
        string stamps = Evidence.Verdict switch
        {
            BeginStamps.MarkStart => "mark the start of a list",
            BeginStamps.DoNotMarkStart => "do not mark the start of a list (not used)",
            _ => "not shown to mark the start of a list (not used)",
        };
        sb.AppendLine(string.Create(CultureInfo.InvariantCulture,
            $"    begin stamps {stamps}: {Evidence.AtStart} of {Evidence.AtStart + Evidence.Early} after a gap did"));
        sb.AppendLine(string.Create(CultureInfo.InvariantCulture,
            $"    clocks: {Drift.Samples} calibrations, offset {Drift.OffsetMs:F3} ms, changes of rate {Drift.ChangeMs:F3} ms (largest {Drift.MaxChangeMs:F3} ms); {Violations} end stamps contradict the CPU's view (worst {WorstViolationMs:F3} ms)"));
        foreach ((string name, QueueLabel l) in Labels.Where(kv => kv.Value.EndToSeenMs.Count > 0)
                     .OrderByDescending(kv => kv.Value.EndToSeenMs.Sum()).ThenBy(kv => kv.Key, StringComparer.Ordinal))
        {
            double[] sorted = [.. l.EndToSeenMs.Order()];
            sb.AppendLine(string.Create(CultureInfo.InvariantCulture,
                $"    end stamp to fence seen, {name}: {sorted.Sum():F1} ms over {sorted.Length} lists, smallest {sorted[0]:F3}, median {sorted[sorted.Length / 2]:F3} ms (a stamp error every list has is at most the smallest, all errors together at most the sum)"));
        }
        if (WaitEndsDropped)
        {
            sb.AppendLine("    the copy queue's end stamps contradict this queue's and were not used");
        }
    }

    /// <summary>The copy queue's lines of the report. <paramref name="timestamps"/>: it has timestamp queries.</summary>
    public void DescribeCopies(StringBuilder sb, bool timestamps)
    {
        sb.AppendLine(string.Create(CultureInfo.InvariantCulture,
            $"  copy queue: {Submissions} lists, {Bytes / 1e9:F3} GB, {Waits} with a wait for the compute queue"));
        if (!timestamps)
        {
            sb.AppendLine("    copy.busy not known: the adapter has no copy-queue timestamps");
            return;
        }
        if (Distrust.Count > 0)
        {
            sb.AppendLine($"    copy.busy NOT TRUSTED, withheld: {string.Join("; ", Distrust)}");
        }
        else
        {
            double busy = BusyMs + BusyOrHeldMs;
            sb.AppendLine(string.Create(CultureInfo.InvariantCulture,
                $"    copy.busy {(BusyOrHeldMs > 0 ? "at most " : "")}{busy:F1} ms ({busy / Math.Max(WallMs, 1e-9) * 100:F1}%), {(BusyOrHeldMs > 0 ? "no less than " : "")}{(busy > 0 ? Bytes / busy / 1e6 : 0):F1} GB/s; held for the compute queue {WaitMs:F1} ms"));
        }
        DescribeQuality(sb);
    }
}
