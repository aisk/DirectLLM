using System.Text;
using DirectLLM.Gpu;

namespace DirectLLM.Tests;

/// <summary>The busy / idle split of a queue (<see cref="QueueTimeline"/>) and the clock conversion on synthetic
/// timestamps: no GPU. Times are milliseconds; QPC runs at 10 MHz and the GPU clock at 100 MHz.</summary>
public class QueueTimelineTests
{
    private const double Qpc = 1e7, Gpu = 1e8;
    private const ulong GpuBase = 5_000_000_000;

    private static long Cpu(double ms) => (long)Math.Round(ms * Qpc / 1e3);

    private static ulong Ticks(double ms) => GpuBase + (ulong)Math.Round(ms * Gpu / 1e3);

    /// <summary>A clock sampled every 10 ms from 0 to 1 s that agrees with the CPU's.</summary>
    private static QueueClock GoodClock(Func<double, double>? gpuAt = null)
    {
        var clock = new QueueClock(Gpu, Qpc);
        for (int t = 0; t <= 1000; t += 10)
        {
            clock.Add(new ClockSample(Ticks(gpuAt?.Invoke(t) ?? t), Cpu(t)));
        }
        return clock;
    }

    private static QueueSubmission Sub(ulong fence, string label, double before, double? begin, double? end,
        double after = -1, ulong wait = 0, double seen = 0, bool drained = true) => new()
        {
            Label = label,
            Fence = fence,
            Before = Cpu(before),
            After = Cpu(after < 0 ? before : after),
            WaitFence = wait,
            Drained = drained,
            BeginTicks = begin is { } b ? Ticks(b) : 0,
            EndTicks = end is { } e ? Ticks(e) : 0,
            SeenComplete = Cpu(seen),
        };

    private static readonly BeginEvidence Shown = new(10, 0);

    private static QueueTimeline Run(QueueSubmission[] subs, double from, double to, BeginEvidence? prior = null,
        QueueClock? clock = null, Func<ulong, double?>? waitEnd = null) =>
        QueueTimeline.Analyze(subs, clock ?? GoodClock(), Cpu(from), Cpu(to), Qpc, waitEnd, prior ?? Shown);

    private static void Near(double expected, double actual) => Assert.Equal(expected, actual, 0.01);

    private static void AddsUp(QueueTimeline t) =>
        Near(t.WallMs, t.BusyMs + t.BusyOrHeldMs + t.IdleMs + t.UnattributedMs);

    [Fact]
    public void AGapIsIdleUntilTheNextLabelIsSubmitted()
    {
        QueueTimeline t = Run([Sub(1, "a", 100, 100, 110, seen: 112), Sub(2, "b", 160, 160.2, 170), Sub(3, "a", 175, 175, 180)], 100, 200);
        Assert.Empty(t.Distrust);
        Near(50, t.Labels["b"].IdleMs);
        Near(48, t.Labels["b"].SeenIdleMs); // the CPU saw the fence 2 ms late
        Near(5, t.Labels["a"].IdleMs);
        Near(0.2, t.SchedulingMs);
        Near(10 + 9.8 + 5, t.BusyMs);
        Near(20, t.Labels[QueueTimeline.WindowEnd].IdleMs);
        AddsUp(t);
    }

    [Fact]
    public void OverlappingSubmissionsAreBusyThroughout()
    {
        // The second and third are submitted while the first runs; the second's begin stamp is the first's end.
        QueueTimeline t = Run([Sub(1, "a", 100, 100, 140), Sub(2, "b", 105, 140, 160), Sub(3, "c", 110, 160, 200)], 100, 200);
        Assert.Empty(t.Distrust);
        Near(100, t.BusyMs);
        Near(0, t.IdleMs);
        Assert.Equal(3, t.Submissions);
        AddsUp(t);
    }

    [Fact]
    public void AListWithoutABeginStampIsNotCalledBusy()
    {
        QueueTimeline t = Run([Sub(1, "a", 100, 100, 110), Sub(2, "b", 120, null, 150, after: 121), Sub(3, "c", 150, 150, 200)], 100, 200);
        Assert.Empty(t.Distrust);
        Near(10, t.Labels["b"].IdleMs);
        Near(1, t.Unattributed[QueueTimeline.SubmitCall]);
        Near(29, t.BusyOrHeldMs);
        Near(60, t.BusyMs);
        AddsUp(t);
    }

    [Fact]
    public void AMissingEndStampLeavesItsTimeUnattributed()
    {
        QueueTimeline t = Run([Sub(1, "a", 100, 100, 110), Sub(2, "b", 120, 120, null), Sub(3, "c", 140, 140, 160), Sub(4, "d", 170, 170, 200)],
            100, 200);
        Near(10, t.Labels["b"].IdleMs);
        Near(0, t.Labels["c"].IdleMs); // the end of b is not known, so neither is the gap
        Near(40, t.Unattributed[QueueTimeline.MissingEnd]);
        Near(10, t.Labels["d"].IdleMs);
        Assert.Contains(t.Distrust, r => r.Contains("cannot be attributed"));
        AddsUp(t);
    }

    [Fact]
    public void AWaitForTheCopyQueueIsSplitFromSchedulingAndBusy()
    {
        QueueSubmission[] subs = [Sub(1, "a", 100, 100, 110), Sub(2, "b", 105, 131, 150, wait: 7), Sub(3, "c", 150, 150, 200)];
        QueueTimeline known = Run(subs, 100, 200, waitEnd: f => f == 7 ? Cpu(130) : null);
        Assert.Empty(known.Distrust);
        Near(20, known.WaitMs);
        Near(1, known.SchedulingMs);
        Near(10 + 19 + 50, known.BusyMs);
        Assert.Equal(1, known.Labels["b"].Waits);
        AddsUp(known);

        // Without begin stamps the copy's end still bounds the wait from below.
        QueueTimeline bounded = Run(subs, 100, 200, prior: new BeginEvidence(0, 5), waitEnd: f => f == 7 ? Cpu(130) : null);
        Near(20, bounded.WaitMs);
        Near(0, bounded.BusyMs);
        Near(80, bounded.BusyOrHeldMs);
        AddsUp(bounded);

        // Without the copy's end nothing says whether the copy or the scheduler held the list.
        QueueTimeline unknown = Run(subs, 100, 200);
        Near(0, unknown.WaitMs);
        Near(21, unknown.Unattributed[QueueTimeline.UnknownWait]);
        AddsUp(unknown);
    }

    [Fact]
    public void ACopyClockThatContradictsTheQueueIsNotUsed()
    {
        QueueTimeline t = Run([Sub(1, "a", 100, 100, 110), Sub(2, "b", 105, 131, 150, wait: 7)], 100, 150, waitEnd: _ => Cpu(170));
        Assert.True(t.WaitEndsDropped);
        Near(0, t.WaitMs);
        Near(21, t.Unattributed[QueueTimeline.UnknownWait]);
    }

    [Fact]
    public void BeginStampsAreJudgedByWhereTheyFallAfterAGap()
    {
        QueueSubmission[] At(bool start) => [.. Enumerable.Range(0, 5).Select(i =>
            Sub((ulong)i + 1, "a", 100 + 20 * i, start || i == 0 ? 100 + 20 * i : 90 + 20 * i, 110 + 20 * i))];
        QueueTimeline good = Run(At(true), 100, 200, prior: default(BeginEvidence));
        Assert.Equal(new BeginEvidence(4, 0), good.Evidence);
        Assert.Equal(BeginStamps.MarkStart, good.Evidence.Verdict);
        Near(50, good.BusyMs);

        // Stamps that repeat the end before the gap: not used, and the idle time does not change.
        QueueTimeline stale = Run(At(false), 100, 200, prior: default(BeginEvidence));
        Assert.Equal(new BeginEvidence(0, 4), stale.Evidence);
        Assert.Equal(BeginStamps.DoNotMarkStart, stale.Evidence.Verdict);
        Near(0, stale.BusyMs);
        Near(50, stale.BusyOrHeldMs);
        Near(good.StarvedMs, stale.StarvedMs);

        Assert.Equal(BeginStamps.NotShown, default(BeginEvidence).Verdict);
        Assert.Equal(BeginStamps.NotShown, new BeginEvidence(2, 0).Verdict);
    }

    [Fact]
    public void WorkAcrossTheWindowsEdgesIsClipped()
    {
        QueueTimeline t = Run([Sub(1, "before", 80, 80, 90), Sub(2, "running", 95, 95, 120), Sub(3, "in", 130, 130, 220)], 100, 200);
        Assert.Empty(t.Distrust);
        Near(100, t.WallMs);
        Near(90, t.BusyMs);
        Near(10, t.Labels["in"].IdleMs);
        Assert.Equal(1, t.Submissions);
        AddsUp(t);

        QueueTimeline empty = Run([], 100, 200);
        Near(100, empty.Labels[QueueTimeline.WindowEnd].IdleMs);
    }

    [Fact]
    public void TheClockInterpolatesAConstantRateError()
    {
        // The GPU clock runs 0.15% fast, 1.5 ms a second: interpolation removes it, so it does not count as a change.
        QueueClock clock = GoodClock(t => t * 1.0015);
        Assert.Equal(Cpu(505), clock.ToCpu(Ticks(505 * 1.0015))!.Value, 1.0);
        ClockDrift drift = clock.Drift(Cpu(0), Cpu(1000));
        Assert.Equal(101, drift.Samples);
        Near(1.5, drift.OffsetMs);
        Near(0, drift.ChangeMs);
        Near(0, drift.MaxChangeMs);
        QueueTimeline t = Run([Sub(1, "a", 0, 0, 500 * 1.0015), Sub(2, "b", 600, 600 * 1.0015, 1000 * 1.0015)], 0, 1000, clock: clock);
        Assert.Empty(t.Distrust);
        Near(100, t.Labels["b"].IdleMs);
        Assert.Null(clock.ToCpu(0));
        // Outside the samples: at the nominal rate.
        Assert.Equal(Cpu(1002), GoodClock().ToCpu(Ticks(1002))!.Value, 1.0);
        clock.TrimBefore(Cpu(500));
        Assert.Equal(Cpu(500), clock.Samples[0].Cpu);
    }

    [Fact]
    public void AClockThatStopsWhileIdleIsNotTrusted()
    {
        // The GPU clock stands still for 8 ms from 200 on.
        QueueClock clock = GoodClock(t => t <= 200 ? t : Math.Max(200, t - 8));
        QueueTimeline t = Run([Sub(1, "a", 100, 100, 150), Sub(2, "b", 300, 292, 392)], 100, 400, clock: clock);
        Assert.InRange(t.Drift.MaxChangeMs, 7, 8);
        Assert.Contains(t.Distrust, r => r.Contains("rate changed"));
        var sb = new StringBuilder();
        t.Describe(sb);
        Assert.Contains("NOT TRUSTED", sb.ToString());
        Assert.DoesNotContain("gpu.busy", sb.ToString());
        Assert.DoesNotContain("gpu.idle.", sb.ToString());
    }

    [Fact]
    public void AClockThatStopsInEveryIntervalIsNotTrusted()
    {
        // 0.05 ms lost in every 10 ms: a constant rate as far as the samples show, but no oscillator is off by 0.5%.
        QueueTimeline t = Run([Sub(1, "a", 0, 0, 995)], 0, 1000, clock: GoodClock(t => t * 0.995));
        Near(0, t.Drift.ChangeMs);
        Assert.Contains(t.Distrust, r => r.Contains("nominal frequency"));
    }

    /// <summary>The queue is idle for 3% of the window, but every end stamp is 1 ms early: the estimate doubles, the
    /// bound by the fences does not, and the 5% between them stays undecided.</summary>
    [Fact]
    public void EarlyEndStampsRaiseTheEstimateButNotTheBound()
    {
        QueueSubmission[] subs = [.. Enumerable.Range(0, 10).Select(i =>
            Sub((ulong)i + 1, "route", 100 + 33 * i, 100 + 33 * i, 131 + 33 * i, seen: 132 + 33 * i))];
        QueueTimeline t = Run(subs, 100, 430);
        Assert.Empty(t.Distrust); // nothing contradicts the CPU
        Near(20, t.IdleMs);
        Near(10, t.FenceIdleMs);
        Assert.Equal(IdleVerdict.Undecided, t.Verdict);
        Assert.Equal(9, t.Labels["route"].EndToSeenMs.Count);
        Near(1, t.Labels["route"].EndToSeenMs.Min());
        var sb = new StringBuilder();
        t.Describe(sb);
        string text = sb.ToString();
        Assert.Contains("UNDECIDED", text);
        Assert.Contains("smallest 1.000", text);
        Assert.Equal(2, text.Split("at least").Length); // said of the bound by the fences only
    }

    [Fact]
    public void AnEndStampBeforeAFenceThatWasStillOpenIsNoIdleTime()
    {
        // The stamp says a ended at 110, but its fence was not complete when b was submitted at 130.
        QueueTimeline t = Run([Sub(1, "a", 100, 100, 110, seen: 135), Sub(2, "b", 130, 135, 200, drained: false)], 100, 200);
        Near(0, t.Labels["b"].IdleMs);
        Near(0, t.FenceIdleMs);
        Near(20, t.Unattributed[QueueTimeline.BeforeFence]);
        Assert.Equal(1, t.Violations);
        Near(20, t.WorstViolationMs);
        Assert.NotEmpty(t.Distrust);
        AddsUp(t);
    }

    [Fact]
    public void TheVerdictRestsOnTheBounds()
    {
        Assert.Equal(IdleVerdict.Above, Run([Sub(1, "a", 100, 100, 150, seen: 151), Sub(2, "b", 160, 160, 200)], 100, 200).Verdict);
        Assert.Equal(IdleVerdict.Below, Run([Sub(1, "a", 100, 100, 150, seen: 151), Sub(2, "b", 152, 152, 200)], 100, 200).Verdict);
        // Idle by the stamps only, or with time that may have been held back.
        Assert.Equal(IdleVerdict.Undecided, Run([Sub(1, "a", 100, 100, 150), Sub(2, "b", 160, 160, 200)], 100, 200).Verdict);
        Assert.Equal(IdleVerdict.Undecided, Run([Sub(1, "a", 100, null, 200)], 100, 200).Verdict);
        // The fences decide even where the stamps are not trusted.
        QueueTimeline untrusted = Run([Sub(1, "a", 100, 80, 85, seen: 151), Sub(2, "b", 160, 160, 200)], 100, 200);
        Assert.NotEmpty(untrusted.Distrust);
        Assert.Equal(IdleVerdict.Above, untrusted.Verdict);
    }

    [Fact]
    public void TheStarvedTimeIsBoundedWithoutBeginStamps()
    {
        // No begin stamps: idle time as a whole stays open, the time with nothing submitted does not. The call that
        // submits b (110 to 111) counts in the upper bound, and so does its overlap with a copy wait.
        QueueSubmission[] subs = [Sub(1, "a", 100, null, 108, seen: 109), Sub(2, "moe experts", 110, null, 150, after: 111, wait: 7, seen: 160),
            Sub(3, "a", 150, null, 200, drained: false)];
        QueueTimeline t = Run(subs, 100, 200, prior: default(BeginEvidence), waitEnd: _ => Cpu(130));
        Assert.Empty(t.Distrust);
        QueueLabel experts = t.Labels["moe experts"];
        Near(1, experts.SeenIdleMs);
        Near(3, experts.StarvedMostMs);
        Assert.Equal(IdleVerdict.Below, t.VerdictOf(experts));
        Near(3, t.StarvedMostMs);
        Assert.Equal(IdleVerdict.Below, t.StarvedVerdict);
        Assert.Equal(IdleVerdict.Undecided, t.Verdict);
    }

    [Fact]
    public void TheStarvedBoundHoldsWhereStampsAreMissingEarlyOrOffTheClock()
    {
        // The end of b is not known: c may have starved from b's submit on.
        QueueTimeline missing = Run([Sub(1, "a", 0, 0, 500), Sub(2, "b", 510, 510, null), Sub(3, "c", 530, 530, 535),
            Sub(4, "d", 533, 535, 1000)], 0, 1000);
        Assert.Empty(missing.Distrust);
        Near(10, missing.Labels["b"].StarvedMostMs);
        Near(20, missing.Labels["c"].StarvedMostMs);

        // An end stamp that the open fence contradicts leaves its gap in the bound.
        QueueTimeline early = Run([Sub(1, "a", 0, 0, 497, seen: 505), Sub(2, "b", 500, 505, 1000, drained: false)], 0, 1000);
        Assert.Empty(early.Distrust);
        Near(0, early.Labels["b"].IdleMs);
        Near(3, early.Labels["b"].StarvedMostMs);

        // The clock jumps by 0.15 ms between two samples: every end may be that much late.
        QueueTimeline jump = Run([Sub(1, "a", 0, 0, 500), Sub(2, "b", 510, 510, 1000)], 0, 1000, clock: GoodClock(t => t < 700 ? t : t + 0.15));
        Assert.Empty(jump.Distrust);
        Assert.InRange(jump.ClockErrorMs, 0.149, 0.152);
        Near(10 + jump.ClockErrorMs, jump.Labels["b"].StarvedMostMs);
        Assert.True(jump.StarvedMostMs >= jump.StarvedMs);

        // Not trusted: no upper bound.
        QueueTimeline broken = Run([Sub(1, "a", 100, 80, 85), Sub(2, "b", 101, 101, 200)], 100, 200);
        Assert.NotEmpty(broken.Distrust);
        Assert.Equal(IdleVerdict.Undecided, broken.StarvedVerdict);
        Assert.Equal(IdleVerdict.Undecided, broken.VerdictOf(broken.Labels["b"]));
    }

    [Fact]
    public void StampsThatContradictTheCpuAreNotTrusted()
    {
        // The first list ends 5 ms before its submit; the second 10 ms after its fence was seen completed.
        QueueTimeline t = Run([Sub(1, "a", 100, 80, 95), Sub(2, "b", 110, 110, 150, seen: 140)], 100, 200);
        Assert.Equal(2, t.Violations);
        Near(10, t.WorstViolationMs);
        Assert.Contains(t.Distrust, r => r.Contains("contradict"));

        // Within the tolerance of the calibration it counts as agreement.
        Assert.Equal(0, Run([Sub(1, "a", 100, 100, 150, seen: 149.95)], 100, 200).Violations);
    }

    [Fact]
    public void WithoutClockSamplesNothingIsClaimed()
    {
        QueueTimeline t = Run([Sub(1, "a", 100, 100, 110, seen: 111), Sub(2, "b", 150, 150, 160)], 100, 200, clock: new QueueClock(Gpu, Qpc));
        Assert.NotEmpty(t.Distrust);
        Near(0, t.BusyMs);
        Near(39, t.Labels["b"].SeenIdleMs); // needs no GPU clock

        var backwards = new QueueClock(Gpu, Qpc);
        backwards.Add(new ClockSample(1000, 1000));
        backwards.Add(new ClockSample(900, 2000));
        Assert.True(backwards.Broken);
        Assert.Null(backwards.ToCpu(950));
    }

    [Fact]
    public void TheReportNamesEveryPart()
    {
        var sb = new StringBuilder();
        Run([Sub(1, "a", 100, 100, 110), Sub(2, "moe experts", 160, 160, 170)], 100, 200).Describe(sb);
        string text = sb.ToString();
        Assert.Contains("gpu.busy ", text);
        Assert.Contains("gpu.idle.moe experts", text);
        Assert.Contains("gpu.idle.copy-join", text);
        Assert.Contains("mark the start of a list", text);
        Assert.DoesNotContain("NOT TRUSTED", text);
    }
}
