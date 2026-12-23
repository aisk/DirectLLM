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
        double after = -1, ulong wait = 0, double seen = 0) => new()
        {
            Label = label,
            Fence = fence,
            Before = Cpu(before),
            After = Cpu(after < 0 ? before : after),
            WaitFence = wait,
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
        // The GPU clock runs 0.05% fast: a disagreement of 5 us per 10 ms, 0.5 ms a second, which interpolation removes.
        QueueClock clock = GoodClock(t => t * 1.0005);
        Assert.Equal(Cpu(505), clock.ToCpu(Ticks(505 * 1.0005))!.Value, 1.0);
        ClockDrift drift = clock.Drift(Cpu(0), Cpu(1000));
        Assert.Equal(101, drift.Samples);
        Near(0.005, drift.MaxMs);
        Near(0.5, drift.SumMs);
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
        Near(8, t.Drift.MaxMs);
        Assert.Contains(t.Distrust, r => r.Contains("drifted"));
        var sb = new StringBuilder();
        t.Describe(sb);
        Assert.Contains("NOT TRUSTED", sb.ToString());
        Assert.DoesNotContain("gpu.busy", sb.ToString());
        Assert.DoesNotContain("gpu.idle.", sb.ToString());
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
