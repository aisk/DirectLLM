using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The adaptive loops on scripted times: a cold first run is never the stored result alone.</summary>
public class AdaptiveTimingTests
{
    [Fact]
    public void ASlowColdFirstUnitIsRunAgainAndTheFasterKept()
    {
        var times = new Queue<double>([2.0, 0.8]); // cold (compiles) then warm, both over SlowSeconds
        int calls = 0;
        double s = AdaptiveTiming.SecondsPerPass((_, _) => { calls++; return times.Dequeue(); }, units: 4,
            firstUnitShare: 0.25, maxSamples: 5, AdaptiveTiming.Statistic.Median);
        Assert.Equal(2, calls);
        Assert.Equal(0.8 / 0.25, s, 9);
    }

    [Fact]
    public void RepetitionsDiscardTheWarmUpAndSizeFromTheSecond()
    {
        var clock = new ManualClock();
        var counts = new List<int>();
        double s = AdaptiveTiming.SecondsPerRep(n =>
        {
            counts.Add(n);
            double t = counts.Count == 1 ? 0.4 : n * 1e-4; // the first repetition holds a 0.4 s compile
            clock.Advance(t);
            return t;
        }, maxReps: 50, maxSamples: 3, AdaptiveTiming.Statistic.Best, clock);
        Assert.Equal(1e-4, s, 9);
        Assert.Equal([1, 1], counts.Take(2));
        Assert.All(counts.Skip(2), n => Assert.Equal(50, n)); // sized from 1e-4 s: the cap
    }

    [Fact]
    public void ASlowRepetitionIsRecheckedNotStoredCold()
    {
        var times = new Queue<double>([3.0, 0.9]);
        double s = AdaptiveTiming.SecondsPerRep(_ => times.Dequeue(), maxReps: 300, maxSamples: 3,
            AdaptiveTiming.Statistic.Best);
        Assert.Equal(0.9, s, 9);
    }

    [Fact]
    public void ACompileInTheWarmUpPassLeavesTheSliceAndTheClockRampOut()
    {
        // A GPU of 0.6 ms passes: the warm-up pass compiles for 0.3 s of wall clock while the GPU idles and clocks
        // down, its timestamps small as ever; for the next 10 ms of work the passes read half as fast.
        var clock = new ManualClock();
        double workedAtRest = 0;
        int full = 0;
        double s = AdaptiveTiming.SecondsPerPass((_, count) =>
        {
            if (count == 14 && full++ == 0)
            {
                clock.Advance(0.3);
                return 1.2e-3;
            }
            double t = workedAtRest < 0.01 ? 1.2e-3 : 0.6e-3;
            workedAtRest += full > 0 ? t : 0;
            clock.Advance(t);
            return t;
        }, units: 14, firstUnitShare: 1.0 / 14, maxSamples: 10, AdaptiveTiming.Statistic.Median, clock);
        Assert.Equal(0.6e-3, s, 9);
        int settling = full - 1 - 10;
        Assert.InRange(settling, 9, 34); // all 10 samples were taken, after 20 ms of work
    }

    [Fact]
    public void AnIdleGapBetweenPassesDoesNotCountAsSettling()
    {
        // 1 ms passes with 2 ms of idle after each: 20 ms of wall clock would be 7 passes.
        var clock = new ManualClock();
        int runs = 0;
        AdaptiveTiming.SecondsPerPass((_, _) =>
        {
            runs++;
            clock.Advance(3e-3);
            return 1e-3;
        }, units: 1, firstUnitShare: 1, maxSamples: 3, AdaptiveTiming.Statistic.Median, clock);
        Assert.InRange(runs, 1 + 16 + 3, 1 + 21 + 3); // settling stops at the wall-clock slice, 17 passes
    }

    [Fact]
    public void ASlowDeviceSettlesInOnePassAndTakesTheMinimumSamples()
    {
        var clock = new ManualClock();
        int runs = 0;
        double s = AdaptiveTiming.SecondsPerPass((_, _) =>
        {
            runs++;
            clock.Advance(0.08);
            return 0.08;
        }, units: 4, firstUnitShare: 0.25, maxSamples: 10, AdaptiveTiming.Statistic.Median, clock);
        Assert.Equal(0.08, s, 9);
        Assert.Equal(1 + 1 + 1 + AdaptiveTiming.MinSamples, runs); // unit 0, warm-up, settling, samples
    }

    [Fact]
    public void CpuWorkDoesNotSettle()
    {
        var clock = new ManualClock();
        int runs = 0;
        double Work()
        {
            runs++;
            clock.Advance(1e-3);
            return 1e-3;
        }
        AdaptiveTiming.SecondsPerPass((_, _) => Work(), units: 1, firstUnitShare: 1, maxSamples: 3,
            AdaptiveTiming.Statistic.Best, clock, settle: false);
        Assert.Equal(1 + 3, runs);
        runs = 0;
        AdaptiveTiming.SecondsPerRep(_ => Work(), maxReps: 1, maxSamples: 3, AdaptiveTiming.Statistic.Best, clock, settle: false);
        Assert.Equal(2 + 3, runs);
    }

    [Fact]
    public void ARunWithoutATimeEndsWithNaN()
    {
        var clock = new ManualClock();
        double s = AdaptiveTiming.SecondsPerPass((_, _) =>
        {
            clock.Advance(1e-3);
            return double.NaN;
        }, units: 1, firstUnitShare: 1, maxSamples: 3, AdaptiveTiming.Statistic.Median, clock);
        Assert.True(double.IsNaN(s));
    }

    /// <summary>A wall clock the scripted runs advance.</summary>
    private sealed class ManualClock : TimeProvider
    {
        private long _ticks;

        public override long TimestampFrequency => 1_000_000_000;

        public override long GetTimestamp() => _ticks;

        public void Advance(double seconds) => _ticks += (long)(seconds * TimestampFrequency);
    }
}
