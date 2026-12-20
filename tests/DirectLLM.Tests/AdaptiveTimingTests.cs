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
        var counts = new List<int>();
        double s = AdaptiveTiming.SecondsPerRep(n =>
        {
            counts.Add(n);
            return counts.Count == 1 ? 0.4 : n * 1e-4; // the first repetition holds a 0.4 s compile
        }, maxReps: 50, maxSamples: 3, AdaptiveTiming.Statistic.Best);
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
}
