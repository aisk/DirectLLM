using DirectLLM.Gpu;

namespace DirectLLM.Tests;

/// <summary>The reuse figures of debug key qsa-trace on hand-made selections.</summary>
public class QsaPoolTraceTests
{
    [Fact]
    public void ReuseIsCountedByAgeAndByTier()
    {
        // Ratio 4; 64 pools and more, so the tiers hold 8, 16 and 32 pools.
        QsaRow[] warm = [new(255, [0, 1])];
        QsaRow[] run = [new(256, [0, 2]), new(257, [0, 2]), new(258, [1, 63])];
        QsaReuse r = QsaPoolTrace.Analyze(warm, run, 4);
        Assert.Equal((256, 3, 64, 2.0, 4), (r.From, r.Tokens, r.Pools, r.Selected, r.Touched));
        Assert.Equal(3 / 6.0, r.Last1, 9);  // 0 and then 0, 2
        Assert.Equal(4 / 6.0, r.Last16, 9); // and 1, three tokens old
        Assert.Equal(4 / 6.0, r.Last64, 9);
        // The tier starts with the newest pools (63 among them) and the warm row; only pool 2 is missed, once.
        Assert.Equal([5 / 6.0, 5 / 6.0, 5 / 6.0], r.Lru);
        Assert.Equal([1, 1, 1], r.WorstMiss);
        Assert.Equal([1.0, 1.0, 1.0], r.Fixed);
    }

    [Fact]
    public void TheTierEvictsTheLeastRecentlyUsedPool()
    {
        // 16 pools: the tiers hold 2, 4 and 8. Three pools in turn never stay in the smallest one.
        QsaRow[] run = [.. Enumerable.Range(0, 9).Select(i => new QsaRow(63, [i % 3]) with { Position = 63 })];
        QsaReuse r = QsaPoolTrace.Analyze([], run, 4);
        Assert.Equal([0, 6 / 9.0, 6 / 9.0], r.Lru);
        Assert.Equal(6 / 9.0, r.Fixed[0], 9);
    }

    [Fact]
    public void ABatchsUnionIsCountedPerWindow()
    {
        // 64 pools; the newest eighth starts at 56, the newest half at 32.
        QsaRow[] rows = [new(252, [0, 40]), new(253, [0, 60]), new(254, [0, 60]), new(255, [1, 60])];
        Assert.Equal(["255,1,64,2,1.3,1.3,1", "255,2,64,3,2,2,1.5", "255,4,64,4,3,3,2"],
            QsaPoolTrace.BatchLines(rows, 4));
    }
}
