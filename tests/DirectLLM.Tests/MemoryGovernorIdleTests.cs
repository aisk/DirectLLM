using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;
using static DirectLLM.Tests.MemoryGovernorFakes;

namespace DirectLLM.Tests;

/// <summary>The governor's idle check (a step of the engine's background scheduler, whose idle definition
/// <see cref="EngineBackgroundTests"/> covers): sampling, signals and growing back while no forward pass runs.</summary>
[Collection(MemoryGovernorFakes.Collection)]
public class MemoryGovernorIdleTests
{
    [Fact]
    public void AnIdleEngineSamplesAndDropsDemotedPagesWithoutAForwardPass()
    {
        var (g, probe, cache, clock, log) = Create();
        int samples = probe.Samples;
        clock.Advance(0.5);
        Assert.True(g.OnIdle()); // within the first sample interval: nothing yet
        Assert.Equal(samples, probe.Samples);
        clock.Advance(0.6);
        Assert.True(g.OnIdle());
        Assert.Equal(samples + 1, probe.Samples);

        // Another process takes memory while nothing runs: the next idle check drops the pages.
        cache.Slow.UnionWith([10, 11]);
        probe.Next = Idle with { KmtDemoted = 2 * GiB };
        Assert.True(g.OnIdle()); // within the sample interval: nothing yet
        Assert.Equal(12, cache.LiveUnits);
        clock.Advance(1);
        Assert.True(g.OnIdle());
        Assert.Equal(10, cache.LiveUnits);
        Assert.Contains("pages 10,11", log[^1]);
    }

    [Fact]
    public void AnIdleEngineRunsNoPeriodicProbeButReactsToASignal()
    {
        var (g, probe, cache, clock, _) = Create();
        for (int i = 0; i < 90; i++)
        {
            clock.Advance(1);
            g.OnIdle();
        }
        Assert.Equal(0, cache.Probes);
        // A forward pass after that long gets its periodic probe at its first sample.
        clock.Advance(1);
        g.OnStepBoundary();
        Assert.Equal(1, cache.Probes);
        // Within the interval, a signal (budget change, low memory) samples at the next idle tick.
        clock.Advance(3.5);
        Assert.True(g.OnIdle());
        int samples = probe.Samples;
        clock.Advance(0.1);
        g.OnIdle();
        Assert.Equal(samples, probe.Samples);
        probe.Signal = true;
        g.OnIdle();
        Assert.Equal(samples + 1, probe.Samples);
    }

    [Fact]
    public void PagesDroppedUnderPressureGrowBackWhileIdleWithoutMisses()
    {
        var (g, probe, cache, clock, log) = Create(pages: 4);
        cache.Misses = false; // nothing ran since the load
        cache.Slow.UnionWith([2, 3]);
        probe.Next = Idle with { KmtDemoted = 2 * GiB };
        clock.Advance(3.5);
        Assert.True(g.OnIdle());
        Assert.Equal(2, cache.LiveUnits);
        cache.Slow.Clear();
        // The other program exits; after the quiet period the dropped pages come back, one per grow interval.
        probe.Next = Released;
        for (int i = 0; i < 40; i++)
        {
            clock.Advance(1);
            g.OnIdle();
        }
        Assert.Equal(4, cache.LiveUnits);
        Assert.Contains("grew fake cache by page 3", log[^1]);
        // Owed pages are back: without misses, nothing more is grown (and pages released for a KV cache are not
        // owed: GovernorDoesNotGrowWithoutMissesOrFreeMemory).
        Assert.Equal(2, cache.GrowCalls);
    }

    [Fact]
    public void TheIdleCheckEndsWithTheGovernorItsProbeOrThePolicy()
    {
        var (g, _, _, clock, _) = Create();
        clock.Advance(3);
        Assert.True(g.OnIdle());
        g.Dispose();
        Assert.False(g.OnIdle()); // the engine drops its idle check

        var off = new MemoryGovernor(new FakeProbe { Next = Idle }, new MemoryPolicy { Enabled = false }, _ => { });
        Assert.False(off.OnIdle());

        var throwing = new ThrowingProbe();
        var failed = new MemoryGovernor(throwing, new MemoryPolicy { Enabled = true }, _ => { }, () => clock.Now);
        throwing.Throw = true;
        clock.Advance(2);
        Assert.True(failed.OnIdle()); // the failing sample stops the governor with a warning
        Assert.False(failed.OnIdle());
    }
}
