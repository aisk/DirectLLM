using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;
using static DirectLLM.Tests.MemoryGovernorFakes;

namespace DirectLLM.Tests;

/// <summary>Shrink level 3: persistent critical demotion releases the optional reservations (DirectML attention,
/// the prefill stream, a prefill-only cache) before any layer, and restores them.</summary>
[Collection(MemoryGovernorFakes.Collection)]
public class MemoryGovernorLevelThreeTests
{
    [Fact]
    public void PersistentCriticalDemotionReleasesTheReservationsBeforeAnyLayer()
    {
        var (g, probe, cache, clock, log) = Create(pages: 4);
        var dml = new FakeReservation(300UL << 20);
        var stream = new FakeReservation(200UL << 20);
        g.Register(new ReservationMemory("DirectML attention", dml));
        g.Register(new ReservationMemory("prefill stream", stream));
        Assert.Equal(4, g.LiveCachePages); // reservations are not pages
        var monitor = new LayerRebuildMonitor(new MemoryPolicy { Rebuild = true }, () => clock.Now);
        g.Sampled = s => monitor.OnSample(s, g.LiveCachePages, 48, 48, g.OptionalReleases);

        // Dense weights and KV in system memory: the cache cannot absorb it; three samples in a row release level 3.
        probe.Next = Critical;
        for (int i = 0; i < 2; i++)
        {
            clock.Advance(1.1);
            g.OnStepBoundary();
        }
        Assert.True(dml.Held);
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.False(dml.Held);
        Assert.False(stream.Held);
        Assert.Equal(4, cache.LiveUnits); // the cache's pages are not level 3
        Assert.Equal(1, g.OptionalReleases);
        Assert.Contains(log, l => l.Contains("released DirectML attention (0.3 GiB") && l.Contains("before any GPU layer"));
        Assert.Contains(log, l => l.Contains("released prefill stream"));
        Assert.Null(monitor.Pending); // the layers wait: the count starts again

        // Still demoted three samples later: nothing optional is left, so the rebuild is asked for.
        for (int i = 0; i < 2; i++)
        {
            clock.Advance(1.1);
            g.OnStepBoundary();
        }
        Assert.Null(monitor.Pending);
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.False(monitor.Pending?.More);
        Assert.Equal(1, g.OptionalReleases);

        // Memory comes back: after the quiet period the reservations return under the grow rules, one per check.
        probe.Next = Released;
        for (int i = 0; i < 40; i++)
        {
            clock.Advance(1);
            g.OnStepBoundary();
        }
        Assert.True(dml.Held);
        Assert.True(stream.Held);
        Assert.Contains(log, l => l.Contains("grew DirectML attention by reservation 0"));
    }

    [Fact]
    public void APrefillOnlyCacheIsLevelThreeAndAFailedRestoreBacksOff()
    {
        var (g, probe, cache, clock, log) = Create(pages: 2);
        var prefill = new FakeCache(2) { Name = "prefill cache", Optional = true };
        g.Register(prefill);
        var dml = new FakeReservation(256UL << 20) { RestoreFails = "out of video memory" };
        g.Register(new ReservationMemory("DirectML attention", dml));
        probe.Next = Critical;
        for (int i = 0; i < 3; i++)
        {
            clock.Advance(1.1);
            g.OnStepBoundary();
        }
        Assert.Equal(0, prefill.LiveUnits);
        Assert.Equal(2, cache.LiveUnits);
        Assert.False(dml.Held);
        probe.Next = Released;
        for (int i = 0; i < 40; i++)
        {
            clock.Advance(1);
            g.OnStepBoundary();
        }
        Assert.Equal(2, prefill.LiveUnits);
        Assert.Contains(log, l => l.Contains("could not grow DirectML attention (out of video memory)"));
        Assert.True(g.GrowQuiet(g.Items.Single(i => i.Name == "DirectML attention")) > TimeSpan.FromSeconds(30));
    }

    [Fact]
    public void ARebuildMonitorRestartsItsCountWhenLevelThreeActed()
    {
        var clock = new Clock();
        var m = new LayerRebuildMonitor(new MemoryPolicy { Rebuild = true }, () => clock.Now);
        m.OnSample(Critical, 0, 48, 48, 0);
        m.OnSample(Critical, 0, 48, 48, 0);
        m.OnSample(Critical, 0, 48, 48, 1); // the governor released the optional items on this sample
        Assert.Null(m.Pending);
        m.OnSample(Critical, 0, 48, 48, 1);
        m.OnSample(Critical, 0, 48, 48, 1);
        Assert.Null(m.Pending);
        m.OnSample(Critical, 0, 48, 48, 1);
        Assert.NotNull(m.Pending);
    }

    [Fact]
    public void LevelThreeNeedsTwoSampleIntervalsAndTheElasticSignalAThreshold()
    {
        var p = new MemoryPolicy();
        // A few MiB below the high class with no page left is noise.
        Assert.Null(p.RebuildSignal(Idle with { KmtDemoted = 16UL << 20, KmtDemotedCritical = 0 }, 0));
        Assert.NotNull(p.RebuildSignal(Idle with { KmtDemoted = p.DemotedStep, KmtDemotedCritical = 0 }, 0));

        var (g, probe, _, clock, _) = Create(pages: 2);
        var dml = new FakeReservation(256UL << 20);
        g.Register(new ReservationMemory("DirectML attention", dml));
        probe.Next = Critical;
        // Signals force three samples within a second: not yet.
        for (int i = 0; i < 4; i++)
        {
            clock.Advance(0.3);
            probe.Signal = true;
            g.OnStepBoundary();
        }
        Assert.True(dml.Held);
        clock.Advance(1.5); // two intervals since the first demoted sample
        g.OnStepBoundary();
        Assert.False(dml.Held);
    }
}
