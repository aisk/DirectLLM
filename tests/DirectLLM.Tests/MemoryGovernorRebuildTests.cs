using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;
using static DirectLLM.Tests.MemoryGovernorFakes;

namespace DirectLLM.Tests;

/// <summary>The layer rebuild: its signal, its refusals and the monitor that waits for it.</summary>
[Collection(MemoryGovernorFakes.Collection)]
public class MemoryGovernorRebuildTests
{
    [Fact]
    public void RebuildSignalNeedsCriticalDemotionOrNoPageLeft()
    {
        var p = new MemoryPolicy { Rebuild = true };
        Assert.Null(p.RebuildSignal(Idle, 4));
        Assert.Null(p.RebuildSignal(Idle with { KmtDemoted = GiB, KmtDemotedCritical = 128UL << 20 }, 4));
        Assert.Contains("dense weights", p.RebuildSignal(Idle with { KmtDemoted = GiB, KmtDemotedCritical = 300UL << 20 }, 4));
        // Cache-class memory demoted: the cache's own business while it has pages, a rebuild's when none is left.
        Assert.Null(p.RebuildSignal(Idle with { KmtDemoted = GiB, KmtDemotedCritical = 0 }, 2));
        Assert.Contains("no expert-cache page", p.RebuildSignal(Idle with { KmtDemoted = GiB, KmtDemotedCritical = 0 }, 0));
    }

    [Fact]
    public void RebuildRefusalKeepsWorkingModelsAndHoldsTheDeadBand()
    {
        var p = new MemoryPolicy { Rebuild = true };
        MemorySnapshot pressure = Idle with { KmtDemoted = 2 * GiB, KmtDemotedCritical = GiB };
        // Fewer layers: a plan with fewer (but some) layers whose estimate beats the measured speed.
        Assert.Null(p.RebuildRefusal(false, 48, Plan(30, 40), null, 12, pressure));
        Assert.Null(p.RebuildRefusal(false, 48, Plan(30, 40), null, null, pressure));
        Assert.Contains("keeps 48", p.RebuildRefusal(false, 48, Plan(48, 70), null, 12, pressure));
        Assert.Contains("no layer", p.RebuildRefusal(false, 48, Plan(0, 10), null, 5, pressure));
        Assert.Contains("does not beat", p.RebuildRefusal(false, 48, Plan(30, 11), null, 12, pressure));
        Assert.Contains("no GPU plan", p.RebuildRefusal(false, 48, null, null, 12, pressure));
        // More layers: the plan that leaves the dead band free must add layers too, and nothing may be demoted.
        Assert.Null(p.RebuildRefusal(true, 30, Plan(48, 70), Plan(40, 60), 40, Idle));
        Assert.Contains("no more than 30", p.RebuildRefusal(true, 30, Plan(36, 45), Plan(30, 40), 40, Idle));
        Assert.Contains("demoted", p.RebuildRefusal(true, 30, Plan(48, 70), Plan(40, 60), 40, pressure));
        Assert.Contains("does not beat", p.RebuildRefusal(true, 30, Plan(48, 39), Plan(40, 38), 40, Idle));
    }

    [Fact]
    public void RebuildMonitorWaitsForThreeSamplesAndAQuietPeriod()
    {
        var clock = new Clock();
        var policy = new MemoryPolicy { Rebuild = true };
        var m = new LayerRebuildMonitor(policy, () => clock.Now);
        MemorySnapshot pressure = Idle with { KmtDemoted = 2 * GiB, KmtDemotedCritical = GiB };
        m.OnSample(pressure, 0, 48, 48);
        m.OnSample(pressure, 0, 48, 48);
        Assert.Null(m.Pending);
        m.OnSample(Idle, 0, 48, 48); // the streak breaks
        m.OnSample(pressure, 0, 48, 48);
        m.OnSample(pressure, 0, 48, 48);
        Assert.Null(m.Pending);
        m.OnSample(pressure, 0, 48, 48);
        RebuildRequest fewer = Assert.IsType<RebuildRequest>(m.Pending);
        Assert.False(fewer.More);
        m.Rebuilt(false);
        Assert.Equal(1, m.Fewer);

        // Memory is back, but more layers wait for the quiet period, and for the dead band of free VRAM.
        MemorySnapshot free = Idle with { AdapterDedicatedUsed = 8 * GiB };
        m.OnSample(free, 0, 30, 48);
        Assert.Null(m.Pending);
        clock.Advance(policy.RebuildQuiet.TotalSeconds + 1);
        m.OnSample(Idle with { AdapterDedicatedUsed = 15 * GiB }, 0, 30, 48); // 1 GiB free: under the band
        Assert.Null(m.Pending);
        m.OnSample(free, 0, 30, 48);
        RebuildRequest more = Assert.IsType<RebuildRequest>(m.Pending);
        Assert.True(more.More);
        // A refused request is not asked again before the retry interval.
        m.Refused(more);
        m.OnSample(free, 0, 30, 48);
        Assert.Null(m.Pending);
        clock.Advance(policy.RebuildRetry.TotalSeconds + 1);
        m.OnSample(free, 0, 30, 48);
        Assert.True(m.Pending?.More);
        m.Rebuilt(true);

        // Fewer layers again within GrowSurvival of the rebuild to more: the quiet period doubles.
        clock.Advance(60);
        for (int i = 0; i < 3; i++)
        {
            m.OnSample(pressure, 0, 48, 48);
        }
        Assert.False(m.Pending?.More);
        m.Rebuilt(false);
        Assert.Equal(policy.RebuildQuiet * 2, m.Quiet);
        // Off: nothing is asked.
        var off = new LayerRebuildMonitor(new MemoryPolicy(), () => clock.Now);
        for (int i = 0; i < 5; i++)
        {
            off.OnSample(pressure, 0, 48, 48);
        }
        Assert.Null(off.Pending);
    }

    [Fact]
    public void RebuildRefusalsBackOffAreSaidOnceAndIgnoreAStaleMeasurement()
    {
        var clock = new Clock();
        var policy = new MemoryPolicy { Rebuild = true };
        var m = new LayerRebuildMonitor(policy, () => clock.Now);
        m.Measured = 70; // a reply before the pressure
        clock.Advance(10);
        MemorySnapshot pressure = Critical with { KmtDemotedCritical = GiB };
        for (int i = 0; i < 3; i++)
        {
            clock.Advance(1);
            m.OnSample(pressure, 0, 48, 48);
        }
        RebuildRequest first = Assert.IsType<RebuildRequest>(m.Pending);
        Assert.False(first.Again);
        Assert.Null(m.MeasuredFor(first)); // measured before the pressure began
        m.Measured = 20; // a reply under the pressure
        Assert.Equal(20, m.MeasuredFor(first));

        Assert.True(m.Refused(first, "its estimate does not beat the measured 20"));
        Assert.Equal(policy.RebuildRetry, m.Retry(false));
        // The pressure holds: asked again after the retry, marked as a repeat, and the same reason is not new.
        clock.Advance(policy.RebuildRetry.TotalSeconds + 1);
        for (int i = 0; i < 3; i++)
        {
            clock.Advance(1);
            m.OnSample(pressure, 0, 48, 48);
        }
        RebuildRequest again = Assert.IsType<RebuildRequest>(m.Pending);
        Assert.True(again.Again);
        Assert.Equal(20, m.MeasuredFor(again)); // the pressure began before the refusal
        Assert.False(m.Refused(again, "its estimate does not beat the measured 20"));
        Assert.Equal(policy.RebuildRetry * 2, m.Retry(false));
        // Not asked within the doubled wait.
        clock.Advance(policy.RebuildRetry.TotalSeconds + 1);
        for (int i = 0; i < 3; i++)
        {
            clock.Advance(1);
            m.OnSample(pressure, 0, 48, 48);
        }
        Assert.Null(m.Pending);
        // The pressure ends: the back-off and the repeat mark start over.
        m.OnSample(Idle, 0, 48, 48);
        Assert.Equal(policy.RebuildRetry, m.Retry(false));
        clock.Advance(policy.RebuildRetry.TotalSeconds * 2);
        for (int i = 0; i < 3; i++)
        {
            clock.Advance(1);
            m.OnSample(pressure, 0, 48, 48);
        }
        Assert.False(m.Pending?.Again);
    }
}
