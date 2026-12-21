using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;
using static DirectLLM.Tests.MemoryGovernorFakes;

namespace DirectLLM.Tests;

/// <summary>The memory governor's policy and bookkeeping with a scripted probe and a fake elastic item (no GPU):
/// the signals, the D3DKMT layout check, sampling and dropping demoted pages, events and residency priorities.
/// </summary>
[Collection(MemoryGovernorFakes.Collection)]
public class MemoryGovernorTests
{
    [Fact]
    public void PolicyTriggersOnEachSignal()
    {
        var p = new MemoryPolicy();
        MemorySnapshot best = Idle;
        TimeSpan soon = TimeSpan.FromSeconds(1);
        Assert.Null(p.Decide(Idle, best, soon));
        Assert.Contains("D3DKMT", p.Decide(Idle with { KmtDemoted = GiB }, best, soon));
        Assert.Null(p.Decide(Idle with { KmtDemoted = 32UL << 20 }, best, soon)); // below the step
        Assert.Contains("shared", p.Decide(Idle with { ProcessShared = GiB }, best, soon));
        Assert.Contains("exceeds the budget", p.Decide(Idle with { VramBudget = 12 * GiB }, best, soon));
        Assert.Contains("physically free", p.Decide(Idle with { AdapterDedicatedUsed = 16 * GiB - (100UL << 20) }, best, soon));
        Assert.Equal("periodic check", p.Decide(Idle, best, p.VerifyInterval));
        // Transitions only: a budget already below usage at the reference does not trigger again.
        MemorySnapshot over = Idle with { VramBudget = 12 * GiB };
        Assert.Null(p.Decide(over, over, soon));
    }

    [Fact]
    public void PolicyIgnoresMissingSignals()
    {
        var p = new MemoryPolicy();
        var bare = new MemorySnapshot { VramBudget = 15 * GiB, VramUsage = 13 * GiB };
        Assert.Null(p.Decide(bare, bare, TimeSpan.FromSeconds(2)));
        Assert.Equal("periodic check", p.Decide(bare, bare, TimeSpan.FromMinutes(1)));
    }

    [Fact]
    public void PolicyProbesWhenD3dkmtStartsWithDemotedBytes()
    {
        // The layout check passed only after load: the best state has no D3DKMT figure, the new one shows demotion.
        var p = new MemoryPolicy();
        MemorySnapshot before = Idle with { KmtDemoted = null, KmtDemotedCritical = null };
        Assert.Contains("D3DKMT", p.Decide(Idle with { KmtDemoted = GiB }, before, TimeSpan.FromSeconds(1)));
        Assert.Null(p.Decide(Idle, before, TimeSpan.FromSeconds(1)));
    }

    [Fact]
    public void KmtLayoutCheckAcceptsMatchingNumbers()
    {
        // Idle RX 6800: the kernel's record equals DXGI's.
        Assert.True(KmtStatistics.Check(Kmt(15_000 * MiB, 9_000 * MiB), (15_000 * MiB, 9_000 * MiB),
            (15_000 * MiB, 9_000 * MiB), out string? why), why);
        // Another thread allocated 1 GiB between the two DXGI samples: either sample may match.
        Assert.True(KmtStatistics.Check(Kmt(15_000 * MiB, 10_024 * MiB), (15_000 * MiB, 9_000 * MiB),
            (15_000 * MiB, 10_024 * MiB), out why), why);
    }

    [Fact]
    public void KmtLayoutCheckAllowsForDemotedBytes()
    {
        // Recorded with another program holding 4.4 GiB: kernel usage 8942 MiB against DXGI's 9781 MiB right after
        // Windows demoted part of a page. DXGI keeps demoted bytes charged to the local group.
        (ulong, ulong) dxgi = (10_200 * MiB, 9_781 * MiB);
        Assert.False(KmtStatistics.Check(Kmt(10_200 * MiB, 8_942 * MiB), dxgi, dxgi, out string? why));
        Assert.Contains("8942", why);
        Assert.True(KmtStatistics.Check(Kmt(10_200 * MiB, 8_942 * MiB, demoted: 839 * MiB), dxgi, dxgi, out why), why);
        // A whole 1 GiB page demoted while DXGI's figure has only part of it moved: still inside usage + demoted.
        Assert.True(KmtStatistics.Check(Kmt(10_200 * MiB, 8_942 * MiB, demoted: 1024 * MiB), dxgi, dxgi, out why), why);
        // A driver whose kernel usage already counts the demoted bytes.
        Assert.True(KmtStatistics.Check(Kmt(10_200 * MiB, 9_781 * MiB, demoted: 1024 * MiB), dxgi, dxgi, out why), why);
    }

    [Fact]
    public void KmtLayoutCheckRejectsWrongNumbers()
    {
        (ulong, ulong) dxgi = (15_000 * MiB, 9_000 * MiB);
        // Zero budget, a budget off by 1 GiB, usage far from DXGI's either way.
        Assert.False(KmtStatistics.Check(Kmt(0, 9_000 * MiB), dxgi, dxgi, out _));
        Assert.False(KmtStatistics.Check(Kmt(14_000 * MiB, 9_000 * MiB), dxgi, dxgi, out _));
        Assert.False(KmtStatistics.Check(Kmt(15_000 * MiB, 7_000 * MiB), dxgi, dxgi, out _));
        Assert.False(KmtStatistics.Check(Kmt(15_000 * MiB, 11_000 * MiB), dxgi, dxgi, out _));
        // Demoted bytes do not excuse usage above DXGI's, and cannot exceed what DXGI charges the process
        // (a field read from the wrong offset).
        Assert.False(KmtStatistics.Check(Kmt(15_000 * MiB, 11_000 * MiB, demoted: 4_000 * MiB), dxgi, dxgi, out _));
        Assert.False(KmtStatistics.Check(Kmt(15_000 * MiB, 9_000 * MiB, demoted: 40_000 * MiB), dxgi, dxgi, out _));
    }

    [Fact]
    public void BestKeepsTheLowestDemotedAndShared()
    {
        MemorySnapshot best = MemoryPolicy.Best(Idle with { KmtDemoted = GiB, ProcessShared = 2 * GiB }, Idle);
        Assert.Equal(0UL, best.KmtDemoted);
        Assert.Equal(GiB / 8, best.ProcessShared);
        // A fall then a rise still counts as a rise against the best.
        Assert.NotNull(new MemoryPolicy().Decide(Idle with { KmtDemoted = GiB }, best, TimeSpan.Zero));
    }

    [Fact]
    public void GovernorSamplesOncePerIntervalAndDropsDemotedPages()
    {
        var (g, probe, cache, clock, log) = Create();
        int samples = probe.Samples;
        g.OnStepBoundary(); // within the first second: nothing
        Assert.Equal(samples, probe.Samples);
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.Equal(samples + 1, probe.Samples);
        Assert.Equal(0, cache.Probes);

        // Another process takes memory: pages 10 and 11 are demoted, D3DKMT sees 2 GiB.
        cache.Slow.UnionWith([10, 11]);
        probe.Next = Idle with { KmtDemoted = 2 * GiB, ProcessShared = 2 * GiB };
        g.OnStepBoundary(); // same second: not yet
        Assert.Equal(0, cache.Probes);
        clock.Advance(1);
        g.OnStepBoundary();
        Assert.Equal(1, cache.Probes);
        Assert.Equal(10, cache.LiveUnits);
        Assert.Equal(2, g.UnitsReleased);
        Assert.Equal(2 * GiB, g.BytesReleased);
        Assert.Single(log);
        Assert.Contains("pages 10,11", log[0]);
        Assert.Contains("D3DKMT", log[0]);

        // The demoted pages are gone: the signals fall back and nothing happens.
        probe.Next = Idle;
        clock.Advance(1);
        g.OnStepBoundary();
        Assert.Equal(1, cache.Probes);
        MemoryStatus s = g.Status();
        Assert.Equal(10, s.Items[0].LiveUnits);
        Assert.Equal(1, s.Checks);
        Assert.Contains("10/12 pages", s.Describe());
    }

    [Fact]
    public void GovernorKeepsSlowPagesWhenTheKernelReportsNothingDemoted()
    {
        var (g, probe, cache, clock, log) = Create();
        cache.Slow.Add(3);
        clock.Advance(31); // periodic check
        g.OnStepBoundary();
        Assert.Equal(1, cache.Probes);
        Assert.Equal(12, cache.LiveUnits);
        Assert.Contains(log, l => l.Contains("kept"));
        // Without D3DKMT (null) the probe is trusted.
        probe.Next = Idle with { KmtDemoted = null };
        clock.Advance(31);
        g.OnStepBoundary();
        Assert.Equal(11, cache.LiveUnits);
    }

    [Fact]
    public void GovernorChecksPeriodicallyAndCanBeDisabled()
    {
        var (g, _, cache, clock, _) = Create();
        for (int i = 0; i < 29; i++)
        {
            clock.Advance(1);
            g.OnStepBoundary();
        }
        Assert.Equal(0, cache.Probes);
        clock.Advance(1.5);
        g.OnStepBoundary();
        Assert.Equal(1, cache.Probes);

        var probe = new FakeProbe { Next = Idle };
        var off = new MemoryGovernor(probe, new MemoryPolicy { Enabled = false }, _ => { }, () => clock.Now);
        var c2 = new FakeCache(4);
        off.Register(c2);
        probe.Next = Idle with { KmtDemoted = 4 * GiB };
        c2.Slow.Add(0);
        clock.Advance(60);
        off.OnStepBoundary();
        Assert.Equal(0, c2.Probes);
        Assert.False(off.Status().Enabled);
    }

    [Fact]
    public void ReleaseShrinksFromTheEnd()
    {
        var (g, _, cache, _, log) = Create(pages: 3);
        Assert.Equal(GiB, g.Release(1, "a new KV cache"));
        Assert.Equal([true, true, false], cache.Live);
        Assert.Equal(2 * GiB, g.Release(2 * GiB, "test"));
        Assert.Equal(0UL, g.Release(1, "test")); // nothing left
        Assert.Equal(2, log.Count);
    }

    [Fact]
    public void AFailingProbeStopsTheGovernorWithoutThrowing()
    {
        var probe = new ThrowingProbe();
        var clock = new Clock();
        var log = new List<string>();
        var g = new MemoryGovernor(probe, new MemoryPolicy { Enabled = true }, log.Add, () => clock.Now);
        g.Register(new FakeCache(2));
        probe.Throw = true;
        clock.Advance(2);
        g.OnStepBoundary();
        Assert.Contains(log, l => l.Contains("memory governor stopped"));
        Assert.False(g.Status().Enabled);
    }

    [Fact]
    public void ActionsAreEventsWithASequenceAndTheLastOnesAreKept()
    {
        var (g, probe, cache, clock, _) = Create(pages: 4);
        var seen = new List<MemoryEvent>();
        g.Event += seen.Add;
        cache.Slow.Add(3);
        probe.Next = Idle with { KmtDemoted = GiB, KmtDemotedCritical = GiB / 2 };
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.Equal(2, seen.Count);
        Assert.Equal(MemoryEventKind.Shrink, seen[0].Kind);
        Assert.Equal("fake cache", seen[0].Item);
        Assert.Equal(MemoryTier.Vram, seen[0].Tier);
        Assert.Equal(GiB, seen[0].Bytes);
        Assert.Equal((3, 4), (seen[0].LiveUnits, seen[0].Units));
        Assert.Equal(MemoryEventKind.Warning, seen[1].Kind);
        Assert.Null(seen[1].Item);
        Assert.Equal([1L, 2L], seen.Select(e => e.Sequence));
        // A handler that throws does not stop the governor.
        g.Event += _ => throw new InvalidOperationException("handler");
        for (int i = 0; i < MemoryGovernor.MaxEvents + 5; i++)
        {
            g.Release(1, "test");
            cache.Live[^1] = true;
        }
        IReadOnlyList<MemoryEvent> kept = g.Status().Events;
        Assert.Equal(MemoryGovernor.MaxEvents, kept.Count);
        Assert.Equal(MemoryGovernor.MaxEvents + 7, kept[^1].Sequence);
        Assert.Contains("earlier:", g.Status().Describe());
    }

    [Fact]
    public void ASignalSamplesBeforeTheInterval()
    {
        var (g, probe, _, clock, _) = Create();
        int samples = probe.Samples;
        clock.Advance(0.2);
        g.OnStepBoundary();
        Assert.Equal(samples, probe.Samples);
        probe.Signal = true; // DXGI's budget changed
        g.OnStepBoundary();
        Assert.Equal(samples + 1, probe.Samples);
    }

    [Fact]
    public void CachePagesRankBelowEveryOtherBuffer()
    {
        // Committed UAV buffers default to HIGH + size / 10 MB; the pages sit below NORMAL, the higher index lower.
        Assert.True((uint)GpuDevice.ElasticPriority(0) <= (uint)Vortice.Direct3D12.ResidencyPriority.Normal);
        Assert.True((uint)GpuDevice.ElasticPriority(0) > (uint)GpuDevice.ElasticPriority(15));
        Assert.True((uint)GpuDevice.ElasticPriority(15) > (uint)Vortice.Direct3D12.ResidencyPriority.Low);
        Assert.Equal(3 * GiB, (Idle with { KmtDemoted = 4 * GiB, KmtDemotedCritical = GiB }).KmtDemotedElastic);
        Assert.Null(Idle.KmtDemotedElastic);
    }

    [Fact]
    public void GovernorWarnsOncePerRiseOfCriticalDemotion()
    {
        var (g, probe, _, clock, log) = Create();
        probe.Next = Idle with { KmtDemoted = GiB, KmtDemotedCritical = GiB };
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.Single(log, l => l.Contains("high-priority"));
        clock.Advance(31);
        g.OnStepBoundary(); // same amount: no second warning
        Assert.Single(log, l => l.Contains("high-priority"));
        probe.Next = Idle with { KmtDemoted = 2 * GiB, KmtDemotedCritical = 2 * GiB };
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.Equal(2, log.Count(l => l.Contains("high-priority")));
    }
}
