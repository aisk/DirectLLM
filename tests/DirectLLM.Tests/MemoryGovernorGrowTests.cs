using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;
using static DirectLLM.Tests.MemoryGovernorFakes;

namespace DirectLLM.Tests;

/// <summary>The governor growing released units back: the dead band, the quiet period, failed grows and the units
/// it owes.</summary>
[Collection(MemoryGovernorFakes.Collection)]
public class MemoryGovernorGrowTests
{
    [Fact]
    public void PolicyGrowsOnlyWithTheDeadBandFree()
    {
        var p = new MemoryPolicy();
        Assert.Null(p.GrowRefusal(MemoryTier.Vram, Released, GiB));
        Assert.NotNull(p.GrowRefusal(MemoryTier.Vram, Idle, GiB)); // 2 GiB free: under a page + 1 GiB
        Assert.NotNull(p.GrowRefusal(MemoryTier.Vram, Released with { KmtDemoted = GiB }, GiB));
        // Without PDH: the DXGI budget headroom.
        Assert.Null(p.GrowRefusal(MemoryTier.Vram, Released with { AdapterDedicatedUsed = null, VramUsage = 5 * GiB }, GiB));
        Assert.NotNull(p.GrowRefusal(MemoryTier.Vram, Released with { AdapterDedicatedUsed = null, VramBudget = 0 }, GiB));
        Assert.Equal(TimeSpan.FromMinutes(16), p.Longer(TimeSpan.FromMinutes(10)));
    }

    [Fact]
    public void GovernorGrowsBackAfterTheQuietPeriodOnePageAtATime()
    {
        var (g, probe, cache, clock, log) = Create(pages: 4);
        cache.Slow.UnionWith([2, 3]);
        probe.Next = Idle with { KmtDemoted = 2 * GiB };
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.Equal(2, cache.LiveUnits);
        cache.Slow.Clear();

        // The other process exits: free VRAM, but the quiet period (30 s) has not passed.
        probe.Next = Released;
        for (int i = 0; i < 28; i++)
        {
            clock.Advance(1);
            g.OnStepBoundary();
        }
        Assert.Equal(0, cache.GrowCalls);
        clock.Advance(2.5);
        g.OnStepBoundary();
        Assert.Equal(3, cache.LiveUnits);
        Assert.Contains("grew fake cache by page 2", log[^1]);
        // Not again within the grow interval; then the last page.
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.Equal(3, cache.LiveUnits);
        clock.Advance(2.5);
        g.OnStepBoundary();
        Assert.Equal(4, cache.LiveUnits);
        MemoryStatus st = g.Status();
        Assert.Equal(2, st.UnitsGrown);
        Assert.Equal(2 * GiB, st.BytesGrown);
    }

    [Fact]
    public void GovernorDoesNotGrowWithoutMissesOrFreeMemory()
    {
        var (g, probe, cache, clock, _) = Create(pages: 4);
        g.Release(GiB, "test");
        cache.Misses = false;
        probe.Next = Released;
        clock.Advance(60);
        g.OnStepBoundary();
        Assert.Equal(0, cache.GrowCalls);
        cache.Misses = true;
        probe.Next = Idle; // 2 GiB free: inside the dead band
        clock.Advance(5);
        g.OnStepBoundary();
        Assert.Equal(0, cache.GrowCalls);
        probe.Next = Released;
        clock.Advance(5);
        g.OnStepBoundary();
        Assert.Equal(4, cache.LiveUnits);
    }

    [Fact]
    public void FailedGrowsBackOffAndASurvivingPageResetsTheQuietPeriod()
    {
        var (g, probe, cache, clock, log) = Create(pages: 4);
        g.Release(2 * GiB, "test");
        probe.Next = Released;
        cache.GrowFails = true;
        clock.Advance(31);
        g.OnStepBoundary();
        Assert.Equal(1, g.FailedGrows);
        Assert.Equal(TimeSpan.FromSeconds(60), g.GrowQuiet(cache));
        Assert.Contains("next try in 60 s", log[^1]);
        // Waits the doubled period.
        clock.Advance(59);
        g.OnStepBoundary();
        Assert.Equal(1, cache.GrowCalls);
        cache.GrowFails = false;
        clock.Advance(2);
        g.OnStepBoundary();
        Assert.Equal(3, cache.LiveUnits);
        // Shrunk again within 5 minutes of the grow: the quiet period doubles again.
        g.Release(GiB, "test");
        Assert.Equal(TimeSpan.FromSeconds(120), g.GrowQuiet(cache));
        clock.Advance(121);
        g.OnStepBoundary();
        Assert.Equal(3, cache.LiveUnits);
        // That page survives 5 minutes: the quiet period is back at 30 s.
        clock.Advance(301);
        g.OnStepBoundary();
        Assert.Equal(TimeSpan.FromSeconds(30), g.GrowQuiet(cache));
    }

    [Fact]
    public void OwedUnitsAreClearedByALoanToTheKvCacheAndNeedPdhWhileIdle()
    {
        var (g, probe, cache, clock, _) = Create(pages: 4);
        cache.Misses = false;
        cache.Slow.UnionWith([3]);
        probe.Next = Idle with { KmtDemoted = GiB };
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.Equal(3, cache.LiveUnits);
        cache.Slow.Clear();
        // A KV cache takes another page: the pages are lent now, nothing is owed.
        g.Release(GiB, "a KV cache");
        probe.Next = Released;
        for (int i = 0; i < 40; i++)
        {
            clock.Advance(1);
            g.OnStepBoundary();
        }
        Assert.Equal(0, cache.GrowCalls);

        // Idle without PDH (no physically free figure): owed pages wait for misses.
        var (g2, probe2, cache2, clock2, _) = Create(pages: 4);
        cache2.Misses = false;
        cache2.Slow.UnionWith([3]);
        probe2.Next = Idle with { KmtDemoted = GiB };
        clock2.Advance(3.5);
        g2.OnIdle();
        Assert.Equal(3, cache2.LiveUnits);
        cache2.Slow.Clear();
        probe2.Next = Released with { AdapterDedicatedUsed = null, VramUsage = 5 * GiB };
        for (int i = 0; i < 40; i++)
        {
            clock2.Advance(1);
            g2.OnIdle();
        }
        Assert.Equal(0, cache2.GrowCalls);
        // With PDH the same idle engine grows the page back.
        probe2.Next = Released;
        for (int i = 0; i < 5; i++)
        {
            clock2.Advance(1);
            g2.OnIdle();
        }
        Assert.Equal(4, cache2.LiveUnits);
    }

    [Fact]
    public void PagesTheCheckAfterLoadDropsAreNotOwed()
    {
        var (g, probe, cache, clock, _) = Create(pages: 4);
        cache.Misses = false;
        cache.Slow.UnionWith([3]);
        probe.Next = Idle with { KmtDemoted = GiB };
        Assert.Equal(GiB, g.Verify("after load"));
        cache.Slow.Clear();
        probe.Next = Released;
        for (int i = 0; i < 60; i++)
        {
            clock.Advance(1);
            g.OnIdle();
        }
        Assert.Equal(0, cache.GrowCalls);
        cache.Misses = true; // a request misses: the cache grows as before
        clock.Advance(1);
        g.OnIdle();
        Assert.Equal(4, cache.LiveUnits);
    }
}
