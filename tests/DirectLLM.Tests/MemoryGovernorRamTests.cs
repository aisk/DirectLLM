using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;
using static DirectLLM.Tests.MemoryGovernorFakes;

namespace DirectLLM.Tests;

/// <summary>The governor under RAM pressure: the host expert arena, parked conversations and the low-memory
/// notification.</summary>
[Collection(MemoryGovernorFakes.Collection)]
public class MemoryGovernorRamTests
{
    [Fact]
    public void PolicyShrinksTheArenaAfterTwoLowSamplesOrOnLowCommit()
    {
        var p = new MemoryPolicy();
        Assert.Equal(0UL, p.RamShrinkBytes(Ram(1.5), lowBefore: false)); // one low sample is not enough
        Assert.Equal((ulong)(2.5 * GiB), p.RamShrinkBytes(Ram(1.5), lowBefore: true)); // back to 4 GiB available
        Assert.Equal(0UL, p.RamShrinkBytes(Ram(3), lowBefore: true));
        Assert.Equal(3 * GiB, p.RamShrinkBytes(Ram(8, commitGib: 1), lowBefore: false)); // commit headroom
        Assert.Equal(0UL, p.RamShrinkBytes(new MemorySnapshot(), lowBefore: true)); // RAM unknown
        // Larger reserve (debug key ram-reserve=6G): shrinks to 8 GiB available, grows above 10 + the step.
        var r = new MemoryPolicy { RamReserve = 6 * GiB };
        Assert.Equal(3 * GiB, r.RamShrinkBytes(Ram(5), lowBefore: true));
        Assert.NotNull(r.GrowRefusal(MemoryTier.Ram, Ram(10.5), GiB));
        Assert.Null(r.GrowRefusal(MemoryTier.Ram, Ram(11), GiB));
        Assert.NotNull(r.GrowRefusal(MemoryTier.Ram, Ram(11, commitGib: 8), GiB));
    }

    [Fact]
    public void GovernorShrinksTheArenaUnderRamPressureAndGrowsItBack()
    {
        var probe = new FakeProbe { Next = Ram(12) };
        var clock = new Clock();
        var log = new List<string>();
        var g = new MemoryGovernor(probe, new MemoryPolicy(), log.Add, () => clock.Now);
        var arena = new FakeArena(8);
        g.Register(arena);
        probe.Next = Ram(1);
        clock.Advance(1.1);
        g.OnStepBoundary();
        Assert.Equal(8, arena.Live); // one low sample
        clock.Advance(1);
        g.OnStepBoundary();
        Assert.Equal(5, arena.Live); // 3 GiB back: 4 GiB available
        Assert.Contains("released 3.0 GiB of fake arena (RAM 1.0 GiB available", log[^1]);
        probe.Next = Ram(0.5);
        clock.Advance(1);
        g.OnStepBoundary();
        clock.Advance(1);
        g.OnStepBoundary();
        Assert.Equal(2, arena.Live); // the floor
        // The other program exits: grows one step per interval after the quiet period, only with 6 GiB + the step free.
        probe.Next = Ram(6.5);
        clock.Advance(40);
        g.OnStepBoundary();
        Assert.Equal(2, arena.Live);
        probe.Next = Ram(12);
        clock.Advance(1);
        g.OnStepBoundary();
        Assert.Equal(3, arena.Live);
        Assert.Contains("grew fake arena by slot 2", log[^1]);
        Assert.Equal(1, g.Status().UnitsGrown);
        Assert.Contains("3/8 slots", g.Status().Describe());
    }

    /// <summary>Under RAM pressure the parked conversations of the prefix cache go first, all but the newest; the
    /// arena next; the newest parked conversation last (docs/design-prefix-cache.md, "Host memory").</summary>
    [Fact]
    public void RamPressureReleasesParkedConversationsBeforeTheArenaAndTheNewestLast()
    {
        var probe = new FakeProbe { Next = Ram(12) };
        var clock = new Clock();
        var log = new List<string>();
        var g = new MemoryGovernor(probe, new MemoryPolicy(), log.Add, () => clock.Now);
        var arena = new FakeArena(8);
        g.Register(arena);
        // Three parked conversations of 1 GiB; the newest is the last.
        var entries = new List<ulong> { GiB, GiB, GiB };
        var calls = new List<(ulong Bytes, bool KeepNewest)>();
        g.HostCache = (bytes, keepNewest) =>
        {
            calls.Add((bytes, keepNewest));
            ulong freed = 0;
            while (freed < bytes && entries.Count > (keepNewest ? 1 : 0))
            {
                freed += entries[0];
                entries.RemoveAt(0);
            }
            return freed;
        };
        // 2.5 GiB to release: two older entries (2 GiB), then one arena slot.
        probe.Next = Ram(1.5);
        clock.Advance(1.1);
        g.OnStepBoundary();
        clock.Advance(1);
        g.OnStepBoundary();
        Assert.Single(entries);
        Assert.Equal(7, arena.Live);
        Assert.Equal((ulong)(2.5 * GiB), calls[0].Bytes);
        Assert.True(calls[0].KeepNewest);
        Assert.Contains(log, l => l.Contains("of parked conversations", StringComparison.Ordinal));
        // The arena gives what it can; once it is at its floor the newest entry goes too.
        probe.Next = Ram(0.1);
        clock.Advance(1);
        g.OnStepBoundary();
        Assert.Equal(3, arena.Live);
        Assert.Single(entries);
        clock.Advance(1);
        g.OnStepBoundary();
        Assert.Equal(2, arena.Live);
        Assert.Empty(entries);
        Assert.False(calls[^1].KeepNewest);
    }

    /// <summary>Parked conversations on their way to disk free their memory soon: no more is taken for that, unless RAM is
    /// critically short.</summary>
    [Fact]
    public void WhatTheWriterStillHoldsIsNotReleasedTwice()
    {
        var probe = new FakeProbe { Next = Ram(1.5) };
        var clock = new Clock();
        var g = new MemoryGovernor(probe, new MemoryPolicy(), _ => { }, () => clock.Now);
        var calls = new List<ulong>();
        g.HostCache = (bytes, _) =>
        {
            calls.Add(bytes);
            return bytes;
        };
        ulong coming = 3 * GiB;
        g.HostCacheComing = () => coming;
        void Step()
        {
            clock.Advance(1.1);
            g.OnStepBoundary();
        }
        Step();
        Step();
        Assert.Empty(calls);
        coming = GiB;
        Step();
        Assert.Equal([(ulong)(1.5 * GiB)], calls);
        probe.Next = Ram(0.9);
        Step();
        Assert.Equal((ulong)(3.1 * GiB), calls[^1], 1024.0);
    }

    [Fact]
    public void TheLowMemoryNotificationShrinksTheArenaAtOnce()
    {
        var p = new MemoryPolicy();
        Assert.Equal(0UL, p.RamShrinkBytes(Ram(1.5), lowBefore: false));
        Assert.Equal((ulong)(2.5 * GiB), p.RamShrinkBytes(Ram(1.5) with { RamLowNotified = true }, lowBefore: false));
        Assert.Equal(0UL, p.RamShrinkBytes(new MemorySnapshot { RamLowNotified = true }, lowBefore: false)); // RAM unknown

        var probe = new FakeProbe { Next = Ram(12) };
        var clock = new Clock();
        var log = new List<string>();
        var g = new MemoryGovernor(probe, new MemoryPolicy(), log.Add, () => clock.Now);
        var arena = new FakeArena(8);
        g.Register(arena);
        // Windows signals low memory between two samples: the signal samples early, the arena shrinks on that sample.
        clock.Advance(0.3);
        probe.Next = Ram(0.05) with { RamLowNotified = true };
        probe.Signal = true;
        g.OnStepBoundary();
        Assert.Equal(4, arena.Live);
        Assert.Contains("released 4.0 GiB of fake arena", log[^1]);
        Assert.Contains("Windows signals low memory", probe.Next.Describe());
    }
}
