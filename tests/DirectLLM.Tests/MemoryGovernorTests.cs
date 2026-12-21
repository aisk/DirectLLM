using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;

namespace DirectLLM.Tests;

/// <summary>The memory governor's policy and bookkeeping with a scripted probe and a fake elastic item (no GPU), the
/// planner's physical-free bound, the load back-off steps and the slot LRU's retirement.</summary>
public class MemoryGovernorTests
{
    private const ulong GiB = 1UL << 30;

    /// <summary>A probe that returns <see cref="Next"/>.</summary>
    private sealed class FakeProbe : IMemoryProbe
    {
        public MemorySnapshot Next;
        public int Samples;

        public MemorySnapshot Sample()
        {
            Samples++;
            return Next;
        }

        public string Sources => "fake";

        public bool Signal;

        public bool TakeSignal()
        {
            bool s = Signal;
            Signal = false;
            return s;
        }

        public void Dispose()
        {
        }
    }

    /// <summary>Pages of 1 GiB; <see cref="Slow"/> holds the pages a probe finds in system memory.</summary>
    private sealed class FakeCache(int pages) : IElasticMemory
    {
        public readonly bool[] Live = Enumerable.Repeat(true, pages).ToArray();
        public readonly HashSet<int> Slow = new();
        public int Probes;

        public bool Misses = true;
        public bool GrowFails;
        public int GrowCalls;

        public string Name { get; init; } = "fake cache";
        public MemoryTier Tier => MemoryTier.Vram;
        public bool Optional { get; init; }
        public ulong GrowBytes => Live.Contains(false) ? GiB : 0;
        public bool WantsMore => Misses;

        public ElasticGrow Grow()
        {
            GrowCalls++;
            int i = Array.IndexOf(Live, false);
            if (GrowFails)
            {
                return ElasticGrow.Failed($"page {i} was placed in system memory");
            }
            Live[i] = true;
            return new ElasticGrow(i, 1, GiB);
        }
        public ulong Bytes => (ulong)LiveUnits * GiB;
        public ulong MaxBytes => (ulong)Units * GiB;
        public int LiveUnits => Live.Count(x => x);
        public int Units => Live.Length;

        public ElasticCheck DropDemoted(bool trustProbe)
        {
            Probes++;
            double[] bw = Enumerable.Range(0, Units).Select(i => !Live[i] ? double.NaN : Slow.Contains(i) ? 12e9 : 450e9).ToArray();
            if (!trustProbe)
            {
                return new ElasticCheck(bw, [], 0, 1);
            }
            int[] drop = Slow.Where(i => Live[i]).Order().ToArray();
            foreach (int i in drop)
            {
                Live[i] = false;
            }
            return new ElasticCheck(bw, drop, (ulong)drop.Length * GiB, 1);
        }

        public ulong Shrink(ulong bytes, string reason)
        {
            ulong released = 0;
            for (int i = Units - 1; i >= 0 && released < bytes; i--)
            {
                if (Live[i])
                {
                    Live[i] = false;
                    released += GiB;
                }
            }
            return released;
        }
    }

    private static MemorySnapshot Idle => new()
    {
        VramBudget = 15 * GiB,
        VramUsage = 13 * GiB,
        AdapterDedicatedTotal = 16 * GiB,
        AdapterDedicatedUsed = 15 * GiB,
        ProcessDedicated = 13 * GiB,
        ProcessShared = GiB / 8,
        KmtDemoted = 0,
    };

    private sealed class Clock
    {
        public long Now;
        public void Advance(double seconds) => Now += (long)(seconds * Stopwatch.Frequency);
    }

    private static (MemoryGovernor Governor, FakeProbe Probe, FakeCache Cache, Clock Clock, List<string> Log) Create(
        int pages = 12)
    {
        var probe = new FakeProbe { Next = Idle };
        var clock = new Clock();
        var log = new List<string>();
        var governor = new MemoryGovernor(probe, new MemoryPolicy { Enabled = true }, log.Add, () => clock.Now);
        var cache = new FakeCache(pages);
        governor.Register(cache);
        return (governor, probe, cache, clock, log);
    }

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

    private const ulong MiB = 1UL << 20;

    private static KmtStatistics.Group Kmt(ulong budget, ulong usage, ulong demoted = 0) =>
        new(budget, usage, usage, demoted, [0, 0, demoted, 0, 0]);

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

    private sealed class ThrowingProbe : IMemoryProbe
    {
        public bool Throw;
        public MemorySnapshot Sample() => Throw ? throw new InvalidOperationException("boom") : Idle;
        public string Sources => "throwing";

        public void Dispose()
        {
        }
    }

    // ------------------------------------------------------------------ planner

    [Fact]
    public void UsableVramTakesThePhysicallyFreeBound()
    {
        var hw = new HardwareInfo
        {
            GpuAvailable = true,
            VramBudget = 15 * GiB,
            VramUsage = 0,
            DedicatedVram = 16 * GiB,
        };
        Assert.Equal(VramBound.Budget, hw.VramBoundBy);
        Assert.Equal(hw.BudgetBound, hw.UsableVram);

        // Another process holds 7 GiB: 9 GiB physically free minus the 5% margin (819 MiB).
        HardwareInfo busy = hw with { AdapterDedicatedUsed = 7 * GiB };
        Assert.Equal(HardwareInfo.DefaultVramMargin(16 * GiB), busy.VramMargin);
        Assert.Equal(819UL << 20, busy.VramMargin >> 20 << 20);
        Assert.Equal(9 * GiB - busy.VramMargin, busy.UsableVram);
        Assert.Equal(VramBound.PhysicalFree, busy.VramBoundBy);

        // Idle (0.5 GiB used by the desktop): the budget bound is the smaller one, as before.
        HardwareInfo idle = hw with { AdapterDedicatedUsed = GiB / 2 };
        Assert.Equal(VramBound.Budget, idle.VramBoundBy);

        // A small card keeps at least 512 MiB; a reserve and a limit plug in.
        Assert.Equal(512UL << 20, HardwareInfo.DefaultVramMargin(4 * GiB));
        Assert.Equal(9 * GiB - 2 * GiB, (busy with { VramReserve = 2 * GiB }).UsableVram);
        HardwareInfo limited = busy with { VramLimit = 4 * GiB };
        Assert.Equal(4 * GiB, limited.UsableVram);
        Assert.Equal(VramBound.Limit, limited.VramBoundBy);

        // UMA: the dedicated figure is not what the GPU allocates from.
        Assert.Equal(VramBound.Budget, (busy with { Uma = true }).VramBoundBy);
    }

    [Fact]
    public void SolverReportsTheBound()
    {
        ModelInventory inv = PlannerInputs.Inventory(48, moe: true);
        var hw = new HardwareInfo
        {
            Adapter = "test",
            GpuAvailable = true,
            VramBudget = 15 * GiB,
            DedicatedVram = 16 * GiB,
            AdapterDedicatedUsed = 8 * GiB,
            RamAvailable = 24 * GiB,
            RamTotal = 32 * GiB,
        };
        PlacementPlan plan = PlacementSolver.Solve(inv, hw, new PlanOptions { ContextSize = 4096 });
        Assert.Equal(VramBound.PhysicalFree, plan.VramBound);
        Assert.Equal(hw.UsableVram, plan.AvailableBytes);
        Assert.Contains("physically free", plan.Describe());
        PlacementPlan idle = PlacementSolver.Solve(inv, hw with { AdapterDedicatedUsed = GiB / 2 },
            new PlanOptions { ContextSize = 4096 });
        Assert.True(idle.ExpertSlots > plan.ExpertSlots);
    }

    [Fact]
    public void BackOffDropsAPageThenDirectMlThenLayers()
    {
        ModelConfig c = PlannerInputs.Inventory(48, moe: true).Config;
        var options = new ModelBuilder.Options();
        PlacementPlan Plan(ExpertMode mode, int slots, int layers, int dmlRows) => new()
        {
            GpuLayers = layers, LayerCount = 48, HeadOnGpu = layers == 48, IsMoe = true, ExpertMode = mode,
            ExpertSlots = slots, ExpertSlotBytes = 3UL << 20, WeightBytes = 0, ExpertVramBytes = 0, KvBytes = 0,
            ScratchBytes = 0, AvailableBytes = 0, RamBytes = 0, Adapter = "test", EstimatedHitRate = 0,
            VramReadPerToken = 0, PcieBytesPerToken = 0, RamReadPerToken = 0, EstimatedTokensPerSecond = 0,
            EstimatedCpuTokensPerSecond = 0, DmlAttentionRows = dmlRows,
        };
        int perPage = (int)((1UL << 30) / (3UL << 20)); // 341
        var (o1, what1) = ModelBuilder.BackOff(Plan(ExpertMode.Cache, 4000, 48, 256), options, c)!.Value;
        Assert.Equal(4000 - perPage, o1.Tuning.MaxExpertSlots);
        Assert.Contains("expert slots", what1);
        var (o2, what2) = ModelBuilder.BackOff(Plan(ExpertMode.Cache, 100, 48, 256), options, c)!.Value;
        Assert.Equal(ExpertMode.Cpu, o2.Tuning.ExpertMode);
        Assert.Contains("CPU", what2);
        var (o3, _) = ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 48, 256), options, c)!.Value;
        Assert.Equal(DmlAttentionMode.Off, o3.Tuning.DmlAttention);
        var (o4, what4) = ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 48, 0), options, c)!.Value;
        Assert.Equal(42, o4.Tuning.GpuLayers);
        Assert.Contains("42 GPU layers", what4);
        Assert.Equal(1, ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 2, 0), options, c)!.Value.Options.Tuning.GpuLayers);
        Assert.Null(ModelBuilder.BackOff(Plan(ExpertMode.Cpu, 0, 1, 0), options, c));
    }

    // ------------------------------------------------------------------ grow

    /// <summary>Idle with plenty of physically free VRAM (the other process released its memory).</summary>
    private static MemorySnapshot Released => Idle with { AdapterDedicatedUsed = 6 * GiB };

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

    // ------------------------------------------------------------------ RAM arena

    /// <summary>An arena of 1 GiB slots with a floor of 2.</summary>
    private sealed class FakeArena : IElasticMemory
    {
        private readonly int _slots;
        public int Live;

        public FakeArena(int slots)
        {
            _slots = slots;
            Live = slots;
        }

        public bool Misses = true;

        public string Name => "fake arena";
        public MemoryTier Tier => MemoryTier.Ram;
        public ulong Bytes => (ulong)Live * GiB;
        public ulong MaxBytes => (ulong)Units * GiB;
        public int LiveUnits => Live;
        public int Units => _slots;
        public ulong GrowBytes => Live < _slots ? GiB : 0;
        public bool WantsMore => Misses;
        public ElasticCheck DropDemoted(bool trustProbe) => throw new InvalidOperationException("RAM items are never probed");

        public ulong Shrink(ulong bytes, string reason)
        {
            int n = Math.Min(Live - 2, (int)((bytes + GiB - 1) / GiB));
            Live -= n;
            return (ulong)n * GiB;
        }

        public ElasticGrow Grow() => new(Live++, 1, GiB);
    }

    private static MemorySnapshot Ram(double availableGib, double commitGib = 20) => Idle with
    {
        RamTotal = 32 * GiB,
        RamAvailable = (ulong)(availableGib * GiB),
        CommitAvailable = (ulong)(commitGib * GiB),
    };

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
    /// arena next; the newest parked conversation last (docs/design-prefix-cache.md 6.2).</summary>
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

    // ------------------------------------------------------------------ events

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

    // ------------------------------------------------------------------ residency priorities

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

    // ------------------------------------------------------------------ slot LRU

    [Fact]
    public void RetiredSlotsAreNeverHandedOutAgain()
    {
        var lru = new ExpertSlotLru(4, 10);
        lru.BeginBatch();
        for (int k = 0; k < 4; k++)
        {
            Assert.Equal(k, lru.Allocate(k, out _));
        }
        lru.BeginBatch();
        Assert.Equal(1, lru.Retire(1)); // held key 1
        Assert.Equal(-1, lru.Retire(1)); // already retired
        Assert.Equal(-1, lru.Find(1));
        Assert.Equal(3, lru.Used);
        Assert.Equal(1, lru.Retired);
        Assert.True(lru.IsRetired(1));
        // Evictions cycle through the three live slots only.
        for (int k = 4; k < 10; k++)
        {
            lru.BeginBatch();
            Assert.NotEqual(1, lru.Allocate(k, out _));
        }
        // A free slot can be retired too, and a pinned one.
        var lru2 = new ExpertSlotLru(3, 5);
        lru2.BeginBatch();
        lru2.Allocate(0, out _);
        Assert.Equal(-1, lru2.Retire(2)); // free
        Assert.Equal(0, lru2.Retire(0)); // pinned in this batch
        Assert.Equal(0, lru2.Pinned);
        Assert.Equal(1, lru2.Allocate(3, out _));
        Assert.Equal(-1, lru2.Allocate(4, out _)); // the only live slot is pinned
        lru2.Retire(1);
        lru2.BeginBatch();
        Assert.Equal(-1, lru2.Allocate(4, out _)); // nothing left
        Assert.Equal(0, lru2.Used);
    }

    private static PlacementPlan Plan(int gpuLayers, double tokensPerSecond) => new()
    {
        GpuLayers = gpuLayers, LayerCount = 48, HeadOnGpu = gpuLayers == 48, IsMoe = false, ExpertMode = ExpertMode.Resident,
        ExpertSlots = 0, ExpertSlotBytes = 0, WeightBytes = 0, ExpertVramBytes = 0, KvBytes = 0, ScratchBytes = 0,
        AvailableBytes = 0, RamBytes = 0, Adapter = "test", EstimatedHitRate = 1, VramReadPerToken = 0,
        PcieBytesPerToken = 0, RamReadPerToken = 0, EstimatedTokensPerSecond = tokensPerSecond,
        EstimatedCpuTokensPerSecond = 1,
    };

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

    // ------------------------------------------------------------------ idle timer

    [Fact]
    public void AnIdleEngineSamplesAndDropsDemotedPagesWithoutAForwardPass()
    {
        var (g, probe, cache, clock, log) = Create();
        clock.Advance(1.1);
        Assert.False(g.OnIdle()); // the load was a moment ago: not idle yet
        int samples = probe.Samples;
        clock.Advance(2);
        Assert.True(g.IsIdle);
        Assert.True(g.OnIdle());
        Assert.Equal(samples + 1, probe.Samples);

        // Another process takes memory while nothing runs: the next idle tick drops the pages.
        cache.Slow.UnionWith([10, 11]);
        probe.Next = Idle with { KmtDemoted = 2 * GiB };
        Assert.True(g.OnIdle()); // within the sample interval: nothing yet
        Assert.Equal(12, cache.LiveUnits);
        clock.Advance(1);
        Assert.True(g.OnIdle());
        Assert.Equal(10, cache.LiveUnits);
        Assert.Contains("pages 10,11", log[^1]);

        // A forward pass ends the idle period until IdleAfter passes again.
        g.OnStepBoundary();
        Assert.False(g.OnIdle());
        // A forward pass that runs longer than IdleAfter is not idle either; the period starts at its end.
        g.ForwardStarted();
        clock.Advance(5);
        Assert.False(g.OnIdle());
        g.ForwardEnded();
        clock.Advance(2.9);
        Assert.False(g.OnIdle());
        clock.Advance(0.2);
        Assert.True(g.OnIdle());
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
    public void TheIdleTimerTicksWhileIdleAndStopsWithTheGovernor()
    {
        var probe = new FakeProbe { Next = Idle };
        var g = new MemoryGovernor(probe, new MemoryPolicy
        {
            SampleInterval = TimeSpan.FromMilliseconds(10),
            IdleAfter = TimeSpan.Zero,
        }, _ => { });
        int ticks = 0;
        using var ticked = new ManualResetEventSlim();
        g.StartIdleTimer(() =>
        {
            Interlocked.Increment(ref ticks);
            Assert.True(g.OnIdle());
            ticked.Set();
        });
        Assert.True(ticked.Wait(TimeSpan.FromSeconds(30)));
        g.Dispose();
        Assert.False(g.OnIdle());
        int after = Volatile.Read(ref ticks);
        Thread.Sleep(100);
        Assert.True(Volatile.Read(ref ticks) <= after + 1); // at most one tick that was already running
    }

    // ------------------------------------------------------------------ shrink level 3

    /// <summary>An optional reservation of <see cref="Size"/> bytes.</summary>
    private sealed class FakeReservation(ulong size) : IReservation
    {
        public ulong Size = size;
        public bool Held = true;
        public string? RestoreFails;

        public ulong ReservedBytes => Held ? Size : 0;
        public bool Released => !Held;

        public ulong Release()
        {
            Held = false;
            return Size;
        }

        public string? Restore()
        {
            if (RestoreFails is { } why)
            {
                return why;
            }
            Held = true;
            return null;
        }
    }

    private static MemorySnapshot Critical => Idle with { KmtDemoted = GiB, KmtDemotedCritical = GiB };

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

    // ------------------------------------------------------------------ low-memory notification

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

    // ------------------------------------------------------------------ review fixes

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
