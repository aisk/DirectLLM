using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.TestSupport;

namespace DirectLLM.Tests;

/// <summary>The scripted probe, fake elastic items, clock and snapshots the memory governor tests share. Those
/// tests run in one collection, one class at a time, as they did when they were one class.</summary>
internal static class MemoryGovernorFakes
{
    public const string Collection = "memory governor";

    internal const ulong GiB = 1UL << 30;

    /// <summary>A probe that returns <see cref="Next"/>.</summary>
    internal sealed class FakeProbe : IMemoryProbe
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
    internal sealed class FakeCache(int pages) : IElasticMemory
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

    internal static MemorySnapshot Idle => new()
    {
        VramBudget = 15 * GiB,
        VramUsage = 13 * GiB,
        AdapterDedicatedTotal = 16 * GiB,
        AdapterDedicatedUsed = 15 * GiB,
        ProcessDedicated = 13 * GiB,
        ProcessShared = GiB / 8,
        KmtDemoted = 0,
    };

    internal sealed class Clock
    {
        public long Now;
        public void Advance(double seconds) => Now += (long)(seconds * Stopwatch.Frequency);
    }

    internal static (MemoryGovernor Governor, FakeProbe Probe, FakeCache Cache, Clock Clock, List<string> Log) Create(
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

    internal const ulong MiB = 1UL << 20;

    internal static KmtStatistics.Group Kmt(ulong budget, ulong usage, ulong demoted = 0) =>
        new(budget, usage, usage, demoted, [0, 0, demoted, 0, 0]);

    internal sealed class ThrowingProbe : IMemoryProbe
    {
        public bool Throw;
        public MemorySnapshot Sample() => Throw ? throw new InvalidOperationException("boom") : Idle;
        public string Sources => "throwing";

        public void Dispose()
        {
        }
    }

    /// <summary>Idle with plenty of physically free VRAM (the other process released its memory).</summary>
    internal static MemorySnapshot Released => Idle with { AdapterDedicatedUsed = 6 * GiB };

    /// <summary>An arena of 1 GiB slots with a floor of 2.</summary>
    internal sealed class FakeArena : IElasticMemory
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

    internal static MemorySnapshot Ram(double availableGib, double commitGib = 20) => Idle with
    {
        RamTotal = 32 * GiB,
        RamAvailable = (ulong)(availableGib * GiB),
        CommitAvailable = (ulong)(commitGib * GiB),
    };

    internal static PlacementPlan Plan(int gpuLayers, double tokensPerSecond) => new()
    {
        GpuLayers = gpuLayers, LayerCount = 48, HeadOnGpu = gpuLayers == 48, IsMoe = false, ExpertMode = ExpertMode.Resident,
        ExpertSlots = 0, ExpertSlotBytes = 0, WeightBytes = 0, ExpertVramBytes = 0, KvBytes = 0, ScratchBytes = 0,
        AvailableBytes = 0, RamBytes = 0, Adapter = "test", EstimatedHitRate = 1, VramReadPerToken = 0,
        PcieBytesPerToken = 0, RamReadPerToken = 0, EstimatedTokensPerSecond = tokensPerSecond,
        EstimatedCpuTokensPerSecond = 1,
    };

    /// <summary>An optional reservation of <see cref="Size"/> bytes.</summary>
    internal sealed class FakeReservation(ulong size) : IReservation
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

    internal static MemorySnapshot Critical => Idle with { KmtDemoted = GiB, KmtDemotedCritical = GiB };
}
