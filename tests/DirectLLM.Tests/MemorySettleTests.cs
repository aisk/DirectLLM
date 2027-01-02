using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Tests;

/// <summary>A load that starts while another process gives its memory back (<see cref="MemorySettle"/>), on a scripted
/// clock, and the warning about a context that little free memory made short (<see cref="ShortContext"/>).</summary>
public class MemorySettleTests
{
    private const ulong G = 1UL << 30, M = 1UL << 20;

    /// <summary>Waits on a clock that only the pauses move. <paramref name="at"/>: the free memory at a time in
    /// seconds.</summary>
    private static (MemorySettle.Outcome Outcome, int Pauses) Run(MemorySettle.Free first, Func<double, MemorySettle.Free> at,
        ulong low = 0)
    {
        TimeSpan now = TimeSpan.Zero;
        int pauses = 0;
        MemorySettle.Outcome o = MemorySettle.WaitSteady(first, () => at(now.TotalSeconds), t =>
        {
            now += t;
            pauses++;
        }, () => now, ram => ram < low);
        return (o, pauses);
    }

    [Theory]
    [InlineData(20 * 1024, 20 * 1024 + 400)] // what the free RAM moves by anyway
    [InlineData(20 * 1024, 12 * 1024)] // taken, not given back
    public void AnOrdinaryLoadDoesNotWait(int firstMiB, int thenMiB)
    {
        (MemorySettle.Outcome o, int pauses) = Run(new((ulong)firstMiB * M, 14 * G), _ => new((ulong)thenMiB * M, 14 * G));
        Assert.Equal((0, TimeSpan.Zero, true), (pauses, o.Waited, o.Steady));
    }

    /// <summary>As measured after a kill: nothing for a second, then 2.5 GiB a second. Little free RAM is watched that long; the
    /// whole wait stays within 3 s.</summary>
    [Fact]
    public void LittleFreeRamIsWatchedForTheFirstGrowth()
    {
        Func<double, MemorySettle.Free> at = t => new((ulong)((7 + 2.5 * Math.Max(0, t - 0.5)) * G), null);
        (MemorySettle.Outcome o, _) = Run(new(7 * G, null), at, low: 19 * G);
        Assert.Equal((true, false, TimeSpan.FromSeconds(3)), (o.Rose, o.Steady, o.Waited));
        Assert.Equal(13.25, o.Last.Ram / (double)G, 2);

        (o, _) = Run(new(7 * G, null), at); // not little here: no wait
        Assert.Equal((false, TimeSpan.Zero), (o.Rose, o.Waited));
        (o, _) = Run(new(7 * G, null), _ => new(7 * G, null), low: 19 * G); // little, and it stays so
        Assert.Equal((false, MemorySettle.Watch), (o.Rose, o.Waited));
    }

    [Fact]
    public void RamThatComesBackIsWaitedFor()
    {
        // 4 GiB, then 10 GiB a second up to 24 GiB at 1.5 s.
        (MemorySettle.Outcome o, _) = Run(new(4 * G, null), t => new((ulong)(Math.Min(24, 9 + 10 * t) * G), null));
        Assert.Equal((24 * G, true), (o.Last.Ram, o.Steady));
        Assert.InRange(o.Waited.TotalSeconds, 1.75, 1.95);
        Assert.Equal("memory: what ran before was still giving memory back; waited 1.8 s before planning (free RAM 4.0 -> 24.0 GiB)",
            MemorySettle.Describe(o with { Waited = TimeSpan.FromSeconds(1.8) }));
    }

    /// <summary>The VRAM counters move once a second: a pause between two steps is not the end.</summary>
    [Fact]
    public void VramIsSteadyOnlyAfterItsCountersWereRefreshed()
    {
        (MemorySettle.Outcome o, _) = Run(new(20 * G, 1 * G), t => new(20 * G, t < 0.95 ? 6 * G : 15 * G));
        Assert.Equal((15 * G, true), (o.Last.Vram!.Value, o.Steady));
        Assert.InRange(o.Waited.TotalSeconds, 2.1, 2.3);
        Assert.Contains("VRAM 1.0 -> 15.0 GiB)", MemorySettle.Describe(o));
    }

    /// <summary>The first VRAM reading of a process takes half a second: it joins a wait that has begun.</summary>
    [Fact]
    public void VramCountersThatComeLateAreWaitedForToo()
    {
        (MemorySettle.Outcome o, _) = Run(new(4 * G, null), t => new(20 * G, t < 0.15 ? null : t < 0.95 ? 6 * G : 15 * G));
        Assert.Equal((15 * G, true), (o.Last.Vram!.Value, o.Steady));
        Assert.InRange(o.Waited.TotalSeconds, 2.1, 2.3);
    }

    [Fact]
    public void TheWaitEndsAfterThreeSeconds()
    {
        (MemorySettle.Outcome o, _) = Run(new(1 * G, null), t => new((ulong)((2 + t) * G), null));
        Assert.False(o.Steady);
        Assert.Equal(TimeSpan.FromSeconds(3), o.Waited);
        Assert.Contains("still growing", MemorySettle.Describe(o));
    }

    /// <summary>RAM that other programs take and give back: only a new high starts the wait again.</summary>
    [Fact]
    public void RamThatGoesUpAndDownDoesNotProlongTheWait()
    {
        bool up = false;
        (MemorySettle.Outcome o, _) = Run(new(10 * G, null), _ => new((up = !up) ? 14 * G : 12 * G, null));
        Assert.True(o.Steady);
        Assert.InRange(o.Waited.TotalSeconds, 0.25, 0.45);
    }

    private static SystemMemory.Info Ram(ulong available) => new(available, 32 * G, available, 64 * G, G, G, G);

    private static EngineOptions Options(Action<string> log) => new()
    {
        Context = ContextSize.Agents, KvFirst = true, Device = ComputeDevice.Cpu, Threads = 2, PrefixCacheDiskBytes = 0,
        CacheDirectory = Path.Combine(Path.GetTempPath(), $"dllm-no-cache-{Guid.NewGuid():N}"), Log = log,
    };

    /// <summary>A load plans with the RAM after the wait; one with steady RAM that is too little says so, once. RAM, clock and
    /// costs (a cache folder that is not there) are the same on every PC.</summary>
    [Fact]
    public void ALoadPlansWithTheMemoryThatCameBack()
    {
        TimeSpan now = TimeSpan.Zero;
        MemorySettle.ClockForTest.Value = (t => now += t, () => now);
        try
        {
            HardwareInfo.RamForTest.Value = () => Ram(20 * G);
            PlanReport report = Engine.Plan(SyntheticModels.Granite, Options(_ => { }));
            Assert.False(report.Hardware.Cost.Calibrated);
            ModelInventory inventory = report.Inventory;
            // The KV of 262144 tokens is half of this, over the quarter a CPU plan gives it; that of 131072 is not.
            ulong little = 2 * inventory.SessionBytes(inventory.Layers, 262144, 1);

            int samples = 0;
            HardwareInfo.RamForTest.Value = () => Ram(samples++ == 0 ? little : 20 * G);
            var log = new List<string>();
            using (Engine engine = Engine.Load(SyntheticModels.Granite, Options(log.Add)))
            {
                Assert.Equal(262144, engine.ContextSize);
            }
            Assert.Single(log, l => l.StartsWith("memory: what ran before was still giving memory back; waited 0.3 s", StringComparison.Ordinal));
            Assert.Equal(MemorySettle.SteadyRam, now);
            Assert.DoesNotContain(log, l => l.Contains("the context is"));

            HardwareInfo.RamForTest.Value = () => Ram(little);
            log.Clear();
            using (Engine engine = Engine.Load(SyntheticModels.Granite, Options(log.Add)))
            {
                Assert.Equal(131072, engine.ContextSize);
            }
            Assert.DoesNotContain(log, l => l.Contains("giving memory back"));
            string warning = Assert.Single(log, l => l.Contains("the context is"));
            Assert.StartsWith("warning: the context is 131072 tokens, not 262144, because only ", warning);
            Assert.Contains("of 32.0 GiB RAM were free", warning);

            log.Clear();
            using (Engine engine = Engine.Load(SyntheticModels.Granite, Options(log.Add)))
            {
                Assert.Equal(131072, engine.ContextSize);
            }
            Assert.DoesNotContain(log, l => l.Contains("the context is"));
        }
        finally
        {
            HardwareInfo.RamForTest.Value = null;
            MemorySettle.ClockForTest.Value = null;
        }
    }

    private static HardwareInfo Machine(ulong ram, ulong vram) => new()
    {
        GpuAvailable = true, RamAvailable = ram, RamTotal = 32 * G, DedicatedVram = 16 * G, VramBudget = 15 * G,
        AdapterDedicatedUsed = 16 * G - vram,
    };

    [Theory]
    [InlineData(5, 15, "5.0 of 32.0 GiB RAM")]
    [InlineData(24, 3, "3.0 of 16.0 GiB VRAM")]
    [InlineData(5, 3, "5.0 of 32.0 GiB RAM and 3.0 of 16.0 GiB VRAM")]
    [InlineData(22, 14, null)]
    public void TheWarningNamesTheMemoryThatWasShort(int ram, int vram, string? names)
    {
        HardwareInfo hw = Machine((ulong)ram * G, (ulong)vram * G);
        static int Context(HardwareInfo h) => h.RamAvailable < 12 * G || h.PhysicalFree < 8 * G ? 65536 : 262144;
        string? warning = ShortContext.Warning(hw, Context(hw), 262144, on => Context(on(hw)));
        Assert.Equal(names is null ? null : $"the context is 65536 tokens, not 262144, because only {names} were free when the model " +
            "loaded; close other programs and load the model again for the longer one", warning);
    }

    /// <summary>What a PC is taken to have free with few programs open; one that has that much is never told to close
    /// some.</summary>
    [Theory]
    [InlineData(8, 2.0)]
    [InlineData(16, 9.6)]
    [InlineData(32, 19.2)]
    [InlineData(64, 38.4)]
    public void TheIdleRamIsACarefulGuess(int total, double free)
    {
        ulong idle = HardwareInfo.IdleRam((ulong)total * G);
        Assert.Equal(free, idle / (double)G, 3);
        var hw = new HardwareInfo { RamAvailable = idle, RamTotal = (ulong)total * G };
        Assert.Null(ShortContext.Warning(hw, 65536, 262144, _ => throw new InvalidOperationException("asked again")));
    }

    /// <summary>A PC on which the context is as short with its memory free gets no warning.</summary>
    [Fact]
    public void ASmallPcIsNotWarned()
    {
        HardwareInfo hw = Machine(5 * G, 3 * G);
        Assert.Null(ShortContext.Warning(hw, 65536, 262144, _ => 65536));
        Assert.Null(ShortContext.Warning(hw, 65536, 262144, _ => 80000));
        Assert.Null(ShortContext.Warning(hw, 65536, 65536, _ => throw new InvalidOperationException("asked again")));
    }
}
