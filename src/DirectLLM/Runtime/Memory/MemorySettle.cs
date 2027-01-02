using System.Diagnostics;
using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Memory;

/// <summary>Free memory at the start of a load and before its plan. A process that just ended (the server before a
/// restart) gives its memory back over a second or so, and a plan made meanwhile keeps a small context and expert arena
/// until the next load: when the free memory grew between the two samples, the load waits until it is steady
/// (<see cref="WaitSteady"/>). Otherwise it costs the second sample only, unless little RAM is free: Windows begins to
/// give back the RAM of a killed server only 1 to 1.4 s after the kill, so such a load watches for <see cref="Watch"/>.
///
/// VRAM that comes back alone may be missed: its counters are refreshed about once a second, so two samples within one
/// refresh show no growth, and waiting for the next one would delay every load. A process that ends gives its RAM back at
/// the same time, which shows at once.</summary>
internal sealed class MemorySettle : IDisposable
{
    /// <summary>Free RAM and VRAM (null: not read).</summary>
    internal readonly record struct Free(ulong Ram, ulong? Vram);

    /// <summary>What <see cref="WaitSteady"/> found. <see cref="Rose"/>: memory was being given back.</summary>
    internal readonly record struct Outcome(Free First, Free Last, TimeSpan Waited, bool Rose, bool Steady);

    /// <summary>Growth between the two samples that counts as a process giving memory back: more than what the free RAM
    /// of a busy PC moves by in the second a load takes to its plan (up to 380 MiB in 250 ms beside a test run).</summary>
    internal const ulong Rising = 512UL << 20;

    /// <summary>Growth that starts the wait for steady memory again.</summary>
    internal const ulong Growing = 128UL << 20;

    internal static readonly TimeSpan Interval = TimeSpan.FromMilliseconds(100);

    /// <summary>How long the memory must not grow. Windows refreshes the VRAM counters about once a second
    /// (<see cref="PdhGpuCounters"/>).</summary>
    internal static readonly TimeSpan SteadyRam = TimeSpan.FromMilliseconds(300), SteadyVram = TimeSpan.FromMilliseconds(1200);

    /// <summary>The longest wait, <see cref="Watch"/> included.</summary>
    internal static readonly TimeSpan Longest = TimeSpan.FromSeconds(3);

    /// <summary>How long a load with little free RAM looks for the first growth.</summary>
    internal static readonly TimeSpan Watch = TimeSpan.FromSeconds(1);

    /// <summary>How long the plan waits for the VRAM counters, opened in the background while the file is read.</summary>
    private static readonly TimeSpan CounterWait = TimeSpan.FromMilliseconds(50);

    private readonly ulong _ram, _total;
    private readonly Task<VramCounter?> _vram;

    /// <summary>Takes the first sample. <paramref name="gpu"/> (in the background): whether the load uses a GPU, the one at
    /// <paramref name="adapterIndex"/>.</summary>
    public MemorySettle(Func<bool> gpu, int adapterIndex)
    {
        SystemMemory.Info ram = Query();
        (_ram, _total) = (ram.Available, ram.Total);
        _vram = Task.Run(() => gpu() ? VramCounter.TryOpen(adapterIndex) : null);
    }

    /// <summary>Takes the second sample, and waits while memory is given back.</summary>
    public Outcome Wait(CancellationToken ct)
    {
        _vram.Wait(CounterWait, ct);
        VramCounter? Vram() => _vram.IsCompletedSuccessfully ? _vram.Result : null; // late counters join a wait
        Free first = new(_ram, Vram()?.First);
        Free Sample() => new(Ram(), Vram()?.Read());
        if (ClockForTest.Value is { } fake)
        {
            return WaitSteady(first, Sample, fake.Pause, fake.Now, IsLow);
        }
        var clock = Stopwatch.StartNew();
        return WaitSteady(first, Sample, pause =>
        {
            ct.WaitHandle.WaitOne(pause);
            ct.ThrowIfCancellationRequested();
        }, () => clock.Elapsed, IsLow);
    }

    /// <summary>Tests: the clock of a load's wait (in this async flow).</summary>
    internal static readonly AsyncLocal<(Action<TimeSpan> Pause, Func<TimeSpan> Now)?> ClockForTest = new();

    /// <param name="low">Whether that much free RAM is little for this PC.</param>
    internal static Outcome WaitSteady(Free first, Func<Free> sample, Action<TimeSpan> pause, Func<TimeSpan> now, Func<ulong, bool> low)
    {
        Free last = sample();
        TimeSpan began = now();
        while (!Grew(first, last, Rising))
        {
            if (!low(last.Ram) || now() - began >= Watch)
            {
                return new Outcome(first, last, now() - began, Rose: false, Steady: true);
            }
            first = first with { Ram = Math.Min(first.Ram, last.Ram) };
            pause(Interval);
            last = sample();
        }
        TimeSpan grew = now(), end = began + Longest;
        Free mark = last;
        while (true)
        {
            TimeSpan left = end - now();
            pause(left < TimeSpan.Zero ? TimeSpan.Zero : left < Interval ? left : Interval);
            last = sample();
            TimeSpan t = now();
            if (Grew(mark, last, Growing) || (mark.Vram is null && last.Vram is not null))
            {
                mark = new Free(Math.Max(mark.Ram, last.Ram), last.Vram is { } v ? Math.Max(mark.Vram ?? 0, v) : mark.Vram);
                grew = t;
            }
            bool steady = t - grew >= (last.Vram is null ? SteadyRam : SteadyVram);
            if (steady || t >= end)
            {
                return new Outcome(first, last, t - began, Rose: true, steady);
            }
        }
    }

    private static bool Grew(Free from, Free to, ulong by) =>
        to.Ram >= from.Ram + by || (from.Vram is { } a && to.Vram is { } b && b >= a + by);

    /// <summary>The log line of a load that waited.</summary>
    internal static string Describe(Outcome o)
    {
        static string G(ulong b) => (b / (double)(1UL << 30)).ToString("F1", CultureInfo.InvariantCulture);
        string vram = o.First.Vram is { } a && o.Last.Vram is { } b ? $", VRAM {G(a)} -> {G(b)} GiB" : "";
        return string.Create(CultureInfo.InvariantCulture,
            $"memory: what ran before was still giving memory back; waited {o.Waited.TotalSeconds:F1} s before planning (free RAM {G(o.First.Ram)} -> {G(o.Last.Ram)} GiB{vram}{(o.Steady ? "" : ", still growing")})");
    }

    private static SystemMemory.Info Query() => HardwareInfo.RamForTest.Value?.Invoke() ?? SystemMemory.Query();

    private static ulong Ram() => Query().Available;

    /// <summary>Less than two thirds of what an idle PC has free (12.8 of 32 GiB).</summary>
    private bool IsLow(ulong ram) => ram < HardwareInfo.IdleRam(_total) / 3 * 2;

    public void Dispose() => _vram.ContinueWith(t => t.Result?.Dispose(), CancellationToken.None,
        TaskContinuationOptions.OnlyOnRanToCompletion, TaskScheduler.Default);

    /// <summary>The adapter's physically free VRAM without a device: one would take VRAM itself.</summary>
    private sealed class VramCounter : IDisposable
    {
        private readonly PdhGpuCounters _counters;
        private readonly ulong _total;

        private VramCounter(PdhGpuCounters counters, ulong total)
        {
            (_counters, _total) = (counters, total);
            First = FreeNow();
        }

        /// <summary>The free VRAM when the counters were opened.</summary>
        public ulong? First { get; }

        public static VramCounter? TryOpen(int adapterIndex)
        {
            try
            {
                return GpuDevice.EnumerateAdapters().FirstOrDefault(a => adapterIndex < 0 ? !a.Software : a.Index == adapterIndex) is
                    { Software: false, DedicatedVideoMemory: > 0 } adapter &&
                    PdhGpuCounters.TryCreate(adapter.Luid, background: false, out _) is { } counters
                    ? new VramCounter(counters, adapter.DedicatedVideoMemory) : null;
            }
            catch (Exception)
            {
                return null; // the load reports a GPU failure itself
            }
        }

        public ulong? Read()
        {
            _counters.Collect();
            return FreeNow();
        }

        private ulong? FreeNow() => _counters.Last.AdapterDedicated is { } used ? _total - Math.Min(used, _total) : null;

        public void Dispose() => _counters.Dispose();
    }
}
