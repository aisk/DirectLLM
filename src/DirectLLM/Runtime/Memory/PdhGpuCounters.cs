using System.Diagnostics;
using System.Runtime.InteropServices;

namespace DirectLLM.Runtime.Memory;

/// <summary>The GPU memory performance counters of one adapter (what Task Manager shows): dedicated and shared usage
/// of all processes together (<c>GPU Adapter Memory</c>) and of this process (<c>GPU Process Memory</c>).
///
/// Microsoft names the adapter-wide figure the accurate one; the per-process counters of other processes over-count
/// memory they share (docs/research/adaptive-memory.md 2.3), so only our own process's are read. A collection takes a
/// few milliseconds and the counters refresh about once a second, so a background timer collects them every
/// <see cref="Period"/> and readers get the last values without waiting (open risk 8 of the design).</summary>
internal sealed class PdhGpuCounters : IDisposable
{
    public static readonly TimeSpan Period = TimeSpan.FromSeconds(1);

    /// <summary>The last collected values (null = not available).</summary>
    public readonly record struct Values(ulong? AdapterDedicated, ulong? AdapterShared, ulong? ProcessDedicated,
        ulong? ProcessShared, long Timestamp);

    private readonly IntPtr _query;
    private readonly IntPtr[] _counters;
    private readonly Timer? _timer;
    private readonly object _sync = new();
    private Values _last;
    private bool _disposed;

    /// <summary>Milliseconds the last collection took.</summary>
    public double LastCollectMilliseconds { get; private set; }

    private PdhGpuCounters(IntPtr query, IntPtr[] counters, bool background)
    {
        _query = query;
        _counters = counters;
        Collect();
        if (background)
        {
            _timer = new Timer(_ => Collect(), null, Period, Period);
        }
    }

    /// <summary>The counters of the adapter <paramref name="luid"/> and this process, collected once now and then
    /// every <see cref="Period"/> when <paramref name="background"/>; null (with the reason) when PDH or the
    /// counter set is unavailable.</summary>
    public static PdhGpuCounters? TryCreate((uint Low, int High) luid, bool background, out string? why)
    {
        why = null;
        if (!OperatingSystem.IsWindows())
        {
            why = "not Windows";
            return null;
        }
        string adapter = $"luid_0x{(uint)luid.High:x8}_0x{luid.Low:x8}_phys_0";
        string process = $"pid_{Environment.ProcessId}_{adapter}";
        string[] paths =
        [
            $@"\GPU Adapter Memory({adapter})\Dedicated Usage",
            $@"\GPU Adapter Memory({adapter})\Shared Usage",
            $@"\GPU Process Memory({process})\Dedicated Usage",
            $@"\GPU Process Memory({process})\Shared Usage",
        ];
        try
        {
            uint status = PdhOpenQueryW(null, IntPtr.Zero, out IntPtr query);
            if (status != 0)
            {
                why = $"PdhOpenQuery failed (0x{status:x8})";
                return null;
            }
            var counters = new IntPtr[paths.Length];
            for (int i = 0; i < paths.Length; i++)
            {
                status = PdhAddEnglishCounterW(query, paths[i], IntPtr.Zero, out counters[i]);
                if (status != 0)
                {
                    PdhCloseQuery(query);
                    why = $"counter {paths[i]} unavailable (0x{status:x8})";
                    return null;
                }
            }
            return new PdhGpuCounters(query, counters, background);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            why = e.Message;
            return null;
        }
    }

    /// <summary>The last collected values.</summary>
    public Values Last
    {
        get
        {
            lock (_sync)
            {
                return _last;
            }
        }
    }

    /// <summary>Collects now (also what the timer runs).</summary>
    public void Collect()
    {
        lock (_sync)
        {
            if (_disposed)
            {
                return;
            }
            long t0 = Stopwatch.GetTimestamp();
            if (PdhCollectQueryData(_query) != 0)
            {
                _last = default;
                return;
            }
            _last = new Values(Read(0), Read(1), Read(2), Read(3), Stopwatch.GetTimestamp());
            LastCollectMilliseconds = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        }
    }

    private ulong? Read(int i)
    {
        const uint large = 0x00000400, noScale = 0x00001000;
        if (PdhGetFormattedCounterValue(_counters[i], large | noScale, out _, out CounterValue v) != 0 ||
            v.CStatus > 1 || v.LargeValue < 0)
        {
            return null; // e.g. the process instance does not exist yet (no GPU allocation)
        }
        return (ulong)v.LargeValue;
    }

    public void Dispose()
    {
        if (_timer is not null)
        {
            using var done = new ManualResetEvent(false);
            if (_timer.Dispose(done))
            {
                done.WaitOne();
            }
        }
        lock (_sync)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            PdhCloseQuery(_query);
        }
    }

    [StructLayout(LayoutKind.Explicit)]
    private struct CounterValue
    {
        [FieldOffset(0)] public uint CStatus;
        [FieldOffset(8)] public long LargeValue;
    }

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhOpenQueryW(string? dataSource, IntPtr userData, out IntPtr query);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhAddEnglishCounterW(IntPtr query, string path, IntPtr userData, out IntPtr counter);

    [DllImport("pdh.dll")]
    private static extern uint PdhCollectQueryData(IntPtr query);

    [DllImport("pdh.dll")]
    private static extern uint PdhGetFormattedCounterValue(IntPtr counter, uint format, out uint type,
        out CounterValue value);

    [DllImport("pdh.dll")]
    private static extern uint PdhCloseQuery(IntPtr query);
}
