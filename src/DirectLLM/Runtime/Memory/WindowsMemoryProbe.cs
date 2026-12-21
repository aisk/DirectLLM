using System.Diagnostics;
using System.Runtime.InteropServices;
using DirectLLM.Gpu;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.Memory;

/// <summary>Reads the machine's memory signals: DXGI through <c>device</c> (both segment groups), the
/// PDH GPU memory counters of its adapter (adapter-wide and this process), D3DKMTQueryStatistics when its layout check
/// passes, and RAM from kernel32. Without a device only RAM is read.
///
/// DXGI, D3DKMT and RAM are read at each <see cref="Sample"/> (microseconds; any thread: DXGI is free-threaded and
/// the probe does not touch the command list). PDH values come from a background collection once a second
/// (<see cref="PdhGpuCounters"/>), so they lag by up to a second.
///
/// A long-lived probe also listens to two events that ask for a sample before the interval
/// (<see cref="TakeSignal"/>): DXGI's budget change, and Windows' low-memory resource notification
/// (<c>CreateMemoryResourceNotification</c>), whose state each sample also reads.</summary>
internal sealed class WindowsMemoryProbe : IMemoryProbe
{
    private readonly GpuDevice? _device;
    private readonly PdhGpuCounters? _pdh;
    private KmtStatistics? _kmt;
    private KmtStatistics? _kmtUnverified;
    private int _kmtChecks;
    private string _kmtState = "";
    private readonly AutoResetEvent? _budgetEvent;
    private readonly IDisposable? _budgetRegistration;
    private readonly RegisteredWaitHandle? _budgetWait;
    private int _signal;
    private readonly NotificationHandle? _lowMemory;
    private RegisteredWaitHandle? _lowMemoryWait;
    private readonly object _sync = new();
    private bool _disposed;

    /// <param name="device">The device whose adapter and process statistics are read (null = RAM only).</param>
    /// <param name="background">Collect PDH on a timer (a long-lived probe); false reads it once, at creation
    /// (planning).</param>
    /// <param name="kmt">Read D3DKMTQueryStatistics (undocumented; used only after its layout check passes).</param>
    public WindowsMemoryProbe(GpuDevice? device, bool background = true, bool kmt = true)
    {
        _device = device;
        var sources = new List<string> { "RAM" };
        if (device is not null && !device.IsLost)
        {
            sources.Add("DXGI");
            _pdh = PdhGpuCounters.TryCreate(device.AdapterLuid, background, out string? pdhWhy);
            sources.Add(_pdh is not null ? "PDH" : $"no PDH ({pdhWhy})");
            sources.Add(""); // the D3DKMT state (Sources)
            if (kmt)
            {
                _kmtUnverified = KmtStatistics.TryOpen(device.AdapterLuid, out string? kmtWhy);
                _kmtState = _kmtUnverified is null ? $"no D3DKMT ({kmtWhy})" : "";
                VerifyKmt(device, background ? KmtChecks : 1);
            }
            else
            {
                _kmtState = "no D3DKMT (debug key kmt=off)";
            }
        }
        if (device is not null && !device.IsLost && background)
        {
            // DXGI signals budget changes (another process took or gave back VRAM): the next step boundary samples.
            _budgetEvent = new AutoResetEvent(false);
            _budgetRegistration = device.NotifyBudgetChanges(_budgetEvent);
            if (_budgetRegistration is not null)
            {
                _budgetWait = ThreadPool.RegisterWaitForSingleObject(_budgetEvent,
                    (_, _) => Interlocked.Exchange(ref _signal, 1), null, Timeout.Infinite, executeOnlyOnce: false);
                sources.Add("budget events");
            }
        }
        if (background && OperatingSystem.IsWindows())
        {
            // Signaled while available RAM is under the system's low threshold; the RAM arena shrinks at once.
            IntPtr h = CreateMemoryResourceNotification(LowMemoryResourceNotification);
            if (h != IntPtr.Zero)
            {
                _lowMemory = new NotificationHandle(h);
                ArmLowMemory();
                sources.Add("low-memory events");
            }
        }
        _sources = sources;
    }

    /// <summary>How many samples run the D3DKMT layout check before a failed check is final: the check can fail
    /// while Windows moves a buffer between VRAM and system memory, so a long-lived probe tries again for about
    /// this many seconds instead of running without the signal for the model's life.</summary>
    internal const int KmtChecks = 30;

    /// <summary>Runs the D3DKMT layout check if it has not passed yet and checks remain (of <paramref name="max"/>).
    /// Under <see cref="_sync"/> or from the constructor.</summary>
    private void VerifyKmt(GpuDevice device, int max)
    {
        if (_kmtUnverified is not { } candidate)
        {
            return;
        }
        _kmtChecks++;
        if (candidate.Verify(() =>
            {
                VideoMemoryInfo v = device.QueryVideoMemory();
                return (v.LocalBudget, v.LocalUsage);
            }, out string? why))
        {
            _kmt = candidate;
            _kmtUnverified = null;
            _kmtState = _kmtChecks > 1 ? $"D3DKMT (layout check passed at try {_kmtChecks})" : "D3DKMT";
        }
        else if (_kmtChecks >= max)
        {
            _kmtUnverified = null;
            _kmtState = $"no D3DKMT ({why}{(_kmtChecks > 1 ? $"; {_kmtChecks} tries" : "")})";
        }
        else
        {
            _kmtState = $"no D3DKMT yet ({why}; checking again)";
        }
    }

    /// <summary>Waits once for the low-memory notification: the handle stays signaled while memory is low, so a
    /// repeating wait would fire without pause. <see cref="Sample"/> arms it again once the state clears.</summary>
    private void ArmLowMemory()
    {
        _lowMemoryWait?.Unregister(null);
        _lowMemoryWait = ThreadPool.RegisterWaitForSingleObject(_lowMemory!, (_, _) =>
        {
            Interlocked.Exchange(ref _signal, 1);
            Volatile.Write(ref _lowMemoryFired, true);
        }, null, Timeout.Infinite, executeOnlyOnce: true);
    }

    private bool _lowMemoryFired;

    /// <summary>The low-memory notification's state (null = not available); re-arms its wait once it cleared after
    /// firing. Under <see cref="_sync"/>.</summary>
    private bool? LowMemory()
    {
        if (_lowMemory is null || _disposed || !QueryMemoryResourceNotification(_lowMemory.SafeWaitHandle, out int state))
        {
            return null;
        }
        if (state == 0 && Volatile.Read(ref _lowMemoryFired))
        {
            Volatile.Write(ref _lowMemoryFired, false);
            ArmLowMemory();
        }
        return state != 0;
    }

    public bool TakeSignal() => Interlocked.Exchange(ref _signal, 0) != 0;

    /// <summary>The sources found at creation; the empty entry stands for the D3DKMT state.</summary>
    private readonly List<string> _sources;

    public string Sources
    {
        get
        {
            lock (_sync)
            {
                return string.Join(", ", _sources.Select(x => x.Length > 0 ? x : _kmtState).Where(x => x.Length > 0));
            }
        }
    }

    /// <summary>Milliseconds of the last PDH collection (on the timer thread), or 0.</summary>
    public double PdhCollectMilliseconds => _pdh?.LastCollectMilliseconds ?? 0;

    public MemorySnapshot Sample()
    {
        SystemMemory.Info ram = SystemMemory.Query();
        var s = new MemorySnapshot
        {
            RamAvailable = ram.Available,
            RamTotal = ram.Total,
            CommitAvailable = ram.CommitAvailable,
            WorkingSet = ram.WorkingSet,
            Timestamp = Stopwatch.GetTimestamp(),
        };
        lock (_sync)
        {
            s = s with { RamLowNotified = LowMemory() };
            return _disposed || _device is null || _device.IsLost ? s : WithDevice(s, _device);
        }
    }

    private MemorySnapshot WithDevice(MemorySnapshot s, GpuDevice device)
    {
        VideoMemoryInfo v = device.QueryVideoMemory();
        s = s with
        {
            VramBudget = v.LocalBudget,
            VramUsage = v.LocalUsage,
            NonLocalBudget = v.NonLocalBudget,
            NonLocalUsage = v.NonLocalUsage,
            AdapterDedicatedTotal = device.DedicatedVideoMemory,
        };
        if (_pdh is not null)
        {
            PdhGpuCounters.Values p = _pdh.Last;
            s = s with
            {
                AdapterDedicatedUsed = p.AdapterDedicated,
                AdapterSharedUsed = p.AdapterShared,
                ProcessDedicated = p.ProcessDedicated,
                ProcessShared = p.ProcessShared,
            };
        }
        VerifyKmt(device, KmtChecks);
        if (_kmt?.Query(local: true) is { } g)
        {
            s = s with
            {
                KmtUsage = g.Usage,
                KmtDemoted = g.Demoted,
                KmtDemotedCritical = g.DemotedByClass[KmtStatistics.HighClass] + g.DemotedByClass[KmtStatistics.MaximumClass],
            };
        }
        return s;
    }

    /// <summary>Stops reading the device (a sample from another thread then returns RAM only) and the PDH timer.
    /// Dispose the probe before its device.</summary>
    public void Dispose()
    {
        lock (_sync)
        {
            _disposed = true;
            _lowMemoryWait?.Unregister(null);
            _lowMemoryWait = null;
        }
        _lowMemory?.Dispose();
        _budgetWait?.Unregister(null);
        _budgetRegistration?.Dispose();
        _budgetEvent?.Dispose();
        _pdh?.Dispose();
    }

    private const int LowMemoryResourceNotification = 0;

    /// <summary>The notification object as a wait handle (closed with it).</summary>
    private sealed class NotificationHandle : WaitHandle
    {
        public NotificationHandle(IntPtr handle) => SafeWaitHandle = new SafeWaitHandle(handle, ownsHandle: true);
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr CreateMemoryResourceNotification(int type);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool QueryMemoryResourceNotification(SafeHandle handle, out int state);
}
