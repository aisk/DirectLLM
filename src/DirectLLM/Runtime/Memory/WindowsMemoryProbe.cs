using System.Diagnostics;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Memory;

/// <summary>Reads the machine's memory signals: DXGI through <paramref name="device"/> (both segment groups), the
/// PDH GPU memory counters of its adapter (adapter-wide and this process), D3DKMTQueryStatistics when its layout check
/// passes, and RAM from kernel32. Without a device only RAM is read.
///
/// DXGI, D3DKMT and RAM are read at each <see cref="Sample"/> (microseconds; any thread: DXGI is free-threaded and
/// the probe does not touch the command list). PDH values come from a background collection once a second
/// (<see cref="PdhGpuCounters"/>), so they lag by up to a second.</summary>
public sealed class WindowsMemoryProbe : IMemoryProbe
{
    private readonly GpuDevice? _device;
    private readonly PdhGpuCounters? _pdh;
    private readonly KmtStatistics? _kmt;
    private readonly AutoResetEvent? _budgetEvent;
    private readonly IDisposable? _budgetRegistration;
    private readonly RegisteredWaitHandle? _budgetWait;
    private int _signal;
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
            if (kmt)
            {
                _kmt = KmtStatistics.TryCreate(device.AdapterLuid, () =>
                {
                    VideoMemoryInfo v = device.QueryVideoMemory();
                    return (v.LocalBudget, v.LocalUsage);
                }, out string? kmtWhy);
                sources.Add(_kmt is not null ? "D3DKMT" : $"no D3DKMT ({kmtWhy})");
            }
            else
            {
                sources.Add("no D3DKMT (debug key kmt=off)");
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
        Sources = string.Join(", ", sources);
    }

    public bool TakeSignal() => Interlocked.Exchange(ref _signal, 0) != 0;

    public string Sources { get; }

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
        }
        _budgetWait?.Unregister(null);
        _budgetRegistration?.Dispose();
        _budgetEvent?.Dispose();
        _pdh?.Dispose();
    }
}
