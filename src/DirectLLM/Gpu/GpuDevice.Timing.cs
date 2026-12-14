using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

/// <summary>GPU time of one region of a submission.</summary>
internal readonly record struct GpuTiming(string Name, double Milliseconds);

// GpuDevice: Timestamp regions and their collection per submission.
internal sealed unsafe partial class GpuDevice
{
    // Timestamps: one query range and readback range per frame.
    private readonly ID3D12QueryHeap _queryHeap;
    private readonly GpuBuffer _queryReadback;
    private readonly int _queryCapacity;
    private int _nextQuery;
    private readonly Dictionary<ulong, IReadOnlyList<GpuTiming>> _timings = new();

    /// <summary>Timestamp ticks per second of the compute queue.</summary>
    public ulong TimestampFrequency { get; }

    /// <summary>Raised with the timestamp regions of every completed submission that had any.</summary>
    public event Action<IReadOnlyList<GpuTiming>>? TimingsCompleted;

    /// <summary>Timings of the most recently completed submission that had any.</summary>
    public IReadOnlyList<GpuTiming> LastTimings { get; private set; } = Array.Empty<GpuTiming>();

    // ------------------------------------------------------------- timestamps

    /// <summary>Time the commands recorded until the scope is disposed. The
    /// result shows up in <see cref="LastTimings"/> once the submission
    /// completes (and is returned by <see cref="ExecuteAndWait"/>). Regions may
    /// nest; a region that spans a submission is dropped. Both ends are preceded
    /// by a global UAV barrier, so regions serialize the work around them.
    /// Caveat (RX 6800, see docs/decisions.md, "Timing"): a region can come out one
    /// dispatch short; put many iterations in a region for numbers you rely on.</summary>
    public TimingScope Time(string name)
    {
        ThrowIfLost();
        UavBarrier();
        int begin = WriteTimestamp();
        return new TimingScope(this, name, begin, _epoch);
    }

    private int WriteTimestamp()
    {
        if (_nextQuery >= _queryCapacity)
        {
            throw new InvalidOperationException($"more than {_queryCapacity} timestamps in one submission");
        }
        int index = _nextQuery++;
        _list.EndQuery(_queryHeap, QueryType.Timestamp, (uint)(_frames[_frameIndex].QueryBase + index));
        _recorded = true;
        return index;
    }

    public readonly struct TimingScope : IDisposable
    {
        private readonly GpuDevice _device;
        private readonly string _name;
        private readonly int _begin;
        private readonly ulong _epoch;

        internal TimingScope(GpuDevice device, string name, int begin, ulong epoch)
        {
            _device = device;
            _name = name;
            _begin = begin;
            _epoch = epoch;
        }

        public void Dispose()
        {
            if (_device is null || _device._lost || _device._disposed || _device._epoch != _epoch)
            {
                return; // the list was submitted (or lost) in between: no meaningful region
            }
            _device.UavBarrier();
            int end = _device.WriteTimestamp();
            _device._frames[_device._frameIndex].Regions.Add((_name, _begin, end));
        }
    }

    /// <summary>Timings of a completed submission (empty if it had none or they
    /// were already dropped; the device keeps the last few).</summary>
    public IReadOnlyList<GpuTiming> TimingsOf(ulong fence) =>
        _timings.TryGetValue(fence, out IReadOnlyList<GpuTiming>? t) ? t : Array.Empty<GpuTiming>();

    private void CollectTimings(Frame frame)
    {
        if (!frame.TimingsPending)
        {
            return;
        }
        frame.TimingsPending = false;
        ulong* ticks = (ulong*)_queryReadback.MappedPointer + frame.QueryBase;
        double toMs = 1000.0 / TimestampFrequency;
        var timings = new List<GpuTiming>(frame.Regions.Count);
        foreach ((string name, int begin, int end) in frame.Regions)
        {
            timings.Add(new GpuTiming(name, (ticks[end] - ticks[begin]) * toMs));
        }
        frame.Regions.Clear();
        LastTimings = timings;
        TimingsCompleted?.Invoke(timings);
        _timings[frame.Fence] = timings;
        if (_timings.Count > 16)
        {
            ulong oldest = _timings.Keys.Min();
            _timings.Remove(oldest);
        }
    }
}
