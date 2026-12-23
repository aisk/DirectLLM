using System.Diagnostics;
using System.Globalization;
using System.Text;
using DirectLLM.Cpu;
using DirectLLM.Runtime.Memory;
using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

/// <summary>Timestamps at both ends of every command list of one queue, in a query heap of its own, and what the
/// CPU knows of each submission. No barriers: a stamp is a bottom-of-pipe query, so the lists run as they would
/// without it. Lists are recorded and submitted by the device's thread; fences may be seen from any thread.</summary>
internal sealed unsafe class GpuQueueStamps : IDisposable
{
    /// <summary>Records kept of one window: past it the window is given up.</summary>
    private const int MaxRecords = 1 << 20;

    /// <summary>The clocks are read again this often (a submission that comes later reads them first).</summary>
    private static readonly long CalibrationInterval = Stopwatch.Frequency / 10;

    private readonly Lock _gate = new();
    private readonly ID3D12CommandQueue _queue;
    private readonly ID3D12QueryHeap? _heap;
    private readonly GpuBuffer? _readback;
    private readonly Stack<int> _free = new();
    private readonly QueueClock _clock;
    private readonly List<QueueSubmission> _records = [];

    // Submissions whose fence has not been seen completed, oldest first, with their query slot (-1: none).
    private readonly Queue<(QueueSubmission Record, int Slot)> _pending = new();
    private ulong _oldestPending = ulong.MaxValue;
    private long _calibrated;
    private bool _windowOpen;

    /// <param name="readback">Two timestamps per slot; null when the queue has no timestamp queries.</param>
    public GpuQueueStamps(ID3D12CommandQueue queue, ID3D12QueryHeap? heap, GpuBuffer? readback, int slots)
    {
        _queue = queue;
        _heap = heap;
        _readback = readback;
        ulong frequency = 1;
        if (heap is not null)
        {
            queue.GetTimestampFrequency(out frequency).CheckError();
            for (int i = slots - 1; i >= 0; i--)
            {
                _free.Push(i);
            }
        }
        _clock = new QueueClock(frequency, Stopwatch.Frequency);
    }

    public bool Timestamps => _heap is not null;

    /// <summary>The window had more submissions than are kept.</summary>
    public bool Overflow { get; private set; }

    /// <summary>First command of a list: the begin stamp. <paramref name="slot"/>: the list's query slot, kept when
    /// a list is recorded again without having been submitted; -1 when none is free (the list is not stamped).</summary>
    public void Open(ID3D12GraphicsCommandList list, ref int slot)
    {
        if (_heap is null)
        {
            return;
        }
        if (slot < 0)
        {
            lock (_gate)
            {
                if (!_free.TryPop(out slot))
                {
                    slot = -1;
                    return;
                }
            }
        }
        list.EndQuery(_heap, QueryType.Timestamp, (uint)slot * 2);
    }

    /// <summary>Last commands of a list: the end stamp, and the copy of both to the readback buffer.</summary>
    public void Close(ID3D12GraphicsCommandList list, int slot)
    {
        if (_heap is null || slot < 0)
        {
            return;
        }
        list.EndQuery(_heap, QueryType.Timestamp, (uint)slot * 2 + 1);
        list.ResolveQueryData(_heap, QueryType.Timestamp, (uint)slot * 2, 2, _readback!.Resource, (ulong)slot * 16);
    }

    /// <summary>Reads both clocks when the last reading is old, before a submission.</summary>
    public void CalibrateIfDue()
    {
        if (Stopwatch.GetTimestamp() - _calibrated > CalibrationInterval)
        {
            Calibrate();
        }
    }

    public void Calibrate()
    {
        if (_heap is null)
        {
            return;
        }
        // A failed reading leaves the clock without a sample: the report says so.
        if (_queue.GetClockCalibration(out ulong gpu, out ulong cpu).Success)
        {
            lock (_gate)
            {
                _clock.Add(new ClockSample(gpu, (long)cpu));
            }
        }
        _calibrated = Stopwatch.GetTimestamp();
    }

    /// <summary>After a submission: takes over its query slot (<paramref name="slot"/> becomes -1).</summary>
    public void Submitted(QueueSubmission record, ref int slot)
    {
        lock (_gate)
        {
            if (_records.Count >= MaxRecords)
            {
                Overflow = true;
                Trim();
            }
            _records.Add(record);
            _pending.Enqueue((record, slot));
            if (_pending.Count == 1)
            {
                Volatile.Write(ref _oldestPending, record.Fence);
            }
            if (!_windowOpen && _records.Count > 64)
            {
                Trim();
            }
        }
        slot = -1;
    }

    /// <summary>The CPU just read <paramref name="completed"/> from the queue's fence.</summary>
    public void Seen(ulong completed)
    {
        if (completed < Volatile.Read(ref _oldestPending) || completed == ulong.MaxValue)
        {
            return;
        }
        long now = Stopwatch.GetTimestamp();
        lock (_gate)
        {
            while (_pending.TryPeek(out (QueueSubmission Record, int Slot) p) && p.Record.Fence <= completed)
            {
                _pending.Dequeue();
                p.Record.SeenComplete = now;
                if (p.Slot >= 0 && _readback!.MappedPointer is not null)
                {
                    ulong* ticks = (ulong*)_readback.MappedPointer + p.Slot * 2;
                    p.Record.BeginTicks = ticks[0];
                    p.Record.EndTicks = ticks[1];
                    _free.Push(p.Slot);
                }
            }
            Volatile.Write(ref _oldestPending, _pending.TryPeek(out (QueueSubmission Record, int Slot) next) ? next.Record.Fence : ulong.MaxValue);
        }
    }

    public void BeginWindow()
    {
        Calibrate();
        lock (_gate)
        {
            Overflow = false;
            _windowOpen = true;
            Trim();
        }
    }

    /// <summary>The records and clock of the window that ends now.</summary>
    public (List<QueueSubmission> Records, QueueClock Clock) EndWindow()
    {
        Calibrate();
        lock (_gate)
        {
            _windowOpen = false;
            return ([.. _records], _clock.Copy());
        }
    }

    /// <summary>Drops the completed records but the last: it says when the queue went idle.</summary>
    private void Trim()
    {
        int running = _records.FindIndex(r => r.SeenComplete == 0);
        int completed = running < 0 ? _records.Count : running;
        if (completed > 1)
        {
            _records.RemoveRange(0, completed - 1);
        }
        if (_records.Count > 0)
        {
            _clock.TrimBefore(_records[0].Before);
        }
    }

    public void Dispose()
    {
        _heap?.Dispose();
        _readback?.ReleaseNative();
    }
}

/// <summary>The debug key <c>profile=queue</c>: how long the compute queue was busy and idle between
/// <see cref="CpuProfiler.Reset"/> and <see cref="CpuProfiler.Report"/>, and what it waited for
/// (<see cref="QueueTimeline"/>), beside the copy queue's load and the expert uploads' rate.</summary>
internal sealed class GpuQueueProfiler(GpuDevice device, GpuQueueStamps compute) : IProfileSource, IDisposable
{
    private long _from = Stopwatch.GetTimestamp();
    private long _expertBytes;
    private long _experts;
    private uint _pageFaults = SystemMemory.PageFaults();
    private BeginEvidence _probe;

    public GpuQueueStamps Compute { get; } = compute;

    /// <summary>Null until the copy queue exists.</summary>
    public GpuQueueStamps? Copies { get; set; }

    /// <summary>The compute queue's part of the last report.</summary>
    public QueueTimeline? Last { get; private set; }

    /// <summary>The adapter's calibrated error of single-dispatch timestamp regions
    /// (<see cref="Runtime.CostModel.TimestampError"/>); null: not calibrated by a load.</summary>
    public double? TimestampError { get; set; }

    /// <summary>A call of <see cref="ExpertUploader.UploadLayer"/> or
    /// <see cref="ExpertUploader.Upload(GpuBufferRange[], Model.ExpertWeights[], int)"/> copied
    /// <paramref name="experts"/> experts, <paramref name="bytes"/> in all, in one <c>moe.upload-memcpy</c>.</summary>
    public void Uploaded(int experts, long bytes)
    {
        Interlocked.Add(ref _experts, experts);
        Interlocked.Add(ref _expertBytes, bytes);
    }

    /// <summary>Submits a few empty lists after idle gaps, to learn whether begin stamps mark the start of a list on
    /// this adapter. Outside any measured window.</summary>
    public void ProbeBeginStamps()
    {
        BeginWindow();
        long from = _from;
        for (int i = 0; i < 6; i++)
        {
            device.Wait(device.ExecuteIsolated(static _ => { }, "stamp probe"));
            Thread.Sleep(3);
        }
        (List<QueueSubmission> records, QueueClock clock) = Compute.EndWindow();
        _probe = QueueTimeline.Analyze(records, clock, from, Stopwatch.GetTimestamp(), Stopwatch.Frequency).Evidence;
    }

    public void BeginWindow()
    {
        Compute.BeginWindow();
        Copies?.BeginWindow();
        Interlocked.Exchange(ref _expertBytes, 0);
        Interlocked.Exchange(ref _experts, 0);
        _pageFaults = SystemMemory.PageFaults();
        _from = Stopwatch.GetTimestamp();
    }

    public string EndWindow()
    {
        long to = Stopwatch.GetTimestamp();
        uint faults = SystemMemory.PageFaults() - _pageFaults;
        var sb = new StringBuilder("  GPU queue (profile=queue):").AppendLine();
        if (device.IsLost)
        {
            return sb.Append("  the device was lost: nothing to report").ToString();
        }
        bool finished = device.WaitForStamps(TimeSpan.FromSeconds(2));
        (List<QueueSubmission> computeRecords, QueueClock computeClock) = Compute.EndWindow();
        (List<QueueSubmission> Records, QueueClock Clock)? copies = Copies?.EndWindow();

        static Func<ulong, double?> EndOf(List<QueueSubmission> records, QueueClock clock)
        {
            Dictionary<ulong, ulong> ticks = records.ToDictionary(r => r.Fence, r => r.EndTicks);
            return fence => ticks.TryGetValue(fence, out ulong t) ? clock.ToCpu(t) : null;
        }
        QueueTimeline? copy = copies is { } c
            ? QueueTimeline.Analyze(c.Records, c.Clock, _from, to, Stopwatch.Frequency, EndOf(computeRecords, computeClock))
            : null;
        bool copyEnds = copy is { ClocksAgree: true } && Copies!.Timestamps && !Copies.Overflow;
        QueueTimeline compute = QueueTimeline.Analyze(computeRecords, computeClock, _from, to, Stopwatch.Frequency,
            copyEnds ? EndOf(copies!.Value.Records, copies.Value.Clock) : null, _probe);
        if (!finished)
        {
            compute.Distrust.Add("work submitted in the window was still running 2 s after it");
        }
        if (Compute.Overflow)
        {
            compute.Distrust.Add("more submissions than are recorded");
        }
        if (Copies is { Overflow: true })
        {
            copy!.Distrust.Add("more submissions than are recorded");
        }
        Last = compute;
        compute.Describe(sb);
        if (TimestampError is { } error)
        {
            sb.AppendLine(string.Create(CultureInfo.InvariantCulture,
                $"    calibrated error of a single-dispatch timestamp region: {error * 100:F1}%"));
        }
        copy?.DescribeCopies(sb, Copies!.Timestamps);

        (double memcpyMs, long calls) = CpuProfiler.Section("moe.upload-memcpy");
        long bytes = Interlocked.Read(ref _expertBytes);
        sb.AppendLine(calls == 0 ? "  expert uploads: none"
            : string.Create(CultureInfo.InvariantCulture,
                $"  expert uploads: {calls} calls, {Interlocked.Read(ref _experts)} experts, {bytes} bytes, memcpy {bytes / memcpyMs / 1e6:F1} GB/s"));
        sb.Append(CultureInfo.InvariantCulture, $"  page faults of the process (soft and hard): {faults}");
        return sb.ToString();
    }

    public void Dispose()
    {
        Copies?.Dispose();
        Compute.Dispose();
    }
}
