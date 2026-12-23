using System.Diagnostics;
using SharpGen.Runtime;
using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

// GpuDevice: the stamps of the debug key profile=queue (GpuQueueProfiler). Without it nothing here is created.
internal sealed unsafe partial class GpuDevice
{
    private readonly GpuQueueProfiler? _queueProfiler;

    // Query slot of the open list (-1: not stamped).
    private int _openStamp = -1;

    /// <summary>The queue profiler, when <see cref="GpuDeviceOptions.QueueTimestamps"/> asked for it.</summary>
    public GpuQueueProfiler? QueueProfiler => _queueProfiler;

    /// <summary>Query slots are taken when a list is opened and given back when its fence is seen completed.</summary>
    private GpuQueueStamps CreateStamps(ID3D12CommandQueue queue, QueryHeapType type, int lists, string name)
    {
        int slots = lists * 2 + 8;
        ID3D12QueryHeap heap = _device.CreateQueryHeap<ID3D12QueryHeap>(new QueryHeapDescription(type, (uint)slots * 2));
        GpuBuffer? readback = null;
        try
        {
            readback = CreateBuffer((ulong)slots * 16, GpuBufferKind.Readback, name);
            return new GpuQueueStamps(queue, heap, readback, slots);
        }
        catch
        {
            readback?.ReleaseNative();
            heap.Dispose();
            throw;
        }
    }

    /// <summary>The copy queue's stamps; only counts where it has no timestamp queries, or where creating them
    /// fails. (A copy list may call EndQuery and ResolveQueryData: Microsoft Learn, "Creating and recording command
    /// lists and bundles", the table of command list API restrictions.)</summary>
    private GpuQueueStamps? CreateCopyStamps(ID3D12CommandQueue queue, int allocators)
    {
        if (_queueProfiler is null)
        {
            return null;
        }
        GpuQueueStamps? stamps = null;
        if (Caps.CopyQueueTimestamps)
        {
            try
            {
                stamps = CreateStamps(queue, QueryHeapType.CopyQueueTimestamp, allocators, "copy-queue-timestamps");
            }
            catch (Exception exception) when (exception is SharpGenException or OutOfVideoMemoryException && !IsRemoved())
            {
                _debugSink($"profile=queue: no copy-queue timestamps: {exception.Message}");
            }
        }
        stamps ??= new GpuQueueStamps(queue, null, null, 0);
        stamps.BeginWindow();
        _queueProfiler.Copies = stamps;
        return stamps;
    }

    /// <summary>Executes a compute list; with the queue profiler also notes when, and what it had to wait for.</summary>
    private void Execute(ID3D12GraphicsCommandList list, string what, ref int stamp, ulong waited)
    {
        if (_queueProfiler is null)
        {
            _queue.ExecuteCommandList(list);
            return;
        }
        GpuQueueStamps stamps = _queueProfiler.Compute;
        stamps.CalibrateIfDue();
        bool drained = CompletedFenceValue() >= _lastSubmitted;
        long before = Stopwatch.GetTimestamp();
        _queue.ExecuteCommandList(list);
        stamps.Submitted(new QueueSubmission
        {
            Label = what,
            Fence = _lastSubmitted + 1,
            Before = before,
            After = Stopwatch.GetTimestamp(),
            Drained = drained,
            WaitFence = waited,
        }, ref stamp);
    }

    /// <summary>Waits until every submission's fence has been seen completed; false after
    /// <paramref name="timeout"/>.</summary>
    internal bool WaitForStamps(TimeSpan timeout)
    {
        long end = Stopwatch.GetTimestamp() + (long)(timeout.TotalSeconds * Stopwatch.Frequency);
        var spin = new SpinWait();
        while (CompletedFenceValue() < _lastSubmitted || (_copy is { } c && CopyCompleted(c) < c.LastSubmitted))
        {
            if (Stopwatch.GetTimestamp() > end)
            {
                return false;
            }
            spin.SpinOnce();
        }
        return true;
    }
}
