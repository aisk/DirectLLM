using System.Diagnostics;
using DirectLLM.Cpu;
using SharpGen.Runtime;
using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

// GpuDevice: Submission: frames in flight (command allocators), fences, waits, discarding recorded work.
internal sealed unsafe partial class GpuDevice
{
    private ulong _lastSubmitted;
    private ulong _submissions;

    private sealed class Frame
    {
        public required ID3D12CommandAllocator Allocator;
        public ulong Fence;
        public int QueryBase;
        public List<(string Name, int Begin, int End)> Regions = new();
        public bool TimingsPending;
    }

    private readonly Frame[] _frames;
    private int _frameIndex;

    /// <summary>Fence value of the last submission (main list or transfer).</summary>
    public ulong LastSubmittedFence => _lastSubmitted;

    /// <summary>Number of open-list submissions (<see cref="Submit"/> calls that executed work). Transfers
    /// (uploads, readbacks, isolated lists) also advance the fence but are not counted here.</summary>
    public ulong SubmissionCount => _submissions;

    /// <summary>Whether anything has been recorded into the open list.</summary>
    public bool HasPendingWork => _recorded || _nextQuery > 0;

    // -------------------------------------------------------------- execution

    /// <summary>Close the open list, execute it and signal; returns the fence
    /// value that marks its completion. Does not wait (except for the command
    /// allocator <see cref="GpuDeviceOptions.FramesInFlight"/> submissions back).
    /// Returns the last fence without submitting when nothing was recorded.
    /// On failure the recorded work is discarded and its state rolled back.</summary>
    public ulong Submit(string what = "submission")
    {
        ThrowIfLost();
        if (!HasPendingWork)
        {
            return _lastSubmitted;
        }
        Frame frame = _frames[_frameIndex];
        int queries = _nextQuery;
        ulong waited;
        try
        {
            // The open list may read what the copy queue writes: submit its copies, and the list waits for them.
            waited = JoinCopies();
        }
        catch (Exception)
        {
            Abandon(frame);
            throw;
        }
        try
        {
            _queueProfiler?.Compute.Close(_list, _openStamp);
            if (queries > 0)
            {
                _list.ResolveQueryData(_queryHeap, QueryType.Timestamp, (uint)frame.QueryBase, (uint)queries,
                    _queryReadback.Resource, (ulong)frame.QueryBase * 8);
            }
            _list.Close();
            Execute(_list, what, ref _openStamp, waited);
            _queue.Signal(_fence, _lastSubmitted + 1).CheckError();
        }
        catch (SharpGenException exception)
        {
            Abandon(frame);
            DrainDebugMessages();
            CheckDeviceRemoved(exception, what);
            throw new InvalidOperationException($"{what}: submission failed: {exception.Message}", exception);
        }

        ulong value = ++_lastSubmitted;
        _submissions++;
        frame.Fence = value;
        frame.TimingsPending = frame.Regions.Count > 0;
        foreach (GpuBuffer buffer in _touched)
        {
            buffer.LastUseFence = value;
            if (buffer.WriteEpoch == _epoch)
            {
                buffer.LastWriteFence = value;
            }
        }
        foreach (ComputeKernel kernel in _touchedKernels)
        {
            kernel.LastUseFence = value;
        }
        for (int i = 0; i < _releases.Count; i++)
        {
            if (_releases[i].Fence == ulong.MaxValue)
            {
                _releases[i] = (value, _releases[i].CopyFence, _releases[i].Item);
            }
        }
        StartNewList();

        // Next frame: its allocator must be idle before reuse.
        _frameIndex = (_frameIndex + 1) % _frames.Length;
        Frame next = _frames[_frameIndex];
        if (next.Fence != 0)
        {
            try
            {
                if (CompletedFenceValue() < next.Fence)
                {
                    long tw = CpuProfiler.Start();
                    // A blocking wait wakes up late (tens of microseconds or more); the oldest frame is usually
                    // about to finish, so poll briefly first.
                    long spinEnd = Stopwatch.GetTimestamp() + Stopwatch.Frequency * _frameSpinMicroseconds / 1_000_000;
                    while (CompletedFenceValue() < next.Fence && Stopwatch.GetTimestamp() < spinEnd)
                    {
                        Thread.SpinWait(20);
                    }
                    WaitCore(next.Fence, _waitTimeout, what);
                    CpuProfiler.Stop("gpu.frame-wait", tw);
                }
            }
            catch (TimeoutException exception)
            {
                // The list is closed and cannot be reset onto a busy allocator: a hung GPU leaves the device in a
                // state no later call could use, so treat it like a removal (the engine rebuilds the device).
                MarkLost($"GPU hang: {exception.Message}");
                throw new DeviceRemovedException($"{what}: {exception.Message}; the device is unusable", exception);
            }
            CollectTimings(next);
        }
        next.Allocator.Reset();
        _list.Reset(next.Allocator);
        _queueProfiler?.Compute.Open(_list, ref _openStamp);
        next.Regions.Clear();
        DrainDebugMessages();
        ReleaseCompleted();
        // Detached copies recorded before this list run after it (they may overwrite what it reads).
        SubmitDetachedCopies(value);
        return value;
    }

    private void StartNewList()
    {
        _epoch++;
        _touched.Clear();
        _touchedKernels.Clear();
        _barriers.Clear();
        _recorded = false;
        _nextQuery = 0;
        InvalidateComputeState();
    }

    /// <summary>Drop everything recorded: the list is reset onto its (idle) allocator. Raises
    /// <see cref="WorkDiscarded"/> when anything had been recorded.</summary>
    private void Abandon(Frame frame)
    {
        bool hadWork = _recorded;
        ulong discarded = _epoch;
        try
        {
            _list.Close();
        }
        catch (SharpGenException)
        {
        }
        // Commands that never executed: their deferred releases can go now.
        for (int i = _releases.Count - 1; i >= 0; i--)
        {
            if (_releases[i].Fence == ulong.MaxValue)
            {
                _releases[i] = (_lastSubmitted, _releases[i].CopyFence, _releases[i].Item);
            }
        }
        frame.Regions.Clear();
        StartNewList();
        DiscardedEpoch = discarded;
        // Results the dropped commands would have written (a quantized GEMM input) are not there to reuse.
        CommandCount++;
        try
        {
            frame.Allocator.Reset();
            _list.Reset(frame.Allocator);
            _queueProfiler?.Compute.Open(_list, ref _openStamp);
        }
        catch (SharpGenException)
        {
        }
        FlushDetachedOnDiscard();
        if (hadWork)
        {
            try
            {
                WorkDiscarded?.Invoke();
            }
            catch (Exception exception)
            {
                _debugSink($"WorkDiscarded handler failed: {exception}");
            }
        }
    }

    /// <summary>Raised whenever recorded work is dropped instead of executed (a failed submission,
    /// <see cref="DiscardPendingWork"/>, a simulated loss), after the open list was reset. State that assumed the
    /// recorded work would run (expert cache slots whose copies were recorded, GPU tables written by copies) must
    /// be rolled back. Handlers must not throw; they may record new work.</summary>
    public event Action? WorkDiscarded;

    /// <summary>The <see cref="OpenEpoch"/> of the list the last <see cref="WorkDiscarded"/> dropped (0: none yet):
    /// state recorded in that epoch never ran.</summary>
    internal ulong DiscardedEpoch { get; private set; }

    /// <summary>Discard everything recorded since the last submission.</summary>
    public void DiscardPendingWork()
    {
        ThrowIfLost();
        Abandon(_frames[_frameIndex]);
    }

    /// <summary>Whether the submission with this fence value has completed.</summary>
    public bool IsComplete(ulong fence) => fence <= CompletedFenceValue();

    /// <summary>Block until <paramref name="fence"/> completes, then release
    /// finished resources and collect timings. Throws
    /// <see cref="DeviceRemovedException"/> on device removal and
    /// <see cref="TimeoutException"/> after the timeout (default from the options).</summary>
    public void Wait(ulong fence, TimeSpan? timeout = null)
    {
        ThrowIfLost();
        if (fence > _lastSubmitted)
        {
            throw new ArgumentOutOfRangeException(nameof(fence), $"fence {fence} was never submitted");
        }
        WaitCore(fence, timeout ?? _waitTimeout, "wait");
        ulong completed = CompletedFenceValue();
        foreach (Frame frame in _frames)
        {
            if (frame.TimingsPending && frame.Fence <= completed)
            {
                CollectTimings(frame);
            }
        }
        ReleaseCompleted();
        DrainDebugMessages();
    }

    private void WaitCore(ulong fence, TimeSpan timeout, string what)
    {
        if (fence == 0)
        {
            return;
        }
        var clock = Stopwatch.StartNew();
        while (CompletedFenceValue() < fence)
        {
            _fence.SetEventOnCompletion(fence, _fenceEvent).CheckError();
            if (CompletedFenceValue() >= fence)
            {
                break;
            }
            TimeSpan left = timeout - clock.Elapsed;
            if (left <= TimeSpan.Zero || !_fenceEvent.WaitOne(left))
            {
                CheckDeviceRemoved(null, what);
                if (CompletedFenceValue() >= fence)
                {
                    break;
                }
                throw new TimeoutException($"{what}: GPU work (fence {fence}) did not finish within {timeout}");
            }
        }
        CheckDeviceRemoved(null, what);
    }

    /// <summary>Submit the open list and wait for it.</summary>
    public void Flush(string what = "flush") => Wait(Submit(what));

    /// <summary>Waits for <paramref name="fence"/>, polling the fence for up to <paramref name="spinMicroseconds"/>
    /// before blocking: a blocking wait wakes up tens to hundreds of microseconds late on Windows.</summary>
    public void WaitSpin(ulong fence, int spinMicroseconds = 3000)
    {
        long end = System.Diagnostics.Stopwatch.GetTimestamp() +
                   spinMicroseconds * System.Diagnostics.Stopwatch.Frequency / 1_000_000;
        while (!IsComplete(fence) && System.Diagnostics.Stopwatch.GetTimestamp() < end)
        {
            Thread.SpinWait(20);
        }
        Wait(fence);
    }

    /// <summary>Submit, wait, and return the submission's timestamp regions.</summary>
    public IReadOnlyList<GpuTiming> ExecuteAndWait(string what = "submission")
    {
        bool hadWork = HasPendingWork;
        ulong fence = Submit(what);
        Wait(fence);
        return hadWork ? TimingsOf(fence) : Array.Empty<GpuTiming>();
    }

    private ulong CompletedFenceValue()
    {
        try
        {
            ulong completed = _fence.CompletedValue;
            _queueProfiler?.Compute.Seen(completed);
            return completed;
        }
        catch (SharpGenException)
        {
            return ulong.MaxValue;
        }
    }
}
