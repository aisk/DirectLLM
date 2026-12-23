using System.Diagnostics;
using DirectLLM.Cpu;
using SharpGen.Runtime;
using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

// GpuDevice: a D3D12 copy queue next to the compute queue, for copies that should run while the compute queue
// computes (the expert uploads of a prefill, decode's background uploads).
internal sealed unsafe partial class GpuDevice
{
    private CopyQueueState? _copy;

    // The newest copy-queue fence value the compute queue has been told to wait for.
    private ulong _copyWaited;

    // A copy-queue fence the next compute submission waits for besides the joined copies (RequestCopyWait).
    private ulong _copyWaitRequest;

    // Set while the open list's detached copies are being submitted after their compute submission.
    private bool _submittingDetached;

    private sealed class CopyQueueState
    {
        public required ID3D12CommandQueue Queue;
        public required ID3D12Fence Fence;
        public required ID3D12GraphicsCommandList List;
        public required ID3D12CommandAllocator[] Allocators;
        public required ulong[] AllocatorFence;
        public readonly AutoResetEvent Event = new(false);
        public int Index;
        public ulong LastSubmitted;
        public bool Recorded;

        // What the open list holds: copies compute submissions wait for (Joined), or detached copies, which run
        // after the next compute submission and which no compute submission waits for (never both).
        public bool Joined;
        public bool Detached;

        // The newest submitted copy-queue fence of a list with joined copies: what JoinCopies waits for.
        public ulong LastJoined;

        // The compute-queue fence value the open copy list waits for before it runs (0: none).
        public ulong AfterCompute;
        public ulong ComputeWaited;

        // With profile=queue: its stamps, the open list's query slot and the bytes it copies.
        public GpuQueueStamps? Stamps;
        public int OpenStamp = -1;
        public ulong Bytes;
    }

    /// <summary>Records a copy on the copy queue (created on first use). It runs after the submitted compute work that
    /// wrote <paramref name="destination"/>'s buffer, whatever range (<see cref="GpuBuffer.LastWriteFence"/>: D3D12 allows
    /// one writing queue per buffer), and after the work that <see cref="CopyAfter"/> named: by that call the caller
    /// orders it against earlier readers of <paramref name="destination"/>. It runs concurrently with the rest. Every
    /// later <see cref="Submit"/> of the compute queue waits for it (it submits the open copy list first), so work recorded
    /// after this call reads the copied bytes. That holds for the whole open list: writes of the buffer recorded there
    /// already run after the copy too, so the caller submits them first when they touch the same range. Buffers are
    /// always in simultaneous access in D3D12: the compute queue may read other ranges of the destination meanwhile, but
    /// not write them (<see cref="OrderWriteAfterCopies"/>). Both buffers remember the copy
    /// (<see cref="GpuBuffer.LastCopyFence"/>), so releasing either waits for it. Returns the copy-queue fence value that
    /// marks its completion (<see cref="CopyComplete"/>).
    ///
    /// <paramref name="detached"/>: no compute submission waits for the copy (decode's background uploads, which
    /// the compute queue must not wait for in line). It runs after every compute-queue command recorded so far: its
    /// list is submitted right after the next <see cref="Submit"/>, waiting for it on the GPU, so it may overwrite
    /// bytes that work in the open list still reads. A reader of the copied bytes recorded later must be ordered
    /// after it by the caller (<see cref="RequestCopyWait"/>), and so must a compute-queue write of them.</summary>
    public ulong QueueCopy(GpuBufferRange destination, GpuBufferRange source, bool detached = false)
    {
        ThrowIfLost();
        if (destination.Length != source.Length)
        {
            throw new ArgumentException($"copy {source} -> {destination}: lengths differ");
        }
        if (destination.Buffer.Kind is GpuBufferKind.Upload || source.Buffer.Kind is GpuBufferKind.Readback)
        {
            throw new ArgumentException($"copy {source} -> {destination}: wrong buffer kinds");
        }
        foreach (GpuBuffer b in (ReadOnlySpan<GpuBuffer>)[destination.Buffer, source.Buffer])
        {
            if (b.IsDisposed)
            {
                throw new ObjectDisposedException(b.Name);
            }
            if (b.Device != this)
            {
                throw new ArgumentException($"{b.Name} belongs to another device");
            }
        }
        CopyQueueState c = _copy ??= CreateCopyQueue();
        if (detached ? c.Joined : c.Detached)
        {
            // One list holds one kind: joined copies depend on submitted compute work only (CopyAfter), detached ones
            // on the open list, which their submission submits first.
            SubmitCopies();
        }
        c.List.CopyBufferRegion(destination.Buffer.Resource, destination.Offset, source.Buffer.Resource,
            source.Offset, source.Length);
        c.Recorded = true;
        c.Bytes += source.Length;
        if (detached)
        {
            c.Detached = true;
        }
        else
        {
            c.Joined = true;
            // Detached copies run after every compute submission so far anyway. No cycle: submitted compute work waits
            // for submitted copies only.
            c.AfterCompute = Math.Max(c.AfterCompute, destination.Buffer.LastWriteFence);
        }
        ulong value = c.LastSubmitted + 1;
        destination.Buffer.LastCopyFence = value;
        source.Buffer.LastCopyFence = value;
        return value;
    }

    /// <summary>The open copy list runs only after compute-queue fence <paramref name="computeFence"/> (already
    /// submitted) completes: the readers of the bytes its copies overwrite.</summary>
    public void CopyAfter(ulong computeFence)
    {
        if (computeFence > _lastSubmitted)
        {
            throw new ArgumentOutOfRangeException(nameof(computeFence), $"fence {computeFence} was never submitted");
        }
        CopyQueueState c = _copy ??= CreateCopyQueue();
        c.AfterCompute = Math.Max(c.AfterCompute, computeFence);
    }

    /// <summary>Submits the open copy list (when anything was recorded); returns its fence value, else the last
    /// one. Detached copies (<see cref="QueueCopy"/>) go after the open compute list, which is submitted first. A
    /// failure leaves the copy queue unusable, so it marks the device lost.</summary>
    public ulong SubmitCopies()
    {
        if (_copy is not { } c || !c.Recorded)
        {
            return _copy?.LastSubmitted ?? 0;
        }
        ThrowIfLost();
        if (c.Detached && !_submittingDetached)
        {
            // The compute work recorded before the copies may read what they overwrite: submit it first; Submit then
            // submits the copies after it.
            Submit("copy dependency");
            SubmitDetachedAfter(_lastSubmitted); // when the open list held nothing to submit
            return c.LastSubmitted;
        }
        ulong value = c.LastSubmitted + 1;
        try
        {
            c.Stamps?.Close(c.List, c.OpenStamp);
            c.List.Close();
            ulong waited = 0;
            if (c.AfterCompute > c.ComputeWaited)
            {
                if (c.AfterCompute > CompletedFenceValue())
                {
                    c.Queue.Wait(_fence, c.AfterCompute).CheckError();
                    waited = c.AfterCompute;
                }
                c.ComputeWaited = c.AfterCompute;
            }
            ExecuteCopies(c, value, waited);
            c.Queue.Signal(c.Fence, value).CheckError();
            c.LastSubmitted = value;
            if (c.Joined)
            {
                c.LastJoined = value;
            }
            c.AllocatorFence[c.Index] = value;
            c.Recorded = false;
            c.Joined = false;
            c.Detached = false;
            c.Index = (c.Index + 1) % c.Allocators.Length;
            WaitCopyCore(c, c.AllocatorFence[c.Index]);
            c.Allocators[c.Index].Reset();
            c.List.Reset(c.Allocators[c.Index]);
            c.Stamps?.Open(c.List, ref c.OpenStamp);
        }
        catch (Exception exception) when (exception is not DeviceRemovedException)
        {
            MarkLost($"copy queue: {exception.Message}");
            throw new DeviceRemovedException($"copy queue: submission failed: {exception.Message}; the device is unusable",
                exception);
        }
        return value;
    }

    /// <summary>Executes the closed copy list; with the queue profiler also notes when, and what it had to wait
    /// for.</summary>
    private static void ExecuteCopies(CopyQueueState c, ulong value, ulong waited)
    {
        if (c.Stamps is not { } stamps)
        {
            c.Queue.ExecuteCommandList(c.List);
            return;
        }
        stamps.CalibrateIfDue();
        bool drained = CopyCompleted(c) >= c.LastSubmitted;
        long before = Stopwatch.GetTimestamp();
        c.Queue.ExecuteCommandList(c.List);
        stamps.Submitted(new QueueSubmission
        {
            Label = "copies",
            Fence = value,
            Before = before,
            After = Stopwatch.GetTimestamp(),
            Drained = drained,
            WaitFence = waited,
            Bytes = c.Bytes,
        }, ref c.OpenStamp);
        c.Bytes = 0;
    }

    /// <summary>Submits the open list's detached copies (if any) to run after compute fence
    /// <paramref name="computeFence"/> (submitted).</summary>
    private void SubmitDetachedAfter(ulong computeFence)
    {
        if (_copy is not { Detached: true } c || !c.Recorded)
        {
            return;
        }
        c.AfterCompute = Math.Max(c.AfterCompute, computeFence);
        _submittingDetached = true;
        try
        {
            SubmitCopies();
        }
        finally
        {
            _submittingDetached = false;
        }
    }

    /// <summary>The next compute submission waits on the GPU for copy-queue fence <paramref name="fence"/> (a
    /// detached copy whose bytes the work recorded from now on reads or overwrites). Submits the copy first when it
    /// is still in the open copy list (and so the compute work it runs after).</summary>
    public void RequestCopyWait(ulong fence)
    {
        if (_copy is not { } c || fence == 0 || fence <= _copyWaited || fence <= CopyCompleted(c))
        {
            return;
        }
        if (fence > c.LastSubmitted)
        {
            SubmitCopies();
        }
        _copyWaitRequest = Math.Max(_copyWaitRequest, Math.Min(fence, c.LastSubmitted));
    }

    /// <summary>A compute-queue write of <paramref name="buffer"/> is about to be recorded: the submission that holds it
    /// waits for the submitted copies that use the buffer, whatever ranges they touch. D3D12 lets one queue at a time
    /// write a resource, buffers included: caches may write back whole lines, so writes of neighbouring ranges from two
    /// queues can still corrupt each other. Reads of ranges no copy writes need no wait. A detached copy that is not
    /// submitted yet runs after the open list anyway.</summary>
    private void OrderWriteAfterCopies(GpuBuffer buffer)
    {
        if (buffer.LastCopyFence != 0 && _copy is { } c)
        {
            RequestCopyWait(Math.Min(buffer.LastCopyFence, c.LastSubmitted));
        }
    }

    /// <summary>Whether the copy-queue submission with this fence value has completed.</summary>
    public bool CopyComplete(ulong fence) => _copy is not { } c || fence <= CopyCompleted(c);

    /// <summary>Whether the copy-queue submission with this fence value was submitted (it completes without any
    /// further call).</summary>
    public bool CopySubmitted(ulong fence) => _copy is not { } c || fence <= c.LastSubmitted;

    /// <summary>Spins until submitted copy-queue fence <paramref name="fence"/> completes; callable from any thread
    /// (a background memcpy about to refill a staging buffer a detached copy reads). Throws
    /// <see cref="TimeoutException"/> after the device's wait timeout; a removed device counts as complete.</summary>
    public void SpinUntilCopied(ulong fence)
    {
        if (_copy is not { } c || CopyCompleted(c) >= fence)
        {
            return;
        }
        long end = Stopwatch.GetTimestamp() + (long)(_waitTimeout.TotalSeconds * Stopwatch.Frequency);
        var spin = new SpinWait();
        while (CopyCompleted(c) < fence)
        {
            if (Stopwatch.GetTimestamp() > end)
            {
                throw new TimeoutException($"copy queue: copies (fence {fence}) did not finish within {_waitTimeout}");
            }
            spin.SpinOnce(sleep1Threshold: -1);
        }
    }

    /// <summary>Waits for copy-queue fence <paramref name="fence"/>, submitting the open copy list when the fence is
    /// its own.</summary>
    public void WaitCopy(ulong fence)
    {
        if (_copy is not { } c)
        {
            return;
        }
        if (fence > c.LastSubmitted)
        {
            SubmitCopies();
        }
        long tw = CpuProfiler.Start();
        WaitCopyCore(c, fence);
        CpuProfiler.Stop("gpu.copy-wait", tw);
    }

    /// <summary>Before a compute submission: submits the open copy list unless it holds detached copies (they go
    /// after this submission) and makes the compute queue wait for every joined copy submitted so far and for the
    /// copy <see cref="RequestCopyWait"/> named. Returns the copy-queue fence it now waits for (0: nothing left to
    /// wait for).</summary>
    private ulong JoinCopies()
    {
        if (_copy is not { } c)
        {
            return 0;
        }
        if (!c.Detached)
        {
            SubmitCopies();
        }
        ulong target = Math.Max(c.LastJoined, _copyWaitRequest);
        ulong waited = 0;
        if (target > _copyWaited)
        {
            if (target > CopyCompleted(c))
            {
                _queue.Wait(c.Fence, target).CheckError();
                waited = target;
            }
            _copyWaited = target;
        }
        return waited;
    }

    /// <summary>After compute submission <paramref name="value"/>: submits the detached copies recorded before it.</summary>
    private void SubmitDetachedCopies(ulong value)
    {
        if (_copy is { Detached: true })
        {
            SubmitDetachedAfter(value);
        }
    }

    /// <summary>When recorded compute work is dropped: the detached copies recorded since the last submission still
    /// run (after the submitted work; the dropped readers never run), and this waits for them, so the caller may
    /// hand their destinations out again at once. Errors are swallowed (a lost device runs nothing).</summary>
    private void FlushDetachedOnDiscard()
    {
        if (_copy is not { Detached: true } c || _lost)
        {
            return;
        }
        try
        {
            SubmitDetachedAfter(_lastSubmitted);
            WaitCopyCore(c, c.LastSubmitted);
        }
        catch (Exception)
        {
            // Lost or hung: MarkLost was called where it failed.
        }
    }

    /// <summary>The copy fence a release of <paramref name="buffer"/> must wait for (0: none), submitting the open
    /// copy list when the buffer's last copy is still in it (its compute dependency is submitted already).</summary>
    private ulong PendingCopyFence(GpuBuffer buffer)
    {
        if (_copy is not { } c || buffer.LastCopyFence == 0 || buffer.LastCopyFence <= CopyCompleted(c))
        {
            return 0;
        }
        if (buffer.LastCopyFence > c.LastSubmitted && !_lost)
        {
            try
            {
                SubmitCopies();
            }
            catch (DeviceRemovedException)
            {
                // The copies never run: nothing to wait for.
                return 0;
            }
        }
        return buffer.LastCopyFence <= c.LastSubmitted ? buffer.LastCopyFence : 0;
    }

    /// <summary>Submits the open copy list and waits for every copy (dispose, a simulated loss); errors are
    /// swallowed.</summary>
    private void DrainCopies()
    {
        if (_copy is not { } c)
        {
            return;
        }
        try
        {
            if (!_lost)
            {
                if (c.Detached)
                {
                    // The open compute list never runs now: the copies go after what was submitted.
                    SubmitDetachedAfter(_lastSubmitted);
                }
                else
                {
                    SubmitCopies();
                }
            }
            WaitCopyCore(c, c.LastSubmitted);
        }
        catch (Exception)
        {
            // Lost or hung: release anyway.
        }
    }

    private ulong CopyCompletedValue() => _copy is { } c ? CopyCompleted(c) : ulong.MaxValue;

    private static ulong CopyCompleted(CopyQueueState c)
    {
        try
        {
            ulong completed = c.Fence.CompletedValue;
            c.Stamps?.Seen(completed);
            return completed;
        }
        catch (SharpGenException)
        {
            return ulong.MaxValue;
        }
    }

    private void WaitCopyCore(CopyQueueState c, ulong fence)
    {
        if (fence == 0 || CopyCompleted(c) >= fence)
        {
            return;
        }
        var clock = Stopwatch.StartNew();
        while (CopyCompleted(c) < fence)
        {
            c.Fence.SetEventOnCompletion(fence, c.Event).CheckError();
            if (CopyCompleted(c) >= fence)
            {
                break;
            }
            TimeSpan left = _waitTimeout - clock.Elapsed;
            if (left <= TimeSpan.Zero || !c.Event.WaitOne(left))
            {
                CheckDeviceRemoved(null, "copy queue");
                if (CopyCompleted(c) >= fence)
                {
                    break;
                }
                // A hung copy queue leaves the device in a state no later call could use, like a compute hang.
                MarkLost($"GPU hang: copies (fence {fence}) did not finish within {_waitTimeout}");
                throw new DeviceRemovedException(
                    $"copy queue: copies (fence {fence}) did not finish within {_waitTimeout}; the device is unusable");
            }
        }
    }

    /// <summary>For tests: holds the copy or the compute queue, so nothing submitted to it from now on starts, until the
    /// result is disposed.</summary>
    internal IDisposable HoldQueue(bool copies)
    {
        ID3D12CommandQueue queue = copies ? (_copy ??= CreateCopyQueue()).Queue : _queue;
        return new QueueHold(queue, _device.CreateFence());
    }

    private sealed class QueueHold : IDisposable
    {
        private readonly ID3D12CommandQueue _queue;
        private readonly ID3D12Fence _fence;

        public QueueHold(ID3D12CommandQueue queue, ID3D12Fence fence)
        {
            (_queue, _fence) = (queue, fence);
            queue.Wait(fence, 1).CheckError();
        }

        public void Dispose()
        {
            _fence.Signal(1);
            // The fence must outlive the queue's wait.
            _queue.Signal(_fence, 2).CheckError();
            SpinWait.SpinUntil(() => _fence.CompletedValue >= 2);
            _fence.Dispose();
        }
    }

    private CopyQueueState CreateCopyQueue()
    {
        const int allocators = 8;
        var allocs = new ID3D12CommandAllocator[allocators];
        for (int i = 0; i < allocators; i++)
        {
            allocs[i] = _device.CreateCommandAllocator(CommandListType.Copy);
        }
        var state = new CopyQueueState
        {
            Queue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Copy)),
            Fence = _device.CreateFence(),
            List = _device.CreateCommandList<ID3D12GraphicsCommandList>(CommandListType.Copy, allocs[0]),
            Allocators = allocs,
            AllocatorFence = new ulong[allocators],
        };
        state.Queue.Name = "copy queue"; // debug-layer messages name it
        state.Stamps = CreateCopyStamps(state.Queue, allocators);
        state.Stamps?.Open(state.List, ref state.OpenStamp);
        return state;
    }

    private void DisposeCopyQueue()
    {
        if (_copy is not { } c)
        {
            return;
        }
        c.List.Dispose();
        foreach (ID3D12CommandAllocator a in c.Allocators)
        {
            a.Dispose();
        }
        c.Fence.Dispose();
        c.Queue.Dispose();
        c.Event.Dispose();
        _copy = null;
    }
}
