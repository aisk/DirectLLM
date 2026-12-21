using System.Diagnostics;
using DirectLLM.Cpu;
using SharpGen.Runtime;
using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

// GpuDevice: a D3D12 copy queue next to the compute queue, for copies that should run while the compute queue
// computes (the expert uploads of a prefill).
internal sealed unsafe partial class GpuDevice
{
    private CopyQueueState? _copy;

    // The newest copy-queue fence value the compute queue has been told to wait for.
    private ulong _copyWaited;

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

        // The compute-queue fence value the open copy list waits for before it runs (0: none).
        public ulong AfterCompute;
        public ulong ComputeWaited;
    }

    /// <summary>Records a copy on the copy queue (created on first use). It runs after the compute-queue work that
    /// <see cref="CopyAfter"/> named and concurrently with the rest: the caller orders it against earlier readers of
    /// <paramref name="destination"/> by that call. Every later <see cref="Submit"/> of the compute queue waits for it
    /// (it submits the open copy list first), so work recorded after this call reads the copied bytes. Buffers
    /// are always in simultaneous access in D3D12, so the compute queue may read other ranges of the destination
    /// meanwhile. Both buffers remember the copy (<see cref="GpuBuffer.LastCopyFence"/>), so releasing either waits
    /// for it. Returns the copy-queue fence value that marks its completion (<see cref="CopyComplete"/>).</summary>
    public ulong QueueCopy(GpuBufferRange destination, GpuBufferRange source)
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
        c.List.CopyBufferRegion(destination.Buffer.Resource, destination.Offset, source.Buffer.Resource,
            source.Offset, source.Length);
        c.Recorded = true;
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
    /// one. A failure leaves the copy queue unusable, so it marks the device lost.</summary>
    public ulong SubmitCopies()
    {
        if (_copy is not { } c || !c.Recorded)
        {
            return _copy?.LastSubmitted ?? 0;
        }
        ThrowIfLost();
        ulong value = c.LastSubmitted + 1;
        try
        {
            c.List.Close();
            if (c.AfterCompute > c.ComputeWaited && c.AfterCompute > CompletedFenceValue())
            {
                c.Queue.Wait(_fence, c.AfterCompute).CheckError();
                c.ComputeWaited = c.AfterCompute;
            }
            c.Queue.ExecuteCommandList(c.List);
            c.Queue.Signal(c.Fence, value).CheckError();
            c.LastSubmitted = value;
            c.AllocatorFence[c.Index] = value;
            c.Recorded = false;
            c.Index = (c.Index + 1) % c.Allocators.Length;
            WaitCopyCore(c, c.AllocatorFence[c.Index]);
            c.Allocators[c.Index].Reset();
            c.List.Reset(c.Allocators[c.Index]);
        }
        catch (Exception exception) when (exception is not DeviceRemovedException)
        {
            MarkLost($"copy queue: {exception.Message}");
            throw new DeviceRemovedException($"copy queue: submission failed: {exception.Message}; the device is unusable",
                exception);
        }
        return value;
    }

    /// <summary>Whether the copy-queue submission with this fence value has completed.</summary>
    public bool CopyComplete(ulong fence) => _copy is not { } c || fence <= CopyCompleted(c);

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

    /// <summary>Before a compute submission: submits the open copy list and makes the compute queue wait for every
    /// copy submitted so far.</summary>
    private void JoinCopies()
    {
        if (_copy is not { } c)
        {
            return;
        }
        SubmitCopies();
        if (c.LastSubmitted > _copyWaited)
        {
            if (c.LastSubmitted > CopyCompleted(c))
            {
                _queue.Wait(c.Fence, c.LastSubmitted).CheckError();
            }
            _copyWaited = c.LastSubmitted;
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
                SubmitCopies();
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
            return c.Fence.CompletedValue;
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

    private CopyQueueState CreateCopyQueue()
    {
        const int allocators = 8;
        var allocs = new ID3D12CommandAllocator[allocators];
        for (int i = 0; i < allocators; i++)
        {
            allocs[i] = _device.CreateCommandAllocator(CommandListType.Copy);
        }
        return new CopyQueueState
        {
            Queue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Copy)),
            Fence = _device.CreateFence(),
            List = _device.CreateCommandList<ID3D12GraphicsCommandList>(CommandListType.Copy, allocs[0]),
            Allocators = allocs,
            AllocatorFence = new ulong[allocators],
        };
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
