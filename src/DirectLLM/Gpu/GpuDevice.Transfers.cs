using SharpGen.Runtime;
using Vortice.Direct3D12;

namespace DirectLLM.Gpu;

// GpuDevice: Uploads, readbacks and isolated lists on small transfer command lists.
internal sealed unsafe partial class GpuDevice
{
    // Transfers: small command lists with their own staging buffers.
    private sealed class TransferSlot
    {
        public required ID3D12CommandAllocator Allocator;
        public required ID3D12GraphicsCommandList List;
        public ulong Fence;
        public int Stamp = -1;
        public GpuBuffer? Upload;
        public GpuBuffer? Download;
    }

    private readonly TransferSlot[] _transfers = new TransferSlot[2];
    private int _transferIndex;
    private const ulong StagingChunk = 32UL << 20;

    // ------------------------------------------------------------- transfers

    /// <summary>Checked before each staging chunk of <see cref="Upload(GpuBuffer, ReadOnlySpan{byte}, ulong)"/> (and
    /// each expert of <see cref="ExpertUploader.Upload"/>): a model load sets it to its token, so cancelling stops the
    /// weight uploads, and the reads of the memory-mapped file they page in, within one chunk. The default never
    /// cancels.</summary>
    public CancellationToken UploadCancellation { get; set; }

    private TransferSlot NextTransferSlot(string what)
    {
        TransferSlot slot = _transfers[_transferIndex];
        _transferIndex = (_transferIndex + 1) % _transfers.Length;
        WaitCore(slot.Fence, _waitTimeout, what);
        slot.Allocator.Reset();
        slot.List.Reset(slot.Allocator);
        _queueProfiler?.Compute.Open(slot.List, ref slot.Stamp);
        return slot;
    }

    private ulong ExecuteTransfer(TransferSlot slot, string what)
    {
        try
        {
            _queueProfiler?.Compute.Close(slot.List, slot.Stamp);
            slot.List.Close();
            ulong waited = JoinCopies();
            Execute(slot.List, what, ref slot.Stamp, waited);
            _queue.Signal(_fence, _lastSubmitted + 1).CheckError();
        }
        catch (SharpGenException exception)
        {
            CheckDeviceRemoved(exception, what);
            throw new InvalidOperationException($"{what}: submission failed: {exception.Message}", exception);
        }
        slot.Fence = ++_lastSubmitted;
        CommandCount++;
        return slot.Fence;
    }

    private void CheckNotInOpenList(GpuBuffer buffer, string what)
    {
        if (buffer.Epoch == _epoch)
        {
            throw new InvalidOperationException(
                $"{what}: {buffer.Name} is used by work recorded but not submitted; call Submit() first " +
                "(transfers run before the open list)");
        }
    }

    /// <summary>Copy host data into a buffer. CPU-visible buffers are written in
    /// place (the caller must make sure the GPU is not reading them, unless the buffer has
    /// <see cref="GpuBuffer.OrderedWrites"/>: then the open list must not use it, and the write waits for the
    /// submitted work that does). Device
    /// buffers go through double-buffered staging chunks on transfer lists
    /// executed now, ordered after all submitted work and before the open list;
    /// the open list itself is never submitted. Returns the fence of the last
    /// chunk (the data is already copied out of <paramref name="data"/>).</summary>
    public ulong Upload(GpuBuffer destination, ReadOnlySpan<byte> data, ulong destinationOffset = 0)
    {
        ThrowIfLost();
        destination.CheckRange(destinationOffset, (ulong)data.Length);
        if (destination.IsDisposed)
        {
            throw new ObjectDisposedException(destination.Name);
        }
        if (destination.Kind is GpuBufferKind.HostVisible or GpuBufferKind.Upload or GpuBufferKind.HostCached
            or GpuBufferKind.HostReadback)
        {
            if (destination.OrderedWrites)
            {
                UploadCancellation.ThrowIfCancellationRequested();
                WaitForWrite(destination, "upload");
            }
            data.CopyTo(destination.AsSpan(destinationOffset, data.Length));
            return _lastSubmitted;
        }
        if (destination.Kind is GpuBufferKind.Readback)
        {
            throw new ArgumentException("cannot upload into a readback buffer");
        }
        CheckNotInOpenList(destination, "upload");
        OrderWriteAfterCopies(destination);
        ulong fence = _lastSubmitted;
        for (int done = 0; done < data.Length;)
        {
            UploadCancellation.ThrowIfCancellationRequested();
            int chunk = (int)Math.Min((ulong)(data.Length - done), StagingChunk);
            TransferSlot slot = NextTransferSlot("upload");
            slot.Upload ??= CreateBuffer(StagingChunk, GpuBufferKind.HostVisible, "upload-staging"); // write-combined
            data.Slice(done, chunk).CopyTo(slot.Upload.AsSpan(0, chunk));
            slot.List.CopyBufferRegion(destination.Resource, destinationOffset + (ulong)done, slot.Upload.Resource, 0,
                (ulong)chunk);
            fence = ExecuteTransfer(slot, "upload");
            done += chunk;
        }
        destination.LastUseFence = Math.Max(destination.LastUseFence, fence);
        if (data.Length > 0)
        {
            destination.LastWriteFence = fence;
        }
        return fence;
    }

    /// <summary>Before the CPU writes <paramref name="buffer"/> in place: throws if the open list uses it (as an upload
    /// into device memory does), then waits for the submitted work that does.</summary>
    internal void WaitForWrite(GpuBuffer buffer, string what)
    {
        CheckNotInOpenList(buffer, what);
        if (!IsComplete(buffer.LastUseFence))
        {
            Wait(buffer.LastUseFence);
        }
    }

    public ulong Upload<T>(GpuBuffer destination, ReadOnlySpan<T> data, ulong destinationOffset = 0)
        where T : unmanaged =>
        Upload(destination, System.Runtime.InteropServices.MemoryMarshal.AsBytes(data), destinationOffset);

    /// <summary>Upload from unmanaged memory (e.g. a memory-mapped file) in
    /// double-buffered chunks.</summary>
    public ulong Upload(GpuBufferRange destination, byte* data, ulong bytes)
    {
        ThrowIfLost();
        if (bytes > destination.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(bytes), $"{bytes} bytes do not fit {destination}");
        }
        ulong fence = _lastSubmitted;
        for (ulong done = 0; done < bytes;)
        {
            int chunk = (int)Math.Min(bytes - done, StagingChunk);
            fence = Upload(destination.Buffer, new ReadOnlySpan<byte>(data + done, chunk), destination.Offset + done);
            done += (ulong)chunk;
        }
        return fence;
    }

    /// <summary>Copy buffer contents to the host and wait for them. Sees all
    /// submitted work; throws if the open list uses the buffer (Submit first).
    /// Never submits the open list.</summary>
    public void Readback(GpuBuffer source, Span<byte> data, ulong sourceOffset = 0)
    {
        ThrowIfLost();
        source.CheckRange(sourceOffset, (ulong)data.Length);
        if (source.IsDisposed)
        {
            throw new ObjectDisposedException(source.Name);
        }
        CheckNotInOpenList(source, "readback");
        // HostVisible memory is write-combined (uncached): CPU reads of it are very slow, so it goes through a
        // readback copy like device memory. HostCached and HostReadback memory is cached and coherent: read in place.
        if (source.Kind is GpuBufferKind.Readback or GpuBufferKind.Upload or GpuBufferKind.HostCached
            or GpuBufferKind.HostReadback)
        {
            Wait(source.LastUseFence);
            source.AsSpan(sourceOffset, data.Length).CopyTo(data);
            return;
        }
        for (int done = 0; done < data.Length;)
        {
            int chunk = (int)Math.Min((ulong)(data.Length - done), StagingChunk);
            TransferSlot slot = NextTransferSlot("readback");
            slot.Download ??= CreateBuffer(StagingChunk, GpuBufferKind.Readback, "readback-staging");
            slot.List.CopyBufferRegion(slot.Download.Resource, 0, source.Resource, sourceOffset + (ulong)done,
                (ulong)chunk);
            ulong fence = ExecuteTransfer(slot, "readback");
            source.LastUseFence = Math.Max(source.LastUseFence, fence);
            Wait(fence);
            slot.Download.AsSpan(0, chunk).CopyTo(data.Slice(done, chunk));
            done += chunk;
        }
    }

    public void Readback<T>(GpuBuffer source, Span<T> data, ulong sourceOffset = 0) where T : unmanaged =>
        Readback(source, System.Runtime.InteropServices.MemoryMarshal.AsBytes(data), sourceOffset);

    public T[] Readback<T>(GpuBuffer source, int count, ulong sourceOffset = 0) where T : unmanaged
    {
        T[] result = GC.AllocateUninitializedArray<T>(count);
        Readback<T>(source, result.AsSpan(), sourceOffset);
        return result;
    }

    /// <summary>Record arbitrary commands into a separate list and execute it now
    /// (before the open list); returns its fence. Buffers it touches start in
    /// COMMON (promotion) and decay afterwards.</summary>
    public ulong ExecuteIsolated(Action<ID3D12GraphicsCommandList> record, string what)
    {
        ThrowIfLost();
        TransferSlot slot = NextTransferSlot(what);
        record(slot.List);
        return ExecuteTransfer(slot, what);
    }
}
