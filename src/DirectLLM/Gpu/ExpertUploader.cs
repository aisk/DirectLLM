using DirectLLM.Cpu;
using DirectLLM.Model;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Gpu;

/// <summary>Copies experts from the mmap into VRAM through a ring of write-combined staging buffers: the CPU fills
/// one (in parallel, which also overlaps page faults on a cold page cache) while the GPU copies the previous ones;
/// copies are recorded into the open command list, and every few experts the list is submitted. A prefill layer's misses
/// go through in one stream (<see cref="UploadLayer"/>), a few experts at a time through <c>Upload</c>. A CPU-visible
/// destination (a direct weight buffer, <see cref="WeightBuffers"/>) is filled in place by the same parallel memcpy,
/// without a staging buffer or a GPU copy, once the GPU no longer uses it.</summary>
internal sealed unsafe class ExpertUploader : IDisposable, IExpertCopyTarget
{
    private readonly GpuBackend _b;
    private readonly CpuThreadPool _pool;
    private readonly GpuBuffer[] _ring;
    private readonly GpuBuffer[] _batch;

    // Per ring buffer: the copy-queue fence of its last copy (0: none).
    private readonly ulong[] _ringCopyFence;
    private readonly int _uploadsPerSubmit;
    private int _next;
    private int _sinceSubmit;

    // The parallel memcpy of a call: its pieces and the cached job that copies them (no allocations per call).
    private readonly ExpertPieces _pieces = new();
    private readonly Action<int, int> _copyPieces;

    // Background uploads (decode cache warming): a memcpy into a staging buffer on a worker thread; the caller
    // records the GPU copy once it is done (TryTakeCompleted).
    private readonly GpuBuffer[] _async;
    private readonly Task?[] _asyncCopy;
    private readonly (int Layer, int Expert, ulong Bytes)[] _asyncWhat;

    public ExpertUploader(GpuBackend backend, CpuThreadPool pool, ulong slotBytes, int ringSize, int uploadsPerSubmit)
    {
        _b = backend;
        _pool = pool;
        _copyPieces = _pieces.CopyRange;
        _uploadsPerSubmit = Math.Max(1, uploadsPerSubmit);
        _ring = new GpuBuffer[Math.Max(2, ringSize)];
        _batch = new GpuBuffer[Math.Min(4, _ring.Length / 2)];
        _ringCopyFence = new ulong[_ring.Length];
        _async = new GpuBuffer[AsyncSlots];
        _asyncCopy = new Task?[AsyncSlots];
        _asyncWhat = new (int, int, ulong)[AsyncSlots];
        try
        {
            for (int i = 0; i < _ring.Length; i++)
            {
                _ring[i] = backend.Device.CreateBuffer(slotBytes, GpuBufferKind.HostVisible, $"expert-staging-{i}");
            }
            for (int i = 0; i < _async.Length; i++)
            {
                _async[i] = backend.Device.CreateBuffer(slotBytes, GpuBufferKind.HostVisible, $"expert-async-{i}");
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Background uploads in flight at most.</summary>
    public const int AsyncSlots = 2;

    public ulong HostBytes => (ulong)(_ring.Length + _async.Length) * _ring[0].Size;

    /// <summary>Whether a background staging buffer is free (<see cref="TryBeginAsync"/> would start).</summary>
    public bool CanBeginAsync
    {
        get
        {
            GpuDevice device = _b.Device;
            for (int i = 0; i < _async.Length; i++)
            {
                if (_asyncCopy[i] is null && AsyncIdle(device, _async[i]))
                {
                    return true;
                }
            }
            return false;
        }
    }

    /// <summary>Starts copying an expert into a free background staging buffer on a worker thread. Returns false
    /// (and does nothing) when none is free: never blocks. <paramref name="hold"/> (the expert's pin in the host
    /// arena) is disposed once the copy is done; on false the caller keeps it.</summary>
    public bool TryBeginAsync(int layer, int expert, in ExpertWeights w, IDisposable? hold = null)
    {
        GpuDevice device = _b.Device;
        for (int i = 0; i < _async.Length; i++)
        {
            GpuBuffer staging = _async[i];
            if (_asyncCopy[i] is not null || !AsyncIdle(device, staging))
            {
                continue;
            }
            nint dst = (nint)staging.MappedPointer;
            (nint Src, long Bytes) g = ((nint)w.Gate.Data, w.Gate.ByteSize);
            (nint Src, long Bytes) u = ((nint)w.Up.Data, w.Up.ByteSize);
            (nint Src, long Bytes) d = ((nint)w.Down.Data, w.Down.ByteSize);
            _asyncWhat[i] = (layer, expert, (ulong)w.Bytes);
            ulong copyFence = staging.LastCopyFence;
            _asyncCopy[i] = Task.Run(() =>
            {
                try
                {
                    // A detached copy may still read the buffer (submitted, about done): the memcpy waits for it.
                    device.SpinUntilCopied(copyFence);
                    Buffer.MemoryCopy((void*)g.Src, (void*)dst, g.Bytes, g.Bytes);
                    Buffer.MemoryCopy((void*)u.Src, (void*)(dst + (nint)g.Bytes), u.Bytes, u.Bytes);
                    Buffer.MemoryCopy((void*)d.Src, (void*)(dst + (nint)(g.Bytes + u.Bytes)), d.Bytes, d.Bytes);
                }
                finally
                {
                    hold?.Dispose();
                }
            });
            return true;
        }
        return false;
    }

    /// <summary>Whether background staging buffer <paramref name="staging"/> may be refilled: no compute-queue copy
    /// reads it any more, and a copy-queue one (<see cref="GpuDevice.QueueCopy"/>, decode's detached copies) is
    /// submitted at least (the memcpy waits for it, <see cref="TryBeginAsync"/>). A detached copy is submitted right
    /// after the compute submission that would have held it in line, so a staging buffer is free at the same points
    /// either way, and so are the uploads that start.</summary>
    private static bool AsyncIdle(GpuDevice device, GpuBuffer staging) =>
        staging.Epoch != device.OpenEpoch && device.IsComplete(staging.LastUseFence) &&
        device.CopySubmitted(staging.LastCopyFence);

    /// <summary>Whether a background upload of (layer, expert) is in flight.</summary>
    public bool AsyncPending(int layer, int expert)
    {
        for (int i = 0; i < _async.Length; i++)
        {
            if (_asyncCopy[i] is not null && _asyncWhat[i].Layer == layer && _asyncWhat[i].Expert == expert)
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Takes one finished background upload (waiting for one if <paramref name="wait"/> and any is in
    /// flight, and <paramref name="waitFor"/>, when given, accepts its (layer, expert)): the caller records the copy
    /// from <paramref name="staging"/> into its slot. Rethrows a failed copy.</summary>
    public bool TryTakeCompleted(bool wait, out int layer, out int expert, out GpuBufferRange staging,
        Func<int, int, bool>? waitFor = null)
    {
        for (int i = 0; i < _async.Length; i++)
        {
            Task? t = _asyncCopy[i];
            if (t is null || (!t.IsCompleted &&
                    (!wait || (waitFor is not null && !waitFor(_asyncWhat[i].Layer, _asyncWhat[i].Expert)))))
            {
                continue;
            }
            _asyncCopy[i] = null;
            t.GetAwaiter().GetResult();
            (layer, expert, ulong bytes) = _asyncWhat[i];
            staging = _async[i].Slice(0, bytes);
            return true;
        }
        (layer, expert, staging) = (-1, -1, default);
        return false;
    }

    /// <summary>A task that completes when every background memcpy started so far has finished (their GPU copies are
    /// still to be recorded, <see cref="TryTakeCompleted"/>). Read it under the caller's lock; await it outside.</summary>
    public Task WhenCopied()
    {
        Task[] running = _asyncCopy.Where(t => t is not null).ToArray()!;
        return running.Length == 0 ? Task.CompletedTask : Task.WhenAll(running);
    }

    /// <summary>Waits until the GPU has finished reading every idle background staging buffer (their copies were
    /// submitted), so <see cref="TryBeginAsync"/> finds them free. Returns false, waiting for nothing, when one is
    /// still in the open command list.</summary>
    public bool WaitForAsyncStaging()
    {
        GpuDevice device = _b.Device;
        for (int i = 0; i < _async.Length; i++)
        {
            if (_asyncCopy[i] is null &&
                (_async[i].Epoch == device.OpenEpoch || !device.CopySubmitted(_async[i].LastCopyFence)))
            {
                return false;
            }
        }
        for (int i = 0; i < _async.Length; i++)
        {
            if (_asyncCopy[i] is null && !device.IsComplete(_async[i].LastUseFence))
            {
                device.Wait(_async[i].LastUseFence);
            }
            if (_asyncCopy[i] is null && !device.CopyComplete(_async[i].LastCopyFence))
            {
                device.WaitCopy(_async[i].LastCopyFence);
            }
        }
        return true;
    }

    /// <summary>Experts <see cref="Upload(GpuBufferRange[], ExpertWeights[], int)"/> copies at most at once (half
    /// the ring, so the CPU fills one half while the GPU copies the other).</summary>
    public int MaxBatch => Math.Min(4, _ring.Length / 2);

    private readonly GpuBufferRange[] _one = new GpuBufferRange[1];
    private readonly ExpertWeights[] _oneW = new ExpertWeights[1];

    /// <summary>Records the copy of one expert (its matrices back to back) into <paramref name="destination"/>.</summary>
    public void Upload(GpuBufferRange destination, in ExpertWeights w)
    {
        _one[0] = destination;
        _oneW[0] = w;
        Upload(_one, _oneW, 1);
    }

    /// <summary>Records the copies of <paramref name="count"/> experts (at most <see cref="MaxBatch"/>), each into its
    /// destination: one parallel memcpy fills their staging buffers, so every worker has pieces to copy. When every
    /// destination is CPU-visible the memcpy writes them in place (after the work that uses them, submitting the open
    /// list if it does) and nothing is recorded.</summary>
    public void Upload(GpuBufferRange[] destinations, ExpertWeights[] weights, int count)
    {
        _b.Device.UploadCancellation.ThrowIfCancellationRequested();
        if (count < 1 || count > MaxBatch)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }
        for (int i = 0; i < count; i++)
        {
            CheckFits(weights[i]);
        }
        GpuDevice device = _b.Device;
        int pieces = 0;
        for (int i = 0; i < count; i++)
        {
            pieces += ExpertPieces.Of(weights[i].Bytes);
        }
        _pieces.Clear(count, pieces);
        bool direct = true;
        for (int i = 0; i < count; i++)
        {
            direct &= WeightBuffers.CpuVisible(destinations[i].Buffer.Kind);
        }
        for (int i = 0; i < count && direct; i++)
        {
            GpuBuffer target = destinations[i].Buffer;
            if ((ulong)weights[i].Bytes > destinations[i].Length)
            {
                throw new ArgumentException($"{weights[i].Gate.Name}: an expert of {weights[i].Bytes} bytes does not fit {destinations[i]}");
            }
            if (target.Epoch == device.OpenEpoch)
            {
                _b.Submit("expert upload");
                _sinceSubmit = 0;
            }
            device.WaitForWrite(target, "expert upload");
            _pieces.Add(target.MappedPointer + destinations[i].Offset, weights[i]);
        }
        for (int i = 0; i < count && !direct; i++)
        {
            int ring = _next;
            GpuBuffer staging = _ring[ring];
            _next = (_next + 1) % _ring.Length;
            long tw = CpuProfiler.Start();
            if (WaitForStaging(ring))
            {
                CpuProfiler.Stop("moe.upload-wait", tw);
            }
            _batch[i] = staging;
            _pieces.Add(staging.MappedPointer, weights[i]);
        }
        long tc = CpuProfiler.Start();
        _pool.For(_pieces.Count, _copyPieces);
        CpuProfiler.Stop("moe.upload-memcpy", tc);
        device.QueueProfiler?.Uploaded(count, _pieces.Bytes);
        if (direct)
        {
            return;
        }
        for (int i = 0; i < count; i++)
        {
            ulong bytes = (ulong)weights[i].Bytes;
            device.Copy(destinations[i].Slice(0, bytes), _batch[i].Slice(0, bytes));
        }
        _sinceSubmit += count;
        if (_sinceSubmit >= _uploadsPerSubmit)
        {
            long ts = CpuProfiler.Start();
            _b.Submit("expert upload");
            CpuProfiler.Stop("moe.upload-submit", ts);
            _sinceSubmit = 0;
        }
    }

    /// <summary>Waits until ring buffer <paramref name="ring"/> may be refilled: submits the open list when it holds the
    /// buffer's last copy, then waits for that copy. Returns whether it had to wait for the GPU.</summary>
    private bool WaitForStaging(int ring)
    {
        GpuDevice device = _b.Device;
        GpuBuffer staging = _ring[ring];
        bool waited = false;
        if (staging.Epoch == device.OpenEpoch)
        {
            _b.Submit("expert upload");
            _sinceSubmit = 0;
        }
        if (!device.IsComplete(staging.LastUseFence))
        {
            device.Wait(staging.LastUseFence);
            waited = true;
        }
        if (!device.CopyComplete(_ringCopyFence[ring]))
        {
            device.WaitCopy(_ringCopyFence[ring]);
            waited = true;
        }
        return waited;
    }

    // The running UploadLayer: its destinations and weights, the ring buffer of its first expert, what to call after
    // each expert, and the experts whose copies are not submitted yet.
    private readonly ExpertCopyStream _stream = new();

    /// <summary>For tests: the stream of <see cref="UploadLayer"/>.</summary>
    internal ExpertCopyStream Stream => _stream;

    private GpuBufferRange[] _streamTo = [];
    private ExpertWeights[] _streamWeights = [];
    private Action<int>? _streamUploaded;
    private bool _streamCopyQueue;
    private int _streamBase, _streamOpen;

    /// <summary>Uploads the first <paramref name="count"/> experts of <paramref name="weights"/>, any number of them,
    /// each into its destination, as one stream (<see cref="ExpertCopyStream"/>): the threads fill the ring's staging
    /// buffers while this one records the GPU copies in order and submits them every <see cref="MaxBatch"/> experts.
    /// <paramref name="copyQueue"/>: they go to the device's copy queue (<see cref="GpuDevice.QueueCopy"/>), so they run
    /// while the compute queue computes; the caller orders them after the readers of the destinations
    /// (<see cref="GpuDevice.CopyAfter"/>). After expert i's copy is recorded, <paramref name="uploaded"/>(i) is called on this
    /// thread: work it records and submits that reads experts 0..i runs after their copies, and the other threads go on
    /// copying meanwhile. It must not use the pool. <paramref name="threads"/>: how many of the pool's threads copy
    /// (null: <see cref="UploadThreads.Auto"/>), by the pages that are mapped already. When this throws, the experts <paramref name="uploaded"/> was not
    /// called for hold no valid copy.</summary>
    public void UploadLayer(GpuBufferRange[] destinations, ExpertWeights[] weights, int count, bool copyQueue,
        Action<int> uploaded, UploadThreads? threads = null)
    {
        for (int i = 0; i < count; i++)
        {
            CheckFits(weights[i]);
        }
        (_streamTo, _streamWeights, _streamUploaded, _streamCopyQueue) = (destinations, weights, uploaded, copyQueue);
        (_streamBase, _streamOpen) = (_next, 0);
        try
        {
            _stream.Run(_pool, weights, count, this, _b.Device.UploadCancellation,
                ThreadsFor(threads ?? UploadThreads.Auto, weights, count));
            if (_streamOpen > 0)
            {
                SubmitStream();
            }
        }
        finally
        {
            _next = (_streamBase + _stream.Queued) % _ring.Length;
            (_streamTo, _streamWeights, _streamUploaded) = ([], [], null);
        }
        _b.Device.QueueProfiler?.Uploaded(count, _stream.Bytes);
    }

    private SystemMemory.PageQuery[] _sample = [];

    /// <summary>The threads for these experts: looks up one page of every matrix, in its middle (a neighbour's copy may
    /// have mapped the first or last), so pages Windows trimmed since the last copy count as not mapped.</summary>
    private int ThreadsFor(UploadThreads threads, ExpertWeights[] weights, int count)
    {
        int pool = _pool.Threads, most = threads.For(1, pool);
        if (most == threads.For(0, pool))
        {
            return most;
        }
        if (_sample.Length < 3 * count)
        {
            _sample = new SystemMemory.PageQuery[3 * Math.Max(count, _sample.Length)];
        }
        for (int i = 0; i < count; i++)
        {
            ref readonly ExpertWeights w = ref weights[i];
            _sample[3 * i].Address = (nint)(w.Gate.Data + w.Gate.ByteSize / 2);
            _sample[3 * i + 1].Address = (nint)(w.Up.Data + w.Up.ByteSize / 2);
            _sample[3 * i + 2].Address = (nint)(w.Down.Data + w.Down.ByteSize / 2);
        }
        int mapped = SystemMemory.InWorkingSet(_sample.AsSpan(0, 3 * count));
        return mapped < 0 ? most : threads.For(1 - mapped / (3.0 * count), pool);
    }

    private void CheckFits(in ExpertWeights w)
    {
        if ((ulong)w.Bytes > _ring[0].Size)
        {
            throw new ArgumentException(
                $"{w.Gate.Name}: an expert of {w.Bytes} bytes; the staging buffers hold {_ring[0].Size}");
        }
    }

    private int RingOf(int index) => (_streamBase + index) % _ring.Length;

    int IExpertCopyTarget.Capacity => _ring.Length;

    byte* IExpertCopyTarget.TryOpen(int index)
    {
        int ring = RingOf(index);
        GpuBuffer staging = _ring[ring];
        GpuDevice device = _b.Device;
        return staging.Epoch != device.OpenEpoch && device.IsComplete(staging.LastUseFence) &&
               device.CopyComplete(_ringCopyFence[ring])
            ? staging.MappedPointer
            : null;
    }

    void IExpertCopyTarget.WaitOpen(int index) => WaitForStaging(RingOf(index));

    void IExpertCopyTarget.Queue(int index)
    {
        int ring = RingOf(index);
        ulong bytes = (ulong)_streamWeights[index].Bytes;
        GpuBufferRange to = _streamTo[index].Slice(0, bytes), from = _ring[ring].Slice(0, bytes);
        if (_streamCopyQueue)
        {
            _ringCopyFence[ring] = _b.Device.QueueCopy(to, from);
        }
        else
        {
            _b.Device.Copy(to, from);
        }
        if (++_streamOpen >= Math.Max(MaxBatch, _streamCopyQueue ? 1 : _uploadsPerSubmit))
        {
            SubmitStream();
        }
        _streamUploaded!(index);
    }

    /// <summary>Submits the stream's copies recorded so far, so the GPU copies while the CPU fills the next staging
    /// buffers.</summary>
    private void SubmitStream()
    {
        _streamOpen = 0;
        long ts = CpuProfiler.Start();
        if (_streamCopyQueue)
        {
            _b.Device.SubmitCopies();
        }
        else
        {
            _b.Submit("expert upload");
            _sinceSubmit = 0;
        }
        CpuProfiler.Stop("moe.upload-submit", ts);
    }

    public void Dispose()
    {
        foreach (Task? t in _asyncCopy ?? [])
        {
            try
            {
                t?.Wait();
            }
            catch (Exception)
            {
                // The upload is dropped anyway.
            }
        }
        foreach (GpuBuffer? b in _ring)
        {
            b?.Dispose();
        }
        foreach (GpuBuffer? b in _async ?? [])
        {
            b?.Dispose();
        }
    }
}
