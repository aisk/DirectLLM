using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Copies experts from the mmap into VRAM through a ring of write-combined staging buffers: the CPU fills
/// one (in parallel, which also overlaps page faults on a cold page cache) while the GPU copies the previous ones;
/// copies are recorded into the open command list, and every few experts the list is submitted. A CPU-visible
/// destination (a direct weight buffer, <see cref="WeightBuffers"/>) is filled in place by the same parallel memcpy,
/// without a staging buffer or a GPU copy, once the GPU no longer uses it.</summary>
internal sealed unsafe class ExpertUploader : IDisposable
{
    private readonly GpuBackend _b;
    private readonly CpuThreadPool _pool;
    private readonly GpuBuffer[] _ring;
    private readonly GpuBuffer[] _batch;
    private readonly int[] _batchRing;

    // Per ring buffer: the copy-queue fence of its last copy (0: none).
    private readonly ulong[] _ringCopyFence;
    private readonly int _uploadsPerSubmit;
    private int _next;
    private int _sinceSubmit;

    // Background uploads (decode cache warming): a memcpy into a staging buffer on a worker thread; the caller
    // records the GPU copy once it is done (TryTakeCompleted).
    private readonly GpuBuffer[] _async;
    private readonly Task?[] _asyncCopy;
    private readonly (int Layer, int Expert, ulong Bytes)[] _asyncWhat;

    public ExpertUploader(GpuBackend backend, CpuThreadPool pool, ulong slotBytes, int ringSize, int uploadsPerSubmit)
    {
        _b = backend;
        _pool = pool;
        _uploadsPerSubmit = Math.Max(1, uploadsPerSubmit);
        _ring = new GpuBuffer[Math.Max(2, ringSize)];
        _batch = new GpuBuffer[Math.Min(4, _ring.Length / 2)];
        _batchRing = new int[_batch.Length];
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

    /// <summary>Experts <see cref="Upload(GpuBufferRange[], ExpertWeights[], int, bool)"/> copies at most at once (half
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
    /// list if it does) and nothing is recorded. <paramref name="copyQueue"/>: the GPU copies go to the device's copy
    /// queue (<see cref="GpuDevice.QueueCopy"/>), so they run while the compute queue computes; the caller orders
    /// them after the readers of the destinations (<see cref="GpuDevice.CopyAfter"/>).</summary>
    public void Upload(GpuBufferRange[] destinations, ExpertWeights[] weights, int count, bool copyQueue = false)
    {
        _b.Device.UploadCancellation.ThrowIfCancellationRequested();
        if (count < 1 || count > MaxBatch)
        {
            throw new ArgumentOutOfRangeException(nameof(count));
        }
        for (int i = 0; i < count; i++)
        {
            if ((ulong)weights[i].Bytes > _ring[0].Size)
            {
                throw new ArgumentException(
                    $"{weights[i].Gate.Name}: an expert of {weights[i].Bytes} bytes; the staging buffers hold {_ring[0].Size}");
            }
        }
        GpuDevice device = _b.Device;
        const long piece = 256 << 10;
        var dst = new nint[count];
        var src = new (nint Gate, nint Up, nint Down, long G, long U, long Total)[count];
        var firstPiece = new int[count + 1];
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
            ExpertWeights w = weights[i];
            dst[i] = (nint)(target.MappedPointer + destinations[i].Offset);
            src[i] = ((nint)w.Gate.Data, (nint)w.Up.Data, (nint)w.Down.Data, w.Gate.ByteSize, w.Up.ByteSize, w.Bytes);
            firstPiece[i + 1] = firstPiece[i] + (int)((w.Bytes + piece - 1) / piece);
        }
        for (int i = 0; i < count && !direct; i++)
        {
            int ring = _next;
            GpuBuffer staging = _ring[ring];
            _next = (_next + 1) % _ring.Length;
            if (staging.Epoch == device.OpenEpoch)
            {
                _b.Submit("expert upload");
                _sinceSubmit = 0;
            }
            if (!device.IsComplete(staging.LastUseFence))
            {
                long tw = CpuProfiler.Start();
                device.Wait(staging.LastUseFence);
                CpuProfiler.Stop("moe.upload-wait", tw);
            }
            if (!device.CopyComplete(_ringCopyFence[ring]))
            {
                long tw = CpuProfiler.Start();
                device.WaitCopy(_ringCopyFence[ring]);
                CpuProfiler.Stop("moe.upload-wait", tw);
            }
            _batch[i] = staging;
            _batchRing[i] = ring;
            ExpertWeights w = weights[i];
            dst[i] = (nint)staging.MappedPointer;
            src[i] = ((nint)w.Gate.Data, (nint)w.Up.Data, (nint)w.Down.Data, w.Gate.ByteSize, w.Up.ByteSize, w.Bytes);
            firstPiece[i + 1] = firstPiece[i] + (int)((w.Bytes + piece - 1) / piece);
        }
        long tc = CpuProfiler.Start();
        _pool.For(firstPiece[count], (s, e) =>
        {
            int x = 0;
            for (int i = s; i < e; i++)
            {
                while (i >= firstPiece[x + 1])
                {
                    x++;
                }
                (nint gp, nint up, nint dp, long g, long u, long total) = src[x];
                byte* to = (byte*)dst[x];
                long o0 = (long)(i - firstPiece[x]) * piece, o1 = Math.Min(total, o0 + piece);
                while (o0 < o1)
                {
                    byte* from;
                    long off, len;
                    if (o0 < g)
                    {
                        from = (byte*)gp; off = o0; len = g;
                    }
                    else if (o0 < g + u)
                    {
                        from = (byte*)up; off = o0 - g; len = u;
                    }
                    else
                    {
                        from = (byte*)dp; off = o0 - g - u; len = total - g - u;
                    }
                    long n = Math.Min(o1 - o0, len - off);
                    Buffer.MemoryCopy(from + off, to + o0, n, n);
                    o0 += n;
                }
            }
        });
        CpuProfiler.Stop("moe.upload-memcpy", tc);
        if (device.QueueProfiler is { } profiler)
        {
            long copied = 0;
            for (int i = 0; i < count; i++)
            {
                copied += src[i].Total;
            }
            profiler.Uploaded(count, copied);
        }
        if (direct)
        {
            return;
        }
        if (copyQueue)
        {
            for (int i = 0; i < count; i++)
            {
                ulong bytes = (ulong)weights[i].Bytes;
                _ringCopyFence[_batchRing[i]] = device.QueueCopy(destinations[i].Slice(0, bytes), _batch[i].Slice(0, bytes));
            }
            // Submitted at once: the copy queue then copies while the CPU fills the next staging buffers.
            long ts = CpuProfiler.Start();
            device.SubmitCopies();
            CpuProfiler.Stop("moe.upload-submit", ts);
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
