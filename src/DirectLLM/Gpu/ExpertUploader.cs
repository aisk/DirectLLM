using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Copies experts from the mmap into VRAM through a ring of write-combined staging buffers: the CPU fills
/// one (in parallel, which also overlaps page faults on a cold page cache) while the GPU copies the previous ones;
/// copies are recorded into the open command list, and every few experts the list is submitted.</summary>
public sealed unsafe class ExpertUploader : IDisposable
{
    private readonly GpuBackend _b;
    private readonly CpuThreadPool _pool;
    private readonly GpuBuffer[] _ring;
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
                if (_asyncCopy[i] is null && _async[i].Epoch != device.OpenEpoch &&
                    device.IsComplete(_async[i].LastUseFence))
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
            if (_asyncCopy[i] is not null || staging.Epoch == device.OpenEpoch || !device.IsComplete(staging.LastUseFence))
            {
                continue;
            }
            nint dst = (nint)staging.MappedPointer;
            (nint Src, long Bytes) g = ((nint)w.Gate.Data, w.Gate.ByteSize);
            (nint Src, long Bytes) u = ((nint)w.Up.Data, w.Up.ByteSize);
            (nint Src, long Bytes) d = ((nint)w.Down.Data, w.Down.ByteSize);
            _asyncWhat[i] = (layer, expert, (ulong)w.Bytes);
            _asyncCopy[i] = Task.Run(() =>
            {
                try
                {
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
    /// flight): the caller records the copy from <paramref name="staging"/> into its slot. Rethrows a failed copy.</summary>
    public bool TryTakeCompleted(bool wait, out int layer, out int expert, out GpuBufferRange staging)
    {
        for (int i = 0; i < _async.Length; i++)
        {
            Task? t = _asyncCopy[i];
            if (t is null || (!wait && !t.IsCompleted))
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

    /// <summary>Records the copy of one expert (its matrices back to back) into <paramref name="destination"/>.</summary>
    public void Upload(GpuBufferRange destination, in ExpertWeights w)
    {
        _b.Device.UploadCancellation.ThrowIfCancellationRequested();
        ulong bytes = (ulong)w.Bytes;
        GpuBuffer staging = _ring[_next];
        _next = (_next + 1) % _ring.Length;
        GpuDevice device = _b.Device;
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
        long tc = CpuProfiler.Start();
        byte* dst = staging.MappedPointer;
        long g = w.Gate.ByteSize, u = w.Up.ByteSize, d = w.Down.ByteSize;
        byte* gs = w.Gate.Data, us = w.Up.Data, ds = w.Down.Data;
        const long piece = 256 << 10;
        long total = g + u + d;
        int pieces = (int)((total + piece - 1) / piece);
        _pool.For(pieces, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                long o0 = i * piece, o1 = Math.Min(total, o0 + piece);
                while (o0 < o1)
                {
                    byte* src;
                    long off, len;
                    if (o0 < g)
                    {
                        src = gs; off = o0; len = g;
                    }
                    else if (o0 < g + u)
                    {
                        src = us; off = o0 - g; len = u;
                    }
                    else
                    {
                        src = ds; off = o0 - g - u; len = d;
                    }
                    long n = Math.Min(o1 - o0, len - off);
                    Buffer.MemoryCopy(src + off, dst + o0, n, n);
                    o0 += n;
                }
            }
        });
        CpuProfiler.Stop("moe.upload-memcpy", tc);
        device.Copy(destination.Slice(0, bytes), staging.Slice(0, bytes));
        if (++_sinceSubmit >= _uploadsPerSubmit)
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
