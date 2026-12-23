using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;
using Microsoft.Win32.SafeHandles;
using Vortice.Direct3D12;

/// <summary>Bytes [<see cref="Offset"/>, + <see cref="Bytes"/>) of the file go to <see cref="To"/> within the unit's
/// destination.</summary>
internal readonly record struct DiskExtent(long Offset, int Bytes, int To);

/// <summary>What one staging buffer takes: an expert (three extents) or a chunk of a load (one).</summary>
internal sealed record DiskUnit(DiskExtent[] Extents)
{
    public int Bytes { get; } = Extents.Sum(e => e.Bytes);
}

/// <summary>The units of a figure: which bytes of the file are read, in which pieces.</summary>
internal sealed record DiskShape(string Name, DiskUnit[] Units, int Ring)
{
    /// <summary>Every offset ends in this, as a GGUF tensor's may: no read starts on a sector by luck.</summary>
    public const int Shift = 32;

    public int UnitBytes { get; } = Units[0].Bytes;

    /// <summary>Experts whose matrices lie as in a GGUF file: all gates, then all ups, then all downs.</summary>
    public static DiskShape Experts(long start, long bytes, int[] matrices)
    {
        long expert = matrices.Sum(m => (long)m);
        int count = (int)((bytes - 4096) / expert);
        var units = new DiskUnit[count];
        for (int e = 0; e < count; e++)
        {
            var extents = new DiskExtent[matrices.Length];
            long at = start;
            int to = 0;
            for (int m = 0; m < matrices.Length; m++)
            {
                extents[m] = new DiskExtent(at + Shift * (m + 1) + (long)e * matrices[m], matrices[m], to);
                at += (long)count * matrices[m];
                to += matrices[m];
            }
            units[e] = new DiskUnit(extents);
        }
        return new DiskShape("experts", units, 32);
    }

    public static DiskShape Chunks(string name, long start, long bytes, int size, int ring)
    {
        int count = (int)Math.Max(1, (bytes - 4096) / size);
        return new DiskShape(name, Enumerable.Range(0, count).Select(i =>
            new DiskUnit([new DiskExtent(start + Shift + (long)i * size, size, 0)])).ToArray(), ring);
    }

    /// <summary>As many units as <paramref name="bytes"/> take, going around the file from unit <paramref name="from"/>.</summary>
    public DiskUnit[] Take(long bytes, int from)
    {
        int count = (int)Math.Max(1, bytes / UnitBytes);
        return Enumerable.Range(0, count).Select(i => Units[(int)(((long)from + i) % Units.Length)]).ToArray();
    }
}

/// <summary>Reads units from the disk into slots of memory, several at a time.</summary>
internal interface IDiskReader : IDisposable
{
    /// <summary>Bytes a slot needs for a unit.</summary>
    int SlotBytes(int unitBytes);

    object Start(DiskUnit unit, nint slot);

    bool IsDone(object read);

    /// <summary>Blocks until the unit is in its slot; throws when a read failed.</summary>
    void Wait(object read);

    /// <summary>Where in the slot each part of the unit lies: (offset in the slot, offset in the destination, bytes).</summary>
    IEnumerable<(int From, int To, int Bytes)> Parts(DiskUnit unit);
}

/// <summary>Today's reader (<see cref="ExpertFileReader"/>): unbuffered reads into bounce buffers, then a memcpy.</summary>
internal sealed class BounceReader(string path, int depth) : IDiskReader
{
    private readonly ExpertFileReader _reader = new(path, depth, log: Console.WriteLine);

    /// <summary>False when the volume refused unbuffered reads and the reader fell back.</summary>
    public bool Unbuffered => _reader.Unbuffered;

    public int SlotBytes(int unitBytes) => unitBytes;

    public object Start(DiskUnit unit, nint slot)
    {
        var extents = new FileExtent[unit.Extents.Length];
        for (int i = 0; i < extents.Length; i++)
        {
            DiskExtent e = unit.Extents[i];
            extents[i] = new FileExtent(e.Offset, e.Bytes, slot + e.To);
        }
        return _reader.Submit(extents);
    }

    public bool IsDone(object read) => ((ReadGroup)read).IsCompleted;

    public void Wait(object read)
    {
        ((ReadGroup)read).Wait();
        ((ReadGroup)read).ThrowIfFailed("disk-upload");
    }

    public IEnumerable<(int From, int To, int Bytes)> Parts(DiskUnit unit) => [(0, 0, unit.Bytes)];

    public void Dispose() => _reader.Dispose();
}

/// <summary>Direct reads: unbuffered reads whose buffer is the slot itself. A read covers whole sectors, so an extent lies
/// in the slot behind the bytes of its first sector that come before it. As in today's reader, a thread per outstanding
/// read issues them.</summary>
internal sealed unsafe class DirectReader : IDiskReader
{
    private const int Sector = ExpertFileReader.DefaultAlignment, MaxExtents = 3;

    private sealed class Pending(int left)
    {
        public int Left = left;
        public Exception? Error;
    }

    private readonly SafeFileHandle _file;
    private readonly int _maxRead;
    private readonly Thread[] _lanes;
    private readonly Queue<(Pending Owner, long Offset, int Bytes, int Needed, nint To)> _queue = new();
    private bool _stop;

    public DirectReader(string path, int depth, int maxRead = 8 << 20)
    {
        _maxRead = Math.Max(Sector, maxRead / Sector * Sector);
        _file = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.Asynchronous | DiskNative.NoBuffering);
        _lanes = new Thread[depth];
        for (int i = 0; i < depth; i++)
        {
            _lanes[i] = new Thread(Lane) { IsBackground = true, Name = $"direct-read-{i}" };
            _lanes[i].Start();
        }
    }

    public int SlotBytes(int unitBytes) => unitBytes + 2 * MaxExtents * Sector;

    private static int Head(DiskExtent e) => (int)(e.Offset % Sector);

    private static int Covered(DiskExtent e) => (Head(e) + e.Bytes + Sector - 1) / Sector * Sector;

    public object Start(DiskUnit unit, nint slot)
    {
        if (unit.Extents.Length > MaxExtents || slot % Sector != 0)
        {
            throw new ArgumentException("direct read: too many extents or a slot that is not aligned");
        }
        var reads = new List<(long Offset, int Bytes, int Needed, nint To)>();
        nint at = slot;
        foreach (DiskExtent e in unit.Extents)
        {
            int covered = Covered(e), needed = Head(e) + e.Bytes;
            for (int o = 0; o < covered; o += _maxRead)
            {
                int n = Math.Min(_maxRead, covered - o);
                // Only the last read may end early, at the end of the file.
                reads.Add((e.Offset - Head(e) + o, n, Math.Min(n, needed - o), at + o));
            }
            at += covered;
        }
        var pending = new Pending(reads.Count);
        lock (_queue)
        {
            foreach ((long offset, int bytes, int needed, nint to) in reads)
            {
                _queue.Enqueue((pending, offset, bytes, needed, to));
            }
            Monitor.PulseAll(_queue);
        }
        return pending;
    }

    private void Lane()
    {
        while (true)
        {
            (Pending Owner, long Offset, int Bytes, int Needed, nint To) read;
            lock (_queue)
            {
                while (_queue.Count == 0 && !_stop)
                {
                    Monitor.Wait(_queue);
                }
                if (_queue.Count == 0)
                {
                    return;
                }
                read = _queue.Dequeue();
            }
            Exception? error = null;
            try
            {
                int got = RandomAccess.Read(_file, new Span<byte>((void*)read.To, read.Bytes), read.Offset);
                if (got < read.Needed)
                {
                    error = new EndOfStreamException($"read {got} of {read.Needed} bytes at {read.Offset}");
                }
            }
            catch (Exception e)
            {
                error = e;
            }
            Finish(read.Owner, error);
        }
    }

    private static void Finish(Pending owner, Exception? error)
    {
        lock (owner)
        {
            owner.Error ??= error;
            owner.Left--;
            Monitor.PulseAll(owner);
        }
    }

    /// <summary>Fails the reads that have not started and cancels those that have (CancelIoEx).</summary>
    public void Cancel()
    {
        lock (_queue)
        {
            while (_queue.TryDequeue(out var read))
            {
                Finish(read.Owner, new OperationCanceledException());
            }
        }
        DiskNative.CancelIoEx(_file, 0); // false when nothing was in flight
    }

    public bool IsDone(object read)
    {
        lock (read)
        {
            return ((Pending)read).Left == 0;
        }
    }

    /// <summary>Blocks until no read of the unit is in flight; returns the first failure.</summary>
    public Exception? Finished(object read)
    {
        var p = (Pending)read;
        lock (p)
        {
            while (p.Left > 0)
            {
                Monitor.Wait(p);
            }
            return p.Error;
        }
    }

    public void Wait(object read)
    {
        if (Finished(read) is { } error)
        {
            throw new IOException($"direct read failed: {error.Message} (0x{(uint)error.HResult:X8})", error);
        }
    }

    public IEnumerable<(int From, int To, int Bytes)> Parts(DiskUnit unit)
    {
        int at = 0;
        foreach (DiskExtent e in unit.Extents)
        {
            yield return (at + Head(e), e.To, e.Bytes);
            at += Covered(e);
        }
    }

    public void Dispose()
    {
        Cancel();
        lock (_queue)
        {
            _stop = true;
            Monitor.PulseAll(_queue);
        }
        foreach (Thread lane in _lanes)
        {
            lane.Join();
        }
        _file.Dispose();
    }
}

/// <summary>The destination in VRAM, cut into slots: unit i of a figure goes to slot i modulo their number.</summary>
internal sealed unsafe class DiskTarget : IDisposable
{
    private const int Piece = 32 << 20;

    private readonly GpuDevice _gpu;
    private readonly GpuBuffer _sentinel;

    public GpuBuffer Buffer { get; }

    public DiskTarget(GpuDevice gpu, ulong bytes)
    {
        (_gpu, Buffer) = (gpu, gpu.CreateBuffer(bytes, GpuBufferKind.Device, "disk-target"));
        _sentinel = gpu.CreateBuffer(Piece, GpuBufferKind.Device, "disk-sentinel");
        var bytesOf = new byte[Piece];
        MemoryMarshal.Cast<byte, ulong>(bytesOf.AsSpan()).Fill(DiskMismatch.Sentinel);
        gpu.Upload(_sentinel, bytesOf);
    }

    public int Slots(int unitBytes) => (int)(Buffer.Size / (ulong)Stride(unitBytes));

    /// <summary>Slots start at multiples of 256 bytes.</summary>
    public static long Stride(int unitBytes) => (unitBytes + 255L) & ~255L;

    public long SlotOffset(int unit, int unitBytes) => unit % Slots(unitBytes) * Stride(unitBytes);

    /// <summary>Overwrites everything, so bytes that an arm did not write cannot pass for its own.</summary>
    public void Clear()
    {
        for (ulong at = 0; at < Buffer.Size; at += Piece)
        {
            ulong n = Math.Min(Piece, Buffer.Size - at);
            _gpu.Copy(Buffer.Slice(at, n), _sentinel.Slice(0, n));
        }
        _gpu.Flush("disk target clear");
    }

    /// <summary>Reads every slot back and counts the wrong 64-bit words of the units that were written last.</summary>
    public long Wrong(DiskUnit[] units) => Inspect(units, 0).Wrong;

    /// <summary>As <see cref="Wrong"/>, and says what the wrong words are.</summary>
    public DiskMismatch Inspect(DiskUnit[] units, long fileBytes)
    {
        int unitBytes = units[0].Bytes, slots = Slots(unitBytes), used = Math.Min(units.Length, slots);
        long stride = Stride(unitBytes);
        var found = new DiskMismatch();
        int group = (int)Math.Max(1, (64L << 20) / stride);
        nuint size = (nuint)(group * stride);
        byte* memory = (byte*)NativeMemory.AlignedAlloc(size, 4096);
        try
        {
            for (int first = 0; first < used; first += group)
            {
                int n = Math.Min(group, used - first), from = first;
                _gpu.Readback(Buffer, new Span<byte>(memory, (int)(n * stride)), (ulong)(first * stride));
                nint p = (nint)memory;
                Parallel.For(0, n, i =>
                {
                    int slot = from + i, last = slot + (units.Length - 1 - slot) / slots * slots;
                    var one = new DiskMismatch();
                    one.Add((byte*)p + i * stride, units[last], last, fileBytes);
                    lock (found)
                    {
                        found.Add(one);
                    }
                });
            }
        }
        finally
        {
            NativeMemory.AlignedFree(memory);
        }
        return found;
    }

    /// <summary>Wrong words of one unit at <paramref name="offset"/>.</summary>
    public long WrongAt(DiskUnit unit, long offset)
    {
        var bytes = new byte[unit.Bytes];
        _gpu.Readback(Buffer, bytes, (ulong)offset);
        fixed (byte* p = bytes)
        {
            return WrongIn(p, unit);
        }
    }

    public static long WrongIn(byte* unit, DiskUnit expected)
    {
        long wrong = 0;
        foreach (DiskExtent e in expected.Extents)
        {
            wrong += DiskPattern.Wrong(unit + e.To, e.Offset, e.Bytes);
        }
        return wrong;
    }

    public void Dispose()
    {
        _sentinel.Dispose();
        Buffer.Dispose();
    }
}

/// <summary>Disk, staging buffer, copy queue: units are read into a ring of the engine's staging buffers (write-combined
/// system memory), and each is copied into its slot in order as soon as it is there.</summary>
internal sealed unsafe class StagedPath : IDisposable
{
    private readonly GpuDevice _gpu;
    private readonly IDiskReader _reader;
    private readonly GpuBuffer[] _ring;
    private readonly ulong[] _fence;

    public StagedPath(GpuDevice gpu, IDiskReader reader, int unitBytes, int ring)
    {
        (_gpu, _reader, _fence) = (gpu, reader, new ulong[ring]);
        _ring = new GpuBuffer[ring];
        for (int i = 0; i < ring; i++)
        {
            _ring[i] = gpu.CreateBuffer((ulong)reader.SlotBytes(unitBytes), GpuBufferKind.HostVisible, $"disk-staging-{i}");
        }
    }

    public void Run(DiskUnit[] units, DiskTarget target, CancellationToken ct)
    {
        var reads = new object?[_ring.Length];
        int started = 0, queued = 0;
        try
        {
            while (queued < units.Length)
            {
                ct.ThrowIfCancellationRequested();
                if (started < units.Length && started - queued < _ring.Length)
                {
                    int r = started % _ring.Length;
                    _gpu.WaitCopy(_fence[r]);
                    reads[r] = _reader.Start(units[started], (nint)_ring[r].MappedPointer);
                    started++;
                }
                bool full = started == units.Length || started - queued == _ring.Length;
                while (queued < started && (full || _reader.IsDone(reads[queued % _ring.Length]!)))
                {
                    int r = queued % _ring.Length;
                    _reader.Wait(reads[r]!);
                    reads[r] = null;
                    _fence[r] = Copy(units[queued], r, target.Buffer, target.SlotOffset(queued, units[queued].Bytes));
                    _gpu.SubmitCopies();
                    queued++;
                    full = false;
                }
            }
            _gpu.WaitCopy(_fence.Max());
        }
        finally
        {
            Settle(reads);
        }
    }

    /// <summary>After an exception reads may still be writing into the ring.</summary>
    private void Settle(object?[] reads)
    {
        foreach (object? read in reads)
        {
            try
            {
                if (read is not null)
                {
                    _reader.Wait(read);
                }
            }
            catch (IOException)
            {
                // The first failure is already on its way.
            }
        }
    }

    /// <summary>Reads <paramref name="unit"/> into staging buffer <paramref name="r"/> and waits for it.</summary>
    public void ReadNow(DiskUnit unit, int r)
    {
        _gpu.WaitCopy(_fence[r]);
        _reader.Wait(_reader.Start(unit, (nint)_ring[r].MappedPointer));
    }

    /// <summary>Records the unit's copy on the copy queue.</summary>
    public ulong Copy(DiskUnit unit, int r, GpuBuffer to, long at)
    {
        foreach ((int from, int into, int bytes) in _reader.Parts(unit))
        {
            _fence[r] = _gpu.QueueCopy(to.Slice((ulong)(at + into), (ulong)bytes), _ring[r].Slice((ulong)from, (ulong)bytes));
        }
        return _fence[r];
    }

    public void Dispose()
    {
        foreach (GpuBuffer b in _ring)
        {
            b?.Dispose();
        }
    }
}

/// <summary>The scratch file through the page cache, and today's two paths from it: the expert stream of a prefill layer
/// (<see cref="ExpertCopyStream"/> into a ring of staging buffers, copies on the copy queue) and the load's
/// <see cref="GpuDevice.Upload(GpuBuffer, ReadOnlySpan{byte}, ulong)"/> from the mapping.</summary>
internal sealed unsafe class MappedPath : IExpertCopyTarget, IDisposable
{
    private readonly GpuDevice _gpu;
    private readonly CpuThreadPool _pool;
    private readonly MemoryMappedFile _file;
    private readonly MemoryMappedViewAccessor _view;
    private readonly ExpertCopyStream _stream = new();
    private readonly GpuBuffer[] _ring;
    private readonly ulong[] _fence;
    private readonly byte* _base;
    private DiskUnit[] _units = [];
    private DiskTarget _target = null!;
    private int _open;

    public MappedPath(GpuDevice gpu, CpuThreadPool pool, string path, int expertBytes, int ring)
    {
        (_gpu, _pool, _fence) = (gpu, pool, new ulong[ring]);
        _ring = Enumerable.Range(0, ring).Select(i => gpu.CreateBuffer((ulong)expertBytes, GpuBufferKind.HostVisible, $"mapped-staging-{i}")).ToArray();
        _file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        _view = _file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
        _view.SafeMemoryMappedViewHandle.AcquirePointer(ref _base);
    }

    /// <summary>PrefetchVirtualMemory over the units' pages, as the hot-expert preload asks for its experts.</summary>
    public void Prefetch(DiskUnit[] units)
    {
        DiskNative.MemoryRange[] ranges = units.SelectMany(u => u.Extents).Select(e =>
            new DiskNative.MemoryRange { Address = (nint)(_base + e.Offset), Bytes = (nuint)e.Bytes }).ToArray();
        fixed (DiskNative.MemoryRange* p = ranges)
        {
            DiskNative.PrefetchVirtualMemory(-1, (nuint)ranges.Length, p, 0);
        }
    }

    /// <summary>Of <paramref name="count"/> random pages of [start, start + bytes), the share that came from memory: a
    /// soft fault takes 1 to 3 us, the fastest SSD tens.</summary>
    public double CachedShare(long start, long bytes, int count, Random random)
    {
        int cached = 0;
        for (int i = 0; i < count; i++)
        {
            byte* page = _base + start + random.NextInt64(bytes / 4096) * 4096;
            long t = System.Diagnostics.Stopwatch.GetTimestamp();
            _ = Volatile.Read(ref *page);
            cached += System.Diagnostics.Stopwatch.GetElapsedTime(t).TotalMicroseconds < 15 ? 1 : 0;
        }
        return (double)cached / count;
    }

    public void Touch(DiskUnit[] units) => Parallel.ForEach(units, u =>
    {
        foreach (DiskExtent e in u.Extents)
        {
            for (int o = 0; o < e.Bytes; o += 4096)
            {
                _ = Volatile.Read(ref *(_base + e.Offset + o));
            }
        }
    });

    public void Experts(DiskUnit[] units, DiskTarget target, bool mapped, CancellationToken ct)
    {
        (_units, _target, _open) = (units, target, 0);
        ExpertWeights[] weights = units.Select(u => new ExpertWeights(Matrix(u, 0), Matrix(u, 1), Matrix(u, 2))).ToArray();
        _stream.Run(_pool, weights, units.Length, this, ct, UploadThreads.Auto.For(mapped ? 0 : 1, _pool.Threads));
        _gpu.WaitCopy(_fence.Max());
    }

    private WeightRef Matrix(DiskUnit u, int m) => new("scratch", GgmlType.I8, u.Extents[m].Bytes, 1, _base + u.Extents[m].Offset);

    public void Load(DiskUnit[] units, DiskTarget target, CancellationToken ct)
    {
        ulong fence = 0;
        for (int i = 0; i < units.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            fence = _gpu.Upload(target.Buffer, new ReadOnlySpan<byte>(_base + units[i].Extents[0].Offset, units[i].Bytes),
                (ulong)target.SlotOffset(i, units[i].Bytes));
        }
        _gpu.Wait(fence);
    }

    int IExpertCopyTarget.Capacity => _ring.Length;

    byte* IExpertCopyTarget.TryOpen(int index)
    {
        int r = index % _ring.Length;
        return _gpu.CopyComplete(_fence[r]) ? _ring[r].MappedPointer : null;
    }

    void IExpertCopyTarget.WaitOpen(int index) => _gpu.WaitCopy(_fence[index % _ring.Length]);

    void IExpertCopyTarget.Queue(int index)
    {
        int r = index % _ring.Length, bytes = _units[index].Bytes;
        _fence[r] = _gpu.QueueCopy(_target.Buffer.Slice((ulong)_target.SlotOffset(index, bytes), (ulong)bytes), _ring[r].Slice(0, (ulong)bytes));
        if (++_open >= 4 || index == _units.Length - 1) // the engine submits every four experts
        {
            _gpu.SubmitCopies();
            _open = 0;
        }
    }

    public void Dispose()
    {
        foreach (GpuBuffer b in _ring)
        {
            b.Dispose();
        }
        _view.SafeMemoryMappedViewHandle.ReleasePointer();
        _view.Dispose();
        _file.Dispose();
    }
}

/// <summary>DirectStorage from the file to a buffer in VRAM or to memory, uncompressed.</summary>
internal sealed class StoragePath : IDisposable
{
    public static readonly TimeSpan Timeout = TimeSpan.FromSeconds(60);

    private readonly int _maxRequest;
    private readonly bool _ownsQueue;

    public DirectStorage.StorageFile File { get; }

    public DirectStorage.Queue Queue { get; }

    /// <summary>Batches waited for in the last run.</summary>
    public int Batched { get; private set; }

    /// <param name="file">Closed with the path.</param>
    /// <param name="maxRequest">At most the staging buffer's size, or requests fail.</param>
    /// <param name="ownsQueue">Also end the queue with the path.</param>
    public StoragePath(DirectStorage.StorageFile file, DirectStorage.Queue queue, int maxRequest, bool ownsQueue = false) =>
        (File, Queue, _maxRequest, _ownsQueue) = (file, queue, maxRequest, ownsQueue);

    public IEnumerable<DirectStorage.Read> Reads(DiskUnit unit, ID3D12Resource? to, long at, ulong tag = 0)
    {
        foreach (DiskExtent e in unit.Extents)
        {
            for (int o = 0; o < e.Bytes; o += _maxRequest)
            {
                yield return new DirectStorage.Read(File, e.Offset + o, (uint)Math.Min(_maxRequest, e.Bytes - o), to, at + e.To + o, tag);
            }
        }
    }

    /// <summary>Queues all units at once. Requests complete in any order, so a slot may be written again only once the
    /// unit before has landed: at most the two halves of the destination are in flight.</summary>
    /// <param name="slots">Slots of the destination.</param>
    /// <param name="slotOffset">Where unit i goes (in memory: an address).</param>
    public void Run(DiskUnit[] units, ID3D12Resource? to, int slots, Func<int, long> slotOffset, CancellationToken ct)
    {
        int half = Math.Max(1, slots / 2);
        Batches(units, to, slotOffset, half, slots > 1 ? 2 : 1, ct);
    }

    /// <summary>One batch per unit, <paramref name="depth"/> of them outstanding.</summary>
    public void RunAtDepth(DiskUnit[] units, ID3D12Resource? to, int depth, Func<int, long> slotOffset, CancellationToken ct) =>
        Batches(units, to, slotOffset, 1, depth, ct);

    private void Batches(DiskUnit[] units, ID3D12Resource? to, Func<int, long> slotOffset, int size, int depth, CancellationToken ct)
    {
        var batches = new Queue<uint>();
        Batched = 0;
        void Wait()
        {
            Queue.Wait(batches.Dequeue(), Timeout);
            Batched++;
        }
        try
        {
            for (int first = 0; first < units.Length; first += size)
            {
                ct.ThrowIfCancellationRequested();
                if (batches.Count == depth)
                {
                    Wait();
                }
                for (int i = first; i < Math.Min(units.Length, first + size); i++)
                {
                    foreach (DirectStorage.Read read in Reads(units[i], to, slotOffset(i)))
                    {
                        Queue.Enqueue(read);
                    }
                }
                batches.Enqueue(Queue.EndBatch());
            }
            while (batches.Count > 0)
            {
                Wait();
            }
            // The status entries report failures; the record must agree with them.
            (uint failures, int hr, int command) = Queue.TakeErrors();
            if (failures > 0)
            {
                throw new DirectStorageException($"{failures} failures in the error record that no status reported (command type {command})", hr);
            }
        }
        finally
        {
            // After an exception requests may still be writing to memory that the caller is about to free.
            while (batches.TryDequeue(out uint batch))
            {
                Queue.Result(batch, Timeout);
            }
        }
    }

    public void Dispose()
    {
        if (_ownsQueue)
        {
            Queue.Dispose();
        }
        File.Close();
        File.Dispose();
    }
}

/// <summary>DirectStorage as an application should hold it: one staging size for the process and one queue.</summary>
internal sealed class StorageSession(string path, ID3D12Device? device, int stagingMib) : IDisposable
{
    private DirectStorage.Queue? _queue;

    /// <summary>The file on the session's queue, or on one of its own that ends with the path.</summary>
    public StoragePath Open(int maxRequest = 8 << 20, bool ownQueue = false, bool decompression = false)
    {
        DirectStorage.UseStaging((uint)stagingMib << 20);
        ownQueue |= decompression;
        DirectStorage.Queue queue = ownQueue ? new DirectStorage.Queue(device, decompression) : _queue ??= new DirectStorage.Queue(device);
        return new StoragePath(new DirectStorage.StorageFile(path), queue, Math.Min(maxRequest, stagingMib << 20), ownQueue);
    }

    /// <summary>Ends the queue; the next <see cref="Open"/> makes a new one.</summary>
    public void Dispose()
    {
        _queue?.Dispose();
        _queue = null;
    }
}
