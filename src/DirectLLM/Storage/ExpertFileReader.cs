using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Storage;

/// <summary>Copy file bytes [<see cref="Offset"/>, <see cref="Offset"/> + <see cref="Length"/>) to
/// <see cref="Destination"/>.</summary>
public readonly record struct FileExtent(long Offset, long Length, nint Destination);

/// <summary>One read the reader issues: <see cref="Length"/> bytes at the sector-aligned <see cref="Offset"/>, which
/// cover the pieces <see cref="FirstPiece"/> .. + <see cref="PieceCount"/> of the plan (adjacent extents merged).</summary>
public readonly record struct FileReadOp(long Offset, long Length, int FirstPiece, int PieceCount);

/// <summary>Reads byte ranges of a file into memory, several reads in flight, bypassing the OS page cache when it can
/// (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED: offsets, lengths and buffers sector aligned, so each read lands in
/// an aligned bounce buffer and the requested bytes are copied out). Adjacent extents (e.g. the same matrix of
/// consecutive experts) are merged into one read of at most <see cref="MaxReadBytes"/>. <see cref="QueueDepth"/>
/// worker threads issue synchronous reads on the overlapped handle, so that many reads are outstanding (an NVMe or
/// SATA SSD needs ~4 to reach its bandwidth). Demand groups are served before advisory (prefetch) groups.
///
/// The alignment is the volume's sector size (FILE_STORAGE_INFO, else GetDiskFreeSpace), at least 4 KiB. If
/// unbuffered I/O is refused (on open, or ERROR_INVALID_PARAMETER / ERROR_INVALID_USER_BUFFER on a read) the reader
/// falls back to buffered reads with a warning: they are correct but go through (and fill) the page cache.
///
/// <see cref="Dispose"/> fails queued reads and waits for the ones in flight; reads that do not finish within
/// <see cref="DisposeGrace"/> are cancelled (CancelIoEx), and lanes still stuck after that are abandoned: their
/// groups fail and they never write to a destination again.</summary>
public sealed unsafe class ExpertFileReader : IDisposable
{
    /// <summary>Smallest alignment of offsets, lengths and buffers for unbuffered reads (covers 512-byte, 512e and
    /// 4K-native sectors; larger sectors raise it).</summary>
    public const int DefaultAlignment = 4096;

    private const FileOptions NoBuffering = (FileOptions)0x20000000;

    /// <summary>The handle reads go to and whether it is unbuffered; replaced as a whole on fallback, so a lane
    /// always sees a consistent pair.</summary>
    private sealed class IoMode(SafeFileHandle handle, bool unbuffered)
    {
        public SafeFileHandle Handle { get; } = handle;
        public bool Unbuffered { get; } = unbuffered;
    }

    private readonly string _path;
    private readonly Action<string> _log;
    private volatile IoMode _mode;
    private readonly List<SafeFileHandle> _retired = new();
    private readonly object _queueLock = new();
    private readonly Queue<(ReadGroup Group, int Op)> _demand = new();
    private readonly Queue<(ReadGroup Group, int Op)> _advisory = new();
    private readonly Thread[] _lanes;
    private readonly LaneState[] _laneState;
    private readonly CancellationTokenSource _abort = new();
    private bool _stopping;
    private long _bytesRead, _reads;

    private sealed class LaneState
    {
        // Guards the copy out of the bounce buffer against abandonment by Dispose.
        public readonly object CopyLock = new();
        public (ReadGroup Group, int Op)? Current;
        public bool Abandoned;
    }

    public ExpertFileReader(string path, int queueDepth = 4, int maxReadBytes = 8 << 20, bool unbuffered = true,
        Action<string>? log = null)
    {
        if (queueDepth < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(queueDepth));
        }
        _path = path;
        _log = log ?? (_ => { });
        QueueDepth = queueDepth;
        FileLength = new FileInfo(path).Length;
        SafeFileHandle? handle = null;
        if (unbuffered)
        {
            try
            {
                handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read,
                    FileOptions.Asynchronous | NoBuffering);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
            {
                _log($"warning: unbuffered reads of {path} are not available ({e.Message}); using buffered reads, " +
                     "which also fill the OS page cache");
            }
        }
        SectorSize = handle is not null ? QuerySectorSize(handle, path) : 512;
        Alignment = Math.Max(DefaultAlignment, SectorSize);
        MaxReadBytes = maxReadBytes / Alignment * Alignment;
        if (MaxReadBytes < 3 * Alignment)
        {
            handle?.Dispose();
            throw new ArgumentOutOfRangeException(nameof(maxReadBytes), maxReadBytes,
                $"a read must hold at least 3 aligned blocks ({3 * Alignment} bytes)");
        }
        _mode = handle is not null ? new IoMode(handle, true) : new IoMode(OpenBuffered(path), false);
        _lanes = new Thread[queueDepth];
        _laneState = new LaneState[queueDepth];
        for (int i = 0; i < queueDepth; i++)
        {
            _laneState[i] = new LaneState();
            LaneState state = _laneState[i];
            _lanes[i] = new Thread(() => Lane(state)) { IsBackground = true, Name = $"dllm-io-{i}" };
            _lanes[i].Start();
        }
    }

    private static SafeFileHandle OpenBuffered(string path) =>
        File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.Asynchronous);

    public int QueueDepth { get; }

    public int MaxReadBytes { get; }

    public long FileLength { get; }

    /// <summary>The volume's logical sector size (the unit of unbuffered I/O).</summary>
    public int SectorSize { get; }

    /// <summary>Alignment of read offsets, lengths and buffers: the sector size, at least
    /// <see cref="DefaultAlignment"/>.</summary>
    public int Alignment { get; }

    /// <summary>Whether reads bypass the page cache (false after a fallback).</summary>
    public bool Unbuffered => _mode.Unbuffered;

    /// <summary>Bytes read from the file (aligned, including the slack around the requested ranges).</summary>
    public long BytesRead => Interlocked.Read(ref _bytesRead);

    /// <summary>Reads issued.</summary>
    public long Reads => Interlocked.Read(ref _reads);

    /// <summary>How long <see cref="Dispose"/> waits for reads in flight before cancelling them, and again before
    /// abandoning lanes that are still stuck.</summary>
    public TimeSpan DisposeGrace { get; set; } = TimeSpan.FromSeconds(5);

    /// <summary>Test hook, called by a lane before each read with (offset, length, unbuffered handle, abort token):
    /// returns an exception to throw instead of reading, or null to read. It may block (a stuck disk); the token is
    /// cancelled when <see cref="Dispose"/> cancels the reads in flight.</summary>
    internal Func<long, int, bool, CancellationToken, Exception?>? ReadFault { get; set; }

    /// <summary>Plans the reads for <paramref name="extents"/>: sorted by offset, each widened to
    /// <paramref name="alignment"/>, merged with the next when their aligned ranges touch or overlap and the merged
    /// read stays within <paramref name="maxRead"/>, split when one extent is larger than that. The pieces (one per
    /// extent, or several for a split extent) are returned in read order. <paramref name="maxRead"/> must be at least
    /// three aligned blocks.</summary>
    public static (FileReadOp[] Ops, FileExtent[] Pieces) Plan(ReadOnlySpan<FileExtent> extents, int alignment,
        int maxRead)
    {
        if (alignment <= 0 || maxRead < 3L * alignment)
        {
            throw new ArgumentOutOfRangeException(nameof(maxRead), maxRead,
                $"a read must hold at least 3 aligned blocks of {alignment} bytes");
        }
        // Split extents whose aligned span is larger than one read, then sort the pieces by offset (a split extent's
        // later pieces may start after other extents).
        var pieces = new List<FileExtent>(extents.Length);
        long chunk = maxRead - 2L * alignment; // a piece of this size fits in one read wherever it starts
        foreach (FileExtent e in extents)
        {
            if (e.Length < 0 || e.Offset < 0)
            {
                throw new ArgumentOutOfRangeException(nameof(extents), $"bad extent {e}");
            }
            for (long o = 0; o < e.Length || (o == 0 && e.Length == 0); o += chunk)
            {
                long n = Math.Min(chunk, e.Length - o);
                pieces.Add(new FileExtent(e.Offset + o, n, e.Destination + (nint)o));
                if (e.Length == 0)
                {
                    break;
                }
            }
        }
        pieces.Sort((a, b) => a.Offset.CompareTo(b.Offset));
        var ops = new List<FileReadOp>();
        int i = 0;
        while (i < pieces.Count)
        {
            long start = AlignDown(pieces[i].Offset, alignment);
            long end = AlignUp(pieces[i].Offset + pieces[i].Length, alignment);
            int first = i++;
            while (i < pieces.Count)
            {
                long s = AlignDown(pieces[i].Offset, alignment);
                long e = Math.Max(end, AlignUp(pieces[i].Offset + pieces[i].Length, alignment));
                if (s > end || e - start > maxRead)
                {
                    break;
                }
                end = e;
                i++;
            }
            ops.Add(new FileReadOp(start, end - start, first, i - first));
        }
        return (ops.ToArray(), pieces.ToArray());
    }

    private static long AlignDown(long v, long a) => v / a * a;

    private static long AlignUp(long v, long a) => (v + a - 1) / a * a;

    /// <summary>Queues the reads of <paramref name="extents"/> as one group. <paramref name="onComplete"/> runs on a
    /// reader thread once every read finished (or one failed: see <see cref="ReadGroup.Error"/>), before waiters wake.
    /// Destinations must stay valid until then.</summary>
    public ReadGroup Submit(ReadOnlySpan<FileExtent> extents, bool advisory = false, Action<ReadGroup>? onComplete = null,
        object? tag = null)
    {
        foreach (FileExtent e in extents)
        {
            if (e.Offset + e.Length > FileLength)
            {
                throw new ArgumentOutOfRangeException(nameof(extents), $"{e} is past the end of {_path}");
            }
        }
        (FileReadOp[] ops, FileExtent[] pieces) = Plan(extents, Alignment, MaxReadBytes);
        var g = new ReadGroup(ops, pieces, onComplete, tag);
        if (ops.Length == 0)
        {
            g.Complete();
            return g;
        }
        lock (_queueLock)
        {
            ObjectDisposedException.ThrowIf(_stopping, this);
            Queue<(ReadGroup, int)> q = advisory ? _advisory : _demand;
            for (int i = 0; i < ops.Length; i++)
            {
                q.Enqueue((g, i));
            }
            Monitor.PulseAll(_queueLock);
        }
        return g;
    }

    /// <summary>Reads <paramref name="extents"/> and waits (rethrows a read error).</summary>
    public void Read(ReadOnlySpan<FileExtent> extents)
    {
        ReadGroup g = Submit(extents);
        g.Wait();
        g.ThrowIfFailed();
    }

    private void Lane(LaneState state)
    {
        nuint bounceBytes = (nuint)(MaxReadBytes + Alignment);
        byte* bounce = (byte*)NativeMemory.AlignedAlloc(bounceBytes, (nuint)Alignment);
        try
        {
            while (true)
            {
                ReadGroup g;
                int op;
                lock (_queueLock)
                {
                    while (_demand.Count == 0 && _advisory.Count == 0 && !_stopping)
                    {
                        Monitor.Wait(_queueLock);
                    }
                    if (_stopping)
                    {
                        // Fail what is still queued so nobody waits forever.
                        FailQueuedLocked();
                        return;
                    }
                    (g, op) = _demand.Count > 0 ? _demand.Dequeue() : _advisory.Dequeue();
                    state.Current = (g, op);
                }
                if (g.Failed)
                {
                    g.OpDone();
                }
                else
                {
                    try
                    {
                        Execute(g, op, bounce, state);
                        g.OpDone();
                    }
                    catch (Exception e)
                    {
                        g.Fail(e);
                    }
                }
                lock (_queueLock)
                {
                    state.Current = null;
                    if (state.Abandoned)
                    {
                        return;
                    }
                }
            }
        }
        finally
        {
            NativeMemory.AlignedFree(bounce);
        }
    }

    private void FailQueuedLocked()
    {
        while (_demand.TryDequeue(out var d))
        {
            d.Group.Fail(new ObjectDisposedException(nameof(ExpertFileReader)));
        }
        while (_advisory.TryDequeue(out var a))
        {
            a.Group.Fail(new ObjectDisposedException(nameof(ExpertFileReader)));
        }
    }

    private void Execute(ReadGroup g, int opIndex, byte* bounce, LaneState state)
    {
        FileReadOp op = g.Ops[opIndex];
        long needed = 0;
        for (int p = op.FirstPiece; p < op.FirstPiece + op.PieceCount; p++)
        {
            needed = Math.Max(needed, g.Pieces[p].Offset + g.Pieces[p].Length - op.Offset);
        }
        long got = ReadAt(op.Offset, bounce, op.Length, needed);
        if (got < needed)
        {
            throw new EndOfStreamException($"{_path}: read {got} of {needed} bytes at {op.Offset}");
        }
        lock (state.CopyLock)
        {
            // An abandoned lane (Dispose gave up on it) must not write into destinations that may be freed by now.
            if (state.Abandoned)
            {
                throw new OperationCanceledException("the reader was disposed");
            }
            for (int p = op.FirstPiece; p < op.FirstPiece + op.PieceCount; p++)
            {
                FileExtent e = g.Pieces[p];
                if (e.Offset < op.Offset || e.Offset + e.Length > op.Offset + op.Length)
                {
                    throw new InvalidOperationException($"read plan error: {e} is outside {op}");
                }
                Buffer.MemoryCopy(bounce + (e.Offset - op.Offset), (void*)e.Destination, e.Length, e.Length);
            }
        }
    }

    private static bool RefusesUnbuffered(IOException e) => (e.HResult & 0xFFFF) is 87 or 1784;

    /// <summary>Reads up to <paramref name="length"/> bytes at <paramref name="offset"/> into the aligned buffer until
    /// at least <paramref name="needed"/> arrived (or end of file). Falls back to buffered I/O if the system refuses
    /// the unbuffered read; a lane that hits the refusal after another lane already fell back just retries.</summary>
    private long ReadAt(long offset, byte* buffer, long length, long needed)
    {
        long got = 0;
        while (got < needed)
        {
            IoMode mode = _mode;
            int n;
            try
            {
                int count = (int)(length - got);
                if (ReadFault is { } fault && fault(offset + got, count, mode.Unbuffered, _abort.Token) is { } injected)
                {
                    throw injected;
                }
                n = RandomAccess.Read(mode.Handle, new Span<byte>(buffer + got, count), offset + got);
            }
            catch (IOException e) when (mode.Unbuffered && RefusesUnbuffered(e))
            {
                // ERROR_INVALID_PARAMETER / ERROR_INVALID_USER_BUFFER: the volume rejects unbuffered I/O here. The
                // filter looks at the mode this read used, not the current one: another lane may have switched
                // already, and then this read is simply retried on the buffered handle.
                FallBackToBuffered(mode, e);
                continue;
            }
            Interlocked.Add(ref _bytesRead, n);
            Interlocked.Increment(ref _reads);
            if (n == 0)
            {
                break;
            }
            got += n;
            if (mode.Unbuffered && got % SectorSize != 0 && got < needed)
            {
                // A read that ends inside a sector only happens at the end of the file. A short read that ends on a
                // sector boundary is continued (offset and buffer stay sector aligned).
                break;
            }
        }
        return got;
    }

    private void FallBackToBuffered(IoMode failed, Exception e)
    {
        lock (_queueLock)
        {
            if (_mode != failed)
            {
                return; // another lane switched already
            }
            _log($"warning: unbuffered read of {_path} failed ({e.Message}); using buffered reads, which also fill " +
                 "the OS page cache");
            _mode = new IoMode(OpenBuffered(_path), false);
            // Other lanes may still be inside a read on the old handle; it is closed with the reader.
            _retired.Add(failed.Handle);
        }
    }

    /// <summary>Failed queued reads, waits for those in flight (cancelling them after <see cref="DisposeGrace"/>, and
    /// abandoning lanes that are still stuck after another grace period), then closes the file.</summary>
    public void Dispose()
    {
        lock (_queueLock)
        {
            if (_stopping)
            {
                return;
            }
            _stopping = true;
            FailQueuedLocked();
            Monitor.PulseAll(_queueLock);
        }
        if (!JoinLanes(DisposeGrace))
        {
            _log($"warning: reads of {_path} did not finish within {DisposeGrace.TotalSeconds:F0} s; cancelling them");
            _abort.Cancel();
            CancelIo(_mode.Handle);
            lock (_queueLock)
            {
                foreach (SafeFileHandle h in _retired)
                {
                    CancelIo(h);
                }
            }
            if (!JoinLanes(DisposeGrace))
            {
                AbandonStuckLanes();
            }
        }
        // SafeHandle reference counting keeps a handle open while an abandoned lane is still inside a read on it.
        _mode.Handle.Dispose();
        lock (_queueLock)
        {
            foreach (SafeFileHandle h in _retired)
            {
                h.Dispose();
            }
        }
    }

    private bool JoinLanes(TimeSpan timeout)
    {
        var sw = Stopwatch.StartNew();
        foreach (Thread t in _lanes)
        {
            TimeSpan left = timeout - sw.Elapsed;
            if (!t.Join(left > TimeSpan.Zero ? left : TimeSpan.Zero))
            {
                return false;
            }
        }
        return true;
    }

    private void AbandonStuckLanes()
    {
        int stuck = 0;
        foreach (LaneState s in _laneState)
        {
            (ReadGroup Group, int Op)? current;
            lock (s.CopyLock)
            {
                lock (_queueLock)
                {
                    s.Abandoned = true;
                    current = s.Current;
                }
            }
            if (current is { } c)
            {
                stuck++;
                c.Group.Fail(new TimeoutException($"a read of {_path} did not finish; the reader was disposed"));
            }
        }
        _log($"warning: {stuck} read(s) of {_path} are stuck; abandoned them");
    }

    private static void CancelIo(SafeFileHandle h)
    {
        if (!h.IsClosed)
        {
            CancelIoEx(h, null);
        }
    }

    // ------------------------------------------------------------------ Win32

    private const int FileStorageInfoClass = 16;

    [StructLayout(LayoutKind.Sequential)]
    private struct FileStorageInfo
    {
        public uint LogicalBytesPerSector;
        public uint PhysicalBytesPerSectorForAtomicity;
        public uint PhysicalBytesPerSectorForPerformance;
        public uint FileSystemEffectivePhysicalBytesPerSectorForAtomicity;
        public uint Flags;
        public uint ByteOffsetForSectorAlignment;
        public uint ByteOffsetForPartitionAlignment;
    }

    /// <summary>The logical sector size of the volume holding the file (FILE_STORAGE_INFO, else
    /// GetDiskFreeSpace on the path root); 512 when neither answers.</summary>
    internal static int QuerySectorSize(SafeFileHandle handle, string path)
    {
        if (GetFileInformationByHandleEx(handle, FileStorageInfoClass, out FileStorageInfo info,
                (uint)sizeof(FileStorageInfo)) && IsSectorSize(info.LogicalBytesPerSector))
        {
            return (int)info.LogicalBytesPerSector;
        }
        string? root = Path.GetPathRoot(Path.GetFullPath(path));
        if (root is not null && GetDiskFreeSpaceW(root, out _, out uint bytesPerSector, out _, out _) &&
            IsSectorSize(bytesPerSector))
        {
            return (int)bytesPerSector;
        }
        return 512;
    }

    private static bool IsSectorSize(uint v) => v >= 512 && v <= (1u << 20) && (v & (v - 1)) == 0;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetFileInformationByHandleEx(SafeFileHandle file, int infoClass,
        out FileStorageInfo info, uint size);

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern bool GetDiskFreeSpaceW(string root, out uint sectorsPerCluster, out uint bytesPerSector,
        out uint freeClusters, out uint totalClusters);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CancelIoEx(SafeFileHandle file, NativeOverlapped* overlapped);
}

/// <summary>A set of reads submitted together; complete when every read finished or one failed.</summary>
public sealed class ReadGroup
{
    private readonly Action<ReadGroup>? _onComplete;
    private readonly object _sync = new();
    private volatile bool _done;
    private int _remaining;
    private int _completed;
    private Exception? _error;

    internal ReadGroup(FileReadOp[] ops, FileExtent[] pieces, Action<ReadGroup>? onComplete, object? tag)
    {
        Ops = ops;
        Pieces = pieces;
        _onComplete = onComplete;
        _remaining = ops.Length;
        Tag = tag;
    }

    internal FileReadOp[] Ops { get; }
    internal FileExtent[] Pieces { get; }

    /// <summary>Caller data (e.g. the arena slots being filled).</summary>
    public object? Tag { get; }

    /// <summary>Reads of this group after merging.</summary>
    public int ReadCount => Ops.Length;

    /// <summary>Aligned bytes the group reads.</summary>
    public long ReadBytes
    {
        get
        {
            long sum = 0;
            foreach (FileReadOp o in Ops)
            {
                sum += o.Length;
            }
            return sum;
        }
    }

    public Exception? Error => Volatile.Read(ref _error);

    public bool Failed => Volatile.Read(ref _error) is not null;

    public bool IsCompleted => _done;

    /// <summary>Waits for completion (spins briefly, then blocks; nothing to dispose).</summary>
    public void Wait()
    {
        var spin = new SpinWait();
        while (!_done && !spin.NextSpinWillYield)
        {
            spin.SpinOnce();
        }
        if (_done)
        {
            return;
        }
        lock (_sync)
        {
            while (!_done)
            {
                Monitor.Wait(_sync);
            }
        }
    }

    /// <summary>Waits up to <paramref name="timeout"/>; returns whether the group completed.</summary>
    public bool Wait(TimeSpan timeout)
    {
        var sw = Stopwatch.StartNew();
        lock (_sync)
        {
            while (!_done)
            {
                TimeSpan left = timeout - sw.Elapsed;
                if (left <= TimeSpan.Zero)
                {
                    return false;
                }
                Monitor.Wait(_sync, left);
            }
        }
        return true;
    }

    public void ThrowIfFailed()
    {
        if (Volatile.Read(ref _error) is { } e)
        {
            throw new IOException($"expert read failed: {e.Message}", e);
        }
    }

    internal void OpDone()
    {
        if (Interlocked.Decrement(ref _remaining) == 0)
        {
            Complete();
        }
    }

    internal void Fail(Exception e)
    {
        Interlocked.CompareExchange(ref _error, e, null);
        OpDone();
    }

    internal void Complete()
    {
        if (Interlocked.Exchange(ref _completed, 1) != 0)
        {
            return;
        }
        try
        {
            _onComplete?.Invoke(this);
        }
        catch (Exception e)
        {
            Interlocked.CompareExchange(ref _error, e, null);
        }
        lock (_sync)
        {
            _done = true;
            Monitor.PulseAll(_sync);
        }
    }
}
