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
/// If unbuffered I/O is refused (open or first read fails) the reader falls back to buffered reads with a warning:
/// they are correct but go through (and fill) the page cache.</summary>
public sealed unsafe class ExpertFileReader : IDisposable
{
    /// <summary>Alignment of offsets, lengths and buffers for unbuffered reads. 4096 covers 512-byte and 4K-native
    /// sectors.</summary>
    public const int Alignment = 4096;

    private const FileOptions NoBuffering = (FileOptions)0x20000000;

    private readonly string _path;
    private readonly Action<string> _log;
    private SafeFileHandle _handle;
    private readonly object _queueLock = new();
    private readonly Queue<(ReadGroup Group, int Op)> _demand = new();
    private readonly Queue<(ReadGroup Group, int Op)> _advisory = new();
    private readonly Thread[] _lanes;
    private bool _stopping;
    private long _bytesRead, _reads;

    public ExpertFileReader(string path, int queueDepth = 4, int maxReadBytes = 8 << 20, bool unbuffered = true,
        Action<string>? log = null)
    {
        if (queueDepth < 1 || maxReadBytes < Alignment)
        {
            throw new ArgumentOutOfRangeException(nameof(queueDepth));
        }
        _path = path;
        _log = log ?? (_ => { });
        QueueDepth = queueDepth;
        MaxReadBytes = maxReadBytes / Alignment * Alignment;
        FileLength = new FileInfo(path).Length;
        if (unbuffered)
        {
            try
            {
                _handle = File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read,
                    FileOptions.Asynchronous | NoBuffering);
                Unbuffered = true;
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
            {
                _log($"warning: unbuffered reads of {path} are not available ({e.Message}); using buffered reads, " +
                     "which also fill the OS page cache");
                _handle = OpenBuffered(path);
            }
        }
        else
        {
            _handle = OpenBuffered(path);
        }
        _lanes = new Thread[queueDepth];
        for (int i = 0; i < queueDepth; i++)
        {
            _lanes[i] = new Thread(Lane) { IsBackground = true, Name = $"dllm-io-{i}" };
            _lanes[i].Start();
        }
    }

    private static SafeFileHandle OpenBuffered(string path) =>
        File.OpenHandle(path, FileMode.Open, FileAccess.Read, FileShare.Read, FileOptions.Asynchronous);

    public int QueueDepth { get; }

    public int MaxReadBytes { get; }

    public long FileLength { get; }

    /// <summary>Whether reads bypass the page cache (false after a fallback).</summary>
    public bool Unbuffered { get; private set; }

    /// <summary>Bytes read from the file (aligned, including the slack around the requested ranges).</summary>
    public long BytesRead => Interlocked.Read(ref _bytesRead);

    /// <summary>Reads issued.</summary>
    public long Reads => Interlocked.Read(ref _reads);

    /// <summary>Plans the reads for <paramref name="extents"/>: sorted by offset, each widened to
    /// <paramref name="alignment"/>, merged with the next when their aligned ranges touch or overlap and the merged
    /// read stays within <paramref name="maxRead"/>, split when one extent is larger than that. The pieces (one per
    /// extent, or several for a split extent) are returned in read order.</summary>
    public static (FileReadOp[] Ops, FileExtent[] Pieces) Plan(ReadOnlySpan<FileExtent> extents, int alignment,
        int maxRead)
    {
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

    private void Lane()
    {
        nuint bounceBytes = (nuint)(MaxReadBytes + Alignment);
        byte* bounce = (byte*)NativeMemory.AlignedAlloc(bounceBytes, Alignment);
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
                        while (_demand.TryDequeue(out var d))
                        {
                            d.Group.Fail(new ObjectDisposedException(nameof(ExpertFileReader)));
                        }
                        while (_advisory.TryDequeue(out var a))
                        {
                            a.Group.Fail(new ObjectDisposedException(nameof(ExpertFileReader)));
                        }
                        return;
                    }
                    (g, op) = _demand.Count > 0 ? _demand.Dequeue() : _advisory.Dequeue();
                }
                if (g.Failed)
                {
                    g.OpDone();
                    continue;
                }
                try
                {
                    Execute(g, op, bounce);
                    g.OpDone();
                }
                catch (Exception e)
                {
                    g.Fail(e);
                }
            }
        }
        finally
        {
            NativeMemory.AlignedFree(bounce);
        }
    }

    private void Execute(ReadGroup g, int opIndex, byte* bounce)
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

    /// <summary>Reads up to <paramref name="length"/> bytes at <paramref name="offset"/> into the aligned buffer until
    /// at least <paramref name="needed"/> arrived (or end of file). Falls back to buffered I/O once if the system
    /// refuses the unbuffered read.</summary>
    private long ReadAt(long offset, byte* buffer, long length, long needed)
    {
        long got = 0;
        while (got < needed)
        {
            int n;
            try
            {
                n = RandomAccess.Read(_handle, new Span<byte>(buffer + got, (int)(length - got)), offset + got);
            }
            catch (IOException e) when (Unbuffered && (e.HResult & 0xFFFF) is 87 or 1784)
            {
                // ERROR_INVALID_PARAMETER / ERROR_INVALID_USER_BUFFER: the volume rejects unbuffered I/O here.
                FallBackToBuffered(e);
                continue;
            }
            Interlocked.Add(ref _bytesRead, n);
            Interlocked.Increment(ref _reads);
            if (n == 0)
            {
                break;
            }
            got += n;
            if (Unbuffered && got % Alignment != 0 && got < needed)
            {
                break; // a short unbuffered read only happens at the end of the file
            }
        }
        return got;
    }

    private void FallBackToBuffered(Exception e)
    {
        lock (_queueLock)
        {
            if (!Unbuffered)
            {
                return;
            }
            _log($"warning: unbuffered read of {_path} failed ({e.Message}); using buffered reads, which also fill " +
                 "the OS page cache");
            SafeFileHandle old = _handle;
            _handle = OpenBuffered(_path);
            Unbuffered = false;
            // Other lanes may still be inside a read on the old handle; it is closed with the reader.
            _retired.Add(old);
        }
    }

    private readonly List<SafeFileHandle> _retired = new();

    public void Dispose()
    {
        lock (_queueLock)
        {
            if (_stopping)
            {
                return;
            }
            _stopping = true;
            Monitor.PulseAll(_queueLock);
        }
        foreach (Thread t in _lanes)
        {
            t.Join();
        }
        _handle.Dispose();
        foreach (SafeFileHandle h in _retired)
        {
            h.Dispose();
        }
    }
}

/// <summary>A set of reads submitted together; complete when every read finished or one failed.</summary>
public sealed class ReadGroup
{
    private readonly Action<ReadGroup>? _onComplete;
    private readonly ManualResetEventSlim _done = new(false);
    private int _remaining;
    private int _completed;
    private volatile Exception? _error;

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
    public long ReadBytes => Ops.Sum(o => o.Length);

    public Exception? Error => _error;

    public bool Failed => _error is not null;

    public bool IsCompleted => _done.IsSet;

    public void Wait() => _done.Wait();

    public void ThrowIfFailed()
    {
        if (_error is { } e)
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
        _error ??= e;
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
            _error ??= e;
        }
        _done.Set();
    }
}
