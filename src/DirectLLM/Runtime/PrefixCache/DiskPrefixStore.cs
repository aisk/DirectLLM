using System.Globalization;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>The disk tier's state for one engine (docs/design-prefix-cache.md, "Disk files"): the cache folder,
/// this model's identity folder, its index, the writer thread and the reads of a restore.
///
/// Thread safety: the index is under a lock; plans and reads run on the forward thread (under the engine's gate),
/// writes on the writer thread. Data files are immutable once named, so a read never sees a half-written file.</summary>
internal sealed partial class DiskPrefixStore : IDisposable
{
    public const string CacheJson = "cache.json", GcLockFile = "gc.lock", IdentityJson = "identity.json",
        WriteRateFile = "write-rate.txt";

    private readonly object _sync = new();
    private readonly Action<string> _log;
    private readonly Action<string> _warn;
    private DiskIndex _index = new();
    private readonly Dictionary<UInt128, List<DiskNode>> _byParent = new();
    private readonly Dictionary<UInt128, DiskNode> _byBlock = new();
    private readonly Dictionary<UInt128, DiskNode> _anchors = new();
    private FileStream? _journal;
    private string? _journalPath;
    private readonly ManualResetEventSlim _ready = new();
    private readonly Thread _writer;
    private readonly List<DiskWriteJob> _jobs = new();
    private long _queuedBytes;
    private bool _stopping, _abort, _disposed;

    /// <summary>The cache closes and its time is over: the file at hand is given up at its next block.</summary>
    private volatile bool _giveUp;
    private bool _writing;
    private long _evictedBytes;
    private bool _drainNow;
    private volatile bool _writingNow; // a request waits for a write (WriteNow): the writer thread makes way
    private Task? _measure;
    private double _readRate = double.NaN; // NaN: unknown; one atomic word, see ReadBytesPerSecond

    private DiskPrefixStore(string root, string identityKey, byte[] salt, long budget, bool explicitDir,
        DiskTierOptions options, Action<string> log, Action<string> warn)
    {
        Root = root;
        IdentityKey = identityKey;
        IdentityBits = DiskFormat.IdentityBits(identityKey);
        Folder = Path.Combine(root, identityKey);
        Chain = new PrefixChain(salt);
        Ledger = new DiskWriteLedger(root, warn);
        BudgetBytes = budget;
        Explicit = explicitDir;
        Options = options;
        _log = log;
        _warn = warn;
        _writer = new Thread(WriterLoop) { IsBackground = true, Name = "prefix-cache disk writer" };
    }

    public string Root { get; }

    /// <summary>This model's identity folder.</summary>
    public string Folder { get; }

    public string IdentityKey { get; }

    public UInt128 IdentityBits { get; }

    /// <summary>The chain with the folder's salt: every tier names prefixes by it.</summary>
    public PrefixChain Chain { get; }

    public long BudgetBytes { get; set; }

    /// <summary>Whether the folder was chosen (option or variable) rather than the default.</summary>
    public bool Explicit { get; }

    public DiskTierOptions Options { get; set; }

    public TimeProvider Time { get; set; } = TimeProvider.System;

    /// <summary>The folder's measured sequential read rate (null until measured; the cost model then assumes 1 GB/s).
    /// Without a lock: restores and the background measurement write it, the writer thread and <see cref="Status"/> read
    /// it.</summary>
    public double? ReadBytesPerSecond
    {
        get
        {
            double rate = Volatile.Read(ref _readRate);
            return double.IsNaN(rate) ? null : rate;
        }
        // Any NaN becomes the one the measurement's compare-exchange looks for (it compares bits).
        set => Volatile.Write(ref _readRate, value is { } rate && !double.IsNaN(rate) ? rate : double.NaN);
    }

    /// <summary>The rate of this folder's own writes that a request or an unload waited for, the reading back from VRAM
    /// included: a moving average (0.7 old, 0.3 new), kept in <see cref="WriteRateFile"/> for the next load. Null before the
    /// first one of <see cref="DiskTierOptions.WriteRateSampleBytes"/>. Used under the gate or at unload only.</summary>
    public double? WriteBytesPerSecond { get; private set; }

    /// <summary>What a write is estimated with: <see cref="WriteBytesPerSecond"/>, else the read rate, else 0.2 GB/s (a slow
    /// SATA SSD; a drive's rates are not measured before it is used). At least half of what it is without own writes: a
    /// refused write measures nothing, so a few slow ones (another process on the drive) would refuse all later ones.</summary>
    internal double WriteRateEstimate
    {
        get
        {
            double unmeasured = ReadBytesPerSecond ?? SlowBytesPerSecond;
            return WriteBytesPerSecond is { } rate ? Math.Max(rate, unmeasured / 2) : unmeasured;
        }
    }

    private const double SlowBytesPerSecond = 0.2e9;

    /// <summary>The write rates taken as real; others are moved to the nearer end.</summary>
    internal const double LeastWriteRate = 20e6, MostWriteRate = 10e9;

    /// <summary>Counts a write in <see cref="WriteBytesPerSecond"/>; a small one says little about the drive.</summary>
    internal void RecordWriteRate(long bytes, double seconds)
    {
        if (bytes < Options.WriteRateSampleBytes || seconds <= 0)
        {
            return;
        }
        double rate = Math.Clamp(bytes / seconds, LeastWriteRate, MostWriteRate);
        rate = WriteBytesPerSecond is { } old ? 0.7 * old + 0.3 * rate : rate;
        WriteBytesPerSecond = rate;
        try
        {
            CacheFile.WriteText(Path.Combine(Root, WriteRateFile), rate.ToString("F0", CultureInfo.InvariantCulture));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // The next load estimates with the read rate.
        }
    }

    private void LoadWriteRate()
    {
        try
        {
            var file = new FileInfo(Path.Combine(Root, WriteRateFile));
            if (file is { Exists: true, Length: <= 32 } && double.TryParse(File.ReadAllText(file.FullName), NumberStyles.None,
                    CultureInfo.InvariantCulture, out double rate) && double.IsFinite(rate))
            {
                WriteBytesPerSecond = Math.Clamp(rate, LeastWriteRate, MostWriteRate);
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            // None yet.
        }
    }

    /// <summary>Time to the first byte of a file.</summary>
    public double LatencySeconds { get; set; } = 0.005;

    /// <summary>Whether the index is loaded: before it, plans are empty and writes wait.</summary>
    public bool Ready => _ready.IsSet;

    public long Hits { get; private set; }

    public long Misses { get; private set; }

    /// <summary>The folder's count of the bytes written today, shared with the other processes on it.</summary>
    internal DiskWriteLedger Ledger { get; }

    /// <summary>The cap on a day's writes.</summary>
    public long WriteCapBytes => Options.MaxWriteBytesPerDay ?? 2 * BudgetBytes;

    /// <summary>Bytes of data and scratch files this store wrote since it was opened.</summary>
    internal long BytesWritten => Volatile.Read(ref _bytesWritten);

    private long _bytesWritten;

    /// <summary>Called with the cache folder and the bytes of every file any store of the process starts to write, also one
    /// that it gives up, and of a measurement's scratch file (tests).</summary>
    internal static Action<string, long>? WrittenForTest { get; set; }

    private void CountWritten(long bytes)
    {
        Interlocked.Add(ref _bytesWritten, bytes);
        WrittenForTest?.Invoke(Root, bytes);
    }

    private DateOnly Today => DateOnly.FromDateTime(Time.GetUtcNow().UtcDateTime);

    /// <summary>Waits until the index is loaded (tests).</summary>
    public bool WaitReady(TimeSpan timeout) => _ready.Wait(timeout);

    /// <summary>The tier's figures for <c>/health</c>, Settings and the log.</summary>
    public PrefixDiskStatus Status
    {
        get
        {
            long writtenToday = Ledger.WrittenOn(Today);
            lock (_sync)
            {
                return new PrefixDiskStatus(Root, _index.Nodes.Count, _index.Nodes.Values.Sum(n => n.Bytes), BudgetBytes,
                    ReadBytesPerSecond, Hits, Misses, writtenToday, Ready) { WriteCapBytes = WriteCapBytes };
            }
        }
    }

    /// <summary>The nodes of this model (tests, <c>dllm cache stat</c>).</summary>
    internal List<DiskNode> Nodes
    {
        get
        {
            lock (_sync)
            {
                return _index.Nodes.Values.ToList();
            }
        }
    }

    // ------------------------------------------------------------------ plan

    /// <summary>Where the prompt's prefix is on disk (docs/design-prefix-cache.md, "Restore from disk"): the extents
    /// whose blocks match it, in chain order, and the restorable positions under <paramref name="limit"/> (at most the
    /// prompt length minus one): every matched block end and tail end on a KV-only model, the anchors on those extents
    /// on a hybrid one. <paramref name="hashAt"/> gives the prompt's chain hash at a position.</summary>
    public DiskPlan Plan(Func<int, UInt128> hashAt, int limit, bool recurrent)
    {
        var plan = new DiskPlan();
        if (!Ready)
        {
            return plan;
        }
        lock (_sync)
        {
            var pieces = new List<(DiskNode Extent, int Blocks)>();
            long bytes = 0;
            int pos = 0, files = 0;
            var ends = new List<(int End, List<(DiskNode, int)> Pieces, long Bytes, int Files)>();
            UInt128 h = Chain.Root;
            while (_byParent.TryGetValue(h, out List<DiskNode>? list))
            {
                DiskNode? best = null;
                int bestFull = 0, bestTail = 0;
                foreach (DiskNode e in list)
                {
                    if (e.First != pos)
                    {
                        continue;
                    }
                    (int full, int tail) = Match(e, hashAt, limit);
                    if (full * DiskFormat.BlockTokens + tail > bestFull * DiskFormat.BlockTokens + bestTail)
                    {
                        (best, bestFull, bestTail) = (e, full, tail);
                    }
                }
                if (best is null)
                {
                    break;
                }
                long header = HeaderBytesOf(best), block = PaddedBlockOf(best);
                files++;
                for (int i = 0; i < bestFull; i++)
                {
                    var p = new List<(DiskNode, int)>(pieces) { (best, i + 1) };
                    ends.Add((pos + (i + 1) * DiskFormat.BlockTokens, p, bytes + header + (i + 1) * block, files));
                }
                if (bestTail > 0)
                {
                    var p = new List<(DiskNode, int)>(pieces) { (best, bestFull + 1) };
                    ends.Add((pos + bestFull * DiskFormat.BlockTokens + bestTail, p, bytes + header + (bestFull + 1) * block, files));
                }
                if (bestFull == 0)
                {
                    break;
                }
                pieces.Add((best, bestFull));
                plan.Extents.Add((best, bestFull));
                bytes += header + bestFull * block;
                pos += bestFull * DiskFormat.BlockTokens;
                h = hashAt(pos);
            }
            if (!recurrent)
            {
                foreach (var e in ends)
                {
                    plan.Candidates.Add(new DiskCandidate(e.End, e.Bytes, e.Files, null) { Pieces = e.Pieces });
                }
            }
            else
            {
                int reach = ends.Count == 0 ? 0 : ends.Max(e => e.End);
                foreach (DiskNode a in _anchors.Values.Where(a => a.First > 0 && a.First <= reach).OrderBy(a => a.First))
                {
                    if (hashAt(a.First) != a.Name)
                    {
                        continue;
                    }
                    // The pieces of the shortest end at or past the anchor (rows beyond it are not read).
                    var cover = ends.Where(e => e.End >= a.First).MinBy(e => e.End);
                    plan.Candidates.Add(new DiskCandidate(a.First, cover.Bytes + a.Bytes, cover.Files + 1, a) { Pieces = cover.Pieces });
                }
            }
            plan.Candidates.Sort((x, y) => x.Position.CompareTo(y.Position));
            if (plan.Candidates.Count == 0)
            {
                Misses++;
            }
        }
        return plan;
    }

    /// <summary>How many of <paramref name="e"/>'s whole blocks match the prompt below <paramref name="limit"/>, and the
    /// tokens of its partial last block when that matches too.</summary>
    private static (int Full, int Tail) Match(DiskNode e, Func<int, UInt128> hashAt, int limit)
    {
        int full = 0;
        for (int i = 0; i < e.Blocks.Length; i++)
        {
            int end = e.First + (i + 1) * DiskFormat.BlockTokens;
            bool partial = i == e.Blocks.Length - 1 && e.End < end;
            if (partial)
            {
                end = e.End;
            }
            if (end > limit || hashAt(end) != e.Blocks[i])
            {
                break;
            }
            if (partial)
            {
                return (full, end - (e.First + full * DiskFormat.BlockTokens));
            }
            full++;
        }
        return (full, 0);
    }

    private static long HeaderBytesOf(DiskNode e) => e.Bytes - e.Blocks.Length * e.BlockBytes;

    private static long PaddedBlockOf(DiskNode e) => e.BlockBytes;

    /// <summary>Whether the folder holds a file of this name.</summary>
    public bool Has(DiskNodeKind kind, UInt128 name)
    {
        lock (_sync)
        {
            return kind == DiskNodeKind.Anchor ? _anchors.ContainsKey(name) : _byBlock.ContainsKey(name);
        }
    }

    // ------------------------------------------------------------------ doorkeeper

    /// <summary>Counts a sighting of the chain hash at an anchor position (T2's doorkeeper) and returns the decayed
    /// count with it.</summary>
    public double Seen(UInt128 hash)
    {
        DateTimeOffset now = Time.GetUtcNow();
        UseCount u;
        lock (_sync)
        {
            u = _index.Doorkeeper.TryGetValue(hash, out UseCount old)
                ? PrefixScore.Use(old, now, PrefixScore.DiskHalfLife)
                : UseCount.First(now);
            _index.Doorkeeper[hash] = u;
        }
        AppendJournal(DiskIndex.EncodeSeen(hash, u));
        return u.F;
    }

    // ------------------------------------------------------------------ close

    /// <summary>Writes what is queued for at most <paramref name="timeout"/>, then stops the writer, compacts the index
    /// (when the lock is free) and closes the journal. <paramref name="cut"/> stops the writer at once.</summary>
    public void Close(TimeSpan timeout, CancellationToken cut = default)
    {
        if (_disposed)
        {
            return;
        }
        lock (_jobs)
        {
            _giveUp = _abort = cut.IsCancellationRequested;
            _stopping = true;
            Monitor.PulseAll(_jobs);
        }
        var sw = System.Diagnostics.Stopwatch.StartNew();
        TimeSpan last = timeout + TimeSpan.FromSeconds(30); // only a drive that hangs in a block takes that long
        while (!_writer.Join(20) && sw.Elapsed < last)
        {
            if (!_abort && (cut.IsCancellationRequested || sw.Elapsed >= timeout))
            {
                lock (_jobs)
                {
                    _giveUp = _abort = true;
                    Monitor.PulseAll(_jobs);
                }
            }
        }
        lock (_jobs)
        {
            foreach (DiskWriteJob job in _jobs)
            {
                WarnNotSaved(job, "no time was left for it");
            }
            _jobs.Clear();
        }
        _disposed = true;
        Ledger.Flush();
        try
        {
            using GcLock? gc = GcLock.TryTake(Root);
            if (gc is not null && Ready)
            {
                Compact(Journals(Folder));
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
        lock (_sync)
        {
            _journal?.Dispose();
            _journal = null;
        }
    }

    public void Dispose() => Close(TimeSpan.Zero);

    // ------------------------------------------------------------------ helpers

    internal static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    internal static void TryDeleteDirectory(string path)
    {
        try
        {
            Directory.Delete(path, recursive: true);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

    internal static string Gib(long bytes) => $"{bytes / (double)(1L << 30):F1} GiB";

    internal static string MiB(long bytes) => bytes >= (1L << 30) ? Gib(bytes) : $"{bytes >> 20} MiB";
}
