using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Model;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>The disk tier's state for one engine (docs/design-prefix-cache-tiers.md 6 to 9, 11): the cache folder,
/// this model's identity folder, its index, the writer thread and the reads of a restore.
///
/// Thread safety: the index is under a lock; plans and reads run on the forward thread (under the engine's gate),
/// writes on the writer thread. Data files are immutable once named, so a read never sees a half-written file.</summary>
internal sealed class DiskPrefixStore : IDisposable
{
    public const string CacheJson = "cache.json", GcLockFile = "gc.lock", IdentityJson = "identity.json";

    /// <summary>The default folder: per user, not roaming.</summary>
    public static string DefaultDirectory => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DirectLLM", "prefix-cache");

    /// <summary>The environment variable that sets the folder (an explicit choice, like the option).</summary>
    public const string DirectoryVariable = "DIRECTLLM_PREFIX_CACHE_DIR";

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
    private DateOnly _writeDay;
    private Task? _measure;

    private DiskPrefixStore(string root, string identityKey, byte[] salt, long budget, bool explicitDir,
        DiskTierOptions options, Action<string> log, Action<string> warn)
    {
        Root = root;
        IdentityKey = identityKey;
        IdentityBits = DiskFormat.IdentityBits(identityKey);
        Folder = Path.Combine(root, identityKey);
        Chain = new PrefixChain(salt);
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

    /// <summary>The folder's measured sequential read rate (null until measured; the cost model then assumes 1 GB/s).</summary>
    public double? ReadBytesPerSecond { get; set; }

    /// <summary>Time to the first byte of a file.</summary>
    public double LatencySeconds { get; set; } = 0.005;

    /// <summary>Whether the index is loaded: before it, plans are empty and writes wait.</summary>
    public bool Ready => _ready.IsSet;

    public long Hits { get; private set; }

    public long Misses { get; private set; }

    public long WrittenToday { get; private set; }

    /// <summary>Waits until the index is loaded (tests).</summary>
    public bool WaitReady(TimeSpan timeout) => _ready.Wait(timeout);

    // ------------------------------------------------------------------ open

    /// <summary>Opens the disk tier for <paramref name="identity"/> in <paramref name="directory"/> (null: the
    /// default folder), or returns null with a log line saying why it is off: <paramref name="budget"/> 0; the default
    /// folder on a hard disk or a removable or network volume; an automatic budget under 2 GiB; a folder that cannot be
    /// created. The salt is read now; the index is loaded in the background.</summary>
    public static DiskPrefixStore? Open(string? directory, long? budget, SnapshotIdentity identity, DiskTierOptions options,
        Action<string> log, Action<string> warn, bool background = true, string? modelFile = null, bool defaultFolder = false)
    {
        if (budget == 0)
        {
            return null;
        }
        bool explicitDir = directory is not null && !defaultFolder;
        string root;
        try
        {
            root = Path.GetFullPath(directory ?? DefaultDirectory);
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
            warn($"prefix-cache: the disk cache is off: {directory} is not a folder ({e.Message})");
            return null;
        }
        if (!explicitDir && VolumeProbe.IsHardDisk(root) == true)
        {
            log($"prefix-cache: the disk cache is off: {root} is on a hard disk; choose a folder on an SSD with --prefix-cache-dir");
            return null;
        }
        if (VolumeProbe.Kind(root) is DriveType.Network or DriveType.Removable)
        {
            if (!explicitDir)
            {
                log($"prefix-cache: the disk cache is off: {root} is on a removable or network volume");
                return null;
            }
            warn($"prefix-cache: {root} is on a removable or network volume; renames and sharing are weaker there");
        }
        try
        {
            Directory.CreateDirectory(root);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            warn($"prefix-cache: the disk cache is off: {root} cannot be created ({e.Message})");
            return null;
        }
        long resolved = budget ?? AutoBudget(root);
        if (resolved < (2L << 30) && budget is null)
        {
            log($"prefix-cache: the disk cache is off: {Gib(resolved)} (10% of the free space on {Path.GetPathRoot(root)}) is under 2 GiB");
            return null;
        }
        byte[] salt;
        try
        {
            salt = OpenCacheJson(root, log);
            Directory.CreateDirectory(Path.Combine(root, identity.Key));
            WriteIdentityJson(Path.Combine(root, identity.Key, IdentityJson), identity, modelFile);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            warn($"prefix-cache: the disk cache is off: {root} ({e.Message})");
            return null;
        }
        var store = new DiskPrefixStore(root, identity.Key, salt, resolved, explicitDir, options, log, warn);
        store.ReadBytesPerSecond = HardwareCalibration.TryLoadSsd(CostModel.VolumeOf(root), options.CalibrationDirectory)?.Sequential;
        if (background)
        {
            Task.Run(store.Load);
        }
        else
        {
            store.Load();
        }
        store._writer.Start();
        return store;
    }

    /// <summary>The automatic budget: min(16 GiB, 10% of the volume's free space).</summary>
    public static long AutoBudget(string root) => Math.Min(16L << 30, VolumeProbe.Space(root).Free / 10);

    /// <summary>Reads the folder's <c>cache.json</c> (format version and salt), creating it when missing; another
    /// format version empties the folder.</summary>
    internal static byte[] OpenCacheJson(string root, Action<string>? log)
    {
        string path = Path.Combine(root, CacheJson);
        for (int attempt = 0; attempt < 3; attempt++)
        {
            if (File.Exists(path))
            {
                try
                {
                    JsonNode? j = JsonNode.Parse(File.ReadAllText(path));
                    if (j?["version"]?.GetValue<int>() == DiskFormat.Version && j["salt"]?.GetValue<string>() is { Length: 32 } hex)
                    {
                        return Convert.FromHexString(hex);
                    }
                }
                catch (Exception e) when (e is JsonException or FormatException or InvalidOperationException)
                {
                }
                log?.Invoke($"prefix-cache: {path} is of another format version or unreadable: emptying the disk cache");
                using (GcLock.Take(root, TimeSpan.FromSeconds(5)))
                {
                    foreach (string d in Directory.EnumerateDirectories(root))
                    {
                        TryDeleteDirectory(d);
                    }
                    File.Delete(path);
                }
            }
            byte[] salt = RandomNumberGenerator.GetBytes(16);
            var json = new JsonObject
            {
                ["version"] = DiskFormat.Version,
                ["salt"] = Convert.ToHexString(salt).ToLowerInvariant(),
                ["created"] = DateTimeOffset.UtcNow.ToString("O", CultureInfo.InvariantCulture),
            };
            string tmp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
            File.WriteAllText(tmp, json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            try
            {
                File.Move(tmp, path, overwrite: false);
                return salt;
            }
            catch (IOException)
            {
                File.Delete(tmp); // another process created it first: use its salt
            }
        }
        throw new IOException($"{path} cannot be created");
    }

    private static void WriteIdentityJson(string path, SnapshotIdentity id, string? modelFile)
    {
        if (File.Exists(path))
        {
            return;
        }
        var json = new JsonObject
        {
            ["key"] = id.Key,
            ["file"] = modelFile,
            ["model"] = id.ModelHash,
            ["content"] = id.ModelContent,
            ["vision"] = id.Vision,
            ["adapters"] = id.LoraSet,
            ["quant"] = id.Quant,
            ["layout"] = id.LayoutVersion,
            ["numerics"] = id.NumericsEpoch,
            ["kv_format"] = id.KvFormat,
        };
        string tmp = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        File.WriteAllText(tmp, json.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        try
        {
            File.Move(tmp, path, overwrite: false);
        }
        catch (IOException)
        {
            File.Delete(tmp);
        }
    }

    /// <summary>Loads the index, merges the journals, reconciles it with the files, compacts when the lock is free and
    /// opens this process's journal (docs/design-prefix-cache-tiers.md 6.3, 11).</summary>
    private void Load()
    {
        try
        {
            Directory.CreateDirectory(Folder);
            DiskIndex index = DiskIndex.Load(Path.Combine(Folder, DiskIndex.IndexFile), out string? problem);
            if (problem is not null)
            {
                _log($"prefix-cache: {problem} in {Folder}: rebuilding it from the files");
            }
            List<string> journals = Journals(Folder);
            foreach (string j in journals)
            {
                index.ApplyJournal(j);
            }
            Reconcile(index, Folder, Time.GetUtcNow(), _log);
            lock (_sync)
            {
                _index = index;
                RebuildMaps();
            }
            using (GcLock? gc = GcLock.TryTake(Root))
            {
                if (gc is not null)
                {
                    CleanTemporaries(Root);
                    Compact(journals);
                }
            }
            OpenJournal();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            _warn($"prefix-cache: the disk cache's index could not be loaded ({e.Message}); it starts empty");
        }
        finally
        {
            _ready.Set();
            lock (_jobs)
            {
                Monitor.PulseAll(_jobs);
            }
        }
    }

    private static List<string> Journals(string folder) =>
        Directory.Exists(folder)
            ? Directory.EnumerateFiles(folder, "journal-*.log").OrderBy(File.GetLastWriteTimeUtc).ToList()
            : [];

    /// <summary>Makes <paramref name="index"/> agree with the files: a file it lacks has its header read and is added
    /// (one use, now); an entry without a file, or whose file has another length, is dropped or re-read; a file whose
    /// header is invalid is deleted.</summary>
    internal static void Reconcile(DiskIndex index, string folder, DateTimeOffset now, Action<string>? log, bool repair = true)
    {
        var seen = new HashSet<(DiskNodeKind, UInt128)>();
        foreach ((DiskNodeKind kind, string sub, string ext) in new[] { (DiskNodeKind.Extent, "kv", ".kvx"), (DiskNodeKind.Anchor, "an", ".anc") })
        {
            string dir = Path.Combine(folder, sub);
            if (!Directory.Exists(dir))
            {
                continue;
            }
            foreach (string file in Directory.EnumerateFiles(dir, "*" + ext, SearchOption.AllDirectories))
            {
                if (!UInt128.TryParse(Path.GetFileNameWithoutExtension(file), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out UInt128 name))
                {
                    continue;
                }
                long length;
                try
                {
                    length = new FileInfo(file).Length;
                }
                catch (IOException)
                {
                    continue;
                }
                if (index.Nodes.TryGetValue((kind, name), out DiskNode? known) && known.Bytes == length)
                {
                    seen.Add((kind, name));
                    continue;
                }
                DiskNode? node = ReadNode(file, kind, name, now, out string? problem);
                if (node is null)
                {
                    if (!repair)
                    {
                        continue;
                    }
                    log?.Invoke($"prefix-cache: deleted {Path.GetFileName(file)} from disk: invalid ({problem})");
                    TryDelete(file);
                    index.Nodes.Remove((kind, name));
                    continue;
                }
                if (known is not null)
                {
                    node.Uses = known.Uses;
                    node.Hits = known.Hits;
                    node.Saved = known.Saved;
                }
                index.Nodes[(kind, name)] = node;
                seen.Add((kind, name));
            }
        }
        foreach (var key in index.Nodes.Keys.Where(k => !seen.Contains(k)).ToList())
        {
            index.Nodes.Remove(key);
        }
    }

    /// <summary>A node from a file's header, or null when the header is invalid.</summary>
    private static DiskNode? ReadNode(string file, DiskNodeKind kind, UInt128 name, DateTimeOffset now, out string? problem)
    {
        problem = null;
        try
        {
            using SafeFileHandle h = DiskFiles.OpenRead(file);
            using var buffer = new DiskFiles.Buffer();
            long length = RandomAccess.GetLength(h);
            byte[] header = ReadHeader(h, buffer, kind, length);
            if (kind == DiskNodeKind.Extent)
            {
                ExtentHeader x = ExtentHeader.Decode(header, length);
                if (x.EndHash != name)
                {
                    throw new InvalidDataException("name");
                }
                return new DiskNode
                {
                    Kind = kind,
                    Name = name,
                    Parent = x.Parent,
                    First = x.First,
                    End = x.End,
                    Bytes = length,
                    BlockBytes = x.PaddedBlockBytes,
                    Saved = (x.End - x.First) / (double)PrefixRates.Default.PrefillTokensPerSecond,
                    Uses = UseCount.First(now),
                    Created = now,
                    Blocks = x.BlockHashes,
                };
            }
            AnchorHeader a = AnchorHeader.Decode(header, length);
            if (a.Hash != name)
            {
                throw new InvalidDataException("name");
            }
            return new DiskNode
            {
                Kind = kind,
                Name = name,
                First = a.Position,
                End = a.Position,
                Bytes = length,
                Saved = a.Position / (double)PrefixRates.Default.PrefillTokensPerSecond,
                Uses = UseCount.First(now),
                Created = now,
            };
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException or EndOfStreamException)
        {
            problem = e.Message;
            return null;
        }
    }

    /// <summary>The whole header of a file: its first page, then the rest of the length it declares.</summary>
    private static byte[] ReadHeader(SafeFileHandle h, DiskFiles.Buffer buffer, DiskNodeKind kind, long length)
    {
        if (length < DiskFormat.Page)
        {
            throw new InvalidDataException($"truncated: {length} bytes");
        }
        Span<byte> page = buffer.Get(DiskFormat.Page);
        DiskFiles.ReadExactly(h, page, 0);
        int declared = kind == DiskNodeKind.Extent ? ExtentHeader.DeclaredBytes(page) : AnchorHeader.DeclaredBytes(page);
        if (declared < DiskFormat.Page || declared % DiskFormat.Page != 0 || declared > (16 << 20) || declared > length)
        {
            throw new InvalidDataException("header length");
        }
        Span<byte> all = buffer.Get(declared);
        if (declared > DiskFormat.Page)
        {
            DiskFiles.ReadExactly(h, all, 0);
        }
        return all.ToArray();
    }

    private void RebuildMaps()
    {
        _byParent.Clear();
        _byBlock.Clear();
        _anchors.Clear();
        foreach (DiskNode n in _index.Nodes.Values)
        {
            AddToMaps(n);
        }
    }

    private void AddToMaps(DiskNode n)
    {
        if (n.Kind == DiskNodeKind.Anchor)
        {
            _anchors[n.Name] = n;
            return;
        }
        if (!_byParent.TryGetValue(n.Parent, out List<DiskNode>? list))
        {
            _byParent[n.Parent] = list = new List<DiskNode>();
        }
        list.Add(n);
        foreach (UInt128 b in n.Blocks)
        {
            _byBlock.TryAdd(b, n);
        }
    }

    private void RemoveNode(DiskNode n, bool journal = true)
    {
        _index.Nodes.Remove(n.Key);
        if (n.Kind == DiskNodeKind.Anchor)
        {
            _anchors.Remove(n.Name);
        }
        else
        {
            if (_byParent.TryGetValue(n.Parent, out List<DiskNode>? list))
            {
                list.Remove(n);
            }
            foreach (UInt128 b in n.Blocks)
            {
                if (_byBlock.TryGetValue(b, out DiskNode? owner) && owner == n)
                {
                    _byBlock.Remove(b);
                }
            }
            foreach (DiskNode other in _index.Nodes.Values.Where(o => o.Kind == DiskNodeKind.Extent))
            {
                foreach (UInt128 b in other.Blocks)
                {
                    _byBlock.TryAdd(b, other);
                }
            }
        }
        if (journal)
        {
            AppendJournal(DiskIndex.EncodeRemove(n.Kind, n.Name));
        }
    }

    private void OpenJournal()
    {
        lock (_sync)
        {
            _journalPath = Path.Combine(Folder,
                $"journal-{Environment.ProcessId}-{RandomNumberGenerator.GetHexString(8, lowercase: true)}.log");
            _journal = new FileStream(_journalPath, FileMode.CreateNew, FileAccess.Write, FileShare.Read);
        }
    }

    private void AppendJournal(byte[] record)
    {
        lock (_sync)
        {
            if (_journal is null)
            {
                return;
            }
            try
            {
                _journal.Write(record);
                _journal.Flush();
            }
            catch (IOException e)
            {
                _warn($"prefix-cache: the disk cache's journal failed ({e.Message})");
            }
        }
    }

    /// <summary>Under <c>gc.lock</c>: writes the merged index and deletes the journals it read that no live process
    /// holds open (this process's own is replaced by a new one).</summary>
    private void Compact(IEnumerable<string> merged)
    {
        lock (_sync)
        {
            _index.TrimDoorkeeper();
            _index.Save(Path.Combine(Folder, DiskIndex.IndexFile));
            if (_journal is not null && _journalPath is not null)
            {
                _journal.Dispose();
                TryDelete(_journalPath);
                _journal = null;
            }
        }
        foreach (string j in merged)
        {
            if (j != _journalPath)
            {
                TryDelete(j); // a live writer holds its journal without delete sharing: that fails, and it stays
            }
        }
        if (_journalPath is not null && !_disposed)
        {
            OpenJournal();
        }
    }

    /// <summary>Deletes leftover temporary files no process is writing (older than a minute and not held open).</summary>
    private static void CleanTemporaries(string root)
    {
        foreach (string tmp in Directory.EnumerateFiles(root, "*.tmp", SearchOption.AllDirectories))
        {
            try
            {
                if (DateTime.UtcNow - File.GetLastWriteTimeUtc(tmp) < TimeSpan.FromMinutes(1))
                {
                    continue;
                }
                using (new FileStream(tmp, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
                {
                }
                File.Delete(tmp);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }
    }

    // ------------------------------------------------------------------ plan

    /// <summary>Where the prompt's prefix is on disk (docs/design-prefix-cache-tiers.md 8.1): the extents whose blocks
    /// match it, in chain order, and the restorable positions under <paramref name="limit"/> (at most the prompt length
    /// minus one): every matched block end and tail end on a KV-only model, the anchors on those extents on a hybrid
    /// one. <paramref name="hashAt"/> gives the prompt's chain hash at a position.</summary>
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

    // ------------------------------------------------------------------ read

    /// <summary>Reads the files of <paramref name="target"/> (docs/design-prefix-cache-tiers.md 8.2 to 8.4): the anchor
    /// first on a hybrid model, then the extents in chain order, checking every header and block, until
    /// <paramref name="deadlineSeconds"/>. A failure or the deadline shortens the restore: a KV-only model keeps every
    /// whole block read; a hybrid one falls back to the highest of <paramref name="fallbacks"/> (lower anchors) whose
    /// rows arrived, else nothing. A bad file is deleted.</summary>
    public DiskReadResult Read(DiskCandidate target, IReadOnlyList<DiskCandidate> fallbacks, KvRowLayout[] layouts,
        KvRowLayout[]? draftLayouts, double deadlineSeconds)
    {
        var sw = Stopwatch.StartNew();
        bool recurrent = target.Anchor is not null;
        var result = new DiskReadResult { Main = new DiskFormat.Assembly(layouts, target.Position) };
        if (draftLayouts is { Length: > 0 })
        {
            result.Draft = new DiskFormat.Assembly(draftLayouts, target.Position);
        }
        using var buffer = new DiskFiles.Buffer();
        float[]?[]? states = null;
        if (recurrent)
        {
            states = ReadAnchor(target.Anchor!, layouts, buffer, result);
        }
        bool stop = recurrent && states is null && fallbacks.Count == 0;
        bool draftOk = result.Draft is not null;
        var used = new List<DiskNode>();
        var failed = new HashSet<DiskNode>();

        // Reads the rows [from, to) of the pieces (rows below from were read already and are skipped by whole blocks);
        // returns the end of the rows read contiguously from 0, from when nothing more arrived.
        int ReadPieces(IReadOnlyList<(DiskNode Extent, int Blocks)> pieces, int from, int to)
        {
            int reached = from;
            foreach ((DiskNode extent, int blocks) in pieces)
            {
                if (stop)
                {
                    break;
                }
                int pieceEnd = Math.Min(extent.First + blocks * DiskFormat.BlockTokens, extent.End);
                if (pieceEnd <= from)
                {
                    continue;
                }
                if (failed.Contains(extent))
                {
                    break;
                }
                try
                {
                    using SafeFileHandle h = DiskFiles.OpenRead(Path.Combine(Folder, extent.RelativePath));
                    long length = RandomAccess.GetLength(h);
                    ExtentHeader x = ExtentHeader.Decode(ReadHeader(h, buffer, DiskNodeKind.Extent, length), length);
                    if (x.Identity != IdentityBits || x.First != extent.First || x.EndHash != extent.Name)
                    {
                        throw new InvalidDataException("identity or name");
                    }
                    if (!x.Layers.SequenceEqual(layouts))
                    {
                        throw new InvalidDataException("another layer layout");
                    }
                    draftOk &= x.DraftLayers is not null && draftLayouts is not null && x.DraftLayers.SequenceEqual(draftLayouts);
                    long mainBytes = DiskFormat.BlockBytes(x.Layers, null);
                    for (int i = 0; i < blocks; i++)
                    {
                        int start = x.First + i * DiskFormat.BlockTokens;
                        int rows = Math.Min(x.TokensOf(i), to - start);
                        if (rows <= 0)
                        {
                            break;
                        }
                        if (start + rows <= from)
                        {
                            continue;
                        }
                        Span<byte> block = buffer.Get(x.PaddedBlockBytes);
                        DiskFiles.ReadExactly(h, block, x.OffsetOf(i));
                        result.Bytes += block.Length;
                        if (DiskFormat.Checksum(block[..(int)x.BlockBytes]) != x.BlockChecksums[i])
                        {
                            throw new InvalidDataException($"block {i} checksum");
                        }
                        DiskFormat.UnpackBlock(block[..(int)mainBytes], x.Layers, result.Main, start, rows);
                        if (draftOk)
                        {
                            DiskFormat.UnpackBlock(block[(int)mainBytes..(int)x.BlockBytes], x.DraftLayers!, result.Draft!, start, rows);
                        }
                        reached = start + rows;
                        if (sw.Elapsed.TotalSeconds > deadlineSeconds && reached < to)
                        {
                            result.Deadline = true;
                            stop = true;
                            break;
                        }
                    }
                    used.Add(extent);
                }
                catch (Exception e) when (e is IOException or InvalidDataException or EndOfStreamException or UnauthorizedAccessException)
                {
                    failed.Add(extent);
                    Invalid(extent, e is FileNotFoundException or DirectoryNotFoundException ? "missing" : e.Message, result);
                    break;
                }
            }
            return reached;
        }

        int reached = ReadPieces(target.Pieces, 0, target.Position);
        result.Seconds = sw.Elapsed.TotalSeconds;
        if (!recurrent)
        {
            result.Position = reached;
        }
        else if (states is not null && reached >= target.Position)
        {
            (result.Position, result.States, result.Anchor) = (target.Position, states, target.Anchor);
        }
        else if (!result.Deadline || sw.Elapsed.TotalSeconds <= deadlineSeconds * 1.5)
        {
            // A lower anchor: one the rows read cover, or one past them whose own pieces (another branch of the
            // prefix tree, such as a shorter conversation's tail) supply the missing rows within the deadline.
            foreach (DiskCandidate f in fallbacks.OrderByDescending(f => f.Position))
            {
                if (f.Position > reached)
                {
                    if (result.Deadline)
                    {
                        continue;
                    }
                    reached = Math.Max(reached, ReadPieces(f.Pieces, reached, f.Position));
                    if (reached < f.Position)
                    {
                        continue;
                    }
                }
                if (ReadAnchor(f.Anchor!, layouts, buffer, result) is { } s)
                {
                    (result.Position, result.States, result.Anchor) = (f.Position, s, f.Anchor);
                    break;
                }
            }
        }
        result.HasDraft = draftOk && result.Position > 0;
        result.Seconds = sw.Elapsed.TotalSeconds;
        if (result.Position > 0)
        {
            Hits++;
            DateTimeOffset now = Time.GetUtcNow();
            IEnumerable<DiskNode> touched = used.Where(e => e.First < result.Position);
            if (result.Anchor is not null)
            {
                touched = touched.Append(result.Anchor);
            }
            foreach (DiskNode n in touched.ToList())
            {
                lock (_sync)
                {
                    n.Uses = PrefixScore.Use(n.Uses, now, PrefixScore.DiskHalfLife);
                    n.Hits++;
                }
                AppendJournal(DiskIndex.EncodeUse(n));
            }
            if (result.Seconds > 0.05 && result.Bytes > (64L << 20))
            {
                double rate = result.Bytes / result.Seconds;
                ReadBytesPerSecond = ReadBytesPerSecond is { } r ? 0.7 * r + 0.3 * rate : rate;
            }
        }
        else
        {
            Misses++;
        }
        return result;
    }

    private float[]?[]? ReadAnchor(DiskNode anchor, KvRowLayout[] layouts, DiskFiles.Buffer buffer, DiskReadResult result)
    {
        try
        {
            using SafeFileHandle h = DiskFiles.OpenRead(Path.Combine(Folder, anchor.RelativePath));
            long length = RandomAccess.GetLength(h);
            AnchorHeader a = AnchorHeader.Decode(ReadHeader(h, buffer, DiskNodeKind.Anchor, length), length);
            if (a.Identity != IdentityBits || a.Hash != anchor.Name || a.Position != anchor.First)
            {
                throw new InvalidDataException("identity or name");
            }
            var expected = Enumerable.Range(0, layouts.Length).Where(i => layouts[i].Kind == KvLayerKind.Recurrent).ToArray();
            if (!a.LayerIndex.SequenceEqual(expected) ||
                expected.Select(i => layouts[i].StateFloats).Zip(a.Floats).Any(p => p.First != p.Second))
            {
                throw new InvalidDataException("another state layout");
            }
            Span<byte> data = buffer.Get(DiskFormat.Pad(a.StateBytes));
            DiskFiles.ReadExactly(h, data, a.HeaderBytes);
            result.Bytes += data.Length;
            ReadOnlySpan<byte> payload = data[..(int)a.StateBytes];
            if (DiskFormat.Checksum(payload) != a.StatesChecksum)
            {
                throw new InvalidDataException("states checksum");
            }
            var states = new float[]?[layouts.Length];
            int at = 0;
            for (int k = 0; k < expected.Length; k++)
            {
                var s = new float[a.Floats[k]];
                payload.Slice(at, s.Length * 4).CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(s.AsSpan()));
                at += s.Length * 4;
                states[expected[k]] = s;
            }
            return states;
        }
        catch (Exception e) when (e is IOException or InvalidDataException or EndOfStreamException or UnauthorizedAccessException)
        {
            Invalid(anchor, e is FileNotFoundException or DirectoryNotFoundException ? "missing" : e.Message, result);
            return null;
        }
    }

    /// <summary>A file that failed a check: deleted (when it exists), dropped from the index, logged.</summary>
    private void Invalid(DiskNode n, string problem, DiskReadResult result)
    {
        result.Problem ??= $"{Path.GetFileName(n.RelativePath)}: {problem}";
        _log($"prefix-cache: evicted 1 file from disk ({n.End - n.First} tokens, {n.Bytes >> 20} MiB): invalid ({problem})");
        TryDelete(Path.Combine(Folder, n.RelativePath));
        lock (_sync)
        {
            if (_index.Nodes.ContainsKey(n.Key))
            {
                RemoveNode(n);
            }
        }
    }

    // ------------------------------------------------------------------ write

    /// <summary>Queues a write; a job beyond <paramref name="maxQueuedBytes"/> of held memory is dropped (T4's bound).</summary>
    public bool Enqueue(DiskWriteJob job, long maxQueuedBytes = long.MaxValue)
    {
        lock (_jobs)
        {
            if (_stopping || _queuedBytes + job.HeldBytes > maxQueuedBytes)
            {
                return false;
            }
            _jobs.Add(job);
            _queuedBytes += job.HeldBytes;
            Monitor.PulseAll(_jobs);
        }
        return true;
    }

    /// <summary>Jobs queued and not yet written.</summary>
    public int Pending
    {
        get
        {
            lock (_jobs)
            {
                return _jobs.Count + (_writing ? 1 : 0);
            }
        }
    }

    private bool _writing;

    /// <summary>Waits until the queue is empty (delays ignored when <paramref name="now"/>) or the timeout passes.</summary>
    public bool Drain(TimeSpan timeout, bool now = false)
    {
        var sw = Stopwatch.StartNew();
        lock (_jobs)
        {
            _drainNow |= now;
            Monitor.PulseAll(_jobs);
            while (_jobs.Count > 0 || _writing)
            {
                TimeSpan left = timeout - sw.Elapsed;
                if (left <= TimeSpan.Zero)
                {
                    _drainNow = false;
                    return false;
                }
                Monitor.Wait(_jobs, left);
            }
            _drainNow = false;
        }
        return true;
    }

    private bool _drainNow;

    private void WriterLoop()
    {
        DiskFiles.BackgroundMode();
        _ready.Wait();
        while (true)
        {
            DiskWriteJob job;
            lock (_jobs)
            {
                while (true)
                {
                    if (_abort || (_stopping && _jobs.Count == 0))
                    {
                        Monitor.PulseAll(_jobs);
                        return;
                    }
                    if (_jobs.Count > 0)
                    {
                        DiskWriteJob first = _jobs.MinBy(j => j.NotBefore)!;
                        TimeSpan wait = first.NotBefore - Time.GetUtcNow();
                        if (wait <= TimeSpan.Zero || _stopping || _drainNow)
                        {
                            job = first;
                            _jobs.Remove(first);
                            _queuedBytes -= first.HeldBytes;
                            _writing = true;
                            break;
                        }
                        Monitor.Wait(_jobs, wait < TimeSpan.FromSeconds(1) ? wait : TimeSpan.FromSeconds(1));
                        continue;
                    }
                    Monitor.Wait(_jobs);
                }
            }
            long written = 0;
            try
            {
                written = Write(job);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException)
            {
                _warn($"prefix-cache: writing {job.Length} tokens to disk failed ({e.Message})");
            }
            finally
            {
                try
                {
                    job.Done?.Invoke(written);
                }
                finally
                {
                    lock (_jobs)
                    {
                        _writing = false;
                        Monitor.PulseAll(_jobs);
                    }
                }
            }
        }
    }

    /// <summary>The disk-write admission of docs/design-prefix-cache-tiers.md 7.1 (length, gain), pure.</summary>
    public static bool Admits(int length, long bytes, double prefillRate, double diskRate, DiskTierOptions o,
        out string? refusal)
    {
        refusal = null;
        if (length < o.MinDiskTokens)
        {
            refusal = $"under {o.MinDiskTokens} tokens";
            return false;
        }
        double gain = PrefixScore.Prefill(length, prefillRate) - PrefixScore.Transfer(bytes, diskRate);
        if (gain < o.MinDiskGainSeconds)
        {
            refusal = $"a restore would save {gain:F1} s";
            return false;
        }
        return true;
    }

    /// <summary>Writes a job's new extents and anchors (skipping what the folder holds) and returns the bytes written.</summary>
    internal long Write(DiskWriteJob job)
    {
        var sw = Stopwatch.StartNew();
        bool draft = job.Draft is { } d && job.DraftLayouts is { Length: > 0 } && d.Length >= job.Length;
        KvRowLayout[]? draftLayouts = draft ? job.DraftLayouts : null;
        long blockBytes = DiskFormat.Pad(DiskFormat.BlockBytes(job.Layouts, draftLayouts));
        int blocks = (job.Length + DiskFormat.BlockTokens - 1) / DiskFormat.BlockTokens;
        long estimate = blocks * blockBytes + job.Anchors.Sum(a => a.States.Sum(s => 4L * (s?.Length ?? 0)));
        if (!Admits(job.Length, estimate, job.PrefillTokensPerSecond, ReadBytesPerSecond ?? 1e9, Options, out string? refusal))
        {
            return 0;
        }
        DateOnly today = DateOnly.FromDateTime(Time.GetUtcNow().UtcDateTime);
        if (today != _writeDay)
        {
            (_writeDay, WrittenToday) = (today, 0);
        }
        long cap = Options.MaxWriteBytesPerDay ?? 2 * BudgetBytes;
        if (WrittenToday + estimate > cap && job.Trigger != DiskTriggers.StableHead)
        {
            _log($"prefix-cache: not written to disk ({job.Length} tokens): the day's write cap of {Gib(cap)} is reached");
            return 0;
        }
        // Where this chain's whole blocks already on disk end; the tail block is rewritten as part of the new extents.
        int covered = Covered(job);
        int alignedEnd = job.Length / DiskFormat.BlockTokens * DiskFormat.BlockTokens;
        bool tailOnDisk = job.Length == alignedEnd ? covered >= job.Length : Has(DiskNodeKind.Extent, job.EndHash);
        var anchors = job.Anchors.Where(a => a.Position <= job.Length && a.Position > 0 && !Has(DiskNodeKind.Anchor, a.Hash)).ToList();
        if ((covered >= alignedEnd && tailOnDisk) && anchors.Count == 0)
        {
            return 0;
        }
        long need = (tailOnDisk ? 0 : (blocks - covered / DiskFormat.BlockTokens) * blockBytes + DiskFormat.Page) +
                    anchors.Sum(a => DiskFormat.Pad(a.States.Sum(s => 4L * (s?.Length ?? 0))) + DiskFormat.Page);
        if (!MakeRoom(need))
        {
            return 0;
        }
        long written = 0;
        int files = 0;
        if (!tailOnDisk)
        {
            int perExtent = (int)Math.Clamp(DiskFormat.MaxExtentBytes / Math.Max(1, blockBytes), 1, DiskFormat.MaxExtentBlocks);
            for (int first = covered; first < job.Length && !_abort; first += perExtent * DiskFormat.BlockTokens)
            {
                int end = Math.Min(job.Length, first + perExtent * DiskFormat.BlockTokens);
                written += WriteExtent(job, first, end, draftLayouts);
                files++;
            }
        }
        int previousPosition = 0;
        foreach (var a in anchors.OrderBy(a => a.Position))
        {
            if (_abort)
            {
                break;
            }
            written += WriteAnchor(job, a.Position, a.Hash, a.States, (a.Position - previousPosition) / Math.Max(1, job.PrefillTokensPerSecond));
            previousPosition = a.Position;
            files++;
        }
        WrittenToday += written;
        if (written > 0)
        {
            string why = job.Trigger switch
            {
                DiskTriggers.StableHead => "stable head",
                DiskTriggers.SeenTwice => "seen twice",
                DiskTriggers.ReturnedTo => "returned to",
                DiskTriggers.Evicted => "evicted from RAM",
                DiskTriggers.Unload => "unload",
                _ => job.Trigger.ToString(),
            };
            _log($"prefix-cache: wrote {job.Length} tokens to disk ({MiB(written)} in {files} {(files == 1 ? "file" : "files")}, " +
                 $"{sw.Elapsed.TotalSeconds:F2} s): {why}");
        }
        return written;
    }

    /// <summary>How far the job's chain has whole blocks on disk from position 0.</summary>
    private int Covered(DiskWriteJob job)
    {
        lock (_sync)
        {
            int pos = 0;
            UInt128 h = job.Root;
            while (pos + DiskFormat.BlockTokens <= job.Length && _byParent.TryGetValue(h, out List<DiskNode>? list))
            {
                int best = 0;
                foreach (DiskNode e in list.Where(e => e.First == pos))
                {
                    (int full, _) = Match(e, job.HashAt, job.Length);
                    best = Math.Max(best, full);
                }
                if (best == 0)
                {
                    break;
                }
                pos += best * DiskFormat.BlockTokens;
                h = job.HashAt(pos);
            }
            return pos;
        }
    }

    private long WriteExtent(DiskWriteJob job, int first, int end, KvRowLayout[]? draftLayouts)
    {
        int count = (end - first + DiskFormat.BlockTokens - 1) / DiskFormat.BlockTokens;
        int lastTokens = end - (first + (count - 1) * DiskFormat.BlockTokens);
        var hashes = new UInt128[count];
        for (int i = 0; i < count; i++)
        {
            hashes[i] = job.HashAt(Math.Min(end, first + (i + 1) * DiskFormat.BlockTokens));
        }
        var header = new ExtentHeader(IdentityBits, first, count, lastTokens, job.HashAt(first), draftLayouts is null ? 0 : job.Length,
            job.Layouts, draftLayouts, hashes, new ulong[count], job.HasMedia);
        string final = Path.Combine(Folder, DiskNode.PathOf(DiskNodeKind.Extent, header.EndHash));
        long mainBytes = DiskFormat.BlockBytes(job.Layouts, null);
        long fileBytes = WriteFile(final, header.FileBytes, (h, buffer) =>
        {
            for (int i = 0; i < count; i++)
            {
                Span<byte> block = buffer.Get(header.PaddedBlockBytes);
                block.Clear();
                int start = first + i * DiskFormat.BlockTokens;
                int rows = header.TokensOf(i);
                DiskFormat.PackBlock(job.Main, job.Layouts, start, rows, block[..(int)mainBytes]);
                if (draftLayouts is not null)
                {
                    DiskFormat.PackBlock(job.Draft!, draftLayouts, start, rows, block[(int)mainBytes..(int)header.BlockBytes]);
                }
                header.BlockChecksums[i] = DiskFormat.Checksum(block[..(int)header.BlockBytes]);
                RandomAccess.Write(h, block, header.OffsetOf(i));
            }
            byte[] encoded = header.Encode();
            Span<byte> hb = buffer.Get(encoded.Length);
            encoded.CopyTo(hb);
            RandomAccess.Write(h, hb, 0);
        });
        if (fileBytes < 0)
        {
            return 0;
        }
        DateTimeOffset now = Time.GetUtcNow();
        Added(new DiskNode
        {
            Kind = DiskNodeKind.Extent,
            Name = header.EndHash,
            Parent = header.Parent,
            First = first,
            End = end,
            Bytes = header.FileBytes,
            BlockBytes = header.PaddedBlockBytes,
            Saved = (end - first) / Math.Max(1, job.PrefillTokensPerSecond),
            Uses = UseCount.First(now),
            Created = now,
            Blocks = hashes,
        });
        return fileBytes;
    }

    private long WriteAnchor(DiskWriteJob job, int position, UInt128 hash, float[]?[] states, double saved)
    {
        int[] index = Enumerable.Range(0, states.Length).Where(i => states[i] is not null).ToArray();
        long[] floats = index.Select(i => (long)states[i]!.Length).ToArray();
        var probe = new AnchorHeader(IdentityBits, position, hash, index, floats, 0);
        long stateBytes = probe.StateBytes;
        string final = Path.Combine(Folder, DiskNode.PathOf(DiskNodeKind.Anchor, hash));
        long fileBytes = WriteFile(final, probe.FileBytes, (h, buffer) =>
        {
            Span<byte> data = buffer.Get(DiskFormat.Pad(stateBytes));
            data.Clear();
            int at = 0;
            foreach (int i in index)
            {
                ReadOnlySpan<byte> s = System.Runtime.InteropServices.MemoryMarshal.AsBytes(states[i].AsSpan());
                s.CopyTo(data[at..]);
                at += s.Length;
            }
            ulong sum = DiskFormat.Checksum(data[..(int)stateBytes]);
            RandomAccess.Write(h, data, probe.HeaderBytes);
            byte[] encoded = (probe with { StatesChecksum = sum }).Encode();
            Span<byte> hb = buffer.Get(encoded.Length);
            encoded.CopyTo(hb);
            RandomAccess.Write(h, hb, 0);
        });
        if (fileBytes < 0)
        {
            return 0;
        }
        DateTimeOffset now = Time.GetUtcNow();
        Added(new DiskNode
        {
            Kind = DiskNodeKind.Anchor,
            Name = hash,
            First = position,
            End = position,
            Bytes = probe.FileBytes,
            Saved = Math.Max(saved, 1e-3),
            Uses = UseCount.First(now),
            Created = now,
        });
        return fileBytes;
    }

    /// <summary>Writes a file through <c>name.tmp</c> (unbuffered), flushes it and renames it; returns its length, or -1
    /// when another process named it first (same name, same content: the temporary file is deleted).</summary>
    private static long WriteFile(string final, long length, Action<SafeFileHandle, DiskFiles.Buffer> fill)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(final)!);
        if (File.Exists(final))
        {
            return -1;
        }
        string tmp = $"{final}.{Environment.ProcessId}-{RandomNumberGenerator.GetHexString(6, lowercase: true)}.tmp";
        try
        {
            using (var buffer = new DiskFiles.Buffer())
            using (SafeFileHandle h = DiskFiles.CreateWrite(tmp, length))
            {
                fill(h, buffer);
                DiskFiles.Flush(h);
            }
            try
            {
                File.Move(tmp, final, overwrite: false);
            }
            catch (IOException) when (File.Exists(final))
            {
                TryDelete(tmp);
                return -1;
            }
            return length;
        }
        catch
        {
            TryDelete(tmp);
            throw;
        }
    }

    private void Added(DiskNode n)
    {
        lock (_sync)
        {
            if (_index.Nodes.ContainsKey(n.Key))
            {
                return;
            }
            _index.Nodes[n.Key] = n;
            AddToMaps(n);
        }
        AppendJournal(DiskIndex.EncodeAdd(n));
        if (_journal is { } j && j.Length > Options.CompactJournalBytes)
        {
            using GcLock? gc = GcLock.TryTake(Root);
            if (gc is not null)
            {
                Compact(Journals(Folder));
            }
        }
    }

    // ------------------------------------------------------------------ eviction

    /// <summary>Makes room for <paramref name="bytes"/> more (docs/design-prefix-cache-tiers.md 5.5): under
    /// <c>gc.lock</c>, files unused for <see cref="DiskTierOptions.MaxAgeDays"/> go, then by the score over every model's
    /// files until the folder fits its budget and the volume keeps its free-space floor. False when it cannot (the
    /// lock is held elsewhere and there is no room, or nothing is left to evict).</summary>
    public bool MakeRoom(long bytes)
    {
        using GcLock? gc = GcLock.TryTake(Root);
        long total = FolderBytes(Root);
        (long free, long size) = VolumeProbe.Space(Root);
        long floor = Math.Max(Options.FreeSpaceFloor, size / 20);
        long need = Math.Max(total + bytes - BudgetBytes, size > 0 ? floor - (free - bytes) : 0);
        DateTimeOffset now = Time.GetUtcNow();
        if (gc is null)
        {
            return need <= 0;
        }
        var evicted = new List<(DiskNode Node, string Folder, bool Own)>();
        lock (_sync)
        {
            foreach (DiskNode n in _index.Nodes.Values.Where(n => now - n.Uses.Last > TimeSpan.FromDays(Options.MaxAgeDays)).ToList())
            {
                evicted.Add((n, Folder, true));
                RemoveNode(n);
            }
        }
        Delete(evicted, "unused for " + Options.MaxAgeDays.ToString(CultureInfo.InvariantCulture) + " days");
        need -= evicted.Sum(e => e.Node.Bytes);
        if (need <= 0)
        {
            return true;
        }
        // Every identity folder's nodes, scored together: saved is in seconds, so models compare.
        var all = new List<(DiskNode Node, string Folder, bool Own)>();
        lock (_sync)
        {
            all.AddRange(_index.Nodes.Values.Select(n => (n, Folder, true)));
        }
        foreach (string dir in Directory.EnumerateDirectories(Root).Where(d => !string.Equals(d, Folder, StringComparison.OrdinalIgnoreCase)))
        {
            DiskIndex other = DiskIndex.Load(Path.Combine(dir, DiskIndex.IndexFile), out _);
            foreach (string j in Journals(dir))
            {
                other.ApplyJournal(j);
            }
            Reconcile(other, dir, now, null);
            all.AddRange(other.Nodes.Values.Select(n => (n, dir, false)));
        }
        var views = new ScoreView[all.Count];
        var byBlock = new Dictionary<(string, UInt128), int>();
        for (int i = 0; i < all.Count; i++)
        {
            foreach (UInt128 b in all[i].Node.Blocks)
            {
                byBlock.TryAdd((all[i].Folder, b), i);
            }
        }
        for (int i = 0; i < all.Count; i++)
        {
            DiskNode n = all[i].Node;
            UInt128 parentHash = n.Kind == DiskNodeKind.Extent ? n.Parent : n.Name;
            int parent = byBlock.TryGetValue((all[i].Folder, parentHash), out int p) && p != i ? p : -1;
            views[i] = new ScoreView(n.Uses, n.Saved, n.Bytes, parent);
        }
        List<int> order = PrefixScore.EvictionOrder(views, now, PrefixScore.DiskHalfLife, need);
        var gone = order.Select(i => all[i]).ToList();
        lock (_sync)
        {
            foreach (var g in gone.Where(g => g.Own))
            {
                if (_index.Nodes.ContainsKey(g.Node.Key))
                {
                    RemoveNode(g.Node);
                }
            }
        }
        string reason = total + bytes > BudgetBytes ? "over budget" : "low disk space";
        Delete(gone, reason);
        return gone.Sum(g => g.Node.Bytes) >= need;
    }

    private void Delete(List<(DiskNode Node, string Folder, bool Own)> nodes, string reason)
    {
        if (nodes.Count == 0)
        {
            return;
        }
        foreach (var (node, folder, _) in nodes)
        {
            TryDelete(Path.Combine(folder, node.RelativePath));
        }
        _log($"prefix-cache: evicted {nodes.Count} {(nodes.Count == 1 ? "file" : "files")} from disk " +
             $"({nodes.Where(n => n.Node.Kind == DiskNodeKind.Extent).Sum(n => (long)(n.Node.End - n.Node.First))} tokens, " +
             $"{MiB(nodes.Sum(n => n.Node.Bytes))}): {reason}");
    }

    /// <summary>Bytes of every data file in the cache folder (all models).</summary>
    public static long FolderBytes(string root)
    {
        long total = 0;
        if (!Directory.Exists(root))
        {
            return 0;
        }
        foreach (string f in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
        {
            try
            {
                total += new FileInfo(f).Length;
            }
            catch (IOException)
            {
            }
        }
        return total;
    }

    /// <summary>Deletes this model's files (Clear in Settings, <c>dllm cache clear</c> for a running engine).</summary>
    public void Clear()
    {
        Drain(TimeSpan.FromSeconds(10), now: true);
        using GcLock gc = GcLock.Take(Root, TimeSpan.FromSeconds(10));
        lock (_sync)
        {
            foreach (DiskNode n in _index.Nodes.Values.ToList())
            {
                TryDelete(Path.Combine(Folder, n.RelativePath));
            }
            _index = new DiskIndex();
            RebuildMaps();
        }
        Compact(Journals(Folder));
    }

    /// <summary>The tier's figures for <c>/health</c>, Settings and the log.</summary>
    public PrefixDiskStatus Status
    {
        get
        {
            lock (_sync)
            {
                return new PrefixDiskStatus(Root, _index.Nodes.Count, _index.Nodes.Values.Sum(n => n.Bytes), BudgetBytes,
                    ReadBytesPerSecond, Hits, Misses, WrittenToday, Ready);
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

    /// <summary>Measures the folder's read rate in the background when it is unknown (docs/design-prefix-cache-tiers.md 9.2).</summary>
    public void MeasureIfUnknown()
    {
        if (ReadBytesPerSecond is not null || _measure is not null)
        {
            return;
        }
        _measure = Task.Run(() =>
        {
            try
            {
                double rate = Measure(Root, calibrationDirectory: Options.CalibrationDirectory);
                if (rate > 0 && ReadBytesPerSecond is null)
                {
                    ReadBytesPerSecond = rate;
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        });
    }

    /// <summary>The sequential read rate of the volume holding <paramref name="root"/>: the per-volume calibration when
    /// cached, else <see cref="HardwareCalibration.MeasureSsd"/> on the largest data file of 64 MiB or more, else on a 256 MiB
    /// scratch file written there and deleted. Cached per volume.</summary>
    public static double Measure(string root, bool useCache = true, string? calibrationDirectory = null)
    {
        string volume = CostModel.VolumeOf(root);
        if (useCache && HardwareCalibration.TryLoadSsd(volume, calibrationDirectory) is { } cached)
        {
            return cached.Sequential;
        }
        Directory.CreateDirectory(root);
        string? largest = Directory.EnumerateFiles(root, "*.kvx", SearchOption.AllDirectories)
            .Select(f => new FileInfo(f)).Where(f => f.Length >= (64L << 20)).MaxBy(f => f.Length)?.FullName;
        string? scratch = null;
        try
        {
            if (largest is null)
            {
                scratch = Path.Combine(root, $"measure-{Environment.ProcessId}.tmp");
                WriteScratch(scratch, 256L << 20);
            }
            (double seq, double rnd, bool unbuffered) = HardwareCalibration.MeasureSsd(largest ?? scratch!);
            if (double.IsFinite(seq) && seq > 1e6 && unbuffered)
            {
                HardwareCalibration.SaveSsd(new SsdCalibration(volume, CostModel.VolumeRoot(root), seq,
                    double.IsFinite(rnd) ? rnd : seq, unbuffered, DateTime.UtcNow), calibrationDirectory);
            }
            return seq;
        }
        finally
        {
            if (scratch is not null)
            {
                TryDelete(scratch);
            }
        }
    }

    private static void WriteScratch(string path, long bytes)
    {
        using SafeFileHandle h = DiskFiles.CreateWrite(path, bytes);
        using var buffer = new DiskFiles.Buffer();
        Span<byte> chunk = buffer.Get(8 << 20);
        new Random(1).NextBytes(chunk);
        for (long o = 0; o < bytes; o += chunk.Length)
        {
            RandomAccess.Write(h, chunk, o);
        }
        DiskFiles.Flush(h);
    }

    // ------------------------------------------------------------------ close

    /// <summary>Writes what is queued for at most <paramref name="timeout"/>, then stops the writer, compacts the index
    /// (when the lock is free) and closes the journal.</summary>
    public void Close(TimeSpan timeout)
    {
        if (_disposed)
        {
            return;
        }
        lock (_jobs)
        {
            _stopping = true;
            Monitor.PulseAll(_jobs);
        }
        if (!_writer.Join(timeout))
        {
            lock (_jobs)
            {
                _abort = true;
                Monitor.PulseAll(_jobs);
            }
            _writer.Join(TimeSpan.FromSeconds(30));
        }
        _disposed = true;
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

/// <summary>What a restore read from disk.</summary>
internal sealed class DiskReadResult
{
    public required DiskFormat.Assembly Main { get; init; }

    public DiskFormat.Assembly? Draft { get; set; }

    public bool HasDraft { get; set; }

    /// <summary>The position the rows and states restore to (0: nothing).</summary>
    public int Position { get; set; }

    /// <summary>The recurrent states at <see cref="Position"/> (hybrid models).</summary>
    public float[]?[]? States { get; set; }

    public DiskNode? Anchor { get; set; }

    public long Bytes { get; set; }

    public double Seconds { get; set; }

    public bool Deadline { get; set; }

    public string? Problem { get; set; }
}

/// <summary>The disk tier's figures: folder, files and bytes of this model, budget (all models), read rate, hits and
/// misses of this process, bytes written today, whether its index is loaded.</summary>
internal sealed record PrefixDiskStatus(string Path, int Files, long Bytes, long BudgetBytes, double? ReadBytesPerSecond,
    long Hits, long Misses, long WrittenToday, bool Ready);

/// <summary><c>gc.lock</c>: a file opened without sharing, held while evicting, compacting or clearing.</summary>
internal sealed class GcLock : IDisposable
{
    private readonly FileStream _file;

    private GcLock(FileStream file) => _file = file;

    public static GcLock? TryTake(string root)
    {
        try
        {
            return new GcLock(new FileStream(Path.Combine(root, DiskPrefixStore.GcLockFile), FileMode.OpenOrCreate,
                FileAccess.ReadWrite, FileShare.None));
        }
        catch (IOException)
        {
            return null;
        }
    }

    public static GcLock Take(string root, TimeSpan timeout)
    {
        var sw = Stopwatch.StartNew();
        while (true)
        {
            if (TryTake(root) is { } l)
            {
                return l;
            }
            if (sw.Elapsed > timeout)
            {
                throw new IOException($"{Path.Combine(root, DiskPrefixStore.GcLockFile)} is held by another process");
            }
            Thread.Sleep(50);
        }
    }

    public void Dispose() => _file.Dispose();
}
