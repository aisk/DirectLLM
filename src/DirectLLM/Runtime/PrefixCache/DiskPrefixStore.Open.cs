using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.PrefixCache;

// DiskPrefixStore: opening the folder: cache.json and the identity, loading and reconciling the index, the journal and
// its compaction.
internal sealed partial class DiskPrefixStore
{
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
            root = Path.GetFullPath(directory ?? CachePaths.Default.PrefixCache);
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
            warn($"prefix-cache: the disk cache is off: {directory} is not a folder ({e.Message})");
            return null;
        }
        if (!explicitDir && VolumeProbe.IsHardDisk(root, options.CalibrationDirectory) == true)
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
        store.ReadBytesPerSecond = CostCalibration.TryLoadSsd(CostModel.VolumeOf(root), options.CalibrationDirectory)?.Sequential;
        store.LoadWriteRate();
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
    /// opens this process's journal (docs/design-prefix-cache.md, "Index and journals").</summary>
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
    /// (one use, when it was written, at most a day ago: neither deleted for its age nor taken for recently used); an entry without a file, or whose file has another length, is dropped or re-read; a file whose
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
            DateTimeOffset written = File.GetLastWriteTimeUtc(h), dayAgo = now - TimeSpan.FromDays(1);
            UseCount use = UseCount.First(written > now ? now : written < dayAgo ? dayAgo : written);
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
                    Uses = use,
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
                Uses = use,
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
}
