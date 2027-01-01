using System.Text.Json.Nodes;
using DirectLLM.Gguf;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>A prefix stored on disk as <see cref="PrefixDiskCache.Stat"/> lists it: an extent of KV rows
/// [<see cref="First"/>, <see cref="End"/>) or an anchor at <see cref="First"/>; no content.</summary>
internal sealed record PrefixDiskEntry(string Kind, int First, int End, long Bytes, int Hits, DateTimeOffset LastUse,
    double Uses, double SavedSeconds);

/// <summary>One model's identity folder: its key, the model file it was written for, its files, and the KV type they
/// were written with ("f16" or "q8").</summary>
internal sealed record PrefixDiskModel(string Key, string? ModelFile, string? Quant, long Bytes,
    IReadOnlyList<PrefixDiskEntry> Entries, string? KvType = null);

/// <summary>The cache folder: its path, its size, the volume's free space and kind, and per model what it holds.</summary>
internal sealed record PrefixDiskFolder(string Path, bool Exists, long Bytes, long FreeBytes, bool? HardDisk,
    IReadOnlyList<PrefixDiskModel> Models)
{
    /// <summary>Bytes written to it today (UTC), by every process.</summary>
    public long WrittenToday { get; init; }
}

/// <summary>The disk tier's folder for the CLI and the app (docs/design-prefix-cache.md, "Cache folder and drive"):
/// where it is, what it holds, clearing it, and how fast its volume reads.</summary>
internal static class PrefixDiskCache
{
    /// <summary>The default folder: <c>%LOCALAPPDATA%\DirectLLM\prefix-cache</c> (<see cref="CachePaths.PrefixCache"/>).</summary>
    public static string DefaultDirectory => CachePaths.Default.PrefixCache;

    /// <summary>The folder a host gives the engine (<see cref="EngineOptions.PrefixCacheDirectory"/>):
    /// <paramref name="directory"/>, else the default folder (<paramref name="isDefault"/>: the engine leaves it off
    /// on a hard disk or a removable or network volume).</summary>
    public static string Choose(string? directory, out bool isDefault)
    {
        isDefault = false;
        if (!string.IsNullOrWhiteSpace(directory))
        {
            return directory.Trim();
        }
        isDefault = true;
        return DefaultDirectory;
    }

    /// <summary>The full path of the folder <see cref="Choose"/> picks for <paramref name="directory"/>.</summary>
    public static string Resolve(string? directory) => Path.GetFullPath(Choose(directory, out _));

    /// <summary>What the folder holds, per model (nothing is changed: invalid files are listed as they are).</summary>
    public static PrefixDiskFolder Stat(string? directory)
    {
        string root = Resolve(directory);
        (long free, _) = VolumeProbe.Space(root);
        bool? hdd = VolumeProbe.SeekPenalty(root);
        if (!Directory.Exists(root))
        {
            return new PrefixDiskFolder(root, false, 0, free, hdd, []);
        }
        var models = new List<PrefixDiskModel>();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        foreach (string dir in Directory.EnumerateDirectories(root))
        {
            DiskIndex index = DiskIndex.Load(Path.Combine(dir, DiskIndex.IndexFile), out _);
            foreach (string j in Directory.EnumerateFiles(dir, "journal-*.log"))
            {
                index.ApplyJournal(j);
            }
            DiskPrefixStore.Reconcile(index, dir, now, null, repair: false);
            (string? file, string? quant, string? kv) = ReadIdentity(Path.Combine(dir, DiskPrefixStore.IdentityJson));
            var entries = index.Nodes.Values.OrderBy(n => n.Kind).ThenBy(n => n.First).Select(n => new PrefixDiskEntry(
                n.Kind == DiskNodeKind.Extent ? "kv" : "anchor", n.First, n.End, n.Bytes, n.Hits, n.Uses.Last,
                PrefixScore.Decayed(n.Uses, now, PrefixScore.DiskHalfLife), n.Saved)).ToList();
            models.Add(new PrefixDiskModel(Path.GetFileName(dir), file, quant, DiskPrefixStore.FolderBytes(dir), entries,
                kv == Model.KvFormats.Q8Head.Id ? Model.KvFormats.Q8Head.Name : kv));
        }
        return new PrefixDiskFolder(root, true, DiskPrefixStore.FolderBytes(root), free, hdd, models)
        {
            WrittenToday = new DiskWriteLedger(root, _ => { }).WrittenOn(DateOnly.FromDateTime(now.UtcDateTime)),
        };
    }

    private static (string? File, string? Quant, string? Kv) ReadIdentity(string path)
    {
        try
        {
            JsonNode? j = File.Exists(path) ? JsonNode.Parse(File.ReadAllText(path)) : null;
            return (j?["file"]?.GetValue<string>(), j?["quant"]?.GetValue<string>(), j?["kv_format"]?.GetValue<string>());
        }
        catch (Exception e) when (e is IOException or System.Text.Json.JsonException or InvalidOperationException)
        {
            return (null, null, null);
        }
    }

    /// <summary>Deletes every model's files, or those of <paramref name="modelPath"/> (its identities with no adapters
    /// and no vision encoder, every KV type's), under the folder's lock; returns the bytes freed. A running engine on the
    /// folder sees misses from then on.</summary>
    public static long Clear(string? directory, string? modelPath = null)
    {
        string root = Resolve(directory);
        if (!Directory.Exists(root))
        {
            return 0;
        }
        long before = DiskPrefixStore.FolderBytes(root);
        IReadOnlySet<string>? only = modelPath is null ? null : IdentityKeys(modelPath);
        using (GcLock.Take(root, TimeSpan.FromSeconds(10)))
        {
            foreach (string dir in Directory.EnumerateDirectories(root))
            {
                if (only is null || only.Contains(Path.GetFileName(dir)))
                {
                    foreach (string sub in new[] { "kv", "an" })
                    {
                        DiskPrefixStore.TryDeleteDirectory(Path.Combine(dir, sub));
                    }
                    DiskPrefixStore.TryDelete(Path.Combine(dir, DiskIndex.IndexFile));
                    foreach (string j in Directory.EnumerateFiles(dir, "journal-*.log"))
                    {
                        DiskPrefixStore.TryDelete(j); // a live writer's journal stays (it holds it open)
                    }
                    if (!Directory.EnumerateFiles(dir, "journal-*.log").Any())
                    {
                        DiskPrefixStore.TryDeleteDirectory(dir);
                    }
                }
            }
        }
        return Math.Max(0, before - DiskPrefixStore.FolderBytes(root));
    }

    /// <summary>The identity keys the disk tier files <paramref name="modelPath"/>'s states under (no adapters, no
    /// vision encoder), one per KV type.</summary>
    public static IReadOnlySet<string> IdentityKeys(string modelPath)
    {
        using GgufFile file = GgufFile.Open(modelPath);
        SnapshotIdentity f16 = SnapshotIdentity.Of(file, [], Model.KvFormats.F16, content: true);
        return new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            f16.Key, (f16 with { KvFormat = Model.KvFormats.Q8Head.Id }).Key,
        };
    }

    /// <summary>The sequential read rate of the folder's volume in bytes per second (<paramref name="useCache"/>: the
    /// volume's cached calibration when there is one). Measures on the largest file of the cache, else on a 256 MiB
    /// scratch file written there and deleted, which counts as written today but is not held to the cap.</summary>
    public static double MeasureReadSpeed(string? directory, bool useCache = true)
    {
        string root = Resolve(directory);
        return DiskPrefixStore.Measure(root, useCache, mayWrite: bytes => new DiskWriteLedger(root, _ => { })
            .TryReserve(bytes, long.MaxValue, DateOnly.FromDateTime(DateTime.UtcNow), exempt: true, out _));
    }

    /// <summary>Whether the folder's volume is a hard disk (null: unknown); may write and delete a 64 MiB probe file
    /// there, once per volume, when Windows does not say (<see cref="VolumeProbe.IsHardDisk"/>).</summary>
    public static bool? IsHardDisk(string? directory) => VolumeProbe.IsHardDisk(Resolve(directory));

    /// <summary>The automatic budget for the folder: min(16 GiB, 10% of its volume's free space), 0 below 2 GiB.</summary>
    public static long AutoBudget(string? directory)
    {
        long b = DiskPrefixStore.AutoBudget(Resolve(directory));
        return b < (2L << 30) ? 0 : b;
    }

    /// <summary>Seconds to restore a prefix of <paramref name="bytes"/> from a volume that reads
    /// <paramref name="bytesPerSecond"/> (the read; the upload runs after it and adds 0.1 to 0.2 s).</summary>
    public static double RestoreSeconds(long bytes, double bytesPerSecond) =>
        bytes / Math.Max(1, bytesPerSecond) + 0.005 * Math.Max(1, bytes / (144L << 20));
}
