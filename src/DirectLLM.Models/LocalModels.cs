using System.Security.Cryptography;
using DirectLLM.Gguf;
using DirectLLM.Runtime;

namespace DirectLLM.Models;

/// <summary>How a local file was found to be a catalog entry.</summary>
public enum LocalMatch
{
    /// <summary>Every file of the entry, with the catalog's name and size (a download, or a copy of one).</summary>
    NameAndSize,

    /// <summary>A file of the entry's size under another name, with the catalog's SHA-256.</summary>
    Sha256,

    /// <summary>The entry's shards merged into one file (<c>gguf-split --merge</c>): the entry's model name and
    /// exactly its tensors (names, types and shapes).</summary>
    MergedShards,
}

/// <summary>A GGUF model on this PC: its first file, total size and architecture, and the catalog entry it is (null:
/// untracked).</summary>
public sealed record LocalModel
{
    public required string Path { get; init; }
    public required long Size { get; init; }
    public string? Arch { get; init; }
    public CatalogEntry? Entry { get; init; }
    public LocalMatch? Match { get; init; }

    /// <summary>For an untracked model: the catalog entry with the same model name, whose bytes differ (another
    /// conversion or quantization mix under the same name).</summary>
    public CatalogEntry? NameTwin { get; init; }

    /// <summary>The model's name from its file name (without the shard suffix).</summary>
    public string Name => GgufFile.ModelName(Path);
}

/// <summary>Finds the models already on this PC: GGUF files in the folders of <see cref="ModelLocations"/>, matched
/// against the catalog by file name and size, by SHA-256 when the file is small enough to hash quickly, or by tensors
/// for a merged split model. Reads headers only.</summary>
public static class LocalModels
{
    /// <summary>Files up to this size are hashed when their size matches an entry but their name does not.</summary>
    public const long Sha256Limit = 2L << 30;

    /// <summary>How deep a folder is searched (the download folder's layout is <c>owner\repo\file</c>).</summary>
    public const int MaxDepth = 3;

    /// <summary>The first file of every model under <paramref name="folders"/>, <see cref="MaxDepth"/> levels deep:
    /// missing folders are skipped, a file found twice counts once, a split model by its first shard, and no mmproj
    /// or imatrix files.</summary>
    public static IEnumerable<string> Files(IEnumerable<string> folders)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var options = new EnumerationOptions
        {
            RecurseSubdirectories = true, MaxRecursionDepth = MaxDepth, IgnoreInaccessible = true,
            MatchCasing = MatchCasing.CaseInsensitive,
        };
        foreach (string folder in folders)
        {
            if (!Directory.Exists(folder))
            {
                continue;
            }
            foreach (string path in Directory.EnumerateFiles(folder, "*.gguf", options).Order(StringComparer.OrdinalIgnoreCase))
            {
                if (GgufFile.ParseShardName(path) is not { Index: > 0 } && !RepoFiles.IsAddOn(path) &&
                    seen.Add(Path.GetFullPath(path)))
                {
                    yield return path;
                }
            }
        }
    }

    /// <summary>Every model under <paramref name="folders"/> (<see cref="Files"/>), each matched against
    /// <paramref name="catalog"/>.</summary>
    public static IReadOnlyList<LocalModel> Scan(IEnumerable<string> folders, IReadOnlyList<CatalogEntry> catalog) =>
        Files(folders).Select(p => Inspect(p, catalog)).OfType<LocalModel>().ToArray();

    /// <summary>The entry of <paramref name="catalog"/> whose files the model whose first file is
    /// <paramref name="path"/> has, by file name and size (every shard); null when none, or a file is missing.</summary>
    public static CatalogEntry? MatchByName(string path, IEnumerable<CatalogEntry> catalog)
    {
        try
        {
            string[] files = FilesOf(path);
            if (files.Length == 0 || !files.All(File.Exists))
            {
                return null;
            }
            long[] sizes = files.Select(f => new FileInfo(f).Length).ToArray();
            return catalog.FirstOrDefault(e => MatchesByName(e, files, sizes));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return null;
        }
    }

    /// <summary>The model whose first file is <paramref name="path"/>, matched against <paramref name="catalog"/>;
    /// null when it is not a readable model (a missing shard, a damaged header).</summary>
    public static LocalModel? Inspect(string path, IReadOnlyList<CatalogEntry> catalog)
    {
        string[] files = FilesOf(path);
        if (files.Length == 0)
        {
            return null;
        }
        long[] sizes = files.Select(f => new FileInfo(f).Length).ToArray();
        var model = new LocalModel { Path = path, Size = sizes.Sum() };
        foreach (CatalogEntry e in catalog)
        {
            if (MatchesByName(e, files, sizes))
            {
                return model with { Arch = e.Arch, Entry = e, Match = LocalMatch.NameAndSize };
            }
        }
        if (files.Length == 1 && sizes[0] <= Sha256Limit &&
            catalog.Where(e => e.Files.Count == 1 && e.Files[0].Size == sizes[0]).ToArray() is { Length: > 0 } sameSize)
        {
            string hash = Sha256(path);
            if (sameSize.FirstOrDefault(e => string.Equals(e.Files[0].Sha256, hash, StringComparison.OrdinalIgnoreCase)) is { } e)
            {
                return model with { Arch = e.Arch, Entry = e, Match = LocalMatch.Sha256 };
            }
        }
        string? arch;
        IReadOnlyList<GgufTensor> tensors;
        try
        {
            using GgufFile file = GgufFile.Open(path);
            arch = file.GetStringOrDefault("general.architecture");
            tensors = file.Tensors;
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException
                                      or ArgumentException or KeyNotFoundException)
        {
            return null;
        }
        model = model with { Arch = arch };
        foreach (CatalogEntry e in catalog.Where(e => e.Arch == arch))
        {
            if (files.Length == 1 && e.Files.Count > 1 &&
                string.Equals(GgufFile.ModelName(path), GgufFile.ModelName(e.Files[0].Path), StringComparison.OrdinalIgnoreCase) &&
                SameTensors(e, tensors))
            {
                return model with { Entry = e, Match = LocalMatch.MergedShards };
            }
        }
        return model with
        {
            NameTwin = catalog.FirstOrDefault(e => string.Equals(GgufFile.ModelName(e.Files[0].Path), model.Name,
                StringComparison.OrdinalIgnoreCase)),
        };
    }

    /// <summary>The files of the model whose first file is <paramref name="path"/>: every shard of a split model
    /// (empty when one is missing), else the file itself.</summary>
    private static string[] FilesOf(string path)
    {
        if (GgufFile.ParseShardName(path) is not { } shard)
        {
            return [path];
        }
        string[] files = Enumerable.Range(0, shard.Count).Select(i => GgufFile.ShardPath(path, i, shard.Count)!).ToArray();
        return files.All(File.Exists) ? files : [];
    }

    private static bool MatchesByName(CatalogEntry e, string[] files, long[] sizes)
    {
        if (e.Files.Count != files.Length)
        {
            return false;
        }
        for (int i = 0; i < files.Length; i++)
        {
            if (!string.Equals(Path.GetFileName(files[i]), e.Files[i].Path, StringComparison.OrdinalIgnoreCase) ||
                sizes[i] != e.Files[i].Size)
            {
                return false;
            }
        }
        return true;
    }

    private static bool SameTensors(CatalogEntry e, IReadOnlyList<GgufTensor> tensors)
    {
        using GgufFile header = e.OpenHeader();
        if (header.Tensors.Count != tensors.Count)
        {
            return false;
        }
        foreach (GgufTensor t in tensors)
        {
            if (header.FindTensor(t.Name) is not { } c || c.Type != t.Type || !c.Dims.AsSpan().SequenceEqual(t.Dims))
            {
                return false;
            }
        }
        return true;
    }

    private static string Sha256(string path)
    {
        using FileStream s = new(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20, FileOptions.SequentialScan);
        return Convert.ToHexStringLower(SHA256.HashData(s));
    }

    /// <summary>Whether this build runs <paramref name="model"/>'s architecture.</summary>
    public static bool Supported(LocalModel model) =>
        model.Arch is not null && ModelArchitectures.SupportedNames.Contains(model.Arch);
}
