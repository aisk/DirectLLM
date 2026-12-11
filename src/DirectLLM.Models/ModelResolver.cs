using DirectLLM.Gguf;

namespace DirectLLM.Models;

/// <summary>Turns what <c>-m</c> was given into a file, in <see cref="ModelLocations"/>. Local only: no network.
/// <list type="number">
/// <item>An existing file, or a path (rooted, or with a directory): as it is.</item>
/// <item>A file name (<c>Qwen3-0.6B-Q8_0.gguf</c>): that file in any folder.</item>
/// <item>A catalog id: its download in the download folder, else its files (name and size) in any folder.</item>
/// <item>A repository (<c>owner/repo[:QUANT]</c>, or its URL): its download in the download folder, else in another
/// folder laid out the same way (an earlier download folder).</item>
/// <item>A model name (<c>Qwen3-0.6B-Q8_0</c>): the GGUF of that name in any folder.</item>
/// </list></summary>
public static class ModelResolver
{
    /// <summary>The path to load, or an error naming what to pull. Text that names nothing comes back unchanged
    /// (the load then reports the missing file).</summary>
    public static (string Path, string? Error) Resolve(string text, Catalog catalog, ModelLocations locations)
    {
        if (File.Exists(text) || Path.IsPathRooted(text) || text.Contains('\\') ||
            (text.Contains('/') && text.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)))
        {
            return (text, null);
        }
        if (text.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            return (FindFile(locations, p => string.Equals(Path.GetFileName(p), text, StringComparison.OrdinalIgnoreCase)) ?? text, null);
        }
        ModelReference? reference = ModelReference.Parse(text);
        if (reference?.CatalogId is { } id)
        {
            if (catalog.Find(id) is not { } entry)
            {
                return (FindFile(locations, p => string.Equals(GgufFile.ModelName(p), text, StringComparison.OrdinalIgnoreCase)) ?? text, null);
            }
            DownloadRequest request = entry.Request(locations.Library);
            if (Downloader.IsDownloaded(request))
            {
                return (request.LocalPaths[0], null);
            }
            string first = Path.GetFileName(entry.Files[0].Path);
            return FindFile(locations, p => string.Equals(Path.GetFileName(p), first, StringComparison.OrdinalIgnoreCase) &&
                                            LocalModels.MatchByName(p, [entry]) is not null) is { } found
                ? (found, null)
                : (text, $"{id} is not downloaded: run `dllm pull {id}`");
        }
        if (reference?.Repo is { } repo)
        {
            foreach (string folder in locations.All)
            {
                var library = new ModelLibrary(folder);
                string? file = reference.File is { } f ? Path.Combine(library.RepoDirectory(repo), Path.GetFileName(f)) : null;
                if (file is not null && File.Exists(file))
                {
                    return (file, null);
                }
                if (file is null && library.Find(repo, reference.Quant) is { } found)
                {
                    return (found, null);
                }
            }
            return (text, $"no downloaded model matches {text} in {locations.Root}: run `dllm pull {text}`");
        }
        return (text, null);
    }

    /// <summary>The first model file in <paramref name="locations"/> that <paramref name="match"/> accepts.</summary>
    private static string? FindFile(ModelLocations locations, Func<string, bool> match) =>
        LocalModels.Files(locations.All).FirstOrDefault(match);
}

/// <summary>Checks catalog entries against the live Hub: every file (and the vision encoder) exists at the pinned
/// commit with the catalog's size and SHA-256.</summary>
public static class CatalogVerifier
{
    /// <summary>One line per problem; empty when every entry matches.</summary>
    public static async Task<IReadOnlyList<string>> VerifyAsync(HuggingFaceClient client, IEnumerable<CatalogEntry> entries,
        CancellationToken ct = default)
    {
        var problems = new List<string>();
        foreach (IGrouping<(string Repo, string Revision), CatalogEntry> g in entries.GroupBy(e => (e.Repo, e.Revision)))
        {
            Dictionary<string, HfFile> files;
            try
            {
                files = (await client.ListFilesAsync(g.Key.Repo, g.Key.Revision, ct).ConfigureAwait(false))
                    .ToDictionary(f => f.Path, StringComparer.Ordinal);
            }
            catch (HuggingFaceException e)
            {
                problems.Add($"{g.Key.Repo}@{g.Key.Revision}: {e.Message}");
                continue;
            }
            foreach (CatalogEntry e in g)
            {
                IEnumerable<(string Path, long Size, string Sha256)> wanted = e.Files.Select(f => (f.Path, f.Size, f.Sha256));
                if (e.Mmproj is { } m)
                {
                    wanted = wanted.Append((m.Path, m.Size, m.Sha256));
                }
                foreach ((string Path, long Size, string Sha256) f in wanted)
                {
                    if (!files.TryGetValue(f.Path, out HfFile? live))
                    {
                        problems.Add($"{e.Id}: {f.Path} is not in {e.Repo}@{e.Revision}");
                    }
                    else if (live.Size != f.Size || !string.Equals(live.Sha256, f.Sha256, StringComparison.OrdinalIgnoreCase))
                    {
                        problems.Add($"{e.Id}: {f.Path} is {live.Size} bytes, SHA-256 {live.Sha256}; the catalog says {f.Size}, {f.Sha256}");
                    }
                }
            }
        }
        return problems;
    }
}
