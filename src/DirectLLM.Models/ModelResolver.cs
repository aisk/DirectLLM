namespace DirectLLM.Models;

/// <summary>Turns what <c>-m</c> was given into a file: a path as it is, else a catalog id or a repository name
/// (<c>owner/repo[:QUANT]</c>, or its URL) found in the download folder. Local only: no network.</summary>
public static class ModelResolver
{
    /// <summary>The path to load, or an error naming what to pull. Text that is neither an existing file nor a known
    /// catalog id or repository comes back unchanged (the load then reports the missing file).</summary>
    public static (string Path, string? Error) Resolve(string text, Catalog catalog, ModelLibrary library)
    {
        if (File.Exists(text) || text.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ||
            Path.IsPathRooted(text) || text.Contains('\\'))
        {
            return (text, null);
        }
        ModelReference? reference = ModelReference.Parse(text);
        if (reference?.CatalogId is { } id)
        {
            if (catalog.Find(id) is not { } entry)
            {
                return (text, null);
            }
            DownloadRequest request = entry.Request(library);
            return Downloader.IsDownloaded(request)
                ? (request.LocalPaths[0], null)
                : (text, $"{id} is not downloaded: run `dllm pull {id}`");
        }
        if (reference?.Repo is { } repo)
        {
            string? file = reference.File is { } f ? Path.Combine(library.RepoDirectory(repo), Path.GetFileName(f)) : null;
            if (file is not null && File.Exists(file))
            {
                return (file, null);
            }
            if (file is null && library.Find(repo, reference.Quant) is { } found)
            {
                return (found, null);
            }
            return (text, $"no downloaded model matches {text} in {library.Root}: run `dllm pull {text}`");
        }
        return (text, null);
    }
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
