using DirectLLM.Gguf;

namespace DirectLLM.Models;

/// <summary>The models on this PC: the download folder, laid out as <c>&lt;folder&gt;\&lt;owner&gt;\&lt;repo&gt;\&lt;file&gt;</c>
/// so that two repositories' files of the same name do not collide and a repository name finds its files.
///
/// The default folder is <c>%USERPROFILE%\DirectLLM\models</c> (docs/research/gui-design.md 4.5): not under
/// AppData, whose new files a packaged app redirects into package storage and deletes on uninstall, and not under
/// Documents, which is often synchronised to OneDrive. The GUI and <c>dllm</c> share it.</summary>
public sealed class ModelLibrary(string? root = null)
{
    public static string DefaultRoot =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "DirectLLM", "models");

    public string Root { get; } = Path.GetFullPath(root ?? DefaultRoot);

    /// <summary>The folder of <paramref name="repo"/>'s files.</summary>
    public string RepoDirectory(string repo)
    {
        string[] parts = repo.Split('/');
        if (parts.Length != 2 || parts.Any(p => p.Length == 0 || p is "." or ".." ||
                                               p.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0))
        {
            throw new ArgumentException($"'{repo}' is not a repository name (owner/name)", nameof(repo));
        }
        return Path.Combine(Root, parts[0], parts[1]);
    }

    /// <summary>The download of <paramref name="files"/> of <paramref name="repo"/> at <paramref name="revision"/>
    /// into the repository's folder.</summary>
    public DownloadRequest Request(string repo, string revision, IReadOnlyList<DownloadFile> files) =>
        new(repo, revision, files, RepoDirectory(repo));

    /// <summary>The downloaded model files (the first shard of a split model) of <paramref name="repo"/>, or of every
    /// repository when null.</summary>
    public IReadOnlyList<string> Models(string? repo = null)
    {
        string dir = repo is null ? Root : RepoDirectory(repo);
        if (!Directory.Exists(dir))
        {
            return [];
        }
        return Directory.EnumerateFiles(dir, "*.gguf", repo is null ? SearchOption.AllDirectories : SearchOption.TopDirectoryOnly)
            .Where(p => GgufFile.ParseShardName(p) is not { } s || s.Index == 0)
            .Where(p => !RepoFiles.IsAddOn(p))
            .Order(StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    /// <summary>The downloaded model of <paramref name="repo"/> for <paramref name="quant"/> (null: the only one, else
    /// the <see cref="RepoFiles.DefaultQuant"/> one), or null when none matches.</summary>
    public string? Find(string repo, string? quant)
    {
        IReadOnlyList<string> models = Models(repo);
        if (quant is not null)
        {
            return models.FirstOrDefault(m => string.Equals(RepoFiles.QuantOf(GgufFile.ModelName(m)), quant,
                StringComparison.OrdinalIgnoreCase));
        }
        return models.Count == 1 ? models[0]
            : models.FirstOrDefault(m => string.Equals(RepoFiles.QuantOf(GgufFile.ModelName(m)), RepoFiles.DefaultQuant,
                StringComparison.OrdinalIgnoreCase));
    }
}
