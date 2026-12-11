using System.Text.Json;
using System.Text.Json.Serialization;

namespace DirectLLM.Models;

/// <summary>Where models live on this PC, the one answer <c>dllm</c> (pull, list, recommend, <c>-m</c>) and the app
/// (downloads, the library) share:
/// <list type="bullet">
/// <item>the download folder (<see cref="Root"/>), where downloads go as <c>&lt;root&gt;\&lt;owner&gt;\&lt;repo&gt;\&lt;file&gt;</c>
/// (<see cref="ModelLibrary"/>): <c>--models-dir</c>, else the shared file's <c>downloadFolder</c>, else
/// <see cref="DefaultRoot"/>;</item>
/// <item>more folders with models the user already has (<see cref="Folders"/>), searched three levels deep in any
/// layout: the shared file's <c>folders</c> and <see cref="PathVariable"/>.</item>
/// </list>
/// The shared file is <see cref="DefaultConfigFile"/> (<see cref="ModelFoldersFile"/>): the app's Settings and
/// <c>dllm folders</c> edit it. Everything sits under <c>%USERPROFILE%\DirectLLM</c>, not under AppData, whose new
/// files a packaged app redirects into its package storage (so the CLI would not see them) and deletes on uninstall,
/// and not under Documents, which is often synchronised to OneDrive (docs/research/gui-design.md 4.5).</summary>
public sealed class ModelLocations
{
    /// <summary>More folders that hold models, separated by ';' (like PATH).</summary>
    public const string PathVariable = "DLLM_MODEL_PATH";

    /// <summary><c>%USERPROFILE%\DirectLLM</c>.</summary>
    public static string Home => Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "DirectLLM");

    /// <summary><c>%USERPROFILE%\DirectLLM\models</c>.</summary>
    public static string DefaultRoot => Path.Combine(Home, "models");

    /// <summary><c>%USERPROFILE%\DirectLLM\models.json</c>.</summary>
    public static string DefaultConfigFile => Path.Combine(Home, "models.json");

    public ModelLocations(string? root = null, IEnumerable<string>? folders = null)
    {
        Root = Path.GetFullPath(string.IsNullOrWhiteSpace(root) ? DefaultRoot : root);
        Library = new ModelLibrary(Root);
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { Key(Root) };
        Folders = (folders ?? []).Where(f => !string.IsNullOrWhiteSpace(f))
            .Select(f => Path.GetFullPath(f.Trim()))
            .Where(f => seen.Add(Key(f)))
            .ToArray();
    }

    /// <summary>The download folder.</summary>
    public string Root { get; }

    /// <summary>The download folder's layout.</summary>
    public ModelLibrary Library { get; }

    /// <summary>The other folders, without the download folder and without duplicates.</summary>
    public IReadOnlyList<string> Folders { get; }

    /// <summary>The download folder, then the other folders.</summary>
    public IReadOnlyList<string> All => [Root, .. Folders];

    /// <summary>The locations of the shared file (<paramref name="configFile"/>, default <see cref="DefaultConfigFile"/>)
    /// with <paramref name="root"/> (<c>--models-dir</c>) over its download folder, and <paramref name="folders"/>,
    /// <see cref="PathVariable"/> (when <paramref name="environment"/>) and its folders.</summary>
    public static ModelLocations Load(string? root = null, IEnumerable<string>? folders = null, string? configFile = null,
        bool environment = true)
    {
        ModelFoldersFile file = ModelFoldersFile.Read(configFile ?? DefaultConfigFile) ?? new ModelFoldersFile();
        return new ModelLocations(root ?? file.DownloadFolder,
            [.. folders ?? [], .. environment ? FoldersFromEnvironment() : [], .. file.Folders]);
    }

    /// <summary>The folders of <see cref="PathVariable"/>.</summary>
    public static IReadOnlyList<string> FoldersFromEnvironment() =>
        (Environment.GetEnvironmentVariable(PathVariable) ?? "")
        .Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    /// <summary>Every model in <see cref="All"/>, matched against <paramref name="catalog"/>.</summary>
    public IReadOnlyList<LocalModel> Scan(Catalog catalog) => LocalModels.Scan(All, catalog.Entries);

    /// <summary>The catalog entries on this PC, id to the first file: downloaded into the download folder, else
    /// found by <paramref name="local"/> (a scan of <see cref="All"/>).</summary>
    public IReadOnlyDictionary<string, string> Installed(Catalog catalog, IReadOnlyList<LocalModel> local)
    {
        var installed = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (CatalogEntry e in catalog.Entries)
        {
            DownloadRequest request = e.Request(Library);
            if (Downloader.IsDownloaded(request))
            {
                installed[e.Id] = request.LocalPaths[0];
            }
        }
        foreach (LocalModel m in local)
        {
            if (m.Entry is { } e)
            {
                installed.TryAdd(e.Id, m.Path);
            }
        }
        return installed;
    }

    private static string Key(string folder) => folder.TrimEnd('\\', '/');
}

/// <summary>The shared file of <see cref="ModelLocations"/> (<c>models.json</c>): the download folder (null: the
/// default) and the other folders. A file that is missing or cannot be read counts as empty.</summary>
public sealed record ModelFoldersFile
{
    [JsonPropertyName("downloadFolder")] public string? DownloadFolder { get; init; }

    [JsonPropertyName("folders")] public IReadOnlyList<string> Folders { get; init; } = [];

    private static readonly JsonSerializerOptions Json = new() { WriteIndented = true };

    /// <summary>The file at <paramref name="path"/>, or null when it is missing or cannot be read.</summary>
    public static ModelFoldersFile? Read(string path)
    {
        try
        {
            if (File.Exists(path) && JsonSerializer.Deserialize<ModelFoldersFile>(File.ReadAllText(path), Json) is { } f)
            {
                return f with { Folders = f.Folders ?? [] };
            }
        }
        catch (Exception e) when (e is JsonException or IOException or UnauthorizedAccessException)
        {
        }
        return null;
    }

    /// <summary>Writes the file whole (to a temporary file, then a rename over the old one).</summary>
    public void Write(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        string temp = path + ".tmp";
        File.WriteAllText(temp, JsonSerializer.Serialize(this, Json));
        File.Move(temp, path, overwrite: true);
    }

    /// <summary>This file with <paramref name="folder"/> added (once, ignoring case).</summary>
    public ModelFoldersFile WithFolder(string folder) =>
        Folders.Contains(folder, StringComparer.OrdinalIgnoreCase) ? this : this with { Folders = [.. Folders, folder] };

    /// <summary>This file without <paramref name="folder"/>.</summary>
    public ModelFoldersFile WithoutFolder(string folder) =>
        this with { Folders = Folders.Where(f => !string.Equals(f, folder, StringComparison.OrdinalIgnoreCase)).ToArray() };

    public bool Equals(ModelFoldersFile? other) =>
        other is not null && DownloadFolder == other.DownloadFolder && Folders.SequenceEqual(other.Folders);

    public override int GetHashCode() => HashCode.Combine(DownloadFolder, Folders.Count);
}
