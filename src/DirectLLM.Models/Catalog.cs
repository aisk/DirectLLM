using System.Text.Json;
using System.Text.Json.Serialization;
using DirectLLM.Gguf;
using DirectLLM.Runtime;

namespace DirectLLM.Models;

/// <summary>One file of a catalog entry, as the Hub reported it at the pinned commit.</summary>
public sealed record CatalogFile
{
    [JsonPropertyName("path")] public required string Path { get; init; }
    [JsonPropertyName("size")] public required long Size { get; init; }
    [JsonPropertyName("sha256")] public required string Sha256 { get; init; }

    /// <summary>The file's reduced GGUF header, gzip-compressed, base64 (<see cref="GgufHeader"/>).</summary>
    [JsonPropertyName("header")] public required string Header { get; init; }
}

/// <summary>An optional file next to a catalog entry's model, from the same repository and commit: the vision encoder
/// (<c>mmproj</c>) of a model that takes images. The engine finds it beside the model.</summary>
public sealed record CatalogCompanion
{
    [JsonPropertyName("path")] public required string Path { get; init; }
    [JsonPropertyName("size")] public required long Size { get; init; }
    [JsonPropertyName("sha256")] public required string Sha256 { get; init; }

    public DownloadFile ToDownload() => new(Path, Size, Sha256);
}

/// <summary>One model and quantization the catalog offers.</summary>
public sealed record CatalogEntry
{
    [JsonPropertyName("id")] public required string Id { get; init; }
    [JsonPropertyName("name")] public required string Name { get; init; }
    [JsonPropertyName("arch")] public required string Arch { get; init; }
    [JsonPropertyName("quant")] public required string Quant { get; init; }

    /// <summary>Quality order set by hand: larger is more capable (larger and newer models first; within a model the
    /// default quant before larger ones). The recommender picks by rank; the solver supplies speed.</summary>
    [JsonPropertyName("rank")] public required int Rank { get; init; }

    /// <summary>The small model offered on its own line (and as the recommendation when nothing else runs).</summary>
    [JsonPropertyName("starter")] public bool Starter { get; init; }

    [JsonPropertyName("license")] public string? License { get; init; }
    [JsonPropertyName("repo")] public required string Repo { get; init; }

    /// <summary>The pinned commit; downloads use it, so a later push to the repository cannot change the bytes.</summary>
    [JsonPropertyName("revision")] public required string Revision { get; init; }

    /// <summary>The model's files; several for a split GGUF, in shard order.</summary>
    [JsonPropertyName("files")] public required IReadOnlyList<CatalogFile> Files { get; init; }

    [JsonPropertyName("minAppVersion")] public string? MinAppVersion { get; init; }

    /// <summary>The model's vision encoder (an mmproj GGUF in the same repository), or null for a text-only model.
    /// <c>dllm pull</c> fetches it with the model unless told not to.</summary>
    [JsonPropertyName("mmproj")] public CatalogCompanion? Mmproj { get; init; }

    [JsonIgnore] public long Size => Files.Sum(f => f.Size);

    /// <summary>The download of this entry into <paramref name="library"/>: the model's files, then its
    /// <see cref="Mmproj"/> when <paramref name="withMmproj"/> (the model stays <see cref="DownloadRequest.LocalPaths"/>[0]).</summary>
    public DownloadRequest Request(ModelLibrary library, bool withMmproj = false) =>
        library.Request(Repo, Revision, Files.Select(f => new DownloadFile(f.Path, f.Size, f.Sha256))
            .Concat(withMmproj && Mmproj is { } m ? [m.ToDownload()] : []).ToArray());

    /// <summary>The header-only model of this entry (for <see cref="Engine.Plan(GgufFile, HardwareInfo, EngineOptions?)"/>);
    /// the caller disposes it.</summary>
    public GgufFile OpenHeader() => GgufHeader.Open(GgufFile.ModelName(Files[0].Path),
        Files.Select(f => Convert.FromBase64String(f.Header)).ToArray(), Files.Select(f => f.Size).ToArray());
}

/// <summary>The catalog file: <c>catalog.json</c>, embedded in this library.</summary>
public sealed record CatalogDocument
{
    [JsonPropertyName("schema")] public int Schema { get; init; }
    [JsonPropertyName("updated")] public string? Updated { get; init; }
    [JsonPropertyName("entries")] public IReadOnlyList<CatalogEntry> Entries { get; init; } = [];
}

/// <summary>The models DirectLLM offers to download (docs/research/gui-design.md 4.4). The embedded
/// <c>catalog.json</c> is used unless an override file exists and is valid (<c>%LOCALAPPDATA%\DirectLLM\catalog.json</c>,
/// for manual updates and tests). Entries whose architecture this build does not run, or whose
/// <c>minAppVersion</c> is newer than it, are left out, so the file can be updated ahead of the app.</summary>
public sealed class Catalog
{
    public const int Schema = 1;

    private Catalog(IReadOnlyList<CatalogEntry> entries, string source, string? updated)
    {
        Entries = entries;
        Source = source;
        Updated = updated;
    }

    /// <summary>The usable entries, best rank first.</summary>
    public IReadOnlyList<CatalogEntry> Entries { get; }

    /// <summary>Where the catalog came from ("embedded" or the override path).</summary>
    public string Source { get; }

    public string? Updated { get; }

    public static string OverridePath =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "DirectLLM", "catalog.json");

    /// <summary>The override file when it exists and parses, else the embedded catalog.</summary>
    public static Catalog Load(string? overridePath = null, Action<string>? log = null)
    {
        overridePath ??= OverridePath;
        if (File.Exists(overridePath))
        {
            try
            {
                return Parse(File.ReadAllText(overridePath), overridePath);
            }
            catch (Exception e) when (e is JsonException or InvalidDataException or IOException)
            {
                log?.Invoke($"warning: ignoring the catalog override {overridePath} ({e.Message})");
            }
        }
        return Embedded();
    }

    public static Catalog Embedded()
    {
        using Stream s = typeof(Catalog).Assembly.GetManifestResourceStream("DirectLLM.Models.catalog.json")
            ?? throw new InvalidOperationException("the embedded catalog is missing");
        using var reader = new StreamReader(s);
        return Parse(reader.ReadToEnd(), "embedded");
    }

    /// <summary>Parses and validates a catalog. Throws <see cref="InvalidDataException"/> for a wrong schema or an
    /// invalid entry (duplicate id, no files, a bad hash or size, a revision that is not a commit).</summary>
    public static Catalog Parse(string json, string source = "catalog")
    {
        CatalogDocument doc = JsonSerializer.Deserialize(json, CatalogJson.Default.CatalogDocument)
                              ?? throw new InvalidDataException($"{source}: empty catalog");
        if (doc.Schema != Schema)
        {
            throw new InvalidDataException($"{source}: schema {doc.Schema}, this build reads {Schema}");
        }
        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var usable = new List<CatalogEntry>();
        foreach (CatalogEntry e in doc.Entries)
        {
            Validate(e, source);
            if (!ids.Add(e.Id))
            {
                throw new InvalidDataException($"{source}: duplicate id {e.Id}");
            }
            if (ModelArchitectures.SupportedNames.Contains(e.Arch) && !NewerThanApp(e.MinAppVersion))
            {
                usable.Add(e);
            }
        }
        return new Catalog(usable.OrderByDescending(e => e.Rank).ThenBy(e => e.Id, StringComparer.Ordinal).ToArray(),
            source, doc.Updated);
    }

    private static void Validate(CatalogEntry e, string source)
    {
        string where = $"{source}: entry {e.Id}";
        if (string.IsNullOrWhiteSpace(e.Id) || e.Id.Contains('/') || e.Id.Contains(':'))
        {
            throw new InvalidDataException($"{where}: an id has no '/' or ':'");
        }
        if (e.Repo.Split('/') is not [{ Length: > 0 }, { Length: > 0 }])
        {
            throw new InvalidDataException($"{where}: repo '{e.Repo}' is not owner/name");
        }
        if (e.Revision.Length != 40 || !e.Revision.All(Uri.IsHexDigit))
        {
            throw new InvalidDataException($"{where}: revision must be a 40-digit commit");
        }
        if (e.Files.Count == 0)
        {
            throw new InvalidDataException($"{where}: no files");
        }
        foreach (CatalogFile f in e.Files)
        {
            if (f.Size <= 0 || f.Sha256.Length != 64 || !f.Sha256.All(Uri.IsHexDigit) || f.Header.Length == 0 ||
                !f.Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException($"{where}: file {f.Path} needs a .gguf path, a size, a SHA-256 and a header");
            }
        }
        if (e.Mmproj is { } m && (m.Size <= 0 || m.Sha256.Length != 64 || !m.Sha256.All(Uri.IsHexDigit) ||
                                  !m.Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ||
                                  !m.Path.Contains("mmproj", StringComparison.OrdinalIgnoreCase)))
        {
            throw new InvalidDataException($"{where}: mmproj {m.Path} needs an mmproj*.gguf path, a size and a SHA-256");
        }
        if (e.Files.Count > 1)
        {
            for (int i = 0; i < e.Files.Count; i++)
            {
                if (GgufFile.ParseShardName(e.Files[i].Path) is not { } s || s.Index != i || s.Count != e.Files.Count)
                {
                    throw new InvalidDataException($"{where}: file {i + 1} is not shard {i + 1} of {e.Files.Count}");
                }
            }
        }
    }

    private static bool NewerThanApp(string? minAppVersion) =>
        minAppVersion is not null && Version.TryParse(minAppVersion, out Version? min) &&
        Version.TryParse(HuggingFaceClient.Version, out Version? app) && min > app;

    /// <summary>The entry with <paramref name="id"/> (case-insensitive), or null.</summary>
    public CatalogEntry? Find(string id) => Entries.FirstOrDefault(e => e.Id.Equals(id, StringComparison.OrdinalIgnoreCase));

    /// <summary>The entry for <paramref name="repo"/> and <paramref name="quant"/> (null: its default quant or its
    /// only entry), or null.</summary>
    public CatalogEntry? Find(string repo, string? quant)
    {
        CatalogEntry[] inRepo = Entries.Where(e => e.Repo.Equals(repo, StringComparison.OrdinalIgnoreCase)).ToArray();
        return quant is not null
            ? inRepo.FirstOrDefault(e => e.Quant.Equals(quant, StringComparison.OrdinalIgnoreCase))
            : inRepo.Length == 1 ? inRepo[0]
            : inRepo.FirstOrDefault(e => e.Quant.Equals(RepoFiles.DefaultQuant, StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>The starter model (the first entry marked <c>starter</c>), or null.</summary>
    public CatalogEntry? Starter => Entries.Where(e => e.Starter).MinBy(e => e.Size);

    /// <summary>Serializes a catalog document (the dev command writes the file with it).</summary>
    public static string Serialize(CatalogDocument doc) => JsonSerializer.Serialize(doc, CatalogJson.Default.CatalogDocument);
}

[JsonSerializable(typeof(CatalogDocument))]
[JsonSourceGenerationOptions(WriteIndented = true, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
internal sealed partial class CatalogJson : JsonSerializerContext;
