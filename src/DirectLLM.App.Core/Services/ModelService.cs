using System.Globalization;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.App.Services;

/// <summary>A GGUF on this PC that the library lists.</summary>
public sealed record LibraryModel(string Path, long Size, string? Detail)
{
    public string Name => Gguf.GgufFile.ModelName(Path);
}

/// <summary>What the landing screen shows: this PC in one line, the two picks, the starter model, the models on this
/// PC.</summary>
public sealed record LandingData
{
    /// <summary>"This PC: AMD Radeon RX 6800, 16.0 GB VRAM | 31.9 GB RAM | D:\models: 120 GB free".</summary>
    public required string SurveyLine { get; init; }

    /// <summary>The cost model is calibrated on this PC (else every speed is a rough estimate).</summary>
    public required bool Calibrated { get; init; }

    public required Recommendation Recommendation { get; init; }

    /// <summary>Catalog entry id to its file, for the entries on this PC.</summary>
    public IReadOnlyDictionary<string, string> Installed { get; init; } = new Dictionary<string, string>();

    public CatalogEntry? Starter { get; init; }

    /// <summary>The models on this PC: downloaded into the library folder, or found there.</summary>
    public IReadOnlyList<LibraryModel> Library { get; init; } = [];
}

/// <summary>The model catalog, the survey and the downloader, as the landing screen uses them (tests fake it).</summary>
public interface IModelService
{
    /// <summary>The download folder.</summary>
    string Folder { get; }

    /// <summary>Surveys this PC, plans the catalog on it and lists the library. Slow (seconds): runs off the UI
    /// thread.</summary>
    Task<LandingData> SurveyAsync(CancellationToken ct = default);

    DownloadRequest Request(CatalogEntry entry);

    /// <summary>Bytes still to download (less than the total when a <c>.part</c> file is there).</summary>
    long RemainingBytes(DownloadRequest request);

    /// <summary>Downloads (or resumes) <paramref name="request"/>; returns the local paths. Cancelling keeps the
    /// <c>.part</c> file.</summary>
    Task<IReadOnlyList<string>> DownloadAsync(DownloadRequest request, IProgress<DownloadProgress> progress, CancellationToken ct);

    /// <summary>Deletes the <c>.part</c> files of a cancelled download.</summary>
    void DeletePartial(DownloadRequest request);
}

/// <summary>The real <see cref="IModelService"/>: the catalog (the override file or the embedded one), the library
/// folder and Hugging Face (the endpoint from the settings, else <c>HF_ENDPOINT</c>; the token from
/// <c>HF_TOKEN</c>).</summary>
public sealed class ModelService(ModelLibrary library, Func<string?> endpoint) : IModelService
{
    private Catalog? _catalog;

    public string Folder => library.Root;

    private Catalog Catalog => _catalog ??= Catalog.Load();

    public Task<LandingData> SurveyAsync(CancellationToken ct = default) => Task.Run(() =>
    {
        Catalog catalog = Catalog;
        MachineSurvey survey = MachineSurvey.Probe(library.Root);
        ct.ThrowIfCancellationRequested();
        IReadOnlyList<LocalModel> local = Directory.Exists(library.Root) ? LocalModels.Scan([library.Root], catalog.Entries) : [];
        var installed = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (CatalogEntry e in catalog.Entries)
        {
            DownloadRequest request = e.Request(library);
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
        Recommendation rec = Recommender.Recommend(catalog.Entries, survey, e => installed.ContainsKey(e.Id),
            untracked: local.Where(m => m.Entry is null && LocalModels.Supported(m)).ToArray());
        HardwareInfo hw = survey.Hardware;
        static string G(double b) => string.Create(CultureInfo.InvariantCulture, $"{b / (1L << 30):F1} GB");
        string gpu = hw.GpuAvailable ? $"{hw.Adapter}, {G(hw.DedicatedVram)} VRAM" : "no GPU";
        return new LandingData
        {
            SurveyLine = $"{gpu}  ·  {G(hw.RamTotal)} RAM  ·  {G(survey.FreeDisk)} free in {survey.Folder}",
            Calibrated = survey.Calibrated,
            Recommendation = rec,
            Installed = installed,
            Starter = catalog.Starter,
            Library = local.Where(LocalModels.Supported).Select(m => new LibraryModel(m.Path, m.Size,
                m.Entry is { } e ? $"{e.Name} {e.Quant}" : m.Arch)).ToArray(),
        };
    }, ct);

    public DownloadRequest Request(CatalogEntry entry) => entry.Request(library);

    public long RemainingBytes(DownloadRequest request) => Downloader.RemainingBytes(request);

    public async Task<IReadOnlyList<string>> DownloadAsync(DownloadRequest request, IProgress<DownloadProgress> progress, CancellationToken ct)
    {
        using var client = new HuggingFaceClient(endpoint() ?? HuggingFaceClient.ResolveEndpoint(),
            Environment.GetEnvironmentVariable(HuggingFaceClient.TokenVariable));
        var downloader = new Downloader(client);
        return await downloader.DownloadAsync(request, progress, ct).ConfigureAwait(false);
    }

    public void DeletePartial(DownloadRequest request) => Downloader.DeletePartial(request);
}
