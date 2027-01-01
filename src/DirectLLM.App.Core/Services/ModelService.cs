using DirectLLM.App.Localization;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.App.Services;

/// <summary>A GGUF on this PC that the library lists; <paramref name="Entry"/> is the catalog entry it is, or null.</summary>
public sealed record LibraryModel(string Path, long Size, string? Arch, CatalogEntry? Entry = null);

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

    /// <summary>The models on this PC: in the download folder and the model folders.</summary>
    public IReadOnlyList<LibraryModel> Library { get; init; } = [];

    /// <summary>The folders scanned: the download folder, then the model folders.</summary>
    public IReadOnlyList<string> Folders { get; init; } = [];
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

    /// <summary>The download of the mmproj the catalog pins for the model at <paramref name="modelPath"/> (a catalog
    /// file of that name and size), into the model's folder, where the engine finds it; null when the catalog has
    /// none for it.</summary>
    DownloadRequest? MmprojRequest(string modelPath);

    /// <summary>Add from Hugging Face, step 1: resolves <paramref name="revision"/> (null: <c>main</c>) of
    /// <paramref name="repo"/> to a commit and lists its GGUF models (single files and complete shard sets).</summary>
    Task<HubListing> ListRepositoryAsync(string repo, string? revision, CancellationToken ct = default);

    /// <summary>Add from Hugging Face, step 2: reads the header of <paramref name="choice"/> (a few MiB), checks
    /// that this build runs its architecture and plans it on this PC. A file the catalog lists gets the catalog's
    /// pinned download (with its mmproj).</summary>
    Task<HubCheck> CheckAsync(HubListing listing, GgufChoice choice, CancellationToken ct = default);
}

/// <summary>A repository's GGUF models at one commit.</summary>
public sealed record HubListing(string Repo, string Commit, string? License, IReadOnlyList<GgufChoice> Choices);

/// <summary>What the header of a repository's file says about it on this PC.</summary>
public sealed record HubCheck
{
    public required GgufChoice Choice { get; init; }

    /// <summary><c>general.architecture</c>.</summary>
    public required string Architecture { get; init; }

    /// <summary>Why this build cannot run it, or null.</summary>
    public string? Unsupported { get; init; }

    /// <summary>The plan's estimate and fit on this PC (null when unsupported).</summary>
    public Estimate? Estimate { get; init; }

    /// <summary>The calibration is missing: the estimate is rough.</summary>
    public bool Rough { get; init; }

    /// <summary>The catalog entry of this file, when the catalog lists it (then the download is pinned).</summary>
    public CatalogEntry? CatalogEntry { get; init; }

    /// <summary>What the file holds, from its header.</summary>
    public QuantMix? Mix { get; init; }

    /// <summary>The download (null when unsupported).</summary>
    public DownloadRequest? Request { get; init; }

    /// <summary>The first file's local path when it is already downloaded.</summary>
    public string? InstalledPath { get; init; }
}

/// <summary>The real <see cref="IModelService"/>: the catalog (the override file <paramref name="catalogPath"/>, by
/// default <see cref="Catalog.OverridePath"/>, or the embedded one), the model
/// folders (<see cref="ModelLocations"/>: the download folder and the others, shared with <c>dllm</c>), and Hugging
/// Face (the endpoint from the settings, else <c>HF_ENDPOINT</c>; the token from the settings, else <c>HF_TOKEN</c>).</summary>
public sealed class ModelService(Func<ModelLocations> locationsOf, Func<string?> endpoint, Func<string?>? token = null,
    string? catalogPath = null, Func<bool>? kvFirst = null, Func<KvType>? kvType = null) : IModelService
{
    private Catalog? _catalog;
    private volatile MachineSurvey? _survey;

    /// <summary>The catalog entries found on this PC by the last survey: id to the first file's path.</summary>
    private volatile IReadOnlyDictionary<string, string>? _installed;

    public ModelService(ModelLocations locations, Func<string?> endpoint) : this(() => locations, endpoint)
    {
    }

    private ModelLocations Locations => locationsOf();

    public string Folder => Locations.Root;

    public Catalog Catalog => _catalog ??= Catalog.Load(catalogPath);

    public Task<LandingData> SurveyAsync(CancellationToken ct = default) => Task.Run(() =>
    {
        Catalog catalog = Catalog;
        ModelLocations locations = Locations;
        MachineSurvey survey = MachineSurvey.Probe(locations.Root);
        _survey = survey;
        ct.ThrowIfCancellationRequested();
        IReadOnlyList<string> scanned = locations.All;
        IReadOnlyList<LocalModel> local = locations.Scan(catalog);
        IReadOnlyDictionary<string, string> installed = locations.Installed(catalog, local);
        _installed = installed;
        Recommendation rec = Recommender.Recommend(catalog.Entries, survey, e => installed.ContainsKey(e.Id),
            untracked: local.Where(m => m.Entry is null && LocalModels.Supported(m)).ToArray(), kvFirst: kvFirst?.Invoke() ?? true,
            kvType: kvType?.Invoke() ?? KvType.F16);
        HardwareInfo hw = survey.Hardware;
        string gpu = hw.GpuAvailable ? Loc.Format("Models_SurveyGpu", hw.Adapter, Format.GiB(hw.DedicatedVram)) : Loc.Get("Models_SurveyNoGpu");
        return new LandingData
        {
            SurveyLine = Loc.Format("Models_SurveyLine", gpu, Format.GiB(hw.RamTotal), Format.GiB(survey.FreeDisk), survey.Folder),
            Calibrated = survey.Calibrated,
            Recommendation = rec,
            Installed = installed,
            Starter = catalog.Starter,
            Library = local.Where(LocalModels.Supported).Select(m => new LibraryModel(m.Path, m.Size, m.Arch, m.Entry)).ToArray(),
            Folders = scanned,
        };
    }, ct);

    /// <summary>A catalog download: the model and its mmproj, if it has one.</summary>
    public DownloadRequest Request(CatalogEntry entry) => entry.Request(Locations.Library, withMmproj: true);

    /// <summary>The catalog entry whose files are at <paramref name="path"/>, by name and size, or null.</summary>
    public CatalogEntry? EntryOf(string path) => LocalModels.MatchByName(path, Catalog.Entries);

    public DownloadRequest? MmprojRequest(string modelPath) => MmprojRequest(Catalog, modelPath);

    /// <summary>The catalog entry the model at <paramref name="modelPath"/> is (<see cref="LocalModels.MatchByName"/>),
    /// when it has an mmproj: its download next to the model.</summary>
    internal static DownloadRequest? MmprojRequest(Catalog catalog, string modelPath)
    {
        CatalogEntry? entry = LocalModels.MatchByName(modelPath, catalog.Entries.Where(e => e.Mmproj is not null));
        return entry is { Mmproj: { } m } && Path.GetDirectoryName(Path.GetFullPath(modelPath)) is { } dir
            ? new DownloadRequest(entry.Repo, entry.Revision, [m.ToDownload()], dir)
            : null;
    }

    public long RemainingBytes(DownloadRequest request) => Downloader.RemainingBytes(request);

    public async Task<IReadOnlyList<string>> DownloadAsync(DownloadRequest request, IProgress<DownloadProgress> progress, CancellationToken ct)
    {
        using HuggingFaceClient client = Client();
        var downloader = new Downloader(client);
        return await downloader.DownloadAsync(request, progress, ct).ConfigureAwait(false);
    }

    public void DeletePartial(DownloadRequest request) => Downloader.DeletePartial(request);

    private HuggingFaceClient Client() => HuggingFaceClient.FromEnvironment(endpoint(), token?.Invoke());

    public async Task<HubListing> ListRepositoryAsync(string repo, string? revision, CancellationToken ct = default)
    {
        using HuggingFaceClient client = Client();
        (string commit, string? license) = await client.GetRevisionAsync(repo, revision ?? "main", ct).ConfigureAwait(false);
        IReadOnlyList<HfFile> files = await client.ListFilesAsync(repo, commit, ct).ConfigureAwait(false);
        return new HubListing(repo, commit, license, RepoFiles.Choices(files));
    }

    public async Task<HubCheck> CheckAsync(HubListing listing, GgufChoice choice, CancellationToken ct = default)
    {
        using HuggingFaceClient client = Client();
        using RemoteModel remote = await RemoteModel.FromChoiceAsync(client, listing.Repo, listing.Commit, listing.License,
            choice, ct).ConfigureAwait(false);
        if (remote.Unsupported is { } why)
        {
            return new HubCheck { Choice = choice, Architecture = remote.Architecture, Unsupported = why, Mix = QuantMix.Of(remote.Header) };
        }
        ModelLibrary lib = Locations.Library;
        CatalogEntry? listed = Catalog.Entries.FirstOrDefault(e =>
            string.Equals(e.Repo, listing.Repo, StringComparison.OrdinalIgnoreCase) &&
            e.Files.Select(f => f.Path).SequenceEqual(choice.Files.Select(f => f.Path), StringComparer.OrdinalIgnoreCase));
        CatalogEntry entry = listed ?? remote.ToEntry($"hf:{listing.Repo}/{choice.Name}", choice.Name, 0);
        MachineSurvey survey = await Task.Run(() => _survey ??= MachineSurvey.Probe(lib.Root), ct).ConfigureAwait(false);
        Estimate estimate = await Task.Run(() => Recommender.Plan(entry, survey.Hardware, kvFirst?.Invoke() ?? true,
            kvType?.Invoke() ?? KvType.F16), ct).ConfigureAwait(false);
        DownloadRequest request = listed is not null ? listed.Request(lib, withMmproj: true) : remote.Request(lib);
        return new HubCheck
        {
            Choice = choice,
            Architecture = remote.Architecture,
            Estimate = estimate,
            Mix = QuantMix.Of(remote.Header),
            Rough = !survey.Calibrated,
            CatalogEntry = listed,
            Request = request,
            // Downloaded here, or (a catalog file) found by the survey in the download folder or a model folder.
            InstalledPath = Downloader.IsDownloaded(request) ? request.LocalPaths[0]
                : listed is not null && _installed?.TryGetValue(listed.Id, out string? found) == true ? found : null,
        };
    }
}
