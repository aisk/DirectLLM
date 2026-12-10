using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Models;

namespace DirectLLM.App.Tests;

/// <summary>A catalog and a downloader without a network: downloads report progress until released or
/// cancelled, then write the file.</summary>
internal sealed class FakeModelService(string folder) : IModelService
{
    public string Folder => folder;
    public LandingData? Data { get; set; }
    public int Surveys { get; private set; }
    public TaskCompletionSource Release { get; set; } = new();
    public List<DownloadRequest> Deleted { get; } = [];
    public Exception? Fail { get; set; }

    public Task<LandingData> SurveyAsync(CancellationToken ct = default)
    {
        Surveys++;
        return Data is null ? Task.FromException<LandingData>(new IOException("no adapter")) : Task.FromResult(Data);
    }

    public DownloadRequest Request(CatalogEntry entry) =>
        new(entry.Repo, entry.Revision, entry.Files.Select(f => new DownloadFile(f.Path, f.Size, f.Sha256)).ToArray(),
            Path.Combine(folder, entry.Repo));

    public long RemainingBytes(DownloadRequest request) => request.TotalBytes / (Deleted.Contains(request) ? 1 : 2);

    public async Task<IReadOnlyList<string>> DownloadAsync(DownloadRequest request, IProgress<DownloadProgress> progress, CancellationToken ct)
    {
        progress.Report(new DownloadProgress(0, 1, request.Files[0].Path, DownloadPhase.Downloading, request.TotalBytes / 2,
            request.TotalBytes, 1 << 20));
        await Release.Task.WaitAsync(ct);
        if (Fail is not null)
        {
            throw Fail;
        }
        Directory.CreateDirectory(request.Directory);
        File.WriteAllText(request.LocalPaths[0], "");
        return request.LocalPaths;
    }

    public void DeletePartial(DownloadRequest request) => Deleted.Add(request);

    public DownloadRequest? Mmproj { get; set; }

    public DownloadRequest? MmprojRequest(string modelPath) => Mmproj;

    /// <summary>The repositories <see cref="ListRepositoryAsync"/> knows: repo to its files.</summary>
    public Dictionary<string, HfFile[]> Repos { get; } = [];

    public List<(string Repo, string? Revision)> Listed { get; } = [];

    public Task<HubListing> ListRepositoryAsync(string repo, string? revision, CancellationToken ct = default)
    {
        Listed.Add((repo, revision));
        return Repos.TryGetValue(repo, out HfFile[]? files)
            ? Task.FromResult(new HubListing(repo, new string('c', 40), "apache-2.0", RepoFiles.Choices(files)))
            : Task.FromException<HubListing>(new HuggingFaceException(System.Net.HttpStatusCode.NotFound, $"{repo} was not found"));
    }

    /// <summary>The architecture of every checked file ("llama" is refused).</summary>
    public string Architecture { get; set; } = "qwen3";

    public List<GgufChoice> Checked { get; } = [];

    public Task<HubCheck> CheckAsync(HubListing listing, GgufChoice choice, CancellationToken ct = default)
    {
        Checked.Add(choice);
        if (Architecture == "llama")
        {
            return Task.FromResult(new HubCheck { Choice = choice, Architecture = "llama", Unsupported = "architecture 'llama' is not supported" });
        }
        var request = new DownloadRequest(listing.Repo, listing.Commit,
            choice.Files.Select(f => new DownloadFile(f.Path, f.Size, f.Sha256)).ToArray(), Path.Combine(folder, listing.Repo));
        var entry = new CatalogEntry
        {
            Id = "hf", Name = choice.Name, Arch = Architecture, Quant = choice.Quant ?? "?", Rank = 0, Repo = listing.Repo,
            Revision = listing.Commit, Files = [],
        };
        return Task.FromResult(new HubCheck
        {
            Choice = choice, Architecture = Architecture, Request = request,
            Estimate = new Estimate { Entry = entry, TokensPerSecond = 61, Fit = FitKind.Vram },
            InstalledPath = File.Exists(request.LocalPaths[0]) ? request.LocalPaths[0] : null,
        });
    }
}

public class LandingViewModelTests
{
    private static CatalogEntry Entry(string id, string name, long size, bool starter = false) => new()
    {
        Id = id, Name = name, Arch = "qwen3", Quant = "Q8_0", Rank = 1, Starter = starter, Repo = $"Qwen/{name}-GGUF",
        Revision = new string('a', 40),
        Files = [new CatalogFile { Path = $"{name}-Q8_0.gguf", Size = size, Sha256 = new string('0', 64), Header = "" }],
    };

    private static Estimate Est(CatalogEntry e, double tps, bool installed = false) =>
        new() { Entry = e, TokensPerSecond = tps, Fit = FitKind.Vram, Installed = installed };

    private static (LandingViewModel Landing, FakeModelService Models, FakeEngineHost Host, FakeDialogs Dialogs) Make(TempDir dir)
    {
        var host = new FakeEngineHost();
        var dialogs = new FakeDialogs();
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, dialogs, new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        var models = new FakeModelService(Path.Combine(dir.Path, "models"));
        return (new LandingViewModel(models, shell, ImmediateDispatcher.Instance), models, host, dialogs);
    }

    [Fact]
    public async Task TwoPicksAndTheStarter()
    {
        using var dir = new TempDir();
        var (landing, models, _, _) = Make(dir);
        CatalogEntry big = Entry("big", "Qwen3-14B", 15L << 30), small = Entry("small", "Qwen3-4B", 4L << 30),
            starter = Entry("starter", "Qwen3-0.6B", 600L << 20, starter: true);
        models.Data = new LandingData
        {
            SurveyLine = "Fake GPU", Calibrated = false, Starter = starter,
            Recommendation = new Recommendation
            {
                MostCapable = Est(big, 12), BestExperience = Est(small, 60), All = [Est(big, 12), Est(small, 60), Est(starter, 200)],
                Rough = true,
            },
        };
        await landing.RefreshAsync();
        Assert.Equal(["Most capable", "Best experience"], landing.Picks.Select(p => p.Title));
        Assert.Equal("Download", landing.Picks[0].Action);
        Assert.Contains("rough est. 12 tok/s", landing.Picks[0].Speed);
        Assert.True(landing.HasStarter);
        Assert.Contains("Qwen3-0.6B", landing.StarterText);
        Assert.True(landing.HasCalibrationNote);
        Assert.True(landing.HasNoLibrary);
    }

    [Fact]
    public async Task OnePickWhenBothAreTheSameAndInstalledOnesAreUsed()
    {
        using var dir = new TempDir();
        var (landing, models, host, dialogs) = Make(dir);
        string path = dir.File("Qwen3-0.6B-Q8_0.gguf");
        CatalogEntry starter = Entry("starter", "Qwen3-0.6B", 600L << 20, starter: true);
        Estimate e = Est(starter, 200, installed: true);
        models.Data = new LandingData
        {
            SurveyLine = "Fake GPU", Calibrated = true, Starter = starter,
            Recommendation = new Recommendation { MostCapable = e, BestExperience = e, All = [e] },
            Installed = new Dictionary<string, string> { ["starter"] = path },
            Library = [new LibraryModel(path, 600L << 20, "Qwen3-0.6B Q8_0")],
        };
        host.Plan = new PlanSummary
        {
            ModelId = "m", ModelLine = "", InventoryLine = "", HardwareLine = "", Device = "GPU", Placement = "", Vram = "",
            Ram = "", ContextSize = 4096, EstimatedTokensPerSecond = 200, EstimatedCpuTokensPerSecond = 20, Calibrated = true,
            PlanText = "",
        };
        await landing.RefreshAsync();
        PickViewModel pick = Assert.Single(landing.Picks);
        Assert.Equal("Recommended", pick.Title);
        Assert.Equal("Use", pick.Action);
        Assert.Contains("on disk", pick.Size);
        Assert.False(landing.HasStarter); // already on this PC
        Assert.False(landing.HasCalibrationNote);

        await pick.GoCommand.ExecuteAsync(null);
        Assert.Single(dialogs.Plans);
        Assert.Equal(path, host.ModelPath);
        Assert.Equal("In use", Assert.Single(landing.Library).Action);
    }

    [Fact]
    public async Task DownloadPauseResumeAndUse()
    {
        using var dir = new TempDir();
        var (landing, models, host, _) = Make(dir);
        CatalogEntry starter = Entry("starter", "Qwen3-0.6B", 600L << 20, starter: true);
        models.Data = new LandingData
        {
            SurveyLine = "x", Calibrated = true, Starter = starter,
            Recommendation = new Recommendation { All = [] },
        };
        await landing.RefreshAsync();
        Task running = landing.Starter!.GoCommand.ExecuteAsync(null);
        DownloadViewModel d = Assert.Single(landing.Downloads);
        Assert.Equal(DownloadState.Downloading, d.State);
        Assert.Equal(50, d.Percent, 1);
        Assert.Contains("300 MiB / 600 MiB", d.Text);

        d.PauseCommand.Execute(null);
        await running;
        Assert.Equal(DownloadState.Paused, d.State);
        Assert.Contains("Paused", d.Text);
        Assert.True(d.ResumeCommand.CanExecute(null));

        models.Release.SetResult();
        await d.ResumeCommand.ExecuteAsync(null);
        Assert.Equal(DownloadState.Done, d.State);
        Assert.Equal(2, models.Surveys); // the library is refreshed
        host.Plan = null; // the fake file cannot be planned: Use shows the error and changes nothing
        await d.UseCommand.ExecuteAsync(null);
        Assert.Null(host.ModelPath);
    }

    [Fact]
    public async Task CancelDeletesThePartialFile()
    {
        using var dir = new TempDir();
        var (landing, models, _, _) = Make(dir);
        CatalogEntry starter = Entry("starter", "Qwen3-0.6B", 600L << 20, starter: true);
        models.Data = new LandingData { SurveyLine = "x", Calibrated = true, Starter = starter, Recommendation = new Recommendation { All = [] } };
        await landing.RefreshAsync();
        Task running = landing.Starter!.GoCommand.ExecuteAsync(null);
        DownloadViewModel d = Assert.Single(landing.Downloads);
        d.CancelCommand.Execute(null);
        await running;
        Assert.Empty(landing.Downloads);
        Assert.False(landing.HasDownloads);
        Assert.Equal(d.Request, Assert.Single(models.Deleted));
    }

    [Fact]
    public async Task AFailedDownloadCanBeRetried()
    {
        using var dir = new TempDir();
        var (landing, models, _, _) = Make(dir);
        CatalogEntry starter = Entry("starter", "Qwen3-0.6B", 600L << 20, starter: true);
        models.Data = new LandingData { SurveyLine = "x", Calibrated = true, Starter = starter, Recommendation = new Recommendation { All = [] } };
        await landing.RefreshAsync();
        models.Fail = new DownloadException("Not enough disk space");
        models.Release.SetResult();
        await landing.Starter!.GoCommand.ExecuteAsync(null);
        DownloadViewModel d = Assert.Single(landing.Downloads);
        Assert.Equal(DownloadState.Failed, d.State);
        Assert.Equal("Not enough disk space", d.Text);
        Assert.True(d.ResumeCommand.CanExecute(null));
    }

    [Fact]
    public async Task ASurveyFailureIsShown()
    {
        using var dir = new TempDir();
        var (landing, _, _, _) = Make(dir);
        await landing.RefreshAsync();
        Assert.True(landing.HasError);
        Assert.Contains("no adapter", landing.Error);
    }
}
