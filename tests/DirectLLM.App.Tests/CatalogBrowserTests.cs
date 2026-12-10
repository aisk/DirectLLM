using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Models;

namespace DirectLLM.App.Tests;

/// <summary>The catalog browser, "Add from Hugging Face" and the notifications, over the fake model service.</summary>
public class CatalogBrowserTests
{
    private static CatalogEntry Entry(string id, string name, string quant, long size) => new()
    {
        Id = id, Name = name, Arch = "qwen3", Quant = quant, Rank = 1, Repo = $"Qwen/{name}-GGUF", Revision = new string('a', 40),
        Files = [new CatalogFile { Path = $"{name}-{quant}.gguf", Size = size, Sha256 = new string('0', 64), Header = "" }],
    };

    private static Estimate Est(CatalogEntry e, double tps, FitKind fit = FitKind.Vram, bool fitsDisk = true, string? error = null) =>
        new() { Entry = e, TokensPerSecond = tps, Fit = fit, FitsDisk = fitsDisk, Error = error };

    private static (LandingViewModel Landing, FakeModelService Models, FakeEngineHost Host, FakeDialogs Dialogs, ShellViewModel Shell)
        Make(TempDir dir)
    {
        var host = new FakeEngineHost();
        var dialogs = new FakeDialogs();
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, dialogs, new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        var models = new FakeModelService(Path.Combine(dir.Path, "models"));
        return (new LandingViewModel(models, shell, ImmediateDispatcher.Instance, dialogs), models, host, dialogs, shell);
    }

    private static readonly CatalogEntry Big = Entry("qwen4", "Qwen4-35B-A3B", "Q4_K_M", 33L << 30);
    private static readonly CatalogEntry Huge = Entry("qwen4-q8", "Qwen4-35B-A3B", "Q8_0", 50L << 30);
    private static readonly CatalogEntry Mid = Entry("qwen35-9b", "Qwen3.5-9B", "Q4_K_M", 5L << 30);
    private static readonly CatalogEntry Small = Entry("qwen3-0.6b", "Qwen3-0.6B", "Q8_0", 600L << 20);

    private static LandingData Data(string installedSmall) => new()
    {
        SurveyLine = "Fake GPU", Calibrated = true, Starter = Small,
        Recommendation = new Recommendation
        {
            All = [Est(Big, 41, FitKind.GpuRam), Est(Huge, 3, FitKind.GpuRamDisk), Est(Mid, 70), Est(Small, 240)],
        },
        Installed = new Dictionary<string, string> { [Small.Id] = installedSmall },
    };

    [Fact]
    public async Task TheBrowserListsWhatRunsHereAndFilters()
    {
        using var dir = new TempDir();
        var (landing, models, _, dialogs, _) = Make(dir);
        models.Data = Data(dir.File("Qwen3-0.6B-Q8_0.gguf"));
        await landing.RefreshAsync();
        CatalogBrowserViewModel? seen = null;
        dialogs.OnCatalog = c =>
        {
            seen = c;
            return Task.CompletedTask;
        };
        await landing.BrowseCatalogCommand.ExecuteAsync(null);
        CatalogBrowserViewModel catalog = seen!;

        // The Q8_0 Qwen4 is below the floor (3 tok/s x 0.8): hidden until Everything.
        Assert.Equal(["qwen4", "qwen35-9b", "qwen3-0.6b"], catalog.Rows.Select(r => r.Entry.Id));
        Assert.Contains("1 more", catalog.Summary);
        CatalogRowViewModel qwen4 = catalog.Rows[0];
        Assert.Equal("41 tok/s", qwen4.Speed);
        Assert.Equal("GPU + RAM", qwen4.Fit);
        Assert.Equal("Download", qwen4.Action);
        CatalogRowViewModel small = catalog.Rows[2];
        Assert.Equal("Use", small.Action);
        Assert.Equal("On this PC", small.Status);

        catalog.ShowEverything = true;
        CatalogRowViewModel slow = Assert.Single(catalog.Rows, r => r.Entry.Id == "qwen4-q8");
        Assert.Equal("too slow here", slow.Note);
        Assert.Equal("GPU + RAM + disk", slow.Fit);
        Assert.True(slow.Opacity < 1);

        Assert.Equal([CatalogBrowserViewModel.AllFamilies, "Qwen4", "Qwen3.5", "Qwen3"], catalog.Families);
        catalog.Family = "Qwen4";
        Assert.Equal(["qwen4", "qwen4-q8"], catalog.Rows.Select(r => r.Entry.Id));
        catalog.Family = CatalogBrowserViewModel.AllFamilies;
        catalog.Size = SizeFilter.All.Single(s => s.Label == "2 to 10 GiB");
        Assert.Equal(["qwen35-9b"], catalog.Rows.Select(r => r.Entry.Id));
        catalog.Size = SizeFilter.All.Single(s => s.Label == "Up to 2 GiB");
        Assert.Equal(["qwen3-0.6b"], catalog.Rows.Select(r => r.Entry.Id));
    }

    [Fact]
    public async Task DownloadFromTheBrowserShowsItsProgressAndUseClosesItFirst()
    {
        using var dir = new TempDir();
        var (landing, models, host, dialogs, _) = Make(dir);
        string installed = dir.File("Qwen3-0.6B-Q8_0.gguf");
        models.Data = Data(installed);
        host.Plan = new PlanSummary
        {
            ModelId = "m", ModelLine = "", InventoryLine = "", HardwareLine = "", Device = "GPU", Placement = "", Vram = "",
            Ram = "", ContextSize = 4096, EstimatedTokensPerSecond = 200, EstimatedCpuTokensPerSecond = 20, Calibrated = true,
            PlanText = "",
        };
        await landing.RefreshAsync();
        // A download started on the landing screen shows in the browser and follows its state.
        Task running = landing.DownloadAsync(Big);
        bool closed = false;
        dialogs.OnCatalog = async c =>
        {
            c.CloseRequested += () => closed = true;
            CatalogRowViewModel big = c.Rows.Single(r => r.Entry.Id == "qwen4");
            Assert.Equal("Downloading…", big.Action);
            Assert.False(big.GoCommand.CanExecute(null));
            landing.FindDownload("qwen4")!.PauseCommand.Execute(null);
            await running;
            Assert.Equal("Resume", big.Action);
            Assert.Equal("Paused", big.Status);

            // Download from the browser: the download goes to the landing screen's list.
            CatalogRowViewModel mid = c.Rows.Single(r => r.Entry.Id == "qwen35-9b");
            mid.GoCommand.Execute(null);
            Assert.Equal("Downloading…", mid.Action);
            Assert.NotNull(landing.FindDownload("qwen35-9b"));

            Assert.Empty(dialogs.Plans); // no plan dialog while the browser is open
            c.Rows.Single(r => r.Entry.Id == "qwen3-0.6b").GoCommand.Execute(null);
        };
        await landing.BrowseCatalogCommand.ExecuteAsync(null);
        Assert.True(closed);
        Assert.Single(dialogs.Plans); // after it closed
        Assert.Equal(installed, host.ModelPath);
        Assert.Equal(2, landing.Downloads.Count);
    }

    private static HfFile F(string path, long size) => new(path, size, new string('1', 64));

    [Fact]
    public async Task AddFromHuggingFaceListsChecksAndDownloads()
    {
        using var dir = new TempDir();
        var (landing, models, _, dialogs, _) = Make(dir);
        models.Repos["bartowski/Qwen3-8B-GGUF"] =
        [
            F("Qwen3-8B-Q4_K_M.gguf", 5L << 30), F("Qwen3-8B-Q8_0.gguf", 9L << 30), F("mmproj-f16.gguf", 1L << 28),
            F("Q8_0/Qwen3-8B-BF16-00001-of-00002.gguf", 9L << 30), F("Q8_0/Qwen3-8B-BF16-00002-of-00002.gguf", 7L << 30),
        ];
        dialogs.OnAddModel = async add =>
        {
            add.Input = "https://huggingface.co/bartowski/Qwen3-8B-GGUF/blob/main/Qwen3-8B-Q8_0.gguf";
            await add.ListCommand.ExecuteAsync(null);
            Assert.Equal(("bartowski/Qwen3-8B-GGUF", "main"), Assert.Single(models.Listed));
            // The projector is not a model; the two shards are one.
            Assert.Equal(["Qwen3-8B-BF16", "Qwen3-8B-Q4_K_M", "Qwen3-8B-Q8_0"], add.Files.Select(f => f.Name));
            Assert.Equal("16.0 GiB in 2 files", add.Files[0].Size);
            Assert.Equal("Qwen3-8B-Q8_0", add.Selected!.Name); // from the URL
            await WaitFor(() => add.HasCheck);
            Assert.Contains("supported", add.CheckText);
            Assert.Contains("est. 61 tok/s", add.PlanText);
            Assert.Contains("Not from the DirectLLM catalog", add.SourceText);
            Assert.Equal("Download 9.0 GiB", add.ActionText);
            add.DownloadCommand.Execute(null);
        };
        await landing.AddFromHubCommand.ExecuteAsync(null);
        DownloadViewModel d = Assert.Single(landing.Downloads);
        Assert.Equal("Qwen3-8B-Q8_0", d.Name);
        Assert.Equal("hf:bartowski/Qwen3-8B-GGUF/Qwen3-8B-Q8_0", d.Id);
        Assert.Contains("not from the DirectLLM catalog", d.Note);
        Assert.Equal(new string('c', 40), d.Request.Revision); // the commit the listing resolved
    }

    [Fact]
    public async Task AddFromHuggingFaceRefusesWhatThisBuildCannotRun()
    {
        using var dir = new TempDir();
        var (_, models, _, _, _) = Make(dir);
        models.Repos["meta/Llama-GGUF"] = [F("Llama-Q4_K_M.gguf", 4L << 30), F("Llama-Q8_0.gguf", 8L << 30)];
        models.Architecture = "llama";
        var add = new AddModelViewModel(models) { Input = "meta/Llama-GGUF" };
        await add.ListCommand.ExecuteAsync(null);
        Assert.Equal("Llama-Q4_K_M", add.Selected!.Name); // no quant asked: the default Q4_K_M
        await WaitFor(() => add.HasCheck);
        Assert.Contains("Cannot run here", add.CheckText);
        Assert.False(add.DownloadCommand.CanExecute(null));

        add.Input = "meta/Llama-GGUF:IQ2_XS";
        await add.ListCommand.ExecuteAsync(null);
        Assert.Contains("no GGUF file for IQ2_XS", add.Error);
        Assert.Null(add.Selected);

        add.Input = "not a repository";
        await add.ListCommand.ExecuteAsync(null);
        Assert.Contains("Enter a repository", add.Error);

        add.Input = "nobody/Missing-GGUF";
        await add.ListCommand.ExecuteAsync(null);
        Assert.Contains("was not found", add.Error);
    }

    [Fact]
    public async Task AFileAlreadyHereIsUsedInsteadOfDownloaded()
    {
        using var dir = new TempDir();
        var (landing, models, host, dialogs, _) = Make(dir);
        models.Repos["Qwen/Qwen3-0.6B-GGUF"] = [F("Qwen3-0.6B-Q8_0.gguf", 600L << 20)];
        string local = Path.Combine(models.Folder, "Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf");
        Directory.CreateDirectory(Path.GetDirectoryName(local)!);
        File.WriteAllText(local, "");
        host.Plan = new PlanSummary
        {
            ModelId = "m", ModelLine = "", InventoryLine = "", HardwareLine = "", Device = "GPU", Placement = "", Vram = "",
            Ram = "", ContextSize = 4096, EstimatedTokensPerSecond = 200, EstimatedCpuTokensPerSecond = 20, Calibrated = true,
            PlanText = "",
        };
        dialogs.OnAddModel = async add =>
        {
            add.Input = "hf.co/Qwen/Qwen3-0.6B-GGUF";
            await add.ListCommand.ExecuteAsync(null);
            await WaitFor(() => add.HasCheck);
            Assert.Equal("Use", add.ActionText);
            add.DownloadCommand.Execute(null);
        };
        await landing.AddFromHubCommand.ExecuteAsync(null);
        Assert.Empty(landing.Downloads);
        Assert.Equal(local, host.ModelPath);
    }

    [Fact]
    public async Task NotificationsForLoadServerAndDownloadOnlyInTheBackground()
    {
        using var dir = new TempDir();
        var (landing, models, host, _, shell) = Make(dir);
        var server = new FakeServer();
        var serverView = new ServerViewModel(server, shell, new FakeSecrets(), new FakeClipboard(), ImmediateDispatcher.Instance);
        var notifier = new FakeNotifier();
        bool foreground = true;
        var clock = new ManualClock(DateTimeOffset.UnixEpoch);
        _ = new NotificationsViewModel(shell, serverView, landing, notifier, () => foreground, clock);
        string model = dir.File("Qwen3-0.6B-Q8_0.gguf");
        await shell.UseAsync(model);

        // In the foreground the window shows it: nothing.
        await serverView.StartAsync();
        Assert.Empty(notifier.Shown);
        await serverView.StopAsync();

        foreground = false;
        await serverView.StartAsync();
        Assert.Equal("DirectLLM server started", Assert.Single(notifier.Shown).Title);
        Assert.Contains("http://127.0.0.1:", notifier.Shown[0].Message);

        host.State = HostState.Loading;
        host.Raise();
        await shell.LoadNowCommand.ExecuteAsync(null);
        Assert.Equal("Qwen3-0.6B-Q8_0 loaded", notifier.Shown[^1].Title);
        Assert.Contains("GPU 28/28 layers", notifier.Shown[^1].Message);

        // The same notification again within the interval is dropped; later it is shown.
        await serverView.StopAsync();
        await serverView.StartAsync();
        Assert.Equal(2, notifier.Shown.Count);
        clock.Now += NotificationsViewModel.MinInterval;
        await serverView.StopAsync();
        await serverView.StartAsync();
        Assert.Equal(3, notifier.Shown.Count);

        // A finished download.
        models.Data = Data(model);
        await landing.RefreshAsync();
        models.Release.SetResult();
        await landing.DownloadAsync(Mid);
        Assert.Equal("Qwen3.5-9B Q4_K_M is ready", notifier.Shown[^1].Title);

        // A failed load.
        await shell.UnloadCommand.ExecuteAsync(null);
        host.FailLoad = "out of memory";
        host.State = HostState.Loading;
        host.Raise();
        await shell.LoadNowCommand.ExecuteAsync(null);
        Assert.Equal("Could not load Qwen3-0.6B-Q8_0", notifier.Shown[^1].Title);
        Assert.Equal("out of memory", notifier.Shown[^1].Message);
    }

    /// <summary>Waits for work the view model started without awaiting (the header check after a selection). The
    /// fakes complete synchronously, so this returns at once; the loop only guards against a scheduling change.</summary>
    private static async Task WaitFor(Func<bool> condition)
    {
        for (int i = 0; i < 1000 && !condition(); i++)
        {
            await Task.Yield();
        }
        Assert.True(condition());
    }
}
