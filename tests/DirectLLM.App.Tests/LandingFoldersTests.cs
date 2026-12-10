using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Models;

namespace DirectLLM.App.Tests;

/// <summary>The landing screen's model folders and its calibration before recommending.</summary>
public class LandingFoldersTests
{
    private static CatalogEntry Entry(string id, string name) => new()
    {
        Id = id, Name = name, Arch = "qwen3", Quant = "Q8_0", Rank = 1, Repo = $"Qwen/{name}-GGUF", Revision = new string('a', 40),
        Files = [new CatalogFile { Path = $"{name}-Q8_0.gguf", Size = 1L << 30, Sha256 = new string('0', 64), Header = "" }],
    };

    private static LandingData Data(bool calibrated, params string[] folders)
    {
        CatalogEntry e = Entry("m", "Qwen3-8B");
        var est = new Estimate { Entry = e, TokensPerSecond = 40, Fit = FitKind.Vram };
        return new LandingData
        {
            SurveyLine = "Fake GPU", Calibrated = calibrated, Folders = folders,
            Recommendation = new Recommendation { MostCapable = est, BestExperience = est, All = [est], Rough = !calibrated },
        };
    }

    private static (LandingViewModel Landing, FakeModelService Models, FakeEngineHost Host, FakeDialogs Dialogs, SettingsStore Store)
        Make(TempDir dir, bool calibrateFirst = false)
    {
        var host = new FakeEngineHost();
        var dialogs = new FakeDialogs();
        var store = new SettingsStore(Path.Combine(dir.Path, "settings.json"));
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, dialogs, store);
        var models = new FakeModelService(Path.Combine(dir.Path, "models"));
        return (new LandingViewModel(models, shell, ImmediateDispatcher.Instance, dialogs, calibrateFirst), models, host, dialogs, store);
    }

    [Fact]
    public async Task TheFirstRunOffersAModelFolder()
    {
        using var dir = new TempDir();
        var (landing, models, _, dialogs, store) = Make(dir);
        models.Data = Data(true, @"C:\Users\me\DirectLLM\models");
        await landing.RefreshAsync();
        Assert.True(landing.ShowFolderOffer);
        Assert.Equal(@"Models from C:\Users\me\DirectLLM\models", landing.FoldersText);

        dialogs.PickedFolder = @"D:\downloads";
        models.Data = Data(true, @"C:\Users\me\DirectLLM\models", @"D:\downloads");
        await landing.AddFolderCommand.ExecuteAsync(null);
        Assert.False(landing.ShowFolderOffer);
        Assert.Equal([@"D:\downloads"], store.Load().ModelFolders);
        Assert.Equal(@"Models from C:\Users\me\DirectLLM\models and D:\downloads", landing.FoldersText);
        Assert.Equal(2, models.Surveys); // surveyed again with the new folder

        // Answered once: not offered again.
        var (again, _, _, _, _) = Make(dir);
        Assert.False(again.ShowFolderOffer);
    }

    [Fact]
    public void TheOfferCanBeDismissed()
    {
        using var dir = new TempDir();
        var (landing, _, _, _, store) = Make(dir);
        landing.DismissFolderOfferCommand.Execute(null);
        Assert.False(landing.ShowFolderOffer);
        Assert.True(store.Load().ModelFoldersOffered);
        Assert.Empty(store.Load().ModelFolders);
    }

    [Fact]
    public async Task AnUncalibratedPcIsMeasuredBeforeTheCardsShow()
    {
        using var dir = new TempDir();
        var (landing, models, host, _, _) = Make(dir, calibrateFirst: true);
        models.Data = Data(false);
        host.Calibration = new TaskCompletionSource<bool>();
        Task refresh = landing.RefreshAsync();
        Assert.True(landing.IsCalibrating);
        Assert.False(landing.ShowPicks);
        Assert.Contains("Measuring this PC", landing.CalibrationNote);
        Assert.Equal(1, host.Calibrations);

        models.Data = Data(true);
        host.Calibration.SetResult(true);
        await refresh;
        Assert.False(landing.IsCalibrating);
        Assert.True(landing.ShowPicks);
        Assert.False(landing.IsRough);
        Assert.Null(landing.CalibrationNote);
        Assert.DoesNotContain("rough", Assert.Single(landing.Picks).Speed);
    }

    [Fact]
    public async Task WhenCalibrationFailsTheEstimatesAreRough()
    {
        using var dir = new TempDir();
        var (landing, models, host, _, _) = Make(dir, calibrateFirst: true);
        models.Data = Data(false);
        host.Calibration = new TaskCompletionSource<bool>();
        host.Calibration.SetException(new InvalidOperationException("the GPU is busy"));
        await landing.RefreshAsync();
        Assert.Equal(1, host.Calibrations);
        Assert.True(landing.IsRough);
        Assert.True(landing.CanCalibrate);
        Assert.Contains("rough est.", Assert.Single(landing.Picks).Speed);
        Assert.Contains("not calibrated", landing.SurveyLine);

        // Not measured again on every refresh; the button measures on request.
        await landing.RefreshAsync();
        Assert.Equal(1, host.Calibrations);
    }
}
