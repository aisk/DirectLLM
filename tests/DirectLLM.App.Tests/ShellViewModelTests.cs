using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;

namespace DirectLLM.App.Tests;

public class ShellViewModelTests
{
    private static PlanSummary SamplePlan(bool calibrated = true) => new()
    {
        ModelId = "m", ModelLine = "Qwen3 0.6B (qwen3), 28 layers", InventoryLine = "", HardwareLine = "",
        Device = "Fake GPU", Placement = "28/28 layers on the GPU", Vram = "0.9 of 12.9 GiB usable", Ram = "0.6 GiB",
        ContextSize = 4096, EstimatedTokensPerSecond = 210, EstimatedCpuTokensPerSecond = 25, Calibrated = calibrated,
        PlanText = "",
    };

    private static (ShellViewModel Shell, FakeEngineHost Host, FakeDialogs Dialogs, SettingsStore Store) Make(TempDir dir)
    {
        var host = new FakeEngineHost();
        var dialogs = new FakeDialogs();
        var store = new SettingsStore(Path.Combine(dir.Path, "settings.json"));
        return (new ShellViewModel(host, ImmediateDispatcher.Instance, dialogs, store), host, dialogs, store);
    }

    [Fact]
    public async Task StartsWithNoModelAndLoadsNothing()
    {
        using var dir = new TempDir();
        var (shell, host, _, _) = Make(dir);
        await shell.StartAsync();
        Assert.Equal(HostState.NoModel, shell.State);
        Assert.Equal("No model", shell.ModelName);
        Assert.False(shell.LoadNowCommand.CanExecute(null));
        Assert.Equal(0, host.Loads);
    }

    [Fact]
    public async Task RestoresTheModelInUseWithoutLoading()
    {
        using var dir = new TempDir();
        string model = dir.File("Qwen3-0.6B-Q8_0.gguf");
        new SettingsStore(Path.Combine(dir.Path, "settings.json")).Save(new AppSettings { ModelInUse = model });
        var (shell, host, _, _) = Make(dir);
        await shell.StartAsync();
        Assert.Equal(model, host.ModelPath);
        Assert.Equal("Qwen3-0.6B-Q8_0", shell.ModelName);
        Assert.Equal("Not loaded", shell.StateText);
        Assert.Equal(0, host.Loads);
        Assert.True(shell.LoadNowCommand.CanExecute(null));
    }

    [Fact]
    public async Task OpenAFileShowsThePlanAndLoadNowLoads()
    {
        using var dir = new TempDir();
        string model = dir.File("a.gguf");
        var (shell, host, dialogs, store) = Make(dir);
        host.Plan = SamplePlan(calibrated: false);
        dialogs.PickedFile = model;
        dialogs.PlanChoice = PlanChoice.LoadNow;
        await shell.OpenModelFileCommand.ExecuteAsync(null);

        PlanViewModel plan = Assert.Single(dialogs.Plans);
        Assert.True(plan.CanUse);
        Assert.Equal("4096 tokens", plan.Context);
        Assert.Contains(plan.Notes, n => n.Contains("not calibrated"));
        Assert.Equal(1, host.Loads);
        Assert.Equal(HostState.Ready, shell.State);
        Assert.Contains("GPU 28/28 layers", shell.StatusDetail);
        Assert.True(shell.UnloadCommand.CanExecute(null));

        AppSettings saved = store.Load();
        Assert.Equal(model, saved.ModelInUse);
        Assert.Equal([model], saved.OpenedModels);
    }

    [Fact]
    public async Task UseDoesNotLoadAndCancelChangesNothing()
    {
        using var dir = new TempDir();
        string a = dir.File("a.gguf");
        string b = dir.File("b.gguf");
        var (shell, host, dialogs, _) = Make(dir);
        host.Plan = SamplePlan();
        await shell.ChooseModelCommand.ExecuteAsync(a);
        Assert.Equal(a, host.ModelPath);
        Assert.Equal(0, host.Loads);

        dialogs.PlanChoice = PlanChoice.Cancel;
        await shell.ChooseModelCommand.ExecuteAsync(b);
        Assert.Equal(a, host.ModelPath);
    }

    [Fact]
    public async Task AFileThatCannotBePlannedCannotBeUsed()
    {
        using var dir = new TempDir();
        string bad = dir.File("bad.gguf", "not a gguf");
        var (shell, host, dialogs, _) = Make(dir);
        await shell.ChooseModelCommand.ExecuteAsync(bad);
        PlanViewModel plan = Assert.Single(dialogs.Plans);
        Assert.False(plan.CanUse);
        Assert.Contains("not a GGUF", plan.Error);
        Assert.Null(host.ModelPath);
    }

    [Fact]
    public async Task AFailedLoadShowsItsReason()
    {
        using var dir = new TempDir();
        string model = dir.File("a.gguf");
        var (shell, host, _, _) = Make(dir);
        host.FailLoad = "out of memory";
        await shell.UseAsync(model);
        await shell.LoadNowCommand.ExecuteAsync(null);
        Assert.Equal(HostState.Failed, shell.State);
        Assert.Equal("out of memory", shell.Error);
        Assert.True(shell.LoadNowCommand.CanExecute(null)); // try again
    }

    [Fact]
    public void ABrokenSettingsFileGivesTheDefaults()
    {
        using var dir = new TempDir();
        string path = dir.File("settings.json", "{ not json");
        AppSettings s = new SettingsStore(path).Load();
        Assert.Null(s.ModelInUse);
        Assert.Empty(s.OpenedModels);
    }
}
