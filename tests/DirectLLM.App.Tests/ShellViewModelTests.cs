using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Gpu;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

namespace DirectLLM.App.Tests;

public class ShellViewModelTests
{
    private static PlanSummary SamplePlan(bool calibrated = true) => new()
    {
        ModelId = "m", ModelLine = "Qwen3 0.6B (qwen3), 28 layers", InventoryLine = "", HardwareLine = "",
        ModelName = "Qwen3 0.6B", Architecture = "qwen3", FileBytes = 639UL << 20, Adapter = "Fake GPU", GpuLayers = 28,
        LayerCount = 28, VramBytes = 922UL << 20, VramUsableBytes = 13210UL << 20, RamBytes = 614UL << 20, RamFreeBytes = 23UL << 30,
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
        Assert.Equal("Qwen3 0.6B (qwen3), 28 layers, file 0.62 GiB", plan.Model);
        Assert.Equal(("Fake GPU", "28/28 layers on the GPU"), (plan.Device, plan.Placement));
        Assert.Equal(("0.9 GiB of 12.9 GiB usable", "0.6 GiB; 23.0 GiB free"), (plan.Vram, plan.Ram));
        Assert.Contains(plan.Notes, n => n.Contains("not calibrated"));
        Assert.Equal(1, host.Loads);
        Assert.Equal(HostState.Ready, shell.State);
        Assert.Contains("GPU 28/28 layers", shell.StatusDetail);
        Assert.True(shell.UnloadCommand.CanExecute(null));
        host.Saving = "saving a conversation of 200000 tokens to disk, about 10 s";
        host.State = HostState.Unloaded; // another model was chosen, which waits for this one's conversations
        shell.Refresh();
        Assert.Equal(host.Saving, shell.StatusDetail);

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
    public void ThePlanDialogBuildsItsTextsFromTheValues()
    {
        PlanViewModel Plan(PlanSummary s) => new("m.gguf", new ModelLabel("m", null, "m")) { Summary = s };
        PlanViewModel cpu = Plan(SamplePlan() with { Adapter = null });
        Assert.Equal(("CPU only", "CPU only", "none"), (cpu.Device, cpu.Placement, cpu.Vram));
        Assert.Equal("est. 210 tok/s", cpu.Speed);

        PlanSummary kv = SamplePlan() with { KvBytes = 1UL << 30, KvF16Bytes = 2UL << 30 };
        Assert.Equal("f16: 1.00 GiB at this context", Plan(kv).Kv);
        Assert.Equal("q8: 1.00 GiB at this context (2.00 GiB as f16)", Plan(kv with { KvName = "q8" }).Kv);
        Assert.Equal("f16: 1.00 GiB at this context (no q8)", Plan(kv with { KvRefusal = "no q8" }).Kv);

        PlanSummary moe = SamplePlan() with { ExpertCount = 128, ExpertUsedCount = 8, Experts = new(ExpertMode.Cache, 12, 0) };
        Assert.Contains("128 experts of which 8 per token", Plan(moe).Model);
        Assert.Equal("28/28 layers on the GPU, experts cached in VRAM (12 slots)", Plan(moe).Placement);
        Assert.EndsWith("experts on the CPU", Plan(moe with { Experts = new(ExpertMode.Cpu, 0, 0) }).Placement);

        PlanViewModel agent = Plan(moe with
        {
            AgentFit = AgentFit.Slow, FullTokensPerSecond = 8, SlowAgentDecode = true, SlowAgentPrefill = true,
            ColdPrefillTokensPerSecond = 100, ColdTurnSeconds = 200,
            AgentCost = new AgentCost
            {
                Layers = 3, Head = true, Experts = (new(ExpertMode.Cpu, 0, 0), new(ExpertMode.Resident, 0, 0)),
                EmptyTokensPerSecond = 27, AutoEmptyTokensPerSecond = 76, FullTokensPerSecond = 17,
            },
        });
        Assert.Contains("3 more layers on the CPU, the output head on the CPU, experts on the CPU instead of experts in VRAM; " +
                        "est. 27 tok/s for a short chat instead of 76 (17 with the context full)", agent.Agents);
        Assert.Contains("Slow for agents: est. 8 tok/s with the context full", agent.Agents);
        Assert.Contains("a 20K first request takes about 200 s", agent.Agents);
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
