using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Models;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.App.Tests;

public class StatusViewModelTests
{
    private static MemoryEvent Event(MemoryEventKind kind, MemoryTier tier = MemoryTier.Vram) =>
        new(1, DateTime.Now, kind, "experts", tier, 2UL << 30, 9, 12, "dropped 2 pages");

    [Fact]
    public void GovernorEventsAreWorded()
    {
        MemoryNotice shrink = MemoryEventText.Format(Event(MemoryEventKind.Shrink));
        Assert.True(shrink.Warning);
        Assert.Equal("Another program took video memory", shrink.Title);
        Assert.Equal("DirectLLM released 2.0 GiB of cache pages and is running slower: 9 of 12 cache pages left.", shrink.Message);
        MemoryNotice ram = MemoryEventText.Format(Event(MemoryEventKind.Shrink, MemoryTier.Ram));
        Assert.Equal("RAM is short", ram.Title);
        Assert.Contains("expert slots", ram.Message);
        MemoryNotice grow = MemoryEventText.Format(Event(MemoryEventKind.Grow));
        Assert.False(grow.Warning);
        Assert.Equal("DirectLLM took back 2.0 GiB of cache pages: 9 of 12 in use.", grow.Message);
        Assert.Equal("dropped 2 pages", MemoryEventText.Format(Event(MemoryEventKind.Warning)).Message);
        Assert.Equal("512 MiB", Format.Bytes(512UL << 20));
    }

    [Fact]
    public async Task MemoryFiguresAndEventsForFifteenSeconds()
    {
        var host = new FakeEngineHost
        {
            Memory = new MemoryReading
            {
                VramUsed = (ulong)(12.9 * (1L << 30)), VramBudget = (ulong)(14.9 * (1L << 30)), RamAvailable = (ulong)(23.2 * (1L << 30)),
                RamTotal = 32UL << 30, Report = "memory: ...",
            },
        };
        var clock = new ManualClock(new DateTimeOffset(2026, 12, 11, 9, 0, 0, TimeSpan.Zero));
        var status = new StatusViewModel(host, ImmediateDispatcher.Instance, clock);
        await status.TickAsync();
        Assert.Equal("VRAM 12.9/14.9 GiB", status.VramText);
        Assert.Equal("RAM 23.2 GiB free", status.RamText);
        Assert.Equal("memory: ...", status.Report);
        Assert.Equal("", status.PrefixCacheText);

        host.Memory = host.Memory with { PrefixCache = new PrefixCacheStatus(2, 1717986918, 8L << 30) };
        await status.TickAsync();
        Assert.Equal("prefix cache 2 · 1.6/8.0 GiB", status.PrefixCacheText);
        host.Memory = host.Memory with { PrefixCache = null };

        host.RaiseMemoryEvent(Event(MemoryEventKind.Shrink));
        Assert.True(status.HasNotice);
        clock.Now += TimeSpan.FromSeconds(14);
        await status.TickAsync();
        Assert.True(status.HasNotice);
        clock.Now += TimeSpan.FromSeconds(2);
        await status.TickAsync();
        Assert.False(status.HasNotice);

        host.Memory = host.Memory with { Demoted = true };
        await status.TickAsync();
        Assert.StartsWith("\u26A0", status.VramText);

        host.Memory = new MemoryReading { RamAvailable = 8UL << 30, RamTotal = 32UL << 30 };
        await status.TickAsync();
        Assert.False(status.HasVram);

        host.Memory = MemoryReading.From(null, new PrefixCacheStatus(0, 0, 0) { Disk = true });
        await status.TickAsync();
        Assert.Equal("prefix cache: disk only", status.PrefixCacheText);
        Assert.Equal("prefix cache: no RAM for parked conversations, long ones go to disk", status.Report);
    }

    [Fact]
    public void SpeedIsLiveThenFinal()
    {
        var status = new StatusViewModel(new FakeEngineHost(), ImmediateDispatcher.Instance);
        Assert.False(status.HasSpeed);
        status.ReportSpeed(55.04, live: true);
        Assert.Equal("55.0 tok/s…", status.SpeedText);
        status.ReportSpeed(61.3, live: false);
        Assert.Equal("61.3 tok/s", status.SpeedText);
    }
}

public class SettingsViewModelTests
{
    private static (SettingsViewModel Settings, ShellViewModel Shell, FakeServer Server, FakeDialogs Dialogs, FakeClipboard Clipboard, FakeEngineHost Host, SettingsStore Store)
        Make(TempDir dir)
    {
        var host = new FakeEngineHost();
        var dialogs = new FakeDialogs();
        var store = new SettingsStore(Path.Combine(dir.Path, "settings.json"), Path.Combine(dir.Path, "models.json"));
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, dialogs, store);
        var server = new FakeServer();
        var clipboard = new FakeClipboard();
        var secrets = new FakeSecrets();
        var serverView = new ServerViewModel(server, shell, secrets, clipboard, ImmediateDispatcher.Instance);
        return (new SettingsViewModel(shell, serverView, secrets, dialogs, new NoStartupRegistration()), shell, server, dialogs, clipboard, host, store);
    }

    [Fact]
    public void TheLanguageIsSavedAtOnceAndReadBack()
    {
        using var dir = new TempDir();
        var (settings, _, _, _, _, _, store) = Make(dir);
        Assert.Equal(["System default", "English", "简体中文", "繁體中文", "日本語"], settings.LanguageNames);
        Assert.Equal(0, settings.LanguageIndex);
        settings.LanguageIndex = 4;
        Assert.Equal("ja", store.Load().Language);
        settings.LanguageIndex = 0;
        Assert.Null(store.Load().Language);
        settings.LanguageIndex = 3;
        var (again, _, _, _, _, _, _) = Make(dir);
        Assert.Equal(3, again.LanguageIndex);
    }

    [Fact]
    public async Task PortZeroShowsTheBoundPort()
    {
        using var dir = new TempDir();
        var (settings, shell, _, _, clipboard, _, _) = Make(dir);
        shell.Settings.Port = 0;
        Assert.Equal("http://127.0.0.1:0/v1", settings.Server.Endpoint);
        await settings.Server.StartCommand.ExecuteAsync(null);
        Assert.Equal($"Listening on 127.0.0.1:{FakeServer.BoundForAny}", settings.Server.StatusText);
        Assert.Equal($"http://127.0.0.1:{FakeServer.BoundForAny}/v1", settings.Server.Endpoint);
        settings.Server.CopyEndpointCommand.Execute(null);
        Assert.Equal($"http://127.0.0.1:{FakeServer.BoundForAny}/v1", clipboard.Text);
    }

    [Fact]
    public async Task SaveValidatesAndStores()
    {
        using var dir = new TempDir();
        var (settings, _, _, _, _, _, store) = Make(dir);
        settings.Context = "lots";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.StartsWith("Context", settings.Error);
        settings.Context = "32k";
        settings.VramLimit = "8g";
        settings.RamLimit = "lots";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.StartsWith("RAM limit", settings.Error);
        settings.RamLimit = "";
        settings.PrefixCache = "half";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.StartsWith("Conversation cache", settings.Error);
        settings.PrefixCache = "3g";
        settings.Device = "npu";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.StartsWith("Device", settings.Error);
        settings.Device = "GPU:1";
        settings.Threads = "none";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.StartsWith("CPU threads", settings.Error);
        settings.Threads = "6";
        settings.DebugKeys = "no-such-key=1";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.StartsWith("Debug keys", settings.Error);
        settings.DebugKeys = "gpu-layers=3, experts=cpu";
        settings.Speculative = "off";
        settings.IdleUnload = true;
        settings.IdleMinutes = "0";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.StartsWith("Idle minutes", settings.Error);
        settings.IdleMinutes = "45";
        settings.HuggingFaceEndpoint = "https://hf-mirror.example/";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Null(settings.Error);
        Assert.Equal("Saved. The model loads with these settings.", settings.Message);

        AppSettings saved = store.Load();
        Assert.Equal("32768", saved.Load.Context);
        Assert.Equal("8G", saved.Load.VramLimit);
        Assert.Null(saved.Load.RamLimit);
        Assert.Equal("3G", saved.Load.PrefixCache);
        Assert.Equal("gpu:1", saved.Load.Device);
        Assert.Equal(6, saved.Load.Threads);
        Assert.Equal("off", saved.Load.Speculative);
        Assert.Equal(["gpu-layers=3", "experts=cpu"], saved.Load.Debug);
        Assert.Equal("32768", settings.Context);
        Assert.Equal("8G", settings.VramLimit);
        Assert.Equal(45, saved.IdleUnloadMinutes);
        Assert.Equal("https://hf-mirror.example", saved.HuggingFaceEndpoint);
        EngineOptions options = saved.EngineOptionsFor("m.gguf");
        Assert.Equal(32768, options.Context.Value);
        Assert.Equal(8L << 30, options.VramLimit);
        Assert.Null(options.RamLimit);
        Assert.Equal(3L << 30, options.PrefixCacheBytes);
        Assert.Equal((ComputeDevice.Gpu, 1), (options.Device, options.AdapterIndex));
        Assert.Equal(6, options.Threads);
        Assert.Equal(3, options.Debug.GpuLayers);
        Assert.Equal(SpeculativeMode.Off, options.Speculative.Mode);
    }

    /// <summary>The Context choice (docs/design.md, "Agent context in the app"): Automatic is unset, the others store
    /// their goal, and a stored value shows as its choice (an existing explicit auto is For chat).</summary>
    [Fact]
    public async Task TheContextChoiceStoresItsGoal()
    {
        using var dir = new TempDir();
        var (settings, _, _, _, _, _, store) = Make(dir);
        Assert.Equal(SettingsViewModel.ContextAutomatic, settings.ContextModeIndex);
        Assert.False(settings.IsContextCustom);
        foreach ((int mode, string? stored) in new (int, string?)[]
                 {
                     (SettingsViewModel.ContextAgents, "auto:agents"), (SettingsViewModel.ContextChat, "auto"),
                     (SettingsViewModel.ContextMax, "max"), (SettingsViewModel.ContextAutomatic, null),
                 })
        {
            settings.ContextModeIndex = mode;
            await settings.SaveCommand.ExecuteAsync(null);
            Assert.Null(settings.Error);
            Assert.Equal(stored, store.Load().Load.Context);
            Assert.Equal(mode, settings.ContextModeIndex);
        }
        settings.Context = "48k";
        Assert.True(settings.IsContextCustom);
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Equal("49152", store.Load().Load.Context);
        settings.Context = "auto:48K";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Equal("auto:48K", store.Load().Load.Context);
        Assert.Equal((SettingsViewModel.ContextCustom, "auto:48K"), SettingsViewModel.ContextModeOf("auto:48K"));
        Assert.Equal((SettingsViewModel.ContextAgents, ""), SettingsViewModel.ContextModeOf("auto:agents"));
        Assert.Equal((SettingsViewModel.ContextCustom, "auto:64K"), SettingsViewModel.ContextModeOf("auto:64K")); // a target named
        Assert.Equal((SettingsViewModel.ContextChat, ""), SettingsViewModel.ContextModeOf("auto"));
        Assert.Equal((SettingsViewModel.ContextAutomatic, ""), SettingsViewModel.ContextModeOf(null));
    }

    [Fact]
    public async Task TheHostLoadsWithTheSavedOptions()
    {
        using var dir = new TempDir();
        var (settings, shell, _, _, _, host, _) = Make(dir);
        settings.Context = "max";
        await settings.SaveCommand.ExecuteAsync(null);
        shell.Settings.Mmproj["m.gguf"] = @"D:\models\mmproj.gguf";
        EngineOptions options = host.OptionsFor!("m.gguf");
        Assert.True(options.Context.IsMax);
        Assert.Equal(@"D:\models\mmproj.gguf", options.Mmproj);
        Assert.Null(host.OptionsFor("other.gguf").Mmproj);
    }

    [Fact]
    public async Task ALoadedModelOffersAReload()
    {
        using var dir = new TempDir();
        var (settings, shell, _, _, _, host, _) = Make(dir);
        await shell.UseAsync(dir.File("m.gguf"));
        await host.LoadAsync();
        settings.Context = "8192";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.True(settings.CanReload);
        await settings.ReloadCommand.ExecuteAsync(null);
        Assert.Equal(2, host.Loads);
        Assert.Equal("Reloaded with the new settings.", settings.Message);
    }

    [Fact]
    public async Task ModelFoldersAreAddedAndRemoved()
    {
        using var dir = new TempDir();
        var (settings, shell, _, dialogs, _, _, store) = Make(dir);
        int changes = 0;
        settings.FoldersChanged += () => changes++;
        dialogs.PickedFolder = @"D:\downloads";
        await settings.AddModelFolderCommand.ExecuteAsync(null);
        await settings.AddModelFolderCommand.ExecuteAsync(null);
        Assert.Equal([@"D:\downloads"], settings.ModelFolders);
        Assert.Equal([@"D:\downloads"], store.Load().ModelFolders);
        Assert.True(store.Load().ModelFoldersOffered);
        // The folders are in the file dllm reads, not in settings.json.
        Assert.Equal([@"D:\downloads"], ModelFoldersFile.Read(store.FoldersFile!)!.Folders);
        Assert.DoesNotContain("\"modelFolders\"", File.ReadAllText(store.Path));
        Assert.Equal([@"D:\downloads"], ModelLocations.Load(configFile: store.FoldersFile, environment: false).Folders);
        Assert.Empty(shell.Settings.Locations(@"D:\downloads").Folders);
        Assert.Equal([@"D:\downloads"], shell.Settings.Locations(@"C:\models").Folders);
        settings.RemoveModelFolderCommand.Execute(@"D:\downloads");
        Assert.Empty(store.Load().ModelFolders);
        Assert.Equal(3, changes);
    }

    [Fact]
    public async Task TheApiKeyIsStoredProtectedAndRestartsTheServer()
    {
        using var dir = new TempDir();
        var (settings, shell, server, _, clipboard, _, store) = Make(dir);
        await settings.Server.StartCommand.ExecuteAsync(null);
        Assert.True(server.IsRunning);
        Assert.Null(server.ApiKey);
        Assert.Equal("Listening on 127.0.0.1:3556", settings.Server.StatusText);

        await settings.Server.GenerateApiKeyCommand.ExecuteAsync(null);
        string key = settings.Server.ApiKey!;
        Assert.Equal(43, key.Length); // 32 bytes, base64url without padding
        Assert.Equal("p:" + key, store.Load().ApiKey);
        Assert.Equal(key, server.ApiKey);
        Assert.Equal(2, server.Starts);
        settings.Server.CopyApiKeyCommand.Execute(null);
        Assert.Equal(key, clipboard.Text);
        settings.Server.CopyEndpointCommand.Execute(null);
        Assert.Equal("http://127.0.0.1:3556/v1", clipboard.Text);

        await settings.Server.ClearApiKeyCommand.ExecuteAsync(null);
        Assert.Null(store.Load().ApiKey);
        Assert.Null(server.ApiKey);
        Assert.True(store.Load().ServerOn);
    }

    [Fact]
    public async Task APortInUseIsReported()
    {
        using var dir = new TempDir();
        var (settings, _, server, _, _, _, store) = Make(dir);
        server.BusyPort = 3556;
        await settings.Server.StartCommand.ExecuteAsync(null);
        Assert.False(settings.Server.IsRunning);
        Assert.Equal("Port 3556 is in use.", settings.Server.StatusText);
        Assert.False(store.Load().ServerOn);
        await settings.Server.SetPortAsync(8181);
        await settings.Server.StartCommand.ExecuteAsync(null);
        Assert.True(settings.Server.IsRunning);
        Assert.Equal(8181, server.Port);
    }

    [Fact]
    public async Task CalibrateMeasures()
    {
        using var dir = new TempDir();
        var (settings, _, _, _, _, host, _) = Make(dir);
        await settings.CalibrateCommand.ExecuteAsync(null);
        Assert.Equal(1, host.Calibrations);
        Assert.Equal("This PC is calibrated.", settings.Message);
    }

    [Fact]
    public void SettingsWithoutTheNewFieldsLoad()
    {
        using var dir = new TempDir();
        string path = dir.File("settings.json", """{ "modelInUse": "m.gguf", "context": null, "mmproj": null, "modelFolders": null }""");
        AppSettings s = new SettingsStore(path).Load();
        Assert.Null(s.Load.Context);
        Assert.Empty(s.ModelFolders);
        Assert.Empty(s.Mmproj);
        Assert.Equal(AppSettings.DefaultPort, s.Port);
        Assert.True(s.KeepInTray);
        Assert.True(s.EngineOptionsFor("m.gguf").Context.IsAuto);
    }

    [Fact]
    public void TheFoldersMoveToTheSharedFileAndKeepItsOtherEdits()
    {
        using var dir = new TempDir();
        string path = dir.File("settings.json", """{ "modelsFolder": "E:\\dl", "modelFolders": ["D:\\downloads"], "port": 8181 }""");
        string shared = Path.Combine(dir.Path, "models.json");
        var store = new SettingsStore(path, shared);
        AppSettings s = store.Load();
        Assert.Equal(@"E:\dl", s.ModelsFolder); // read from settings.json until the shared file exists
        Assert.Equal([@"D:\downloads"], s.ModelFolders);
        store.Save(s);
        Assert.Equal(new ModelFoldersFile { DownloadFolder = @"E:\dl", Folders = [@"D:\downloads"] }, ModelFoldersFile.Read(shared));
        Assert.DoesNotContain("modelsFolder", File.ReadAllText(path));

        // dllm folders add while the app runs: an unrelated save keeps it, and the next start reads it.
        ModelFoldersFile.Read(shared)!.WithFolder(@"F:\models").Write(shared);
        s.Port = 8282;
        store.Save(s);
        AppSettings next = new SettingsStore(path, shared).Load();
        Assert.Equal([@"D:\downloads", @"F:\models"], next.ModelFolders);
        Assert.Equal(@"E:\dl", next.ModelsFolder);
        Assert.Equal(8282, next.Port);
    }

    [Fact]
    public void AnEditedLoadSettingFailsTheLoadWithItsMessage()
    {
        using var dir = new TempDir();
        string path = dir.File("settings.json", """{ "load": { "context": "lots" } }""");
        AppSettings s = new SettingsStore(path).Load();
        Assert.Throws<ArgumentException>(() => s.EngineOptionsFor("m.gguf"));
    }
}

public class LoadPercentTests
{
    [Fact]
    public void TheStatusBarShowsTheLoadPercentage()
    {
        using var dir = new TempDir();
        var host = new FakeEngineHost();
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, new FakeDialogs(), new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        host.State = HostState.Loading;
        shell.Refresh();
        Assert.True(shell.ShowsSpinner); // nothing reported yet
        Assert.False(shell.HasLoadPercent);
        host.LoadFraction = 0.423;
        shell.Refresh();
        Assert.Equal(42.3, shell.LoadPercent);
        Assert.False(shell.ShowsSpinner);
        host.State = HostState.Ready;
        shell.Refresh();
        Assert.Null(shell.LoadPercent);
        Assert.False(shell.ShowsSpinner);
    }
}
