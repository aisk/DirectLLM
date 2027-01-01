using System.Collections.Concurrent;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.App.Tests;

/// <summary>The disk tier of the conversation cache in Settings
/// (docs/design-prefix-cache.md, "Cache folder and drive").</summary>
public class PrefixDiskSettingsTests
{
    private const string DefaultDir = @"C:\Users\me\AppData\Local\DirectLLM\prefix-cache";

    private static async Task<(SettingsViewModel Settings, FakePrefixDiskFolders Disk, FakeDialogs Dialogs, SettingsStore Store)> MakeAsync(
        TempDir dir, FakePrefixDiskFolders? disk = null)
    {
        var host = new FakeEngineHost();
        var dialogs = new FakeDialogs();
        var store = new SettingsStore(Path.Combine(dir.Path, "settings.json"), Path.Combine(dir.Path, "models.json"));
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, dialogs, store);
        var secrets = new FakeSecrets();
        var serverView = new ServerViewModel(new FakeServer(), shell, secrets, new FakeClipboard(), ImmediateDispatcher.Instance);
        disk ??= new FakePrefixDiskFolders();
        var settings = new SettingsViewModel(shell, serverView, secrets, dialogs, new NoStartupRegistration(), disk);
        // The page's first look at the folder, so it does not race the test's.
        await settings.DiskRefresh;
        return (settings, disk, dialogs, store);
    }

    /// <summary>The hosts, not the engine, pick the default folder, and mark it so the engine keeps it off a hard
    /// disk; a folder the user names is not marked.</summary>
    [Fact]
    public void TheHostGivesTheEngineTheDefaultFolder()
    {
        EngineOptions byDefault = new LoadSettings().ToEngineOptions();
        Assert.Equal((PrefixDiskCache.DefaultDirectory, true), (byDefault.PrefixCacheDirectory, byDefault.PrefixCacheDefaultFolder));
        EngineOptions chosen = new LoadSettings { PrefixCacheDir = @" D:\cache " }.ToEngineOptions();
        Assert.Equal((@"D:\cache", false), (chosen.PrefixCacheDirectory, chosen.PrefixCacheDefaultFolder));
    }

    [Fact]
    public async Task TheDiskSettingsAreSavedAndReadBack()
    {
        using var dir = new TempDir();
        var (settings, _, _, store) = await MakeAsync(dir);
        Assert.Equal(["Off", "System prompts and tools only", "Conversations too"], settings.DiskModes);
        Assert.Equal(2, settings.DiskModeIndex);
        Assert.True(settings.IsDiskOn);
        Assert.Equal("auto", settings.PrefixCacheDisk);
        Assert.Equal("", settings.PrefixCacheDir);
        Assert.Equal(DefaultDir, settings.DefaultPrefixCacheDir);

        // Untouched, nothing is stored: auto, the default folder and conversations are the defaults.
        await settings.SaveCommand.ExecuteAsync(null);
        LoadSettings load = store.Load().Load;
        Assert.Equal((null, null, null), (load.PrefixCacheDisk, load.PrefixCacheDir, load.PrefixCacheDiskScope));

        settings.DiskModeIndex = 1;
        settings.PrefixCacheDisk = "32g";
        settings.PrefixCacheDir = @" D:\cache ";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Null(settings.Error);
        load = store.Load().Load;
        Assert.Equal(("32G", @"D:\cache", "heads"), (load.PrefixCacheDisk, load.PrefixCacheDir, load.PrefixCacheDiskScope));
        EngineOptions options = store.Load().EngineOptionsFor("m.gguf");
        Assert.Equal(32L << 30, options.PrefixCacheDiskBytes);
        Assert.Equal(@"D:\cache", options.PrefixCacheDirectory);
        Assert.Equal(PrefixDiskScope.Heads, options.PrefixCacheDiskScope);

        var (again, _, _, _) = await MakeAsync(dir);
        Assert.Equal((1, "32G", @"D:\cache"), (again.DiskModeIndex, again.PrefixCacheDisk, again.PrefixCacheDir));

        // Off is the disk size "off"; the size field shows auto again.
        again.DiskModeIndex = 0;
        Assert.False(again.IsDiskOn);
        await again.SaveCommand.ExecuteAsync(null);
        load = store.Load().Load;
        Assert.Equal(("off", null), (load.PrefixCacheDisk, load.PrefixCacheDiskScope));
        Assert.Equal(0, store.Load().EngineOptionsFor("m.gguf").PrefixCacheDiskBytes);
        var (third, _, _, _) = await MakeAsync(dir);
        Assert.Equal((0, "auto"), (third.DiskModeIndex, third.PrefixCacheDisk));

        third.DiskModeIndex = 2;
        third.PrefixCacheDir = "";
        await third.SaveCommand.ExecuteAsync(null);
        load = store.Load().Load;
        Assert.Equal((null, null, null), (load.PrefixCacheDisk, load.PrefixCacheDir, load.PrefixCacheDiskScope));
    }

    /// <summary>The daily write cap: auto is stored as no value, a size is given to the engine, anything else is an
    /// error; what was written today shows beside it.</summary>
    [Fact]
    public async Task TheDailyWriteCapIsSavedAndReadBack()
    {
        using var dir = new TempDir();
        var (settings, disk, _, store) = await MakeAsync(dir);
        Assert.Equal("auto", settings.PrefixCacheDiskWrites);
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Null(store.Load().Load.PrefixCacheDiskWrites);

        settings.PrefixCacheDiskWrites = " 8g ";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Null(settings.Error);
        Assert.Equal("8G", store.Load().Load.PrefixCacheDiskWrites);
        Assert.Equal(8L << 30, store.Load().EngineOptionsFor("m.gguf").PrefixCacheDiskWriteBytes);
        var (again, _, _, _) = await MakeAsync(dir);
        Assert.Equal("8G", again.PrefixCacheDiskWrites);

        settings.PrefixCacheDiskWrites = "off";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Equal("Disk writes per day: auto, or a size such as 32G.", settings.Error);
        Assert.Equal("8G", store.Load().Load.PrefixCacheDiskWrites);

        disk.WrittenToday = 3L << 29;
        settings.PrefixCacheDiskWrites = "8G";
        await settings.RefreshDiskAsync();
        Assert.Equal("1.5 GiB of 8.0 GiB written today", settings.DiskWritesText);
        settings.PrefixCacheDiskWrites = "auto"; // twice the automatic 16 GiB
        await settings.RefreshDiskAsync();
        Assert.Equal("1.5 GiB of 32.0 GiB written today", settings.DiskWritesText);
    }

    /// <summary>The hot-expert preload's switch sits beside the cache settings: on by default (stored as no value),
    /// off stored as false and given to the engine.</summary>
    [Fact]
    public async Task TheHotExpertSwitchIsSavedAndReadBack()
    {
        using var dir = new TempDir();
        var (settings, _, _, store) = await MakeAsync(dir);
        Assert.True(settings.HotExperts);
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Null(store.Load().Load.HotExperts);
        Assert.True(store.Load().EngineOptionsFor("m.gguf").PreloadHotExperts);

        settings.HotExperts = false;
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.False(store.Load().Load.HotExperts);
        Assert.False(store.Load().EngineOptionsFor("m.gguf").PreloadHotExperts);
        var (again, _, _, _) = await MakeAsync(dir);
        Assert.False(again.HotExperts);
    }

    [Fact]
    public async Task TheKvFirstSwitchIsSavedAndReadBack()
    {
        using var dir = new TempDir();
        var (settings, _, _, store) = await MakeAsync(dir);
        Assert.True(settings.KvFirst);
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Null(store.Load().Load.KvFirst);
        Assert.True(store.Load().EngineOptionsFor("m.gguf").KvFirst);

        settings.KvFirst = false;
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.False(store.Load().Load.KvFirst);
        Assert.False(store.Load().EngineOptionsFor("m.gguf").KvFirst);
        var (again, _, _, _) = await MakeAsync(dir);
        Assert.False(again.KvFirst);
    }

    [Fact]
    public async Task TheKvTypeIsSavedAndReadBack()
    {
        using var dir = new TempDir();
        var (settings, _, _, store) = await MakeAsync(dir);
        Assert.Equal("f16", settings.KvType);
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Null(store.Load().Load.KvType);

        settings.KvType = "q8";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Equal("q8", store.Load().Load.KvType);
        Assert.Equal(Runtime.KvType.Q8, store.Load().EngineOptionsFor("m.gguf").KvType);
        var (again, _, _, _) = await MakeAsync(dir);
        Assert.Equal("q8", again.KvType);
    }

    [Fact]
    public async Task TheDiskSizeIsValidated()
    {
        using var dir = new TempDir();
        var (settings, _, _, store) = await MakeAsync(dir);
        settings.PrefixCacheDisk = "lots";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Equal("Disk size: auto, off, or a size such as 16G.", settings.Error);
        Assert.Null(store.Load().Load.PrefixCacheDisk);
        settings.PrefixCacheDisk = "0";
        await settings.SaveCommand.ExecuteAsync(null);
        Assert.Null(settings.Error);
        Assert.Equal("off", store.Load().Load.PrefixCacheDisk);
    }

    [Fact]
    public async Task TheMeasuredSpeedGivesTheRestoreEstimate()
    {
        using var dir = new TempDir();
        var (settings, disk, _, _) = await MakeAsync(dir);
        disk.HardDisk = false;
        await settings.RefreshDiskAsync();
        Assert.Equal("Read speed: not measured yet", settings.DiskSpeedText);
        Assert.False(settings.HasDiskEstimate);
        Assert.Empty(disk.Measures);

        await settings.MeasurePrefixDiskCommand.ExecuteAsync(null);
        Assert.Equal(new List<(string?, bool)> { (null, false) }, disk.Measures);
        Assert.Equal("Read speed: 3.1 GB/s (SSD)", settings.DiskSpeedText);
        // No model loaded: 36 KiB a token.
        double seconds = PrefixDiskCache.RestoreSeconds(20480L * 36 * 1024, 3.1e9);
        Assert.Equal($"Restoring a 20K-token prompt here takes about {seconds.ToString("F1", System.Globalization.CultureInfo.InvariantCulture)} s",
            settings.DiskEstimateText);

        // The loaded model's restore size.
        disk.Restore = 2L << 30;
        await settings.RefreshDiskAsync();
        seconds = PrefixDiskCache.RestoreSeconds(2L << 30, 3.1e9);
        Assert.Equal($"Restoring a 20K-token prompt here takes about {seconds.ToString("F1", System.Globalization.CultureInfo.InvariantCulture)} s",
            settings.DiskEstimateText);

        // A hard disk, slow enough for whole seconds.
        disk.HardDisk = true;
        disk.Speed = 142e6;
        await settings.RefreshDiskAsync();
        await settings.MeasurePrefixDiskCommand.ExecuteAsync(null);
        Assert.Equal("Read speed: 142 MB/s (hard disk)", settings.DiskSpeedText);
        Assert.EndsWith($"about {PrefixDiskCache.RestoreSeconds(2L << 30, 142e6):F0} s", settings.DiskEstimateText);

        // Another folder has not been measured.
        settings.PrefixCacheDir = @"C:\Users\me\cache";
        await settings.RefreshDiskAsync();
        Assert.Equal("Read speed: not measured yet", settings.DiskSpeedText);
        Assert.Equal("", settings.DiskEstimateText);
    }

    [Fact]
    public async Task BrowsingMeasuresTheNewFolder()
    {
        using var dir = new TempDir();
        var (settings, disk, dialogs, _) = await MakeAsync(dir);
        dialogs.PickedFolder = null;
        await settings.BrowsePrefixCacheDirCommand.ExecuteAsync(null);
        Assert.Equal("", settings.PrefixCacheDir);
        Assert.Empty(disk.Measures);

        dialogs.PickedFolder = @"E:\fast";
        await settings.BrowsePrefixCacheDirCommand.ExecuteAsync(null);
        Assert.Equal(@"E:\fast", settings.PrefixCacheDir);
        Assert.Equal(new List<(string?, bool)> { (@"E:\fast", true) }, disk.Measures);
        Assert.StartsWith("Read speed: 3.1 GB/s", settings.DiskSpeedText);
    }

    [Fact]
    public async Task AHardDiskAndAFolderOutsideTheProfileAreCalledOut()
    {
        using var dir = new TempDir();
        var (settings, disk, _, _) = await MakeAsync(dir);
        disk.HardDisk = false;
        await settings.RefreshDiskAsync();
        Assert.False(settings.HasDiskWarning);
        Assert.False(settings.HasDiskOutsideProfile);

        disk.HardDisk = true;
        await settings.RefreshDiskAsync();
        Assert.True(settings.HasDiskWarning);
        Assert.Contains("an SSD is recommended", settings.DiskWarning);
        Assert.Contains("default folder", settings.DiskWarning);

        settings.PrefixCacheDir = @"D:\cache";
        await settings.RefreshDiskAsync();
        Assert.Contains("an SSD is recommended", settings.DiskWarning);
        Assert.DoesNotContain("default folder", settings.DiskWarning);
        Assert.True(settings.HasDiskOutsideProfile);
        Assert.Contains("outside your user profile", settings.DiskOutsideProfileText);

        settings.PrefixCacheDir = @"C:\Users\me\Documents\cache";
        await settings.RefreshDiskAsync();
        Assert.False(settings.HasDiskOutsideProfile);
        settings.PrefixCacheDir = @"C:\Users\meow\cache";
        await settings.RefreshDiskAsync();
        Assert.True(settings.HasDiskOutsideProfile);
    }

    [Fact]
    public async Task TheUseShowsTheBudgetAndTheEnginesFigures()
    {
        using var dir = new TempDir();
        var (settings, disk, _, _) = await MakeAsync(dir);
        disk.Bytes[DefaultDir] = 3L << 29;
        await settings.RefreshDiskAsync();
        Assert.Equal("1.5 GiB of 16.0 GiB in use", settings.DiskUseText);
        settings.PrefixCacheDisk = "4g";
        await settings.RefreshDiskAsync();
        Assert.Equal("1.5 GiB of 4.0 GiB in use", settings.DiskUseText);
        disk.Auto = 0;
        settings.PrefixCacheDisk = "auto";
        await settings.RefreshDiskAsync();
        Assert.Equal("1.5 GiB in use", settings.DiskUseText);

        // The loaded engine on this folder: its budget and its measured rate, without measuring.
        disk.EngineStatus = new PrefixDiskStatus(DefaultDir, 4, 3L << 29, 8L << 30, 2.9e9, 3, 1, 0, true);
        await settings.RefreshDiskAsync();
        Assert.Equal("1.5 GiB of 8.0 GiB in use", settings.DiskUseText);
        Assert.StartsWith("Read speed: 2.9 GB/s", settings.DiskSpeedText);
        Assert.True(settings.HasDiskEstimate);
        Assert.Empty(disk.Measures);
    }

    [Fact]
    public async Task ClearAsksThenClearsTheFolder()
    {
        using var dir = new TempDir();
        var (settings, disk, dialogs, _) = await MakeAsync(dir);
        await settings.RefreshDiskAsync();
        Assert.Equal("Clear (0 B)", settings.DiskClearText);
        Assert.False(settings.ClearPrefixDiskCommand.CanExecute(null));

        disk.Bytes[@"D:\cache"] = 2L << 30;
        settings.PrefixCacheDir = @"D:\cache";
        await settings.RefreshDiskAsync();
        Assert.Equal("Clear (2.0 GiB)", settings.DiskClearText);
        Assert.True(settings.ClearPrefixDiskCommand.CanExecute(null));

        dialogs.Confirm = false;
        await settings.ClearPrefixDiskCommand.ExecuteAsync(null);
        Assert.Empty(disk.Clears);
        Assert.Equal(["Clear the conversation cache on disk?"], dialogs.Confirms);

        dialogs.Confirm = true;
        await settings.ClearPrefixDiskCommand.ExecuteAsync(null);
        Assert.Equal([@"D:\cache"], disk.Clears);
        Assert.Equal("Cleared 2.0 GiB from the conversation cache on disk.", settings.Message);
        Assert.Equal(0, settings.DiskBytes);
        Assert.Equal("Clear (0 B)", settings.DiskClearText);

        disk.Bytes[@"D:\cache"] = 1L << 30;
        disk.ClearFails = true;
        await settings.RefreshDiskAsync();
        await settings.ClearPrefixDiskCommand.ExecuteAsync(null);
        Assert.Equal("Could not clear the folder: locked", settings.Error);
    }
}

/// <summary>The disk folders with set answers: no file is read, written or measured.</summary>
internal sealed class FakePrefixDiskFolders : IPrefixDiskFolders
{
    public string Default { get; set; } = @"C:\Users\me\AppData\Local\DirectLLM\prefix-cache";
    public string UserProfile { get; set; } = @"C:\Users\me";
    public ConcurrentDictionary<string, long> Bytes { get; } = new(StringComparer.OrdinalIgnoreCase);
    public bool? HardDisk { get; set; }
    public double Speed { get; set; } = 3.1e9;
    public long Auto { get; set; } = 16L << 30;
    public long? Restore { get; set; }
    public long WrittenToday { get; set; }
    public bool ClearFails { get; set; }
    public PrefixDiskStatus? EngineStatus { get; set; }
    public List<(string? Dir, bool UseCache)> Measures { get; } = [];
    public List<string> Clears { get; } = [];

    public string Resolve(string? directory) => directory ?? Default;

    public PrefixDiskFolder Stat(string? directory)
    {
        string path = Resolve(directory);
        long bytes = Bytes.GetValueOrDefault(path);
        return new PrefixDiskFolder(path, bytes > 0, bytes, 100L << 30, HardDisk, []) { WrittenToday = WrittenToday };
    }

    public long AutoBudget(string? directory) => Auto;

    public double MeasureReadSpeed(string? directory, bool useCache)
    {
        lock (Measures)
        {
            Measures.Add((directory, useCache));
        }
        return Speed;
    }

    public long Clear(string? directory)
    {
        if (ClearFails)
        {
            throw new IOException("locked");
        }
        string path = Resolve(directory);
        Clears.Add(path);
        long freed = Bytes.GetValueOrDefault(path);
        Bytes[path] = 0;
        return freed;
    }

    public long? RestoreBytes(int tokens) => tokens == 20480 ? Restore : null;
}
