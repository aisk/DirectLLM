using System.Collections.ObjectModel;
using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.Hosting;
using DirectLLM.Models;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.App.ViewModels;

/// <summary>The settings page (docs/design-app.md, "Settings page"): the model options (<see cref="LoadSettings"/>:
/// context, VRAM and RAM limits, device, CPU threads, speculative decoding and debug keys, as dllm's flags,
/// applied at the next load), the models (download folder, model folders, Hugging Face endpoint and token,
/// calibration), the chat's tools and startup. The server's port, key and network access are on the Server page.
/// Folder, tool and startup changes are saved at once; the text fields with Save.</summary>
public sealed partial class SettingsViewModel : ObservableObject
{
    private readonly ShellViewModel _shell;
    private readonly ISecrets _secrets;
    private readonly IDialogs _dialogs;
    private readonly IStartupRegistration _startup;
    private readonly IPrefixDiskFolders _disk;

    /// <param name="disk">The prefix cache's disk folders; null: <see cref="PrefixDiskFolders"/> with no engine.</param>
    internal SettingsViewModel(ShellViewModel shell, ServerViewModel server, ISecrets secrets, IDialogs dialogs, IStartupRegistration startup,
        IPrefixDiskFolders? disk = null)
    {
        _shell = shell;
        Server = server;
        _secrets = secrets;
        _dialogs = dialogs;
        _startup = startup;
        _disk = disk ?? new PrefixDiskFolders(() => null);
        Reset();
    }

    public ServerViewModel Server { get; }

    private AppSettings Settings => _shell.Settings;

    /// <summary>Raised when the folders the library is built from change (the landing screen surveys again).</summary>
    public event Action? FoldersChanged;

    /// <summary>The Custom context: "auto", "max", "auto:48K" or a token count. Typing in it selects Custom.</summary>
    [ObservableProperty]
    public partial string Context { get; set; } = "";

    // The context choice (docs/design.md, "Agent context in the app").

    internal const int ContextAutomatic = 0, ContextAgents = 1, ContextChat = 2, ContextMax = 3, ContextCustom = 4;

    /// <summary>The choices of Context: Automatic (unset: for agents while the server is on at load, else for chat),
    /// for code agents (<c>auto:agents</c>), for chat (<c>auto</c>), maximum (<c>max</c>), custom.</summary>
    public IReadOnlyList<string> ContextModes { get; } =
    [
        Loc.Get("Settings_ContextAutomatic"), Loc.Get("Settings_ContextAgents"), Loc.Get("Settings_ContextChat"),
        Loc.Get("Settings_ContextMax"), Loc.Get("Settings_ContextCustom"),
    ];

    /// <summary>The index in <see cref="ContextModes"/>.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsContextCustom))]
    public partial int ContextModeIndex { get; set; }

    public bool IsContextCustom => ContextModeIndex == ContextCustom;

    private bool _showingContext;

    partial void OnContextChanged(string value)
    {
        if (!_showingContext && value.Trim().Length > 0)
        {
            ContextModeIndex = ContextCustom;
        }
    }

    /// <summary>The choice and the Custom text of a stored <see cref="LoadSettings.Context"/>.</summary>
    internal static (int Mode, string Text) ContextModeOf(string? stored)
    {
        if (string.IsNullOrWhiteSpace(stored))
        {
            return (ContextAutomatic, "");
        }
        Runtime.ContextSize c;
        try
        {
            c = LoadSettings.ParseContext(stored);
        }
        catch (ArgumentException)
        {
            return (ContextCustom, stored);
        }
        return c switch
        {
            { IsAgents: true } => (ContextAgents, ""),
            { IsPlainAuto: true } => (ContextChat, ""),
            { IsMax: true } => (ContextMax, ""),
            _ => (ContextCustom, stored),
        };
    }

    /// <summary>The stored <see cref="LoadSettings.Context"/> of a choice (null for Automatic).</summary>
    private string? StoredContext(string? custom) => ContextModeIndex switch
    {
        ContextAgents => Runtime.ContextSize.AgentsText,
        ContextChat => "auto",
        ContextMax => "max",
        ContextCustom => custom ?? "auto",
        _ => null,
    };

    /// <summary>auto, cpu, gpu or gpu:N.</summary>
    [ObservableProperty]
    public partial string Device { get; set; } = "";

    /// <summary>Empty for the physical cores.</summary>
    [ObservableProperty]
    public partial string Threads { get; set; } = "";

    [ObservableProperty]
    public partial string VramLimit { get; set; } = "";

    [ObservableProperty]
    public partial string RamLimit { get; set; } = "";

    /// <summary>The prefix cache's RAM: auto, off or a size (<see cref="LoadSettings.PrefixCache"/>).</summary>
    [ObservableProperty]
    public partial string PrefixCache { get; set; } = "auto";

    // Conversation cache on disk (docs/design-prefix-cache.md, "Cache folder and drive").

    internal const int DiskModeOff = 0, DiskModeHeads = 1, DiskModeConversations = 2;

    /// <summary>The choices of "Keep on disk": off, system prompts and tools only, conversations too.</summary>
    public IReadOnlyList<string> DiskModes { get; } =
        [Loc.Get("Settings_DiskOff"), Loc.Get("Settings_DiskHeads"), Loc.Get("Settings_DiskConversations")];

    /// <summary>The index in <see cref="DiskModes"/>: off is <see cref="LoadSettings.PrefixCacheDisk"/> "off", the others
    /// are <see cref="LoadSettings.PrefixCacheDiskScope"/> "heads" and "conversations".</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsDiskOn))]
    public partial int DiskModeIndex { get; set; } = DiskModeConversations;

    public bool IsDiskOn => DiskModeIndex != DiskModeOff;

    /// <summary>The disk tier's size: auto or a size (<see cref="LoadSettings.PrefixCacheDisk"/>).</summary>
    [ObservableProperty]
    public partial string PrefixCacheDisk { get; set; } = "auto";

    /// <summary>The most the disk tier writes in a day: auto or a size (<see cref="LoadSettings.PrefixCacheDiskWrites"/>).</summary>
    [ObservableProperty]
    public partial string PrefixCacheDiskWrites { get; set; } = "auto";

    /// <summary>"1.2 GiB written today": what the folder's processes wrote since midnight UTC.</summary>
    [ObservableProperty]
    public partial string DiskWritesText { get; private set; } = "";

    /// <summary>Conversations before expert speed (<see cref="LoadSettings.KvFirst"/>).</summary>
    [ObservableProperty]
    public partial bool KvFirst { get; set; } = true;

    /// <summary>The KV cache's type, f16 or q8 (<see cref="LoadSettings.KvType"/>, <see cref="KvTypes"/>).</summary>
    [ObservableProperty]
    public partial string KvType { get; set; } = "f16";

    public IReadOnlyList<string> KvTypes { get; } = ["f16", "q8"];

    /// <summary>The hot-expert preload after a load (<see cref="LoadSettings.HotExperts"/>).</summary>
    [ObservableProperty]
    public partial bool HotExperts { get; set; } = true;

    /// <summary>The disk tier's folder; empty for the default (<see cref="LoadSettings.PrefixCacheDir"/>).</summary>
    [ObservableProperty]
    public partial string PrefixCacheDir { get; set; } = "";

    /// <summary>The folder an empty <see cref="PrefixCacheDir"/> means, shown as its placeholder.</summary>
    public string DefaultPrefixCacheDir => _disk.Resolve(null);

    /// <summary>"1.2 GiB of 16.0 GiB in use": the folder's size and the budget.</summary>
    [ObservableProperty]
    public partial string DiskUseText { get; private set; } = "";

    /// <summary>"Read speed: 3.1 GB/s (SSD)", or not measured.</summary>
    [ObservableProperty]
    public partial string DiskSpeedText { get; private set; } = "";

    /// <summary>"Restoring a 20K-token prompt here takes about 0.3 s", or empty before a measurement.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasDiskEstimate))]
    public partial string DiskEstimateText { get; private set; } = "";

    public bool HasDiskEstimate => DiskEstimateText.Length > 0;

    /// <summary>The folder is on a hard disk: an SSD is recommended.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasDiskWarning))]
    public partial string DiskWarning { get; private set; } = "";

    public bool HasDiskWarning => DiskWarning.Length > 0;

    /// <summary>The folder is outside the user's profile: no special protection.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasDiskOutsideProfile))]
    public partial string DiskOutsideProfileText { get; private set; } = "";

    public bool HasDiskOutsideProfile => DiskOutsideProfileText.Length > 0;

    /// <summary>The bytes of cached prompts in the folder (what Clear frees).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(DiskClearText), nameof(CanClearDisk))]
    [NotifyCanExecuteChangedFor(nameof(ClearPrefixDiskCommand))]
    public partial long DiskBytes { get; private set; }

    /// <summary>"Clear (1.2 GiB)".</summary>
    public string DiskClearText => Loc.Format("Settings_DiskClear", Models.Format.Bytes(DiskBytes));

    public bool CanClearDisk => DiskBytes > 0 && !IsDiskBusy;

    /// <summary>Measuring or clearing the folder.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanClearDisk), nameof(CanMeasureDisk))]
    [NotifyCanExecuteChangedFor(nameof(ClearPrefixDiskCommand), nameof(MeasurePrefixDiskCommand))]
    public partial bool IsDiskBusy { get; private set; }

    public bool CanMeasureDisk => !IsDiskBusy;

    /// <summary>The tokens of the prompt the restore estimate is for.</summary>
    internal const int EstimateTokens = 20480;

    /// <summary>A restore's bytes per token when no model is loaded (Qwen3.5-9B).</summary>
    internal const long EstimateBytesPerToken = 36L << 10;

    /// <summary>Measured read speeds by resolved folder (bytes per second).</summary>
    private readonly Dictionary<string, double> _diskSpeeds = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>The look at the folder the page started last (when it opened or saved).</summary>
    internal Task DiskRefresh { get; private set; } = Task.CompletedTask;

    private bool? _diskHard;
    private int _diskGeneration;

    /// <summary>The folder the cache uses for <paramref name="dir"/>; the text itself when it is not a valid path.</summary>
    private string ResolveDisk(string? dir)
    {
        try
        {
            return _disk.Resolve(dir);
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
            return dir ?? "";
        }
    }

    /// <summary>The folder field as the cache would use it.</summary>
    private string? DiskDirectory => PrefixCacheDir.Trim().Length == 0 ? null : PrefixCacheDir.Trim();

    /// <summary>Picks the folder; saved with Save. Its read speed is measured (the volume's cached rate when there is
    /// one).</summary>
    [RelayCommand]
    private async Task BrowsePrefixCacheDirAsync()
    {
        if (await _dialogs.PickFolderAsync() is not { } folder)
        {
            return;
        }
        PrefixCacheDir = folder;
        await RefreshDiskAsync();
        await MeasureDiskAsync(useCache: true);
    }

    /// <summary>Measures the folder's volume again.</summary>
    [RelayCommand(CanExecute = nameof(CanMeasureDisk))]
    private Task MeasurePrefixDiskAsync() => MeasureDiskAsync(useCache: false);

    private async Task MeasureDiskAsync(bool useCache)
    {
        if (IsDiskBusy)
        {
            return;
        }
        string? dir = DiskDirectory;
        string resolved = ResolveDisk(dir);
        IsDiskBusy = true;
        DiskSpeedText = Loc.Get("Settings_DiskMeasuring");
        try
        {
            double speed = await Task.Run(() => _disk.MeasureReadSpeed(dir, useCache));
            if (speed > 0)
            {
                _diskSpeeds[resolved] = speed;
            }
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Error = Loc.Format("Settings_DiskMeasureFailed", e.Message);
        }
        finally
        {
            IsDiskBusy = false;
        }
        ShowDiskSpeed();
    }

    /// <summary>Deletes the cached prompts in the folder, after asking.</summary>
    [RelayCommand(CanExecute = nameof(CanClearDisk))]
    private async Task ClearPrefixDiskAsync()
    {
        string? dir = DiskDirectory;
        string resolved = ResolveDisk(dir);
        if (IsDiskBusy || !await _dialogs.ConfirmAsync(Loc.Get("Settings_DiskClearTitle"),
                Loc.Format("Settings_DiskClearMessage", Models.Format.Bytes(DiskBytes), resolved), Loc.Get("Settings_DiskClearButton")))
        {
            return;
        }
        IsDiskBusy = true;
        try
        {
            long freed = await Task.Run(() => _disk.Clear(dir));
            Error = null;
            Message = Loc.Format("Settings_DiskCleared", Models.Format.Bytes(freed));
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Error = Loc.Format("Settings_DiskClearFailed", e.Message);
        }
        finally
        {
            IsDiskBusy = false;
        }
        await RefreshDiskAsync();
    }

    /// <summary>Reads what the folder of <see cref="PrefixCacheDir"/> holds, its volume's kind and the engine's disk
    /// tier, off the UI thread, and shows them.</summary>
    public async Task RefreshDiskAsync()
    {
        int generation = ++_diskGeneration;
        string? dir = DiskDirectory;
        string resolved = ResolveDisk(dir);
        string size = PrefixCacheDisk, writes = PrefixCacheDiskWrites;
        (PrefixDiskFolder? folder, PrefixDiskStatus? engine, long autoBudget) = await Task.Run(() =>
        {
            PrefixDiskFolder? f = null;
            long auto = 0;
            try
            {
                f = _disk.Stat(dir);
                auto = _disk.AutoBudget(dir);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
            {
            }
            return (f, _disk.EngineStatus, auto);
        });
        if (generation != _diskGeneration)
        {
            return;
        }
        PrefixDiskStatus? same = engine is not null && SamePath(engine.Path, resolved) ? engine : null;
        if (same?.ReadBytesPerSecond is > 0 and double rate && !_diskSpeeds.ContainsKey(resolved))
        {
            _diskSpeeds[resolved] = rate;
        }
        long bytes = folder?.Bytes ?? same?.Bytes ?? 0;
        long budget = same is { BudgetBytes: > 0 } ? same.BudgetBytes
            : ParseDiskSize(size) is { } b ? b
            : autoBudget;
        DiskBytes = bytes;
        DiskUseText = budget > 0
            ? Loc.Format("Settings_DiskUseOf", Models.Format.Bytes(bytes), Models.Format.Bytes(budget))
            : Loc.Format("Settings_DiskUse", Models.Format.Bytes(bytes));
        long written = folder?.WrittenToday ?? same?.WrittenToday ?? 0;
        // The loaded engine's cap, else what these settings give the next one.
        long writeCap = same is { WriteCapBytes: > 0 } ? same.WriteCapBytes : ParseDiskWrites(writes) ?? 2 * budget;
        DiskWritesText = writeCap > 0
            ? Loc.Format("Settings_DiskWrittenOf", Models.Format.Bytes(written), Models.Format.Bytes(writeCap))
            : Loc.Format("Settings_DiskWritten", Models.Format.Bytes(written));
        _diskHard = folder?.HardDisk;
        DiskWarning = _diskHard == true
            ? Loc.Get("Settings_DiskHardDisk") + (dir is null ? " " + Loc.Get("Settings_DiskHardDiskDefault") : "")
            : "";
        DiskOutsideProfileText = IsInside(resolved, _disk.UserProfile) ? "" : Loc.Get("Settings_DiskOutsideProfile");
        ShowDiskSpeed();
    }

    /// <summary>Shows the read speed of the folder and the restore estimate it gives.</summary>
    private void ShowDiskSpeed()
    {
        if (!_diskSpeeds.TryGetValue(ResolveDisk(DiskDirectory), out double speed))
        {
            DiskSpeedText = Loc.Get("Settings_DiskSpeedNone");
            DiskEstimateText = "";
            return;
        }
        string rate = Rate(speed);
        DiskSpeedText = _diskHard switch
        {
            true => Loc.Format("Settings_DiskSpeed", rate, Loc.Get("Settings_DiskKindHdd")),
            false => Loc.Format("Settings_DiskSpeed", rate, Loc.Get("Settings_DiskKindSsd")),
            null => Loc.Format("Settings_DiskSpeedPlain", rate),
        };
        long bytes = _disk.RestoreBytes(EstimateTokens) ?? EstimateTokens * EstimateBytesPerToken;
        double seconds = PrefixDiskCache.RestoreSeconds(bytes, speed);
        DiskEstimateText = Loc.Format("Settings_DiskRestoreEstimate",
            seconds.ToString(seconds >= 10 ? "F0" : "F1", CultureInfo.InvariantCulture));
    }

    /// <summary>"3.1 GB/s", "142 MB/s": decimal units, as drives are rated.</summary>
    internal static string Rate(double bytesPerSecond) => bytesPerSecond >= 1e9
        ? (bytesPerSecond / 1e9).ToString("F1", CultureInfo.InvariantCulture) + " GB/s"
        : (bytesPerSecond / 1e6).ToString("F0", CultureInfo.InvariantCulture) + " MB/s";

    /// <summary>A disk size above 0, or null for auto, off or text that does not parse.</summary>
    private static long? ParseDiskWrites(string s)
    {
        try
        {
            return LoadSettings.ParseDiskWrites(s);
        }
        catch (ArgumentException)
        {
            return null;
        }
    }

    private static long? ParseDiskSize(string s)
    {
        try
        {
            return LoadSettings.ParsePrefixCache(s) is > 0 and long b ? b : null;
        }
        catch (ArgumentException)
        {
            return null;
        }
    }

    private static string Full(string path) => Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));

    private static bool SamePath(string a, string b)
    {
        try
        {
            return string.Equals(Full(a), Full(b), StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
            return false;
        }
    }

    /// <summary>Whether <paramref name="path"/> is <paramref name="folder"/> or inside it.</summary>
    internal static bool IsInside(string path, string folder)
    {
        if (folder.Length == 0)
        {
            return true;
        }
        try
        {
            string p = Full(path), f = Full(folder);
            return string.Equals(p, f, StringComparison.OrdinalIgnoreCase) ||
                   p.StartsWith(f + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase);
        }
        catch (Exception e) when (e is ArgumentException or NotSupportedException or PathTooLongException)
        {
            return true;
        }
    }

    /// <summary>auto, on or off (<see cref="SpeculativeModes"/>).</summary>
    [ObservableProperty]
    public partial string Speculative { get; set; } = "auto";

    public IReadOnlyList<string> SpeculativeModes { get; } = ["auto", "on", "off"];

    /// <summary>Mechanism overrides, <c>key=value</c> separated by commas (<c>dllm dev keys</c> lists them).</summary>
    [ObservableProperty]
    public partial string DebugKeys { get; set; } = "";

    /// <summary>The LoRA adapter applied at load (<see cref="LoadSettings.Lora"/>, the first of them); empty for none.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(LoraText), nameof(HasLora))]
    public partial string LoraPath { get; set; } = "";

    /// <summary>The adapter's scale (1: as trained).</summary>
    [ObservableProperty]
    public partial string LoraScale { get; set; } = "1";

    public bool HasLora => LoraPath.Length > 0;

    public string LoraText => HasLora ? Path.GetFileName(LoraPath) : Loc.Get("Settings_LoraNone");

    /// <summary>Picks the LoRA adapter (a GGUF adapter file); saved with Save.</summary>
    [RelayCommand]
    private async Task ChooseLoraAsync()
    {
        if (await _dialogs.PickFileAsync(".gguf") is { } path)
        {
            LoraPath = path;
        }
    }

    [RelayCommand]
    private void ClearLora() => LoraPath = "";

    [ObservableProperty]
    public partial string HuggingFaceEndpoint { get; set; } = "";

    [ObservableProperty]
    public partial string DownloadFolder { get; private set; } = "";

    public ObservableCollection<string> ModelFolders { get; } = [];

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(TokenText))]
    public partial bool HasToken { get; private set; }

    public string TokenText => HasToken ? Loc.Get("Settings_TokenSet") : Loc.Get("Settings_TokenNone");

    /// <summary>The build's version (<see cref="BuildInfo.Version"/>), shown in About.</summary>
    public string VersionText => $"DirectLLM {BuildInfo.Version}";

    /// <summary>DirectLLM's license (the <c>LICENSE</c> file).</summary>
    public string LicenseText =>"BSD 3-Clause License. Copyright (c) 2026, An Long.";

    /// <summary>The notices file next to the app (<c>THIRD-PARTY-NOTICES.md</c>, copied there by the build).</summary>
    public string NoticesPath { get; init; } = Path.Combine(AppContext.BaseDirectory, NoticesFile);

    public const string NoticesFile = "THIRD-PARTY-NOTICES.md";
    public const string NoticesUrl = "https://github.com/aisk/DirectLLM/blob/master/THIRD-PARTY-NOTICES.md";

    /// <summary>Opens the third-party notices: the file shipped with the app, or the repository's copy online.</summary>
    [RelayCommand]
    private void OpenNotices() => _dialogs.OpenFile(File.Exists(NoticesPath) ? NoticesPath : NoticesUrl);

    /// <summary>The choices of Settings &gt; Language: the Windows display language, then each of
    /// <see cref="AppLanguages.Supported"/> in its own language.</summary>
    public IReadOnlyList<string> LanguageNames { get; } =
        [Loc.Get("Settings_LanguageSystem"), .. AppLanguages.Supported.Select(l => l.Name)];

    /// <summary>The index in <see cref="LanguageNames"/>: 0 for the Windows display language. Saved at once; the
    /// app shows it from the next start.</summary>
    [ObservableProperty]
    public partial int LanguageIndex { get; set; }

    partial void OnLanguageIndexChanged(int value)
    {
        string? tag = value > 0 && value <= AppLanguages.Supported.Count ? AppLanguages.Supported[value - 1].Tag : null;
        if (value >= 0 && Settings.Language != tag)
        {
            Settings.Language = tag;
            _shell.Save();
        }
    }

    [ObservableProperty]
    public partial bool KeepInTray { get; set; }

    partial void OnKeepInTrayChanged(bool value)
    {
        if (Settings.KeepInTray != value)
        {
            Settings.KeepInTray = value;
            _shell.Save();
        }
    }

    /// <summary>Answers may use the built-in tools (applies from the next message).</summary>
    [ObservableProperty]
    public partial bool AllowTools { get; set; }

    partial void OnAllowToolsChanged(bool value)
    {
        if (Settings.ToolsEnabled != value)
        {
            Settings.ToolsEnabled = value;
            _shell.Save();
        }
    }

    /// <summary>With <see cref="AllowTools"/>, the model may fetch web pages.</summary>
    [ObservableProperty]
    public partial bool AllowWebFetch { get; set; }

    partial void OnAllowWebFetchChanged(bool value)
    {
        if (Settings.WebFetchEnabled != value)
        {
            Settings.WebFetchEnabled = value;
            _shell.Save();
        }
    }

    /// <summary>Starting the server also loads the model in use.</summary>
    [ObservableProperty]
    public partial bool LoadOnServerStart { get; set; }

    partial void OnLoadOnServerStartChanged(bool value)
    {
        if (Settings.LoadOnServerStart != value)
        {
            Settings.LoadOnServerStart = value;
            _shell.Save();
        }
    }

    /// <summary>Unload the model after <see cref="IdleMinutes"/> idle minutes (applies with Save).</summary>
    [ObservableProperty]
    public partial bool IdleUnload { get; set; }

    [ObservableProperty]
    public partial string IdleMinutes { get; set; } = "30";

    [ObservableProperty]
    public partial bool StartAtSignIn { get; set; }

    public bool CanStartAtSignIn => _startup.IsAvailable;

    [ObservableProperty]
    public partial string? StartupNote { get; private set; }

    private bool _settingStartup;

    async partial void OnStartAtSignInChanged(bool value)
    {
        if (_settingStartup || !_startup.IsAvailable)
        {
            return;
        }
        bool now = await _startup.SetEnabledAsync(value);
        _settingStartup = true;
        StartAtSignIn = now;
        _settingStartup = false;
        StartupNote = _startup.Note;
    }

    /// <summary>A validation error, or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    public partial string? Error { get; private set; }

    public bool HasError => Error is not null;

    /// <summary>"Saved. The model loads with these settings next time." and the like.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasMessage))]
    public partial string? Message { get; private set; }

    public bool HasMessage => Message is not null;

    /// <summary>The model is loaded: Save offers to reload it so the model options apply now.</summary>
    [ObservableProperty]
    public partial bool CanReload { get; private set; }

    [ObservableProperty]
    public partial bool IsCalibrating { get; private set; }

    /// <summary>Reads the fields from the settings (the page opens, or Cancel).</summary>
    public void Reset()
    {
        ShowLoad(Settings.Load);
        LoadOnServerStart = Settings.LoadOnServerStart;
        IdleUnload = Settings.IdleUnloadMinutes > 0;
        IdleMinutes = (Settings.IdleUnloadMinutes > 0 ? Settings.IdleUnloadMinutes : 30).ToString(CultureInfo.InvariantCulture);
        HuggingFaceEndpoint = Settings.HuggingFaceEndpoint ?? "";
        DownloadFolder = Settings.ModelsFolder ?? ModelLocations.DefaultRoot;
        ModelFolders.Clear();
        foreach (string f in Settings.ModelFolders)
        {
            ModelFolders.Add(f);
        }
        HasToken = Settings.HuggingFaceToken is not null;
        KeepInTray = Settings.KeepInTray;
        LanguageIndex = AppLanguages.Normalize(Settings.Language) is { } language
            ? 1 + AppLanguages.Supported.ToList().FindIndex(l => l.Tag == language) : 0;
        AllowTools = Settings.ToolsEnabled;
        AllowWebFetch = Settings.WebFetchEnabled;
        Error = null;
        Message = null;
        CanReload = false;
        StartupNote = _startup.Note;
        LoadStartupAsync().Forget("reading the startup task");
        DiskRefresh = RefreshDiskAsync();
        DiskRefresh.Forget("reading the prefix cache's folder");
    }

    private async Task LoadStartupAsync()
    {
        bool on = await _startup.IsEnabledAsync();
        _settingStartup = true;
        StartAtSignIn = on;
        _settingStartup = false;
    }

    /// <summary>Checks and saves the text fields. Model options apply at the next load.</summary>
    [RelayCommand]
    private Task SaveAsync()
    {
        Message = null;
        if (ReadLoad() is not { } load)
        {
            return Task.CompletedTask;
        }
        if (!int.TryParse(IdleMinutes.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out int idle) || idle is < 1 or > 1440)
        {
            Error = Loc.Get("Settings_ErrorIdleMinutes");
            return Task.CompletedTask;
        }
        string? endpoint = HuggingFaceEndpoint.Trim().TrimEnd('/');
        if (endpoint.Length == 0)
        {
            endpoint = null;
        }
        else if (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? uri) || uri.Scheme is not ("https" or "http"))
        {
            Error = Loc.Get("Settings_ErrorEndpoint");
            return Task.CompletedTask;
        }
        Error = null;
        bool modelChanged = !SameLoad(load, Settings.Load);
        Settings.Load = load;
        Settings.HuggingFaceEndpoint = endpoint;
        Settings.IdleUnloadMinutes = IdleUnload ? idle : 0;
        _shell.Save();
        IdleMinutes = idle.ToString(CultureInfo.InvariantCulture);
        ShowLoad(load);
        DiskRefresh = RefreshDiskAsync();
        DiskRefresh.Forget("reading the prefix cache's folder");
        bool loaded = _shell.IsLoaded;
        CanReload = modelChanged && loaded;
        Message = modelChanged && loaded ? Loc.Get("Settings_SavedLoaded")
            : modelChanged ? Loc.Get("Settings_SavedNextLoad") : Loc.Get("Settings_Saved");
        return Task.CompletedTask;
    }

    /// <summary>Shows <paramref name="load"/> in the model fields.</summary>
    private void ShowLoad(LoadSettings load)
    {
        (int mode, string text) = ContextModeOf(load.Context);
        _showingContext = true;
        Context = text;
        _showingContext = false;
        ContextModeIndex = mode;
        Device = load.Device ?? "auto";
        Threads = load.Threads is > 0 and int t ? t.ToString(CultureInfo.InvariantCulture) : "";
        VramLimit = load.VramLimit ?? "";
        RamLimit = load.RamLimit ?? "";
        PrefixCache = load.PrefixCache ?? "auto";
        bool diskOff = load.PrefixCacheDisk?.Trim().ToLowerInvariant() is "off" or "0";
        DiskModeIndex = diskOff ? DiskModeOff
            : load.PrefixCacheDiskScope?.Trim().ToLowerInvariant() == "heads" ? DiskModeHeads : DiskModeConversations;
        PrefixCacheDisk = diskOff ? "auto" : load.PrefixCacheDisk ?? "auto";
        PrefixCacheDiskWrites = load.PrefixCacheDiskWrites ?? "auto";
        PrefixCacheDir = load.PrefixCacheDir ?? "";
        KvType = load.KvType?.Trim().ToLowerInvariant() ?? "f16";
        HotExperts = load.HotExperts ?? true;
        KvFirst = load.KvFirst ?? true;
        Speculative = load.Speculative ?? "auto";
        DebugKeys = string.Join(", ", load.Debug);
        LoraPath = load.Lora.FirstOrDefault()?.Path ?? "";
        LoraScale = (load.Lora.FirstOrDefault()?.Scale ?? 1f).ToString(CultureInfo.InvariantCulture);
    }

    /// <summary>The model fields as <see cref="LoadSettings"/> (normalized: "32k" is "32768", "8g" is "8G"), or null
    /// with <see cref="Error"/> set for the first field <see cref="LoadSettings.Validate"/> rejects.</summary>
    private LoadSettings? ReadLoad()
    {
        static string? Text(string s) => s.Trim().Length == 0 ? null : s.Trim();
        int? threads = null;
        if (Text(Threads) is { } t)
        {
            if (!int.TryParse(t, NumberStyles.None, CultureInfo.InvariantCulture, out int n) || n < 1)
            {
                Error = Loc.Get("Settings_ErrorThreads");
                return null;
            }
            threads = n;
        }
        float loraScale = 1f;
        if (Text(LoraScale) is { } ls &&
            !float.TryParse(ls, NumberStyles.Float, CultureInfo.InvariantCulture, out loraScale))
        {
            Error = Loc.Get("Settings_ErrorLoraScale");
            return null;
        }
        var load = Settings.Load with
        {
            Context = StoredContext(Text(Context)),
            Device = (Text(Device) ?? "auto").ToLowerInvariant(),
            Threads = threads,
            VramLimit = Text(VramLimit),
            RamLimit = Text(RamLimit),
            PrefixCache = Text(PrefixCache),
            PrefixCacheDisk = DiskModeIndex == DiskModeOff ? "off" : Text(PrefixCacheDisk),
            PrefixCacheDiskScope = DiskModeIndex == DiskModeHeads ? "heads" : null,
            PrefixCacheDiskWrites = Text(PrefixCacheDiskWrites),
            PrefixCacheDir = Text(PrefixCacheDir),
            KvFirst = KvFirst ? null : false,
            KvType = KvType == "f16" ? null : KvType, // f16 is the default: stored as no value
            HotExperts = HotExperts ? null : false, // on is the default: stored as no value
            Speculative = (Text(Speculative) ?? "auto").ToLowerInvariant(),
            Debug = Runtime.DebugKeys.Split(DebugKeys).ToArray(),
            Lora = Text(LoraPath) is { } lora
                ? [new LoraSetting { Path = lora, Scale = loraScale }, .. Settings.Load.Lora.Skip(1)]
                : [],
        };
        if (load.Validate().FirstOrDefault() is { } e)
        {
            Error = e.Field switch
            {
                nameof(LoadSettings.Context) => Loc.Get("Settings_ErrorContext"),
                nameof(LoadSettings.Device) => Loc.Get("Settings_ErrorDevice"),
                nameof(LoadSettings.VramLimit) => Loc.Get("Settings_ErrorVramLimit"),
                nameof(LoadSettings.RamLimit) => Loc.Get("Settings_ErrorRamLimit"),
                nameof(LoadSettings.PrefixCache) => Loc.Get("Settings_ErrorPrefixCache"),
                nameof(LoadSettings.PrefixCacheDisk) => Loc.Get("Settings_ErrorPrefixCacheDisk"),
                nameof(LoadSettings.PrefixCacheDiskWrites) => Loc.Get("Settings_ErrorDiskWrites"),
                nameof(LoadSettings.Speculative) => Loc.Get("Settings_ErrorSpeculative"),
                nameof(LoadSettings.Debug) => Loc.Format("Settings_ErrorDebugKeys", e.Message),
                nameof(LoadSettings.Lora) => Loc.Format("Settings_ErrorLora", e.Message),
                _ => $"{e.Field}: {e.Message}.",
            };
            return null;
        }
        return load with
        {
            Context = load.Context is null ? null : LoadSettings.ParseContext(load.Context).ToString(),
            VramLimit = LoadSettings.NormalizeSize(load.VramLimit),
            RamLimit = LoadSettings.NormalizeSize(load.RamLimit),
            // auto is the default: stored as no value, so an untouched field does not count as a change.
            PrefixCache = LoadSettings.NormalizePrefixCache(load.PrefixCache) is var pc && pc == "auto" ? null : pc,
            PrefixCacheDisk = LoadSettings.NormalizePrefixCache(load.PrefixCacheDisk) is var pd && pd == "auto" ? null : pd,
            PrefixCacheDiskWrites = LoadSettings.ParseDiskWrites(load.PrefixCacheDiskWrites) is null
                ? null : load.PrefixCacheDiskWrites!.Trim().ToUpperInvariant(),
        };
    }

    private static bool SameLoad(LoadSettings a, LoadSettings b) =>
        a with { Debug = Array.Empty<string>(), Lora = Array.Empty<LoraSetting>() } ==
        b with { Debug = Array.Empty<string>(), Lora = Array.Empty<LoraSetting>() } &&
        a.Debug.SequenceEqual(b.Debug) && a.Lora.SequenceEqual(b.Lora);

    /// <summary>Unloads the model and loads it again with the saved options.</summary>
    [RelayCommand]
    private async Task ReloadAsync()
    {
        CanReload = false;
        IEngineHost host = _shell.Host;
        await host.UnloadAsync();
        try
        {
            await host.LoadAsync();
            Message = Loc.Get("Settings_Reloaded");
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Message = null;
            Error = Loc.Format("Settings_ReloadFailed", e.Message);
        }
    }

    [RelayCommand]
    private async Task ChangeDownloadFolderAsync()
    {
        if (await _dialogs.PickFolderAsync() is not { } folder)
        {
            return;
        }
        Settings.ModelsFolder = string.Equals(folder, ModelLocations.DefaultRoot, StringComparison.OrdinalIgnoreCase) ? null : folder;
        _shell.Save();
        DownloadFolder = folder;
        FoldersChanged?.Invoke();
    }

    /// <summary>The folder of the app's log and crash records (<see cref="AppLog.Folder"/>), or null when the app
    /// does not log.</summary>
    public string? LogFolder { get; init; } = AppLog.Folder;

    public bool HasLogFolder => LogFolder is not null;

    [RelayCommand]
    private void OpenLogFolder()
    {
        if (LogFolder is { } folder)
        {
            Directory.CreateDirectory(folder);
            _dialogs.OpenFolder(folder);
        }
    }

    [RelayCommand]
    private void OpenDownloadFolder()
    {
        Directory.CreateDirectory(DownloadFolder);
        _dialogs.OpenFolder(DownloadFolder);
    }

    /// <summary>Adds a folder with models the user already has.</summary>
    [RelayCommand]
    public async Task AddModelFolderAsync()
    {
        if (await _dialogs.PickFolderAsync() is not { } folder)
        {
            return;
        }
        AddModelFolder(folder);
    }

    internal void AddModelFolder(string folder)
    {
        if (!Settings.ModelFolders.Contains(folder, StringComparer.OrdinalIgnoreCase))
        {
            Settings.ModelFolders.Add(folder);
            ModelFolders.Add(folder);
        }
        Settings.ModelFoldersOffered = true;
        _shell.Save();
        FoldersChanged?.Invoke();
    }

    [RelayCommand]
    private void RemoveModelFolder(string folder)
    {
        Settings.ModelFolders.RemoveAll(f => string.Equals(f, folder, StringComparison.OrdinalIgnoreCase));
        ModelFolders.Remove(folder);
        _shell.Save();
        FoldersChanged?.Invoke();
    }

    [RelayCommand]
    private async Task SetTokenAsync()
    {
        if (await _dialogs.PromptAsync(Loc.Get("Settings_TokenPrompt"), "") is { } token && token.Trim().Length > 0)
        {
            Settings.HuggingFaceToken = _secrets.Protect(token.Trim());
            _shell.Save();
            HasToken = true;
        }
    }

    [RelayCommand]
    private void ClearToken()
    {
        Settings.HuggingFaceToken = null;
        _shell.Save();
        HasToken = false;
    }

    /// <summary>The token in clear, or null.</summary>
    public string? Token => Settings.HuggingFaceToken is { } p ? _secrets.Unprotect(p) : null;

    /// <summary>Removes every agent configuration the app wrote (before uninstalling); set by the app to the Agents
    /// page's Revert all.</summary>
    public Func<Task<string>>? RemoveAgentConfigs { get; set; }

    [RelayCommand]
    private async Task RemoveAllAgentConfigsAsync()
    {
        if (RemoveAgentConfigs is null)
        {
            return;
        }
        if (!await _dialogs.ConfirmAsync(Loc.Get("Settings_RemoveAgentConfigsTitle"),
                Loc.Get("Settings_RemoveAgentConfigsMessage"), Loc.Get("Settings_RemoveAgentConfigsButton")))
        {
            return;
        }
        Error = null;
        Message = await RemoveAgentConfigs();
    }

    /// <summary>Measures this PC again (the cost model the planner and the recommendations use).</summary>
    [RelayCommand]
    private async Task CalibrateAsync()
    {
        IsCalibrating = true;
        Message = Loc.Get("Settings_Calibrating");
        try
        {
            bool measured = await _shell.Host.CalibrateAsync();
            Message = measured ? Loc.Get("Settings_Calibrated") : Loc.Get("Settings_CalibratedAlready");
            FoldersChanged?.Invoke();
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Message = null;
            Error = Loc.Format("Settings_CalibrationFailed", e.Message);
        }
        finally
        {
            IsCalibrating = false;
        }
    }
}
