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

namespace DirectLLM.App.ViewModels;

/// <summary>The settings page (docs/design-app.md 3.7): the model options (<see cref="LoadSettings"/>: context,
/// VRAM and RAM limits, device, CPU threads, speculative decoding and debug keys, as dllm's flags,
/// applied at the next load), the models (download folder, model folders, Hugging Face endpoint and token,
/// calibration), the chat's tools and startup. The server's port, key and network access are on the Server page.
/// Folder, tool and startup changes are saved at once; the text fields with Save.</summary>
public sealed partial class SettingsViewModel : ObservableObject
{
    private readonly ShellViewModel _shell;
    private readonly ISecrets _secrets;
    private readonly IDialogs _dialogs;
    private readonly IStartupRegistration _startup;

    public SettingsViewModel(ShellViewModel shell, ServerViewModel server, ISecrets secrets, IDialogs dialogs, IStartupRegistration startup)
    {
        _shell = shell;
        Server = server;
        _secrets = secrets;
        _dialogs = dialogs;
        _startup = startup;
        Reset();
    }

    public ServerViewModel Server { get; }

    private AppSettings Settings => _shell.Settings;

    /// <summary>Raised when the folders the library is built from change (the landing screen surveys again).</summary>
    public event Action? FoldersChanged;

    [ObservableProperty]
    public partial string Context { get; set; } = "";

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
        bool loaded = _shell.IsLoaded;
        CanReload = modelChanged && loaded;
        Message = modelChanged && loaded ? Loc.Get("Settings_SavedLoaded")
            : modelChanged ? Loc.Get("Settings_SavedNextLoad") : Loc.Get("Settings_Saved");
        return Task.CompletedTask;
    }

    /// <summary>Shows <paramref name="load"/> in the model fields.</summary>
    private void ShowLoad(LoadSettings load)
    {
        Context = load.Context ?? "auto";
        Device = load.Device ?? "auto";
        Threads = load.Threads is > 0 and int t ? t.ToString(CultureInfo.InvariantCulture) : "";
        VramLimit = load.VramLimit ?? "";
        RamLimit = load.RamLimit ?? "";
        PrefixCache = load.PrefixCache ?? "auto";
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
            Context = Text(Context) ?? "auto",
            Device = (Text(Device) ?? "auto").ToLowerInvariant(),
            Threads = threads,
            VramLimit = Text(VramLimit),
            RamLimit = Text(RamLimit),
            PrefixCache = Text(PrefixCache),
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
                nameof(LoadSettings.Speculative) => Loc.Get("Settings_ErrorSpeculative"),
                nameof(LoadSettings.Debug) => Loc.Format("Settings_ErrorDebugKeys", e.Message),
                nameof(LoadSettings.Lora) => Loc.Format("Settings_ErrorLora", e.Message),
                _ => $"{e.Field}: {e.Message}.",
            };
            return null;
        }
        return load with
        {
            Context = LoadSettings.ParseContext(load.Context).ToString(),
            VramLimit = LoadSettings.NormalizeSize(load.VramLimit),
            RamLimit = LoadSettings.NormalizeSize(load.RamLimit),
            // auto is the default: stored as no value, so an untouched field does not count as a change.
            PrefixCache = LoadSettings.NormalizePrefixCache(load.PrefixCache) is var pc && pc == "auto" ? null : pc,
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
