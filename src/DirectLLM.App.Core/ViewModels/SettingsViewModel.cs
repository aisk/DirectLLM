using System.Collections.ObjectModel;
using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.Hosting;
using DirectLLM.Models;
using DirectLLM.Runtime;

namespace DirectLLM.App.ViewModels;

/// <summary>The settings page (docs/research/gui-design.md 3.7): the model options (context, VRAM and RAM limits,
/// applied at the next load), the models (download folder, model folders, Hugging Face endpoint and token,
/// calibration), the server (port, API key, endpoint) and startup. Folder and key changes are saved at once; the text
/// fields with Save.</summary>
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

    [ObservableProperty]
    public partial string VramLimit { get; set; } = "";

    [ObservableProperty]
    public partial string RamLimit { get; set; } = "";

    [ObservableProperty]
    public partial string Port { get; set; } = "";

    [ObservableProperty]
    public partial string HuggingFaceEndpoint { get; set; } = "";

    [ObservableProperty]
    public partial string DownloadFolder { get; private set; } = "";

    public ObservableCollection<string> ModelFolders { get; } = [];

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(TokenText))]
    public partial bool HasToken { get; private set; }

    public string TokenText => HasToken ? "A token is set" : "None (only needed for gated repositories)";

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
        Context = Settings.Context;
        VramLimit = Settings.VramLimit ?? "";
        RamLimit = Settings.RamLimit ?? "";
        Port = Settings.Port.ToString(CultureInfo.InvariantCulture);
        HuggingFaceEndpoint = Settings.HuggingFaceEndpoint ?? "";
        DownloadFolder = Settings.ModelsFolder ?? ModelLibrary.DefaultRoot;
        ModelFolders.Clear();
        foreach (string f in Settings.ModelFolders)
        {
            ModelFolders.Add(f);
        }
        HasToken = Settings.HuggingFaceToken is not null;
        KeepInTray = Settings.KeepInTray;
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

    /// <summary>Checks and saves the text fields. Model options apply at the next load; a running server restarts on
    /// a new port.</summary>
    [RelayCommand]
    private async Task SaveAsync()
    {
        Message = null;
        string context = Context.Trim().Length == 0 ? "auto" : Context.Trim();
        try
        {
            context = ContextSize.Parse(context).ToString();
        }
        catch (ArgumentException)
        {
            Error = "Context: auto, max, or a number of tokens such as 8192 or 32K.";
            return;
        }
        if (!TrySize(VramLimit, out string? vram))
        {
            Error = "VRAM limit: empty for none, or a size such as 8G.";
            return;
        }
        if (!TrySize(RamLimit, out string? ram))
        {
            Error = "RAM limit: empty for none, or a size such as 16G.";
            return;
        }
        if (!int.TryParse(Port.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out int port) || port is < 1024 or > 65535)
        {
            Error = "Port: a number from 1024 to 65535.";
            return;
        }
        string? endpoint = HuggingFaceEndpoint.Trim().TrimEnd('/');
        if (endpoint.Length == 0)
        {
            endpoint = null;
        }
        else if (!Uri.TryCreate(endpoint, UriKind.Absolute, out Uri? uri) || uri.Scheme is not ("https" or "http"))
        {
            Error = "Hugging Face endpoint: empty for the default, or a URL such as https://huggingface.co.";
            return;
        }
        Error = null;
        bool modelChanged = context != Settings.Context || vram != Settings.VramLimit || ram != Settings.RamLimit;
        bool portChanged = port != Settings.Port;
        Settings.Context = context;
        Settings.VramLimit = vram;
        Settings.RamLimit = ram;
        Settings.Port = port;
        Settings.HuggingFaceEndpoint = endpoint;
        _shell.Save();
        Context = context;
        Port = port.ToString(CultureInfo.InvariantCulture);
        bool loaded = _shell.IsLoaded;
        CanReload = modelChanged && loaded;
        Message = modelChanged && loaded ? "Saved. The loaded model keeps its settings until it loads again."
            : modelChanged ? "Saved. The model loads with these settings." : "Saved.";
        if (portChanged)
        {
            await Server.ApplyAsync();
        }
    }

    private static bool TrySize(string text, out string? value)
    {
        value = null;
        string t = text.Trim();
        if (t.Length == 0)
        {
            return true;
        }
        try
        {
            if (ByteSize.Parse(t) <= 0)
            {
                return false;
            }
        }
        catch (ArgumentException)
        {
            return false;
        }
        value = t.ToUpperInvariant();
        return true;
    }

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
            Message = "Reloaded with the new settings.";
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Message = null;
            Error = $"The model did not load: {e.Message}";
        }
    }

    [RelayCommand]
    private async Task ChangeDownloadFolderAsync()
    {
        if (await _dialogs.PickFolderAsync() is not { } folder)
        {
            return;
        }
        Settings.ModelsFolder = string.Equals(folder, ModelLibrary.DefaultRoot, StringComparison.OrdinalIgnoreCase) ? null : folder;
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
        if (await _dialogs.PromptAsync("Hugging Face access token", "") is { } token && token.Trim().Length > 0)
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

    [RelayCommand]
    private Task GenerateApiKeyAsync() => Server.SetApiKeyAsync(ServerViewModel.NewKey());

    [RelayCommand]
    private Task ClearApiKeyAsync() => Server.SetApiKeyAsync(null);

    /// <summary>Measures this PC again (the cost model the planner and the recommendations use).</summary>
    [RelayCommand]
    private async Task CalibrateAsync()
    {
        IsCalibrating = true;
        Message = "Measuring this PC…";
        try
        {
            bool measured = await _shell.Host.CalibrateAsync();
            Message = measured ? "This PC is calibrated." : "This PC is calibrated already (`dllm calibrate` measures again).";
            FoldersChanged?.Invoke();
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Message = null;
            Error = $"Calibration failed: {e.Message}";
        }
        finally
        {
            IsCalibrating = false;
        }
    }
}
