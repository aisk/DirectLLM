using System.Security.Cryptography;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Services;
using DirectLLM.Hosting;

namespace DirectLLM.App.ViewModels;

/// <summary>The server as the tray and the settings page show it (docs/research/gui-design.md 6): start and stop,
/// the endpoint, the API key. The server binds to 127.0.0.1 only; the key is optional and kept encrypted.</summary>
public sealed partial class ServerViewModel : ObservableObject
{
    private readonly IServerControl _server;
    private readonly ShellViewModel _shell;
    private readonly ISecrets _secrets;
    private readonly IClipboard _clipboard;
    private readonly IUiDispatcher _ui;

    public ServerViewModel(IServerControl server, ShellViewModel shell, ISecrets secrets, IClipboard clipboard, IUiDispatcher ui)
    {
        _server = server;
        _shell = shell;
        _secrets = secrets;
        _clipboard = clipboard;
        _ui = ui;
        _server.Changed += () => _ui.Post(Refresh);
        Refresh();
    }

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ToggleText))]
    public partial bool IsRunning { get; private set; }

    /// <summary>"Listening on 127.0.0.1:8080", "Server off", or why it could not start.</summary>
    [ObservableProperty]
    public partial string StatusText { get; private set; } = "";

    [ObservableProperty]
    public partial string? Error { get; private set; }

    public string ToggleText => IsRunning ? "Stop server" : "Start server";

    /// <summary>The endpoint on the bound port while running (the system's choice for port 0), else on the
    /// configured port.</summary>
    public string Endpoint => _server.Endpoint ?? IServerControl.EndpointFor(_shell.Settings.Port);

    /// <summary>The API key in clear, or null when none is set.</summary>
    public string? ApiKey => _shell.Settings.ApiKey is { } p ? _secrets.Unprotect(p) : null;

    public bool HasApiKey => ApiKey is not null;

    private void Refresh()
    {
        IsRunning = _server.IsRunning;
        Error = _server.Error;
        StatusText = _server.IsRunning ? $"Listening on {IServerControl.Address}:{_server.Port}"
            : _server.Error ?? "Server off";
        OnPropertyChanged(nameof(Endpoint));
        OnPropertyChanged(nameof(HasApiKey));
    }

    /// <summary>Starts the server when it was on last time (at app start).</summary>
    public Task RestoreAsync() => _shell.Settings.ServerOn ? StartAsync() : Task.CompletedTask;

    [RelayCommand]
    public async Task StartAsync()
    {
        bool ok = await _server.StartAsync(_shell.Settings.Port, ApiKey);
        _shell.Settings.ServerOn = ok;
        _shell.Save();
        _ui.Post(Refresh);
    }

    [RelayCommand]
    public async Task StopAsync()
    {
        await _server.StopAsync();
        _shell.Settings.ServerOn = false;
        _shell.Save();
        _ui.Post(Refresh);
    }

    [RelayCommand]
    private Task ToggleAsync() => IsRunning ? StopAsync() : StartAsync();

    /// <summary>Restarts a running server so a new port or key applies.</summary>
    public Task ApplyAsync() => _server.IsRunning ? StartAsync() : Task.CompletedTask;

    [RelayCommand]
    private void CopyEndpoint() => _clipboard.SetText(Endpoint);

    [RelayCommand]
    private void CopyApiKey()
    {
        if (ApiKey is { } key)
        {
            _clipboard.SetText(key);
        }
    }

    /// <summary>A new key: 32 random bytes as base64url.</summary>
    public static string NewKey() => Convert.ToBase64String(RandomNumberGenerator.GetBytes(32))
        .TrimEnd('=').Replace('+', '-').Replace('/', '_');

    /// <summary>Sets (or with null clears) the key and restarts a running server with it.</summary>
    public async Task SetApiKeyAsync(string? key)
    {
        _shell.Settings.ApiKey = key is null ? null : _secrets.Protect(key);
        _shell.Save();
        OnPropertyChanged(nameof(ApiKey));
        OnPropertyChanged(nameof(HasApiKey));
        await ApplyAsync();
    }
}
