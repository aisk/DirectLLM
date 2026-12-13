using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Security.Cryptography;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Hosting;

namespace DirectLLM.App.ViewModels;

/// <summary>The server as the Server page, the tray and the agents see it (docs/design-app.md 3.8, 6): start and
/// stop, the port, the API key, network access and the endpoint. The server binds to 127.0.0.1, or with Network
/// access to every interface (::) with a key required; the key is kept encrypted.</summary>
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
        // Automatic context aims at agents while the server is on.
        _shell.ServerOn = () => _server.IsRunning;
        _server.Changed += () => _ui.Post(Refresh);
        Refresh();
    }

    public ShellViewModel Shell => _shell;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ToggleText))]
    public partial bool IsRunning { get; private set; }

    /// <summary>A start or stop is under way.</summary>
    [ObservableProperty]
    public partial bool IsStarting { get; private set; }

    /// <summary>"Listening on 127.0.0.1:3556", "Server off", or why it could not start.</summary>
    [ObservableProperty]
    public partial string StatusText { get; private set; } = "";

    [ObservableProperty]
    public partial string? Error { get; private set; }

    public string ToggleText => IsRunning ? Loc.Get("Server_StopServer") : Loc.Get("Server_StartServer");

    /// <summary>The port the server uses (bound while running, else the setting).</summary>
    public int Port => _server.IsRunning ? _server.Port : _shell.Settings.Port;

    /// <summary>The OpenAI endpoint on the bound port while running (the system's choice for port 0), else on the
    /// configured port; always on 127.0.0.1, which reaches the server in both binding modes.</summary>
    public string Endpoint => _server.Endpoint ?? IServerControl.EndpointFor(_shell.Settings.Port);

    /// <summary>The Anthropic base URL (no /v1).</summary>
    public string AnthropicEndpoint => Endpoint[..^"/v1".Length];

    /// <summary>The API key in clear, or null when none is set.</summary>
    public string? ApiKey => _shell.Settings.ApiKey is { } p ? _secrets.Unprotect(p) : null;

    public bool HasApiKey => ApiKey is not null;

    /// <summary>The key masked but for its last four characters, or "None".</summary>
    public string ApiKeyText => ApiKey is { } k ? "••••••••" + k[^Math.Min(4, k.Length)..] : Loc.Get("Server_KeyNone");

    /// <summary>The server listens on every interface (the setting; applies at the next start).</summary>
    public bool NetworkAccess => _shell.Settings.NetworkAccess;

    /// <summary>The addresses other PCs use while Network access is on: this PC's IPv4 and IPv6 addresses (tests
    /// replace the probe).</summary>
    public Func<IEnumerable<IPAddress>> LocalAddresses { get; init; } = ProbeAddresses;

    /// <summary>"http://192.168.1.20:3556/v1" for each LAN address, while Network access is on.</summary>
    public IReadOnlyList<string> NetworkEndpoints => NetworkAccess
        ? [.. LocalAddresses().Select(a => $"http://{(a.AddressFamily == AddressFamily.InterNetworkV6 ? $"[{a}]" : a.ToString())}:{Port}/v1")]
        : [];

    public string NetworkEndpointsText => string.Join("\n", NetworkEndpoints);

    private void Refresh()
    {
        IsRunning = _server.IsRunning;
        Error = _server.Error;
        StatusText = _server.IsRunning
            ? NetworkAccess ? Loc.Format("Server_ListeningEverywhere", _server.Port) : Loc.Format("Server_ListeningOn", IServerControl.Address, _server.Port)
            : _server.Error ?? Loc.Get("Server_Off");
        OnPropertyChanged(nameof(Endpoint));
        OnPropertyChanged(nameof(AnthropicEndpoint));
        OnPropertyChanged(nameof(Port));
        OnPropertyChanged(nameof(ApiKey));
        OnPropertyChanged(nameof(HasApiKey));
        OnPropertyChanged(nameof(ApiKeyText));
        OnPropertyChanged(nameof(NetworkAccess));
        OnPropertyChanged(nameof(NetworkEndpoints));
        OnPropertyChanged(nameof(NetworkEndpointsText));
    }

    /// <summary>Starts the server when it was on last time (at app start).</summary>
    public Task RestoreAsync() => _shell.Settings.ServerOn ? StartAsync() : Task.CompletedTask;

    /// <summary>Raised after the server started (the totals of the request log start again).</summary>
    public event Action? Started;

    [RelayCommand]
    public async Task StartAsync()
    {
        IsStarting = true;
        try
        {
            if (NetworkAccess && ApiKey is null)
            {
                // Network access never runs without a key.
                _shell.Settings.ApiKey = _secrets.Protect(NewKey());
            }
            bool ok = await _server.StartAsync(_shell.Settings.Port, ApiKey, address: NetworkAccess ? IServerControl.AnyAddress : null);
            _shell.Settings.ServerOn = ok;
            _shell.Save();
            if (ok)
            {
                Started?.Invoke();
                if (_shell.Settings.LoadOnServerStart && _shell.LoadNowCommand.CanExecute(null))
                {
                    // Load at server start: enqueued as Load now is; a failure shows as a failed load.
                    _shell.LoadNowCommand.ExecuteAsync(null).Forget("loading the model at server start");
                }
            }
        }
        finally
        {
            IsStarting = false;
            _ui.Post(Refresh);
        }
    }

    [RelayCommand]
    public async Task StopAsync()
    {
        IsStarting = true;
        try
        {
            await _server.StopAsync();
            _shell.Settings.ServerOn = false;
            _shell.Save();
        }
        finally
        {
            IsStarting = false;
            _ui.Post(Refresh);
        }
    }

    [RelayCommand]
    private Task ToggleAsync() => IsRunning ? StopAsync() : StartAsync();

    /// <summary>Restarts a running server so a new port, key or binding applies.</summary>
    public Task ApplyAsync() => _server.IsRunning ? StartAsync() : Task.CompletedTask;

    /// <summary>Sets the port and restarts a running server on it.</summary>
    public async Task SetPortAsync(int port)
    {
        _shell.Settings.Port = port;
        _shell.Save();
        Refresh();
        await ApplyAsync();
    }

    /// <summary>Turns Network access on (generating a key when none is set) or off, and restarts a running server.</summary>
    public async Task SetNetworkAccessAsync(bool on)
    {
        _shell.Settings.NetworkAccess = on;
        if (on && ApiKey is null)
        {
            _shell.Settings.ApiKey = _secrets.Protect(NewKey());
        }
        _shell.Save();
        Refresh();
        await ApplyAsync();
    }

    [RelayCommand]
    private void CopyEndpoint() => _clipboard.SetText(Endpoint);

    [RelayCommand]
    private void CopyAnthropicEndpoint() => _clipboard.SetText(AnthropicEndpoint);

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

    /// <summary>Sets (or with null clears) the key and restarts a running server with it. With Network access on, the
    /// key cannot be cleared.</summary>
    public async Task SetApiKeyAsync(string? key)
    {
        if (key is null && NetworkAccess)
        {
            return;
        }
        _shell.Settings.ApiKey = key is null ? null : _secrets.Protect(key);
        _shell.Save();
        Refresh();
        await ApplyAsync();
    }

    [RelayCommand]
    private Task GenerateApiKeyAsync() => SetApiKeyAsync(NewKey());

    [RelayCommand]
    private Task ClearApiKeyAsync() => SetApiKeyAsync(null);

    /// <summary>A free port at or after <paramref name="from"/> on the loopback address (Try another port).</summary>
    public static int FreePortNear(int from, Func<int, bool>? isFree = null)
    {
        isFree ??= IsFree;
        for (int p = Math.Max(1024, from); p < Math.Min(65535, from + 200); p++)
        {
            if (isFree(p))
            {
                return p;
            }
        }
        return from;
    }

    private static bool IsFree(int port)
    {
        try
        {
            using var listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            return true;
        }
        catch (SocketException)
        {
            return false;
        }
    }

    private static IEnumerable<IPAddress> ProbeAddresses()
    {
        try
        {
            return NetworkInterface.GetAllNetworkInterfaces()
                .Where(n => n.OperationalStatus == OperationalStatus.Up && n.NetworkInterfaceType != NetworkInterfaceType.Loopback)
                .SelectMany(n => n.GetIPProperties().UnicastAddresses.Select(u => u.Address))
                .Where(a => a.AddressFamily == AddressFamily.InterNetwork || (a.AddressFamily == AddressFamily.InterNetworkV6 && !a.IsIPv6LinkLocal))
                .OrderBy(a => a.AddressFamily == AddressFamily.InterNetworkV6)
                .Take(4)
                .ToArray();
        }
        catch (NetworkInformationException)
        {
            return [];
        }
    }
}
