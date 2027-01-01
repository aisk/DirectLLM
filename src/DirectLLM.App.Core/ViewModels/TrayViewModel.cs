using System.ComponentModel;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Hosting;

namespace DirectLLM.App.ViewModels;

/// <summary>What a tray menu item does.</summary>
public enum TrayAction
{
    None,
    Open,
    LoadNow,
    Unload,
    StartServer,
    StopServer,
    CopyEndpoint,
    CopyApiKey,
    UseModel,
    LaunchAgent,
    MoreModels,
    StartAtSignIn,
    Quit,
}

/// <summary>One line of the tray menu (docs/design-app.md, "Tray icon and menu"). A null <see cref="Text"/> is a
/// separator.</summary>
public sealed record TrayItem(string? Text, TrayAction Action = TrayAction.None, string? Path = null, bool Enabled = true,
    bool? Checked = null)
{
    public static TrayItem Separator { get; } = new((string?)null);
    public bool IsSeparator => Text is null;
}

/// <summary>The icon's look (<see cref="TrayGlyph"/>).</summary>
public enum TrayIconState
{
    /// <summary>The server is off, or there is no model: the empty bottle.</summary>
    Off,
    /// <summary>The server listens with a model (loaded or not): the solid bottle.</summary>
    Serving,
    /// <summary>Loading or generating: the empty bottle with a star.</summary>
    Working,
    /// <summary>The model or the server failed: the empty bottle with an exclamation mark.</summary>
    Error,
}

/// <summary>The tray icon and its menu (docs/design-app.md, "Tray icon and menu"): the model and server state, Open
/// (the Server page), Start or Stop server, Load now or Unload, Copy endpoint and API key, the agents launched from the
/// window (up to 3, in their last folder, and a line for each that needs a restart because the model's window shrank),
/// the models on this PC (up to 5), Start at sign-in and Quit. The menu is rebuilt whenever the shell or the server
/// changes; the app turns it into the native menu.</summary>
public sealed class TrayViewModel
{
    /// <summary>The most models the menu lists.</summary>
    public const int MaxModels = 5;

    private readonly ShellViewModel _shell;
    private readonly ServerViewModel _server;
    private readonly IStartupRegistration _startup;
    private bool _startAtSignIn;

    public TrayViewModel(ShellViewModel shell, ServerViewModel server, IStartupRegistration startup)
    {
        _shell = shell;
        _server = server;
        _startup = startup;
        _shell.PropertyChanged += OnChanged;
        _server.PropertyChanged += OnChanged;
        Rebuild();
    }

    private AgentsViewModel? _agents;

    /// <summary>The Agents page's view model: its launched agents get Launch entries.</summary>
    public AgentsViewModel? Agents
    {
        get => _agents;
        set
        {
            _agents = value;
            if (value is not null)
            {
                value.Launched += Rebuild;
                value.StaleChanged += Rebuild;
            }
            Rebuild();
        }
    }

    public IReadOnlyList<TrayItem> Menu { get; private set; } = [];

    public string ToolTip { get; private set; } = "";

    public TrayIconState IconState { get; private set; }

    /// <summary>Raised after the menu, tooltip or icon changed.</summary>
    public event Action? Changed;

    /// <summary>Open DirectLLM (or a double-click on the icon).</summary>
    public event Action? OpenRequested;

    /// <summary>More models…: the window on the models screen.</summary>
    public event Action? MoreModelsRequested;

    public event Action? QuitRequested;

    /// <summary>The app is quitting, and may still save conversations: Quit is the only item left, and asks not to
    /// wait.</summary>
    public bool IsQuitting
    {
        get;
        set
        {
            field = value;
            Rebuild();
        }
    }

    private void OnChanged(object? sender, PropertyChangedEventArgs e) => Rebuild();

    /// <summary>Reads whether the app starts at sign-in (a Windows call; the menu shows the last answer).</summary>
    public async Task RefreshStartupAsync()
    {
        _startAtSignIn = _startup.IsAvailable && await _startup.IsEnabledAsync();
        Rebuild();
    }

    public void Rebuild()
    {
        string model = _shell.HasModel
            ? Loc.Format("Tray_ModelState", _shell.ModelLine, _shell.StateText.ToLowerInvariant()) : Loc.Get("Shell_NoModel");
        var items = new List<TrayItem>
        {
            new("DirectLLM - " + model, Enabled: false),
            new(_server.StatusText, Enabled: false),
            TrayItem.Separator,
            new(Loc.Get("Tray_Open"), TrayAction.Open),
        };
        items.Add(_server.IsRunning
            ? new(Loc.Get("Tray_StopServer"), TrayAction.StopServer) : new(Loc.Get("Tray_StartServer"), TrayAction.StartServer));
        if (_shell.IsLoaded)
        {
            items.Add(new(Loc.Get("Tray_Unload"), TrayAction.Unload));
        }
        else if (_shell.HasModel)
        {
            items.Add(new(Loc.Get("Tray_LoadNow"), TrayAction.LoadNow, Enabled: _shell.LoadNowCommand.CanExecute(null)));
        }
        items.Add(new(Loc.Get("Tray_CopyEndpoint"), TrayAction.CopyEndpoint));
        if (_server.HasApiKey)
        {
            items.Add(new(Loc.Get("Tray_CopyApiKey"), TrayAction.CopyApiKey));
        }
        items.Add(TrayItem.Separator);
        // Agents launched with a larger window than the model now gives (docs/design.md,
        // "Promised contexts and stale agents").
        IReadOnlyList<AgentLaunch> staleAgents = _agents?.StaleLaunches ?? [];
        foreach (AgentLaunch stale in staleAgents)
        {
            items.Add(new(Loc.Format("Tray_AgentStale", stale.Name), Enabled: false));
        }
        if (_agents?.TrayAgents is { Count: > 0 } agents)
        {
            foreach ((string id, string name, _) in agents)
            {
                items.Add(new(Loc.Format("Tray_Launch", name), TrayAction.LaunchAgent, id));
            }
        }
        if (staleAgents.Count > 0 || _agents?.TrayAgents is { Count: > 0 })
        {
            items.Add(TrayItem.Separator);
        }
        foreach (ModelChoice c in _shell.Choices.Where(c => c.Exists).Take(MaxModels))
        {
            items.Add(new(c.Name, TrayAction.UseModel, c.Path, Checked: c.InUse));
        }
        items.Add(new(Loc.Get("Tray_MoreModels"), TrayAction.MoreModels));
        items.Add(TrayItem.Separator);
        items.Add(new(_startup.IsAvailable ? Loc.Get("Tray_StartAtSignIn") : Loc.Get("Tray_StartAtSignInInstalledOnly"), TrayAction.StartAtSignIn,
            Enabled: _startup.IsAvailable, Checked: _startAtSignIn));
        items.Add(new(Loc.Get("Tray_Quit"), TrayAction.Quit));
        if (IsQuitting)
        {
            items.RemoveRange(0, items.Count - 1);
        }
        Menu = items;
        ToolTip = Trim($"DirectLLM - {model}\n{_server.StatusText}" +
            (_shell.Status.HasSpeed ? $"\n{_shell.Status.SpeedText}" : ""));
        IconState = _shell.Error is not null || _server.Error is not null ? TrayIconState.Error
            : _shell.IsBusy || _shell.State == HostState.Generating ? TrayIconState.Working
            : _shell.HasModel && _server.IsRunning ? TrayIconState.Serving
            : TrayIconState.Off;
        Changed?.Invoke();
    }

    /// <summary>Whether closing the window hides it to the tray (and the app keeps running) instead of quitting:
    /// "keep running in the tray" is on and the server listens or a download runs
    /// (docs/design-app.md, "Lifecycle").</summary>
    public bool HidesOnClose(bool downloading) => _shell.Settings.KeepInTray && (_server.IsRunning || downloading);

    /// <summary>True the first time the window is hidden to the tray (the app then says it is still running).</summary>
    public bool TakeHideNotice()
    {
        if (_shell.Settings.TrayNoticeShown)
        {
            return false;
        }
        _shell.Settings.TrayNoticeShown = true;
        _shell.Save();
        return true;
    }

    /// <summary>A notification-area tooltip holds at most 127 characters.</summary>
    private static string Trim(string text) => text.Length <= 127 ? text : text[..126] + "…";

    /// <summary>Runs a menu item.</summary>
    public async Task RunAsync(TrayItem item)
    {
        if (IsQuitting && item.Action != TrayAction.Quit)
        {
            return; // a double-click on the icon, or a menu that was open
        }
        switch (item.Action)
        {
            case TrayAction.Open:
                OpenRequested?.Invoke();
                break;
            case TrayAction.LoadNow:
                await _shell.LoadNowCommand.ExecuteAsync(null);
                break;
            case TrayAction.Unload:
                await _shell.UnloadCommand.ExecuteAsync(null);
                break;
            case TrayAction.StartServer:
                await _server.StartAsync();
                break;
            case TrayAction.StopServer:
                await _server.RequestStopAsync();
                break;
            case TrayAction.CopyEndpoint:
                _server.CopyEndpointCommand.Execute(null);
                break;
            case TrayAction.CopyApiKey:
                _server.CopyApiKeyCommand.Execute(null);
                break;
            case TrayAction.UseModel when item.Path is { } path:
                // No plan dialog from the tray: the model becomes the one in use and loads at its next use.
                await _shell.UseAsync(path);
                break;
            case TrayAction.LaunchAgent when item.Path is { } id && _agents is not null:
                await _agents.LaunchFromTrayAsync(id);
                break;
            case TrayAction.MoreModels:
                MoreModelsRequested?.Invoke();
                break;
            case TrayAction.StartAtSignIn when _startup.IsAvailable:
                _startAtSignIn = await _startup.SetEnabledAsync(!_startAtSignIn);
                break;
            case TrayAction.Quit:
                QuitRequested?.Invoke();
                break;
        }
        Rebuild();
    }
}
