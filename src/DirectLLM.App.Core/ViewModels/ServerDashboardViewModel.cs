using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Agents;
using DirectLLM.App.Services;
using DirectLLM.Hosting;

namespace DirectLLM.App.ViewModels;

/// <summary>One row of the Server page's request log, as text.</summary>
public sealed class RequestRowViewModel(RequestRow row)
{
    public RequestRow Row { get; } = row;

    public string Time => Row.Time.ToLocalTime().ToString("HH:mm:ss", CultureInfo.InvariantCulture);
    public string Client => Row.Client;
    public string Endpoint => Row.Endpoint;
    public bool Failed => Row.Failed;
    public bool IsRunning => Row.IsRunning;

    public string Status => Row.IsRunning ? Row.Phase switch
    {
        RequestPhase.Queued => "waiting",
        RequestPhase.Loading => "loading",
        RequestPhase.Prefill => "reading",
        _ => "writing",
    } : Row.Endpoint == "chat" ? (Row.Failed ? "failed" : "done") : Row.Status.ToString(CultureInfo.InvariantCulture);

    /// <summary>"18.4K prompt (17.9K cached)".</summary>
    public string Prompt => Row.PromptTokens == 0 ? "" :
        Row.CachedTokens > 0 ? $"{Count(Row.PromptTokens)} prompt ({Count(Row.CachedTokens)} cached)" : $"{Count(Row.PromptTokens)} prompt";

    /// <summary>"412 tok · 47.3 tok/s · 9.8 s · tool_use", or the error code.</summary>
    public string Detail
    {
        get
        {
            var parts = new List<string>();
            if (Row.OutputTokens > 0)
            {
                parts.Add($"{Count(Row.OutputTokens)} tok");
            }
            if (Row.DecodeTokensPerSecond > 0)
            {
                parts.Add(string.Create(CultureInfo.InvariantCulture, $"{Row.DecodeTokensPerSecond:F1} tok/s"));
            }
            if (!Row.IsRunning)
            {
                parts.Add(string.Create(CultureInfo.InvariantCulture, $"{Row.Duration.TotalSeconds:F1} s"));
            }
            if ((Row.ErrorCode ?? Row.FinishReason) is { } end)
            {
                parts.Add(end);
            }
            return string.Join(" · ", parts);
        }
    }

    public string? Error => Row.ErrorMessage;
    public bool HasError => Row.ErrorMessage is not null;

    /// <summary>1234 as "1234", 18412 as "18.4K", 1.9 million as "1.9M".</summary>
    public static string Count(long n) => n switch
    {
        >= 1_000_000 => string.Create(CultureInfo.InvariantCulture, $"{n / 1_000_000.0:0.#}M"),
        >= 10_000 => string.Create(CultureInfo.InvariantCulture, $"{n / 1000.0:0.#}K"),
        _ => n.ToString(CultureInfo.InvariantCulture),
    };
}

/// <summary>The Server page (docs/design-app.md 3.8): the server card (start, stop, the failure and Try another
/// port), the model card (the model in use, its state, capabilities, the context warning and Use 64K), the Connect
/// card (base URLs, model id, key, port, Network access), the Now card and the request log. It reads the request
/// log on the window's one-second timer (<see cref="Tick"/>), which stops while the window is hidden.</summary>
public sealed partial class ServerDashboardViewModel : ObservableObject
{
    private readonly ServerViewModel _server;
    private readonly ShellViewModel _shell;
    private readonly IDialogs _dialogs;
    private readonly IClipboard _clipboard;
    private readonly IUiDispatcher _ui;
    private int _version = -1;
    private string? _capabilitiesFor;
    private string? _plannedFor;

    public ServerDashboardViewModel(ServerViewModel server, IDialogs dialogs, IClipboard clipboard, IUiDispatcher ui, LandingViewModel? landing = null)
    {
        _server = server;
        _shell = server.Shell;
        _dialogs = dialogs;
        _clipboard = clipboard;
        _ui = ui;
        Landing = landing;
        _server.PropertyChanged += OnChanged;
        _shell.PropertyChanged += OnChanged;
        _server.Started += Requests.ResetTotals;
        if (landing is not null)
        {
            landing.Picks.CollectionChanged += (_, _) => PickChanged();
            landing.PropertyChanged += (_, e) =>
            {
                if (e.PropertyName == nameof(LandingViewModel.Starter))
                {
                    PickChanged();
                }
            };
        }
        Port = _server.Port.ToString(CultureInfo.InvariantCulture);
        Refresh();
        Tick();
    }

    public ServerViewModel Server => _server;
    public ShellViewModel Shell => _shell;
    public RequestLog Requests => _shell.Requests;
    public LandingViewModel? Landing { get; }

    /// <summary>Port checks for Try another port (tests replace it).</summary>
    public Func<int, bool>? PortIsFree { get; init; }

    /// <summary>Called after the port or the key changed: the Agents page offers to update the configurations that
    /// recorded the old values.</summary>
    public Func<Task>? EndpointChanged { get; set; }

    /// <summary>Opens a page (Open Agents, More models).</summary>
    public event Action<AppPage>? NavigateRequested;

    private void OnChanged(object? sender, PropertyChangedEventArgs e) => Refresh();

    private void PickChanged()
    {
        OnPropertyChanged(nameof(TopPick));
        OnPropertyChanged(nameof(HasTopPick));
        OnPropertyChanged(nameof(TopPickText));
        OnPropertyChanged(nameof(TopPickAction));
    }

    // ---- The server card ----

    /// <summary>"Server is off", "Starting…", "Server is running", or the failure.</summary>
    [ObservableProperty]
    public partial string ServerState { get; private set; } = "";

    /// <summary>off, listening, serving, failed: the dot beside Server in the side pane.</summary>
    [ObservableProperty]
    public partial ServerDot Dot { get; private set; }

    public bool HasServerError => _server.Error is not null && !_server.IsRunning;

    public string ToggleText => _server.IsRunning ? "Stop" : "Start";

    // ---- The model card ----

    [ObservableProperty]
    public partial string ModelLine { get; private set; } = "";

    [ObservableProperty]
    public partial string ModelDetail { get; private set; } = "";

    /// <summary>No model is in use: the Get a model card shows instead.</summary>
    public bool ShowGetModel => !_shell.HasModel;

    public bool ShowModel => _shell.HasModel;

    /// <summary>The model's file is gone.</summary>
    public bool ModelMissing => _shell.ModelPath is { } p && !File.Exists(p);

    /// <summary>The top recommendation for the Get a model card (the Models page's first pick, else the starter).</summary>
    public PickViewModel? TopPick => Landing?.Picks.FirstOrDefault() ?? Landing?.Starter;

    public bool HasTopPick => TopPick is not null;

    /// <summary>"Qwen3 8B Q4_K_M · 5.0 GB download · about 40 tok/s".</summary>
    public string TopPickText => TopPick is { } p ? string.Join(" · ", new[] { p.Name, p.Size, p.Speed }.Where(x => x.Length > 0)) : "";

    public string TopPickAction => TopPick?.Action ?? "";

    [RelayCommand]
    private Task GetTopPickAsync() => TopPick?.GoCommand.ExecuteAsync(null) ?? Task.CompletedTask;

    /// <summary>The chat template takes tool definitions (read from the GGUF without loading); null: not known.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ToolsText))]
    public partial bool? TakesTools { get; private set; }

    public string ToolsText => TakesTools switch { true => "tools: yes", false => "tools: no", _ => "tools: ?" };

    public string ImagesText => _shell.ModelPath is { } p && _shell.Settings.Mmproj.ContainsKey(p) ? "images: yes" : "images: no";

    /// <summary>The loaded model's context, else the plan's for the model in use, or null.</summary>
    [ObservableProperty]
    public partial int? Context { get; private set; }

    /// <summary>"Code agents need a larger context (32K or more)." while the context is below
    /// <see cref="AgentCatalog.WarnContext"/>; null otherwise.</summary>
    public string? ContextWarning => Context is { } c && c < AgentCatalog.WarnContext
        ? $"This model runs with a {c / 1024}K context. Code agents need a larger one (32K or more)."
        : null;

    public bool HasContextWarning => ContextWarning is not null;

    // ---- The Now card ----

    [ObservableProperty]
    public partial string NowLine { get; private set; } = "";

    [ObservableProperty]
    public partial string TotalsLine { get; private set; } = "";

    public string MemoryLine => string.Join(" · ", new[] { _shell.Status.VramText, _shell.Status.RamText }.Where(s => s.Length > 0));

    // ---- The request log ----

    public ObservableCollection<RequestRowViewModel> Rows { get; } = [];

    public bool HasRows => Rows.Count > 0;

    // ---- Connect ----

    [ObservableProperty]
    public partial string Port { get; set; }

    public string ModelId => AgentCatalog.ModelAlias;

    /// <summary>The real model id, for the alias's tooltip.</summary>
    public string RealModelId => _shell.ModelPath is { } p ? $"Any model name works; {ModelId} is the stable one. The model in use: {Gguf.GgufFile.ModelName(p)}" : "Any model name works";

    [ObservableProperty]
    public partial string? PortError { get; private set; }

    private void Refresh()
    {
        ServerState = _server.IsStarting ? (_server.IsRunning ? "Stopping…" : "Starting…")
            : _server.IsRunning ? "Server is running"
            : _server.Error ?? "Server is off";
        Dot = _server.Error is not null && !_server.IsRunning ? ServerDot.Failed
            : !_server.IsRunning ? ServerDot.Off
            : Requests.Active is not null || _shell.State == HostState.Generating ? ServerDot.Serving
            : ServerDot.Listening;
        OnPropertyChanged(nameof(HasServerError));
        OnPropertyChanged(nameof(ToggleText));
        ModelLine = _shell.HasModel ? $"{_shell.ModelName} · {_shell.StateText}" : "No model";
        ModelDetail = ModelMissing ? "File not found: choose another model."
            : _shell.State switch
            {
                HostState.Ready or HostState.Generating when _shell.Host.Loaded is { } l => $"{l.Placement} · ctx {l.ContextSize}",
                HostState.Failed => _shell.Error ?? "The load failed",
                HostState.Loading or HostState.Calibrating => _shell.StatusDetail,
                HostState.Unloaded => "Loads with the first request" + (Context is { } c ? $" · ctx {c} planned" : ""),
                _ => "",
            };
        OnPropertyChanged(nameof(ShowGetModel));
        OnPropertyChanged(nameof(ShowModel));
        OnPropertyChanged(nameof(ModelMissing));
        OnPropertyChanged(nameof(ImagesText));
        OnPropertyChanged(nameof(RealModelId));
        if (_shell.Host.Loaded is { } loaded)
        {
            Context = loaded.ContextSize;
        }
        else if (_shell.ModelPath != _plannedFor)
        {
            _plannedFor = _shell.ModelPath;
            Context = null;
            PlanContextAsync(_shell.ModelPath).Forget("planning the context");
        }
        if (_shell.ModelPath != _capabilitiesFor)
        {
            _capabilitiesFor = _shell.ModelPath;
            TakesTools = null;
            ReadCapabilitiesAsync(_shell.ModelPath).Forget("reading the model's template");
        }
        OnPropertyChanged(nameof(ContextWarning));
        OnPropertyChanged(nameof(HasContextWarning));
    }

    partial void OnContextChanged(int? value)
    {
        OnPropertyChanged(nameof(ContextWarning));
        OnPropertyChanged(nameof(HasContextWarning));
    }

    private async Task PlanContextAsync(string? path)
    {
        if (path is null || !File.Exists(path))
        {
            return;
        }
        try
        {
            PlanSummary plan = await _shell.Host.PlanAsync(path);
            _ui.Post(() =>
            {
                if (_shell.ModelPath == path && _shell.Host.Loaded is null)
                {
                    Context = plan.ContextSize;
                    Refresh();
                }
            });
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            // No plan: the context stays unknown and no warning shows.
        }
    }

    /// <summary>Reads whether the model's chat template takes tools (a memory-mapped header read, off the UI thread).</summary>
    private async Task ReadCapabilitiesAsync(string? path)
    {
        if (path is null || !File.Exists(path))
        {
            return;
        }
        bool? tools = await Task.Run(() => TemplateTakesTools(path));
        _ui.Post(() =>
        {
            if (_shell.ModelPath == path)
            {
                TakesTools = tools;
            }
        });
    }

    /// <summary>Whether the GGUF's chat template mentions tools (it renders tool definitions), or null when the file
    /// cannot be read.</summary>
    public static bool? TemplateTakesTools(string path)
    {
        try
        {
            using Gguf.GgufFile file = Gguf.GgufFile.Open(path);
            return file.GetStringOrDefault("tokenizer.chat_template") is { } t && t.Contains("tools", StringComparison.Ordinal);
        }
        catch (Exception e) when (e is IOException or InvalidDataException or UnauthorizedAccessException or NotSupportedException)
        {
            return null;
        }
    }

    /// <summary>The window's one-second timer: the Now card and the log (rebuilt only when the log changed).</summary>
    public void Tick()
    {
        RequestLog log = Requests;
        RequestRow? active = log.Active;
        int running = log.RunningCount, waiting = log.WaitingCount;
        var now = new List<string> { $"{running} running", $"{waiting} waiting" };
        if (active is { Phase: RequestPhase.Decode })
        {
            now.Add($"{active.Client} is writing ({active.OutputTokens} tokens so far)");
        }
        else if (active is not null)
        {
            now.Add($"{active.Client}: reading {RequestRowViewModel.Count(active.PromptTokens)} prompt tokens");
        }
        if (log.LastDecodeTokensPerSecond > 0)
        {
            now.Add(string.Create(CultureInfo.InvariantCulture,
                $"last: {log.LastDecodeTokensPerSecond:F1} tok/s decode, {log.LastPrefillTokensPerSecond:F0} tok/s prefill"));
        }
        NowLine = string.Join(" · ", now);
        TotalsLine = $"Since start: {log.TotalRequests} requests · {RequestRowViewModel.Count(log.TotalPromptTokens)} prompt · {RequestRowViewModel.Count(log.TotalOutputTokens)} output tokens" +
            (log.TotalErrors > 0 ? $" · {log.TotalErrors} failed" : "");
        OnPropertyChanged(nameof(MemoryLine));
        if (log.Version != _version)
        {
            _version = log.Version;
            Rows.Clear();
            foreach (RequestRow r in log.Rows)
            {
                Rows.Add(new RequestRowViewModel(r));
            }
            OnPropertyChanged(nameof(HasRows));
            Refresh();
        }
    }

    // ---- Commands ----

    /// <summary>Start, or Stop (asking first while requests run).</summary>
    [RelayCommand]
    private async Task ToggleAsync()
    {
        if (_server.IsRunning)
        {
            int busy = Requests.Rows.Count(r => r.IsRunning && r.Endpoint != "chat");
            if (busy > 0 && !await _dialogs.ConfirmAsync("Stop the server?",
                    busy == 1 ? "1 request is running. Stopping cancels it." : $"{busy} requests are running. Stopping cancels them.", "Stop anyway"))
            {
                return;
            }
            await _server.StopAsync();
        }
        else
        {
            await _server.StartAsync();
        }
        Refresh();
    }

    /// <summary>Picks a free port near the configured one and starts on it.</summary>
    [RelayCommand]
    private async Task TryAnotherPortAsync()
    {
        int port = ServerViewModel.FreePortNear(_shell.Settings.Port + 1, PortIsFree);
        Port = port.ToString(CultureInfo.InvariantCulture);
        await _server.SetPortAsync(port);
        if (!_server.IsRunning)
        {
            await _server.StartAsync();
        }
        if (EndpointChanged is { } changed)
        {
            await changed();
        }
    }

    /// <summary>Applies the port box (Enter): restarts a running server on it.</summary>
    [RelayCommand]
    private async Task ApplyPortAsync()
    {
        if (!int.TryParse(Port.Trim(), NumberStyles.None, CultureInfo.InvariantCulture, out int port) || port is < 1024 or > 65535)
        {
            PortError = "A number from 1024 to 65535.";
            return;
        }
        PortError = null;
        if (port == _shell.Settings.Port)
        {
            return;
        }
        await _server.SetPortAsync(port);
        if (EndpointChanged is { } changed)
        {
            await changed();
        }
    }

    [RelayCommand]
    private async Task GenerateKeyAsync()
    {
        await _server.SetApiKeyAsync(ServerViewModel.NewKey());
        if (EndpointChanged is { } changed)
        {
            await changed();
        }
    }

    [RelayCommand]
    private async Task ClearKeyAsync()
    {
        await _server.SetApiKeyAsync(null);
        if (EndpointChanged is { } changed)
        {
            await changed();
        }
    }

    /// <summary>Network access: on asks first (other PCs can reach the server; Windows may ask about the firewall),
    /// and makes sure a key is set.</summary>
    public async Task SetNetworkAccessAsync(bool on)
    {
        if (on == _server.NetworkAccess)
        {
            return;
        }
        if (on && !await _dialogs.ConfirmAsync("Listen on the network?",
                "Other devices on your network can then use this server with the API key (one is generated if none is set). " +
                "Windows may ask whether to allow DirectLLM through the firewall: allow it on private networks only. Agents on this PC keep using 127.0.0.1.",
                "Turn on"))
        {
            OnPropertyChanged(nameof(NetworkAccess));
            return;
        }
        await _server.SetNetworkAccessAsync(on);
        OnPropertyChanged(nameof(NetworkAccess));
        if (EndpointChanged is { } changed)
        {
            await changed();
        }
    }

    /// <summary>The Network access switch (two-way: a refused confirmation puts it back).</summary>
    public bool NetworkAccess
    {
        get => _server.NetworkAccess;
        set => SetNetworkAccessAsync(value).Forget("changing network access");
    }

    [RelayCommand]
    private void CopyModelId() => _clipboard.SetText(ModelId);

    [RelayCommand]
    private void ClearLog()
    {
        Requests.Clear();
        Tick();
    }

    [RelayCommand]
    private void CopyLog() => _clipboard.SetText(RequestLog.ToTsv(Rows.Select(r => r.Row)));

    [RelayCommand]
    private void OpenAgents() => NavigateRequested?.Invoke(AppPage.Agents);

    [RelayCommand]
    private void MoreModels() => NavigateRequested?.Invoke(AppPage.Models);

    /// <summary>Use 64K: shows the plan with the larger context; Use or Load now saves it (and reloads a loaded
    /// model with it).</summary>
    [RelayCommand]
    public async Task UseLargerContextAsync()
    {
        if (_shell.ModelPath is not { } path)
        {
            return;
        }
        string? old = _shell.Settings.Load.Context;
        _shell.Settings.Load = _shell.Settings.Load with { Context = AgentCatalog.SuggestedContext.ToString(CultureInfo.InvariantCulture) };
        var plan = new PlanViewModel(path);
        Task planning = plan.LoadAsync(_shell.Host);
        PlanChoice choice = await _dialogs.ShowPlanAsync(plan);
        await planning;
        if (choice == PlanChoice.Cancel || !plan.CanUse)
        {
            _shell.Settings.Load = _shell.Settings.Load with { Context = old };
            return;
        }
        _shell.Save();
        if (_shell.IsLoaded || choice == PlanChoice.LoadNow)
        {
            await _shell.Host.UnloadAsync();
            try
            {
                await _shell.Host.LoadAsync();
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                // The model card shows the failure.
            }
        }
        _plannedFor = null;
        Context = AgentCatalog.SuggestedContext;
        _shell.Refresh();
        Refresh();
    }
}

/// <summary>The server's dot in the side pane: grey off, blue listening, green serving, red failed.</summary>
public enum ServerDot
{
    Off,
    Listening,
    Serving,
    Failed,
}
