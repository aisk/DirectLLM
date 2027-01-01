using System.Collections.ObjectModel;
using System.ComponentModel;
using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Agents;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Hosting;
using DirectLLM.Models;
using DirectLLM.Runtime;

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
        RequestPhase.Queued => Loc.Get("Requests_Waiting"),
        RequestPhase.Loading => Loc.Get("Requests_Loading"),
        RequestPhase.Prefill => Loc.Get("Requests_Reading"),
        _ => Loc.Get("Requests_Writing"),
    } : Row.Endpoint == "chat" ? (Row.Failed ? Loc.Get("Requests_Failed") : Loc.Get("Requests_Done")) : Row.Status.ToString(CultureInfo.InvariantCulture);

    /// <summary>"18.4K prompt (17.9K cached)", "(17.9K restored from RAM)" or "(17.9K restored from disk)" when the prefix
    /// cache brought the conversation back, "(evicted from RAM)" when it had dropped it.</summary>
    public string Prompt => Row.PromptTokens == 0 ? ""
        : Row.CachedTokens > 0 && Row.Prefix == PrefixSource.Restored
            ? Loc.Format("Requests_PromptRestored", Count(Row.PromptTokens), Count(Row.CachedTokens))
        : Row.CachedTokens > 0 && Row.Prefix == PrefixSource.Disk
            ? Loc.Format("Requests_PromptRestoredDisk", Count(Row.PromptTokens), Count(Row.CachedTokens))
        : Row.CachedTokens > 0 ? Loc.Format("Requests_PromptCached", Count(Row.PromptTokens), Count(Row.CachedTokens))
        : Row.EvictedTokens > 0 ? Loc.Format("Requests_PromptEvicted", Count(Row.PromptTokens))
        : Loc.Format("Requests_Prompt", Count(Row.PromptTokens));

    /// <summary>"412 tok · 47.3 tok/s · 9.8 s · tool_use", or the error code.</summary>
    public string Detail
    {
        get
        {
            var parts = new List<string>();
            if (Row.HeldTokens > 0)
            {
                parts.Add(Loc.Format("Requests_Held", Count(Row.HeldTokens), Models.Format.GiBNumber((ulong)Row.HeldBytes)));
            }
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
            if (Row.End is { } end)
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

/// <summary>The Server page (docs/design-app.md, "Server page"): the server card (start, stop, the failure and Try
/// another port), the model card (the model in use, its state, capabilities, the context warning and its fixes), the
/// Connect card (base URLs, model id, key, port, Network access), the Now card and the request log. It reads the
/// request log on the window's one-second timer (<see cref="Tick"/>), which stops while the window is hidden.</summary>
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

    public string ToggleText => _server.IsRunning ? Loc.Get("Dashboard_Stop") : Loc.Get("Dashboard_Start");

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
    public string TopPickText => TopPick is { } p ? string.Join(" · ", new[] { p.Name, p.QuantText, p.Size, p.Speed }.Where(x => x.Length > 0)) : "";

    public string TopPickAction => TopPick?.Action ?? "";

    [RelayCommand]
    private Task GetTopPickAsync() => TopPick?.GoCommand.ExecuteAsync(null) ?? Task.CompletedTask;

    /// <summary>The chat template takes tool definitions (read from the GGUF without loading); null: not known.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ToolsText))]
    public partial bool? TakesTools { get; private set; }

    public string ToolsText => TakesTools switch { true => Loc.Get("Dashboard_ToolsYes"), false => Loc.Get("Dashboard_ToolsNo"), _ => Loc.Get("Dashboard_ToolsUnknown") };

    public string ImagesText => _shell.ModelPath is { } p && _shell.Settings.Mmproj.ContainsKey(p) ? Loc.Get("Dashboard_ImagesYes") : Loc.Get("Dashboard_ImagesNo");

    /// <summary>The loaded model's context, else the plan's for the model in use (with the current load settings and
    /// the context promised to agents), or null while it is planned or when the plan failed.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(Window))]
    public partial int? Context { get; private set; }

    /// <summary>What agents are told about <see cref="Context"/>, or null.</summary>
    public AgentWindow? Window => Context is { } c ? AgentWindow.For(c) : null;

    /// <summary>Why the model in use could not be planned (no context to tell agents), or null.</summary>
    [ObservableProperty]
    public partial string? PlanError { get; private set; }

    /// <summary>How well the load or plan of the model in use serves code agents (docs/design.md,
    /// "Agent turns, speed lines and fit"): set for an agent goal (<c>auto:N</c>), null for a chat goal or while
    /// unknown.</summary>
    [ObservableProperty]
    internal partial AgentFit? Fit { get; private set; }

    /// <summary>The decode estimate with the context full of the load or plan, tok/s.</summary>
    [ObservableProperty]
    public partial double FullSpeed { get; private set; }

    /// <summary>The line under the model card (docs/design.md, "Agent context in the app"): for an agent goal that is
    /// <c>Slow</c>, <c>Short</c> or <c>Unfit</c>, what agents get; for a chat goal, a context below
    /// <see cref="AgentCatalog.WarnContext"/>; null otherwise.</summary>
    public string? ContextWarning => Context is not { } c ? null : Fit switch
    {
        AgentFit.Slow => Loc.Format("Dashboard_AgentsSlow", Recommender.Speed(FullSpeed)),
        AgentFit.Short => Loc.Format("Dashboard_AgentsShort", c / 1024),
        AgentFit.Unfit => Loc.Get("Dashboard_AgentsUnfit"),
        null when c < AgentCatalog.WarnContext => Loc.Format("Dashboard_ContextWarning", c / 1024),
        _ => null,
    };

    public bool HasContextWarning => ContextWarning is not null;

    /// <summary>Reload for agents is offered: the context goal was for chat and the context is short.</summary>
    public bool CanReloadForAgents => Fit is null && Context is { } c && c < AgentCatalog.WarnContext;

    // ---- The Now card ----

    [ObservableProperty]
    public partial string NowLine { get; private set; } = "";

    [ObservableProperty]
    public partial string TotalsLine { get; private set; } = "";

    public string MemoryLine => string.Join(" · ",
        new[] { _shell.Status.VramText, _shell.Status.RamText, _shell.Status.PrefixCacheText }.Where(s => s.Length > 0));

    // ---- The request log ----

    public ObservableCollection<RequestRowViewModel> Rows { get; } = [];

    public bool HasRows => Rows.Count > 0;

    // ---- Connect ----

    [ObservableProperty]
    public partial string Port { get; set; }

    public string ModelId => AgentCatalog.ModelAlias;

    /// <summary>The real model id, for the alias's tooltip.</summary>
    public string RealModelId => _shell.ModelPath is { } p ? Loc.Format("Dashboard_ModelIdTip", ModelId, Gguf.GgufFile.ModelName(p)) : Loc.Get("Dashboard_ModelIdTipNoModel");

    [ObservableProperty]
    public partial string? PortError { get; private set; }

    private void Refresh()
    {
        ServerState = _server.IsStarting ? (_server.IsRunning ? Loc.Get("Dashboard_Stopping") : Loc.Get("Dashboard_Starting"))
            : _server.IsRunning ? Loc.Get("Dashboard_Running")
            : _server.Error ?? Loc.Get("Dashboard_Off");
        Dot = _server.Error is not null && !_server.IsRunning ? ServerDot.Failed
            : !_server.IsRunning ? ServerDot.Off
            : Requests.Active is not null || _shell.State == HostState.Generating ? ServerDot.Serving
            : ServerDot.Listening;
        OnPropertyChanged(nameof(HasServerError));
        OnPropertyChanged(nameof(ToggleText));
        ModelLine = _shell.HasModel ? $"{_shell.ModelLine} · {_shell.StateText}" : Loc.Get("Dashboard_NoModel");
        ModelDetail = ModelMissing ? Loc.Get("Dashboard_FileNotFound")
            : _shell.State switch
            {
                HostState.Ready or HostState.Generating when _shell.Host.Loaded is { } l =>
                    Loc.Format("Dashboard_LoadedDetail", l.Placement, l.ContextSize, AgentWindow.For(l.ContextSize).Advertised),
                HostState.Failed => _shell.Error ?? Loc.Get("Dashboard_LoadFailed"),
                HostState.Loading or HostState.Calibrating => _shell.StatusDetail,
                HostState.Unloaded => Context is not { } c ? Loc.Get("Dashboard_LoadsFirst")
                    : _shell.ActivePromise?.Context == c ? Loc.Format("Dashboard_LoadsFirstPromised", c, AgentWindow.For(c).Advertised)
                    : Loc.Format("Dashboard_LoadsFirstPlanned", c, AgentWindow.For(c).Advertised),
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
            TakeFit(loaded.AgentFit, loaded.FullTokensPerSecond);
            PlanError = null;
            _plannedFor = null;
        }
        else if (PlanKey() != _plannedFor)
        {
            // A plan is taken again whenever what it depends on changed: the model, its load settings, the promise.
            _plannedFor = PlanKey();
            Context = null;
            TakeFit(null, 0);
            PlanError = null;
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

    partial void OnContextChanged(int? value) => OnFitChanged(Fit);

    partial void OnFitChanged(AgentFit? value)
    {
        OnPropertyChanged(nameof(ContextWarning));
        OnPropertyChanged(nameof(HasContextWarning));
        OnPropertyChanged(nameof(CanReloadForAgents));
    }

    partial void OnFullSpeedChanged(double value) => OnFitChanged(Fit);

    /// <summary>Takes the agent fit and speed of a plan or load.</summary>
    private void TakeFit(AgentFit? fit, double full)
    {
        FullSpeed = full;
        Fit = fit;
    }

    /// <summary>What the plan of an unloaded model depends on: the model, its load settings and the promise.</summary>
    private string? PlanKey() => _shell.ModelPath is { } path
        ? string.Join("|", path, Agents.ContextPromise.Fingerprint(_shell.Settings.Load), _shell.ActivePromise?.Context,
            _shell.AutomaticForAgents)
        : null;

    private async Task PlanContextAsync(string? path)
    {
        if (path is null)
        {
            return;
        }
        if (!File.Exists(path))
        {
            PlanError = Loc.Get("Dashboard_FileNotFound");
            return;
        }
        string? key = _plannedFor;
        try
        {
            PlanSummary plan = await _shell.Host.PlanAsync(path);
            _ui.Post(() =>
            {
                if (_plannedFor == key && _shell.Host.Loaded is null)
                {
                    Context = plan.ContextSize;
                    TakeFit(plan.AgentFit, plan.FullTokensPerSecond);
                    Refresh();
                }
            });
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            // No plan: the context stays unknown, no warning shows, and agents are not told a number.
            _ui.Post(() =>
            {
                if (_plannedFor == key && _shell.Host.Loaded is null)
                {
                    PlanError = e.Message;
                }
            });
        }
    }

    /// <summary>The context to tell agents now (docs/design.md, "Promised contexts and stale agents"): the loaded
    /// model's, else a fresh plan of the model in use with the current load settings (which holds the context already
    /// promised), or null with <see cref="PlanError"/> set when there is no model or the plan fails. Never a
    /// guess.</summary>
    public async Task<int?> ContextForAgentsAsync(CancellationToken ct = default)
    {
        if (_shell.Host.Loaded is { } loaded)
        {
            return loaded.ContextSize;
        }
        if (_shell.Host.ModelPath is not { } path)
        {
            return null;
        }
        try
        {
            PlanSummary plan = await _shell.Host.PlanAsync(path, ct);
            if (_shell.Host.Loaded is { } now)
            {
                return now.ContextSize; // loaded meanwhile: the load's context is the one that counts
            }
            if (_shell.Host.ModelPath != path)
            {
                return null;
            }
            _plannedFor = PlanKey();
            PlanError = null;
            Context = plan.ContextSize;
            TakeFit(plan.AgentFit, plan.FullTokensPerSecond);
            Refresh();
            return plan.ContextSize;
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            PlanError = e.Message;
            return null;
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
        var now = new List<string> { Loc.Format("Dashboard_NowRunning", running), Loc.Format("Dashboard_NowWaiting", waiting) };
        if (active is { Phase: RequestPhase.Decode })
        {
            now.Add(Loc.Format("Dashboard_NowWriting", active.Client, active.OutputTokens));
        }
        else if (active is not null)
        {
            now.Add(Loc.Format("Dashboard_NowReading", active.Client, RequestRowViewModel.Count(active.PromptTokens)));
        }
        if (log.LastDecodeTokensPerSecond > 0)
        {
            now.Add(Loc.Format("Dashboard_NowLast", log.LastDecodeTokensPerSecond, log.LastPrefillTokensPerSecond));
        }
        NowLine = string.Join(" · ", now);
        string promptTotal = RequestRowViewModel.Count(log.TotalPromptTokens), outputTotal = RequestRowViewModel.Count(log.TotalOutputTokens);
        TotalsLine = log.TotalErrors > 0
            ? Loc.Format("Dashboard_TotalsFailed", log.TotalRequests, promptTotal, outputTotal, log.TotalErrors)
            : Loc.Format("Dashboard_Totals", log.TotalRequests, promptTotal, outputTotal);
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
            if (busy > 0 && !await _dialogs.ConfirmAsync(Loc.Get("Dashboard_StopTitle"),
                    busy == 1 ? Loc.Get("Dashboard_StopOne") : Loc.Format("Dashboard_StopMany", busy), Loc.Get("Dashboard_StopAnyway")))
            {
                return;
            }
            await _server.RequestStopAsync();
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
            PortError = Loc.Get("Dashboard_PortRange");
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
        if (on && !await _dialogs.ConfirmAsync(Loc.Get("Dashboard_NetworkTitle"), Loc.Get("Dashboard_NetworkBody"), Loc.Get("Dashboard_NetworkTurnOn")))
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

    /// <summary>Models for agents…: the Models page.</summary>
    [RelayCommand]
    private void ModelsForAgents() => NavigateRequested?.Invoke(AppPage.Models);

    /// <summary>Reload for agents: shows the plan with the agent goal (Automatic context with the server on needs
    /// no change; otherwise Context becomes For code agents); Use or Load now saves it (and reloads a loaded model
    /// with it).</summary>
    [RelayCommand]
    public async Task ReloadForAgentsAsync()
    {
        if (_shell.ModelPath is not { } path)
        {
            return;
        }
        string? old = _shell.Settings.Load.Context;
        if (!_shell.AutomaticForAgents)
        {
            _shell.Settings.Load = _shell.Settings.Load with
            {
                Context = ContextSize.AutoTarget(ContextSize.AgentTarget).ToString(),
            };
        }
        var plan = new PlanViewModel(path, _shell.LabelOf(path));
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
        // The context is the load's, or the plan's for the new settings (the planner clamps to the trained length:
        // Qwen3 gives 40,960 for 64K), never the number asked for.
        if (_shell.Host.Loaded is { } loaded)
        {
            Context = loaded.ContextSize;
            TakeFit(loaded.AgentFit, loaded.FullTokensPerSecond);
        }
        else if (plan.Summary is { } planned)
        {
            _plannedFor = PlanKey(); // the dialog's plan was taken with the new settings
            Context = planned.ContextSize;
            TakeFit(planned.AgentFit, planned.FullTokensPerSecond);
        }
        else
        {
            _plannedFor = null;
        }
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
