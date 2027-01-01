using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Agents;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.Hosting;

namespace DirectLLM.App.ViewModels;

/// <summary>A model file the picker offers: downloaded or opened.</summary>
public sealed record ModelChoice(string Path, ModelLabel Label, bool InUse)
{
    /// <summary>"Qwen3-8B · Q4_K_M", or a file name.</summary>
    public string Name => Label.Line;
    public bool Exists => File.Exists(Path);
    public string Size => Exists ? Models.Format.Bytes(new FileInfo(Path).Length) : Loc.Get("Shell_FileNotFound");
}

/// <summary>The pages of the main window (docs/design-app.md, "Layout and navigation").</summary>
public enum AppPage
{
    Server,
    Agents,
    Chat,
    Models,
    Settings,
}

/// <summary>The main window: the page shown, the model in use and its state (header and status bar), choosing a model through the
/// plan dialog, Load now and Unload. The window opens on the Server page.</summary>
public sealed partial class ShellViewModel : ObservableObject
{
    private readonly IEngineHost _host;
    private readonly IUiDispatcher _ui;
    private readonly IDialogs _dialogs;
    private readonly SettingsStore _settingsStore;

    internal ShellViewModel(IEngineHost host, IUiDispatcher ui, IDialogs dialogs, SettingsStore settings, IClock? clock = null)
    {
        Requests = new RequestLog(clock ?? SystemClock.Instance);
        _host = host;
        _ui = ui;
        _dialogs = dialogs;
        _settingsStore = settings;
        Settings = settings.Load();
        Status = new StatusViewModel(host, ui);
        _host.OptionsFor = OptionsFor;
        _host.Changed += () => _ui.Post(Refresh);
        Refresh();
    }

    public string Title => "DirectLLM";

    /// <summary>The page shown in the window; the window opens on <see cref="AppPage.Server"/>.</summary>
    [ObservableProperty]
    public partial AppPage Page { get; set; }

    [RelayCommand]
    public void Navigate(AppPage page) => Page = page;

    /// <summary>The requests the server and the chat ran (the Server page's log and Now card).</summary>
    public RequestLog Requests { get; }

    public AppSettings Settings { get; }

    /// <summary>The status bar's memory figures, speed and governor events.</summary>
    public StatusViewModel Status { get; }

    /// <summary>The host (the settings page reloads the model through it).</summary>
    internal IEngineHost Host => _host;

    /// <summary>The models the picker lists: opened files first, then other downloaded ones (filled by the landing
    /// screen's library).</summary>
    public ObservableCollection<ModelChoice> Choices { get; } = [];

    private IReadOnlyList<string> _library = [];

    /// <summary>How the app shows model files (<see cref="LabelOf"/>).</summary>
    public ModelNames Names { get; } = new();

    /// <summary>The library of the landing screen's survey: the models the picker lists, and what they are.</summary>
    public void SetLibrary(IReadOnlyList<LibraryModel> library)
    {
        _library = library.Select(m => m.Path).ToArray();
        Names.Learn(library);
        RefreshChoices();
        RefreshLabel();
    }

    /// <summary>The models the app knows: the one in use, the opened files, the library.</summary>
    private IEnumerable<string> KnownModels => (_host.ModelPath is { } p ? new[] { p } : [])
        .Concat(Settings.OpenedModels).Concat(_library).Distinct(StringComparer.OrdinalIgnoreCase);

    /// <summary>The name to show for the model at <paramref name="path"/>.</summary>
    public ModelLabel LabelOf(string path) => Names.Label(path, KnownModels);

    private void RefreshLabel()
    {
        ModelLabel? label = _host.ModelPath is { } p ? LabelOf(p) : null;
        ModelTag = label?.Tag;
        ModelName = label?.Title ?? Loc.Get("Shell_NoModel");
    }

    [ObservableProperty]
    public partial HostState State { get; private set; }

    /// <summary>The GGUF in use, or null.</summary>
    [ObservableProperty]
    public partial string? ModelPath { get; private set; }

    /// <summary>The model in use, or "No model".</summary>
    [ObservableProperty]
    public partial string ModelName { get; private set; } = "";

    /// <summary>The quantization tag of a catalog model in use, unless <see cref="ModelName"/> has it.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasModelTag))]
    public partial string? ModelTag { get; private set; }

    public bool HasModelTag => ModelTag is not null;

    /// <summary>"Qwen3-8B · Q4_K_M": the name and the tag in one line.</summary>
    public string ModelLine => ModelTag is null ? ModelName : $"{ModelName} · {ModelTag}";

    [ObservableProperty]
    public partial bool HasModel { get; private set; }

    /// <summary>"Not loaded", "Loading…", "Ready" and so on (the header and the status bar).</summary>
    [ObservableProperty]
    public partial string StateText { get; private set; } = "";

    /// <summary>The status bar's detail: the load's last line, or where the loaded model runs and its memory.</summary>
    [ObservableProperty]
    public partial string StatusDetail { get; private set; } = "";

    [ObservableProperty]
    public partial bool IsBusy { get; private set; }

    /// <summary>The load's progress in percent, or null (not loading, or not reported yet).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasLoadPercent), nameof(LoadPercentValue), nameof(ShowsSpinner))]
    public partial double? LoadPercent { get; private set; }

    public bool HasLoadPercent => LoadPercent is not null;

    public double LoadPercentValue => LoadPercent ?? 0;

    /// <summary>Busy without a percentage (calibrating, or a load that has not reported yet).</summary>
    public bool ShowsSpinner => IsBusy && LoadPercent is null;

    partial void OnIsBusyChanged(bool value) => OnPropertyChanged(nameof(ShowsSpinner));

    [ObservableProperty]
    public partial bool IsLoaded { get; private set; }

    /// <summary>An error to show in the status bar (a failed load).</summary>
    [ObservableProperty]
    public partial string? Error { get; private set; }

    /// <summary>Restores the model in use from the settings (loads nothing).</summary>
    public async Task StartAsync(string? use = null)
    {
        string? path = use ?? Settings.ModelInUse;
        if (path is not null && File.Exists(path))
        {
            await UseAsync(path);
        }
        RefreshChoices();
    }

    /// <summary>The context last handed to agents for the model in use (docs/design.md,
    /// "Promised contexts and stale agents"), or null.</summary>
    [ObservableProperty]
    public partial ContextPromise? Promise { get; private set; }

    /// <summary>The promise that applies to the next load of the model in use: not broken, same model, same load
    /// settings.</summary>
    public ContextPromise? ActivePromise => Promise is { } p && p.Holds(_host.ModelPath, Settings.Load) ? p : null;

    /// <summary>Records that agents were told the model in use has <paramref name="context"/> tokens: its next load
    /// asks for that context.</summary>
    public void PromiseContext(int context)
    {
        if (_host.ModelPath is { } model && ActivePromise?.Context != context)
        {
            Promise = new ContextPromise(model, ContextPromise.Fingerprint(Settings.Load), context);
        }
    }

    /// <summary>Whether the server is on (the app sets it to the server's switch): the sign Automatic context reads
    /// (docs/design.md, "Agent context in the app").</summary>
    public Func<bool> ServerOn { get; set; } = static () => false;

    /// <summary>The context is Automatic (unset) and the server is on: loads and plans aim at
    /// <c>auto:64K</c>.</summary>
    public bool AutomaticForAgents => string.IsNullOrWhiteSpace(Settings.Load.Context) && ServerOn();

    /// <summary>The load options the host reads at each load and plan: the settings' (Automatic context resolved by
    /// the server switch), with the promised context in place of a goal (auto or max) while the promise holds.</summary>
    private Runtime.EngineOptions OptionsFor(string path)
    {
        Runtime.EngineOptions options = Settings.EngineOptionsFor(path);
        if (AutomaticForAgents)
        {
            options = options with { Context = Runtime.ContextSize.AutoTarget(Runtime.ContextSize.AgentTarget) };
        }
        return Promise is { } p && p.Holds(path, Settings.Load) && options.Context.Value is null
            ? options with { Context = Runtime.ContextSize.Tokens(p.Context) }
            : options;
    }

    private HostState _lastState;

    /// <summary>Reads the host's state again (the window's timer calls it: HTTP requests in the queue raise no
    /// event).</summary>
    public void Refresh()
    {
        // State is set last, so a listener to it sees the other properties of the same state.
        HostState state = _host.State;
        if (state == HostState.Failed && _lastState != HostState.Failed && ActivePromise is { } promise)
        {
            // The load with the promised context failed: the next one goes by the settings' goal.
            Promise = promise with { Broken = true };
        }
        _lastState = state;
        ModelPath = _host.ModelPath;
        HasModel = ModelPath is not null;
        RefreshLabel();
        IsBusy = state is HostState.Calibrating or HostState.Loading;
        LoadPercent = state == HostState.Loading && _host.LoadFraction is { } f ? Math.Round(f * 100, 1) : null;
        IsLoaded = state is HostState.Ready or HostState.Generating;
        Error = state == HostState.Failed ? _host.LoadError : null;
        StateText = state switch
        {
            HostState.NoModel => Loc.Get("Shell_NoModel"),
            HostState.Unloaded => Loc.Get("Shell_StateNotLoaded"),
            HostState.Calibrating => Loc.Get("Shell_StateCalibrating"),
            HostState.Loading => Loc.Get("Shell_StateLoading"),
            HostState.Ready when _host.Pending > 0 => _host.Pending == 1
                ? Loc.Get("Shell_StateServingOne") : Loc.Format("Shell_StateServingMany", _host.Pending - 1),
            HostState.Ready => Loc.Get("Shell_StateReady"),
            HostState.Generating => Loc.Get("Shell_StateGenerating"),
            HostState.Failed => Loc.Get("Shell_StateFailed"),
            _ => state.ToString(),
        };
        StatusDetail = state switch
        {
            HostState.Calibrating or HostState.Loading => _host.Status ?? "",
            HostState.Ready or HostState.Generating when _host.Loaded is { } l =>
                Loc.Format("Shell_DetailLoaded", l.Placement, l.Memory, l.ContextSize, l.LoadTime.TotalSeconds),
            HostState.Failed => _host.LoadError ?? "",
            HostState.NoModel or HostState.Unloaded when _host.Saving is { } saving => saving,
            HostState.NoModel => Loc.Get("Shell_DetailNoModel"),
            _ => Loc.Get("Shell_DetailUnloaded"),
        };
        State = state;
        LoadNowCommand.NotifyCanExecuteChanged();
        UnloadCommand.NotifyCanExecuteChanged();
    }

    /// <summary>Rebuilds the picker list: the model in use, the opened files, the library.</summary>
    public void RefreshChoices()
    {
        string? inUse = _host.ModelPath;
        Choices.Clear();
        foreach (string p in KnownModels)
        {
            Choices.Add(new ModelChoice(p, LabelOf(p), string.Equals(p, inUse, StringComparison.OrdinalIgnoreCase)));
        }
    }

    /// <summary>Makes <paramref name="path"/> the model in use without a dialog, and remembers it.</summary>
    public async Task UseAsync(string path)
    {
        await _host.UseAsync(path);
        Settings.ModelInUse = path;
        Save();
        RefreshChoices();
    }

    /// <summary>The plan dialog for <paramref name="path"/>: Use makes it the model in use, Load now also loads it.
    /// The model in use opens no dialog.</summary>
    [RelayCommand]
    public async Task ChooseModelAsync(string path)
    {
        if (string.Equals(path, _host.ModelPath, StringComparison.OrdinalIgnoreCase))
        {
            return;
        }
        var plan = new PlanViewModel(path, LabelOf(path));
        Task planning = plan.LoadAsync(_host);
        PlanChoice choice = await _dialogs.ShowPlanAsync(plan);
        await planning;
        if (choice == PlanChoice.Cancel || !plan.CanUse)
        {
            return;
        }
        await UseAsync(path);
        if (choice == PlanChoice.LoadNow)
        {
            await LoadNowAsync();
        }
    }

    /// <summary>Open a GGUF: adds a file from anywhere (not copied) and offers it through the plan dialog.</summary>
    [RelayCommand]
    private async Task OpenModelFileAsync()
    {
        string? path = await _dialogs.PickModelFileAsync();
        if (path is null)
        {
            return;
        }
        Settings.OpenedModels.RemoveAll(p => string.Equals(p, path, StringComparison.OrdinalIgnoreCase));
        Settings.OpenedModels.Insert(0, path);
        Save();
        RefreshChoices();
        await ChooseModelAsync(path);
    }

    private bool CanLoadNow() => State is HostState.Unloaded or HostState.Failed;

    [RelayCommand(CanExecute = nameof(CanLoadNow))]
    private async Task LoadNowAsync()
    {
        try
        {
            await _host.LoadAsync();
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            // The state shows the failure (Failed and the reason).
        }
        Refresh();
    }

    private bool CanUnload() => State is HostState.Ready or HostState.Generating;

    [RelayCommand(CanExecute = nameof(CanUnload))]
    private async Task UnloadAsync()
    {
        await _host.UnloadAsync();
        Refresh();
    }

    /// <summary>Records the measured decode speed of the model in use (kept in the settings, not shown yet).</summary>
    public void RecordSpeed(string path, double tokensPerSecond)
    {
        if (tokensPerSecond > 0)
        {
            Settings.MeasuredSpeed[path] = Math.Round(tokensPerSecond, 1);
            Save();
        }
    }

    /// <summary>Writes the settings, and tells listeners they may have changed (the Server page plans the model again
    /// when its load settings did).</summary>
    public void Save()
    {
        try
        {
            _settingsStore.Save(Settings);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Error = Loc.Format("Shell_SaveFailed", e.Message);
        }
        OnPropertyChanged(nameof(Settings));
    }
}
