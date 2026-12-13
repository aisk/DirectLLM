using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.Models;

namespace DirectLLM.App.ViewModels;

/// <summary>One of the two recommendation cards (or the starter line): a catalog entry with its estimate on this PC,
/// and Download or Use.</summary>
public sealed partial class PickViewModel(LandingViewModel owner, string title, string reason, CatalogEntry entry, Estimate? estimate,
    string? installedPath, bool rough) : ObservableObject
{
    public string Title { get; } = title;

    /// <summary>Why this pick: "The largest model that runs at a usable speed here".</summary>
    public string Reason { get; } = reason;

    public CatalogEntry Entry { get; } = entry;
    public string Name => $"{Entry.Name} {Entry.Quant}";

    /// <summary>"0.6 GB download" or "0.6 GB on disk".</summary>
    public string Size => InstalledPath is null
        ? Loc.Format("Models_PickSizeDownload", Format.Bytes(Entry.Size))
        : Loc.Format("Models_PickSizeOnDisk", Format.Bytes(Entry.Size));

    /// <summary>"est. 240 tok/s · fits in VRAM".</summary>
    public string Speed => estimate is null ? "" :
        rough ? Loc.Format("Models_EstimateRough", estimate.SpeedText, estimate.FitText)
        : Loc.Format("Models_Estimate", estimate.SpeedText, estimate.FitText);

    public string? InstalledPath { get; } = installedPath;
    public bool IsInstalled => InstalledPath is not null;
    public string Action => IsInstalled ? Loc.Get("Models_Use") : Loc.Get("Models_Download");

    [RelayCommand]
    private Task GoAsync() => IsInstalled ? owner.UseAsync(InstalledPath!) : owner.DownloadAsync(Entry);
}

public enum DownloadState
{
    Downloading,
    Paused,
    Verifying,
    Done,
    Failed,
}

/// <summary>A download in the downloads list: progress, Pause/Resume and Cancel, and Use once it is done.</summary>
public sealed partial class DownloadViewModel : ObservableObject
{
    private readonly LandingViewModel _owner;
    private CancellationTokenSource? _cts;
    private bool _cancelling;

    /// <param name="id">The catalog id, or for a file added from Hugging Face "hf:" with its repository and
    /// name.</param>
    /// <param name="note">Shown under the name: "Not from the DirectLLM catalog" for a pasted repository.</param>
    public DownloadViewModel(LandingViewModel owner, string id, string name, DownloadRequest request, string? note = null)
    {
        _owner = owner;
        Id = id;
        Name = name;
        Request = request;
        Note = note;
    }

    public string Id { get; }
    public DownloadRequest Request { get; }
    public string Name { get; }
    public string? Note { get; }
    public bool HasNote => Note is not null;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsActive), nameof(IsPaused), nameof(IsDone), nameof(CanPause), nameof(IsActiveOrPaused))]
    [NotifyCanExecuteChangedFor(nameof(PauseCommand), nameof(ResumeCommand), nameof(CancelCommand), nameof(UseCommand))]
    public partial DownloadState State { get; private set; }

    partial void OnStateChanged(DownloadState value) => _owner.RaiseDownloadsChanged();

    /// <summary>0 to 100.</summary>
    [ObservableProperty]
    public partial double Percent { get; private set; }

    /// <summary>"120 MB / 610 MB · 25 MB/s · 20 s left", "Paused", "Verifying", the error.</summary>
    [ObservableProperty]
    public partial string Text { get; private set; } = "";

    public string? Path { get; private set; }

    public bool IsActive => State is DownloadState.Downloading or DownloadState.Verifying;
    public bool IsPaused => State == DownloadState.Paused;
    public bool IsDone => State == DownloadState.Done;
    public bool IsActiveOrPaused => State != DownloadState.Done;
    public bool CanPause => State == DownloadState.Downloading;

    internal void Report(DownloadProgress p)
    {
        if (p.Phase == DownloadPhase.Verifying)
        {
            State = DownloadState.Verifying;
            Percent = p.FileBytes > 0 ? 100.0 * p.FileBytesDone / p.FileBytes : 100;
            Text = Loc.Get("Models_Verifying");
            return;
        }
        Percent = p.BytesTotal > 0 ? 100.0 * p.BytesDone / p.BytesTotal : 0;
        Text = Loc.Format("Models_DownloadProgress", Format.Bytes(p.BytesDone), Format.Bytes(p.BytesTotal)) +
               (p.BytesPerSecond > 0 ? "  ·  " + Loc.Format("Models_DownloadRate", Format.Bytes(p.BytesPerSecond)) : "") +
               (p.Remaining is { } left ? "  ·  " + Loc.Format("Models_DownloadLeft", Format.Duration(left)) : "");
    }

    /// <summary>Runs (or resumes) the download until it ends, is paused or is cancelled.</summary>
    internal async Task RunAsync(IModelService models, IProgress<DownloadProgress> progress)
    {
        _cts = new CancellationTokenSource();
        State = DownloadState.Downloading;
        long remaining = models.RemainingBytes(Request);
        Text = remaining < Request.TotalBytes ? Loc.Format("Models_DownloadResuming", Format.Bytes(remaining)) : Loc.Get("Models_DownloadStarting");
        try
        {
            IReadOnlyList<string> paths = await models.DownloadAsync(Request, progress, _cts.Token);
            Path = paths[0];
            Percent = 100;
            State = DownloadState.Done;
            Text = Loc.Format("Models_DownloadDone", Format.Bytes(Request.TotalBytes));
            await _owner.DownloadedAsync(this);
        }
        catch (OperationCanceledException) when (_cts.IsCancellationRequested)
        {
            if (_cancelling)
            {
                models.DeletePartial(Request);
                _owner.Remove(this);
            }
            else
            {
                State = DownloadState.Paused;
                Text = Loc.Format("Models_DownloadPausedAt", Format.Bytes(Request.TotalBytes - models.RemainingBytes(Request)), Format.Bytes(Request.TotalBytes));
            }
        }
        catch (Exception e) when (e is DownloadException or HttpRequestException or IOException or HuggingFaceException or UnauthorizedAccessException)
        {
            State = DownloadState.Failed;
            Text = e.Message;
        }
        finally
        {
            _cts.Dispose();
            _cts = null;
        }
    }

    [RelayCommand(CanExecute = nameof(CanPause))]
    private void Pause() => _cts?.Cancel();

    private bool CanResume() => State is DownloadState.Paused or DownloadState.Failed;

    [RelayCommand(CanExecute = nameof(CanResume))]
    private Task ResumeAsync() => _owner.StartAsync(this);

    private bool CanCancel() => State != DownloadState.Done;

    /// <summary>Stops the download and deletes the partial file.</summary>
    [RelayCommand(CanExecute = nameof(CanCancel))]
    private void Cancel()
    {
        _cancelling = true;
        if (_cts is not null)
        {
            _cts.Cancel();
        }
        else
        {
            _owner.Models.DeletePartial(Request);
            _owner.Remove(this);
        }
    }

    [RelayCommand(CanExecute = nameof(IsDone))]
    private Task UseAsync() => _owner.UseAsync(Path!);
}

/// <summary>A model in the library list.</summary>
public sealed partial class LibraryItemViewModel(LandingViewModel owner, LibraryModel model, bool inUse) : ObservableObject
{
    public string Path => model.Path;
    public string Name => model.Name;
    public string Detail => $"{Format.Bytes(model.Size)}{(model.Detail is { } d ? $"  ·  {d}" : "")}";
    public bool InUse { get; } = inUse;
    public string Action => InUse ? Loc.Get("Models_InUse") : Loc.Get("Models_Use");

    [RelayCommand(CanExecute = nameof(CanUse))]
    private Task UseAsync() => owner.UseAsync(Path);

    private bool CanUse() => !InUse;
}

/// <summary>The landing screen (docs/design-app.md 4.1): this PC in one line, the two recommendations, the
/// starter model, Open a GGUF, the downloads and the library. Use goes through the shell's plan dialog.</summary>
public sealed partial class LandingViewModel : ObservableObject
{
    private readonly ShellViewModel _shell;
    private readonly IUiDispatcher _ui;
    private readonly IDialogs? _dialogs;
    private readonly bool _calibrateFirst;
    private bool _calibrationTried;
    private LandingData? _data;

    /// <param name="calibrateFirst">Measure this PC before the first recommendation when it is not calibrated
    /// (docs/design-app.md 4.2); off for smoke runs and tests that do not test it.</param>
    public LandingViewModel(IModelService models, ShellViewModel shell, IUiDispatcher ui, IDialogs? dialogs = null,
        bool calibrateFirst = false)
    {
        Models = models;
        _shell = shell;
        _ui = ui;
        _dialogs = dialogs;
        _calibrateFirst = calibrateFirst;
        ShowFolderOffer = !shell.Settings.ModelFoldersOffered && shell.Settings.ModelFolders.Count == 0;
        _shell.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName == nameof(ShellViewModel.ModelPath))
            {
                FillLibrary();
            }
        };
    }

    internal IModelService Models { get; }

    public ShellViewModel Shell => _shell;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasNoLibrary))]
    public partial bool IsSurveying { get; private set; }

    [ObservableProperty]
    public partial string SurveyLine { get; private set; } = Loc.Get("Models_Surveying");

    /// <summary>"Speeds are rough estimates until this PC is calibrated (on the first load)", or null.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasCalibrationNote))]
    public partial string? CalibrationNote { get; private set; }

    public bool HasCalibrationNote => CalibrationNote is not null;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    public partial string? Error { get; private set; }

    public bool HasError => Error is not null;

    /// <summary>The cards: one when both picks are the same model, none when nothing can be planned.</summary>
    public ObservableCollection<PickViewModel> Picks { get; } = [];

    /// <summary>The recommender's notes ("No model reaches a comfortable speed on this PC").</summary>
    public ObservableCollection<string> Notes { get; } = [];

    /// <summary>"New here? Start with the small starter model" (hidden once it is on this PC).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasStarter), nameof(StarterText))]
    public partial PickViewModel? Starter { get; private set; }

    public bool HasStarter => Starter is not null;

    public string StarterText => Starter is { } s ? Loc.Format("Models_StarterText", s.Name, s.Size) : "";

    public ObservableCollection<DownloadViewModel> Downloads { get; } = [];
    public ObservableCollection<LibraryItemViewModel> Library { get; } = [];

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasNoLibrary))]
    public partial bool HasLibrary { get; private set; }

    public bool HasNoLibrary => !HasLibrary && !IsSurveying;

    [ObservableProperty]
    public partial bool HasDownloads { get; private set; }

    /// <summary>First run: "Add a folder with models you already have".</summary>
    [ObservableProperty]
    public partial bool ShowFolderOffer { get; private set; }

    /// <summary>"Models from the download folder and D:\downloads".</summary>
    [ObservableProperty]
    public partial string FoldersText { get; private set; } = "";

    /// <summary>Measuring this PC before recommending: the cards wait.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ShowPicks), nameof(CanCalibrate))]
    public partial bool IsCalibrating { get; private set; }

    /// <summary>Not calibrated and not measuring: the speeds are rough and "Calibrate this PC" is offered.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanCalibrate))]
    public partial bool IsRough { get; private set; }

    public bool CanCalibrate => IsRough && !IsCalibrating;

    public bool ShowPicks => !IsCalibrating;

    /// <summary>Raised after a model folder was added here (the settings page shows the list).</summary>
    public event Action? FoldersChanged;

    /// <summary>Adds a folder with models already on this PC; they show in the library, and catalog models found
    /// there count as installed (Use instead of Download).</summary>
    [RelayCommand]
    private async Task AddFolderAsync()
    {
        if (_dialogs is null || await _dialogs.PickFolderAsync() is not { } folder)
        {
            return;
        }
        AddFolder(folder);
        await RefreshAsync();
    }

    internal void AddFolder(string folder)
    {
        AppSettings settings = _shell.Settings;
        if (!settings.ModelFolders.Contains(folder, StringComparer.OrdinalIgnoreCase))
        {
            settings.ModelFolders.Add(folder);
        }
        settings.ModelFoldersOffered = true;
        _shell.Save();
        ShowFolderOffer = false;
        FoldersChanged?.Invoke();
    }

    [RelayCommand]
    private void DismissFolderOffer()
    {
        _shell.Settings.ModelFoldersOffered = true;
        _shell.Save();
        ShowFolderOffer = false;
    }

    /// <summary>Measures this PC (through the host's queue), then recommends again with measured speeds.</summary>
    [RelayCommand]
    public async Task CalibrateAsync()
    {
        _calibrationTried = true;
        IsCalibrating = true;
        CalibrationNote = Loc.Get("Models_Calibrating");
        try
        {
            await _shell.Host.CalibrateAsync();
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Error = Loc.Format("Models_CalibrateFailed", e.Message);
        }
        finally
        {
            IsCalibrating = false;
        }
        await RefreshAsync();
    }
    /// <summary>Surveys this PC and fills the screen.</summary>
    [RelayCommand]
    public async Task RefreshAsync()
    {
        IsSurveying = true;
        Error = null;
        try
        {
            _data = await Models.SurveyAsync();
            Fill(_data);
            if (!_data.Calibrated && _calibrateFirst && !_calibrationTried)
            {
                IsSurveying = false;
                await CalibrateAsync();
                return;
            }
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Error = Loc.Format("Models_SurveyFailed", e.Message);
            SurveyLine = "";
        }
        finally
        {
            IsSurveying = false;
        }
    }

    private void Fill(LandingData data)
    {
        SurveyLine = data.Calibrated
            ? Loc.Format("Models_SurveyCalibrated", data.SurveyLine)
            : Loc.Format("Models_SurveyNotCalibrated", data.SurveyLine);
        IsRough = !data.Calibrated;
        CalibrationNote = data.Calibrated ? null : Loc.Get("Models_RoughNote");
        FoldersText = data.Folders.Count switch
        {
            0 => "",
            1 => Loc.Format("Models_FoldersOne", data.Folders[0]),
            _ => Loc.Format("Models_FoldersMany", string.Join(Loc.Get("Models_ListSeparator"), data.Folders.Take(data.Folders.Count - 1)), data.Folders[^1]),
        };
        Recommendation rec = data.Recommendation;
        Picks.Clear();
        PickViewModel Pick(string title, string reason, Estimate e) =>
            new(this, title, reason, e.Entry, e, data.Installed.GetValueOrDefault(e.Entry.Id), rec.Rough);
        if (rec.Same && rec.MostCapable is { } both)
        {
            Picks.Add(Pick(Loc.Get("Models_PickRecommended"), Loc.Get("Models_PickRecommendedReason"), both));
        }
        else
        {
            if (rec.MostCapable is { } capable)
            {
                Picks.Add(Pick(Loc.Get("Models_PickMostCapable"), Loc.Get("Models_PickMostCapableReason"), capable));
            }
            if (rec.BestExperience is { } best)
            {
                Picks.Add(Pick(Loc.Get("Models_PickBestExperience"), Loc.Get("Models_PickBestExperienceReason"), best));
            }
        }
        Notes.Clear();
        foreach (string note in rec.Notes)
        {
            Notes.Add(note);
        }
        Starter = data.Starter is { } s && !data.Installed.ContainsKey(s.Id) && Picks.All(p => p.Entry.Id != s.Id)
            ? new PickViewModel(this, Loc.Get("Models_PickStarter"), Loc.Get("Models_PickStarterReason"), s,
                rec.All.FirstOrDefault(e => e.Entry.Id == s.Id), null, rec.Rough)
            : null;
        FillLibrary();
    }

    private void FillLibrary()
    {
        Library.Clear();
        if (_data is not null)
        {
            foreach (LibraryModel m in _data.Library)
            {
                Library.Add(new LibraryItemViewModel(this, m, string.Equals(m.Path, _shell.ModelPath, StringComparison.OrdinalIgnoreCase)));
            }
        }
        HasLibrary = Library.Count > 0;
        _shell.LibraryModels = Library.Select(l => l.Path).ToArray();
    }

    /// <summary>Use from a card, the library or a finished download: the plan dialog, then Use or Load now.</summary>
    public Task UseAsync(string path) => _shell.ChooseModelAsync(path);

    /// <summary>Starts downloading <paramref name="entry"/> (or shows the download already running).</summary>
    public Task DownloadAsync(CatalogEntry entry) =>
        Download(entry.Id, $"{entry.Name} {entry.Quant}", () => Models.Request(entry));

    /// <summary>Starts a download that "Add from Hugging Face" checked: a catalog file gets the catalog's id (and
    /// pinned download), any other file is marked as not from the catalog.</summary>
    public Task DownloadAsync(HubCheck check)
    {
        if (check.CatalogEntry is { } entry)
        {
            return DownloadAsync(entry);
        }
        string id = $"hf:{check.Request!.Repo}/{check.Choice.Name}";
        return Download(id, check.Choice.Name, () => check.Request, Loc.Format("Models_HubNote", check.Request.Repo));
    }

    /// <summary>Whether a download of the catalog entry or file <paramref name="id"/> is in the list (any
    /// state).</summary>
    public DownloadViewModel? FindDownload(string id) => Downloads.FirstOrDefault(d => d.Id == id);

    private Task Download(string id, string name, Func<DownloadRequest> request, string? note = null)
    {
        if (FindDownload(id) is { } existing)
        {
            return existing.IsPaused || existing.State == DownloadState.Failed ? StartAsync(existing) : Task.CompletedTask;
        }
        var item = new DownloadViewModel(this, id, name, request(), note);
        Downloads.Insert(0, item);
        HasDownloads = true;
        DownloadsChanged?.Invoke();
        return StartAsync(item);
    }

    /// <summary>A download was added, removed or changed state (the catalog browser's rows follow it).</summary>
    public event Action? DownloadsChanged;

    internal void RaiseDownloadsChanged() => DownloadsChanged?.Invoke();

    /// <summary>A download finished and was verified (a notification says so).</summary>
    public event Action<DownloadViewModel>? DownloadFinished;

    /// <summary>The catalog browser: every catalog entry with its estimate and fit on this PC, filtered by family and
    /// size. Use closes it first (the plan dialog is a dialog too).</summary>
    [RelayCommand]
    private async Task BrowseCatalogAsync()
    {
        if (_dialogs is null)
        {
            return;
        }
        if (_data is null)
        {
            await RefreshAsync();
        }
        if (_data is null)
        {
            return;
        }
        var catalog = new CatalogBrowserViewModel(this, _data);
        await _dialogs.ShowCatalogAsync(catalog);
        catalog.Detach();
        if (catalog.ChosenPath is { } path)
        {
            await UseAsync(path);
        }
    }

    /// <summary>Add from Hugging Face: a repository or URL, its GGUF files, the header check, then the download in
    /// the downloads list (or Use when the file is already here).</summary>
    [RelayCommand]
    private Task AddFromHubAsync() => OpenAddModelAsync(null);

    /// <summary>The Add dialog, listing <paramref name="input"/> at once when it is given.</summary>
    public async Task OpenAddModelAsync(string? input)
    {
        if (_dialogs is null)
        {
            return;
        }
        var add = new AddModelViewModel(Models);
        Task shown = _dialogs.ShowAddModelAsync(add);
        if (input is not null)
        {
            add.Input = input;
            await add.ListCommand.ExecuteAsync(null);
        }
        await shown;
        add.Cancel();
        await AfterAddAsync(add);
    }

    /// <summary>What the Add dialog ended with: a download, or Use of a file already here.</summary>
    internal async Task AfterAddAsync(AddModelViewModel add)
    {
        if (add.ChosenPath is { } path)
        {
            await UseAsync(path);
        }
        else if (add.Accepted is { } check)
        {
            DownloadAsync(check).Forget("the download");
        }
    }

    internal Task StartAsync(DownloadViewModel item) => item.RunAsync(Models, new UiProgress<DownloadProgress>(_ui, item.Report));

    internal void Remove(DownloadViewModel item)
    {
        Downloads.Remove(item);
        HasDownloads = Downloads.Count > 0;
        DownloadsChanged?.Invoke();
    }

    internal async Task DownloadedAsync(DownloadViewModel item)
    {
        DownloadFinished?.Invoke(item);
        await RefreshAsync();
        DownloadsChanged?.Invoke();
    }

    /// <summary>The survey the screen shows (null before the first one).</summary>
    public LandingData? Data => _data;

    /// <summary>Reports on the UI thread (a download reports from the thread pool).</summary>
    private sealed class UiProgress<T>(IUiDispatcher ui, Action<T> report) : IProgress<T>
    {
        public void Report(T value) => ui.Post(() => report(value));
    }
}
