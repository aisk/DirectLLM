using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Models;

namespace DirectLLM.App.ViewModels;

/// <summary>A size bucket of the catalog browser's filter (download size).</summary>
public sealed record SizeFilter(string Label, long Min, long Max)
{
    public static IReadOnlyList<SizeFilter> All { get; } =
    [
        new(Loc.Get("Catalog_SizeAny"), 0, long.MaxValue),
        new(Loc.Get("Catalog_SizeUpTo2"), 0, 2L << 30),
        new(Loc.Get("Catalog_Size2To10"), 2L << 30, 10L << 30),
        new(Loc.Get("Catalog_Size10To25"), 10L << 30, 25L << 30),
        new(Loc.Get("Catalog_SizeOver25"), 25L << 30, long.MaxValue),
    ];

    public bool Contains(long bytes) => bytes >= Min && bytes < Max;

    public override string ToString() => Label;
}

/// <summary>One catalog entry in the browser: its estimate and fit on this PC, and Download, Use or the state of its
/// download.</summary>
public sealed partial class CatalogRowViewModel : ObservableObject
{
    private readonly CatalogBrowserViewModel _owner;

    internal CatalogRowViewModel(CatalogBrowserViewModel owner, Estimate estimate, string? installedPath, bool rough)
    {
        _owner = owner;
        Estimate = estimate;
        InstalledPath = installedPath;
        Rough = rough;
    }

    public Estimate Estimate { get; }
    public CatalogEntry Entry => Estimate.Entry;
    public string? InstalledPath { get; }
    public bool Rough { get; }
    public string Name => Entry.Name;
    public string Quant => Entry.Quant;
    public string Family => CatalogBrowserViewModel.FamilyOf(Entry);
    public string Size => Format.Bytes(Entry.Size);

    /// <summary>"41 tok/s" ("rough 41 tok/s" uncalibrated), or "?" when it cannot be planned.</summary>
    public string Speed => Estimate.Error is not null ? "?"
        : Rough ? Loc.Format("Catalog_SpeedRough", ShortSpeed)
        : Loc.Format("Catalog_Speed", ShortSpeed);

    private string ShortSpeed => Recommender.ShortSpeed(Estimate.TokensPerSecond, Estimate.SpeculativeTokensPerSecond);

    /// <summary>"VRAM", "GPU + RAM", "GPU + RAM + disk", "RAM + disk" or "CPU".</summary>
    public string Fit => Estimate.Error is not null ? Loc.Get("Catalog_CannotPlan") : Estimate.FitLabel;

    /// <summary>The fit in words, as the cards say it (the tooltip).</summary>
    public string FitText => Estimate.Error ?? Loc.Format("Catalog_FitTooltip", Estimate.FitText);

    /// <summary>At least the floor speed here, plannable, and on the disk or fitting it.</summary>
    public bool RunsHere => Estimate.Error is null && Estimate.Counted >= Recommender.FloorTokensPerSecond &&
                            (InstalledPath is not null || Estimate.FitsDisk);

    /// <summary>Why the row is greyed: "too slow here", "not enough disk space", or the planner's error.</summary>
    public string? Note => Estimate.Error is not null ? Loc.Get("Catalog_CannotPlan")
        : Estimate.Counted < Recommender.FloorTokensPerSecond ? Loc.Get("Catalog_TooSlow")
        : InstalledPath is null && !Estimate.FitsDisk ? Loc.Get("Catalog_NoDisk") : null;

    public bool HasNote => Note is not null;

    public bool IsInstalled => InstalledPath is not null;

    public double Opacity => RunsHere ? 1 : 0.55;

    /// <summary>"Use", "Download", "Downloading…", "Paused" (Resume), "Failed" (Retry).</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(GoCommand))]
    public partial string Action { get; private set; } = "";

    /// <summary>"On this PC", or a download's progress.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasStatus))]
    public partial string Status { get; private set; } = "";

    public bool HasStatus => Status.Length > 0;

    /// <summary>The entry's download is running or verifying (Go does nothing then).</summary>
    private bool _downloading;

    internal void Update(DownloadViewModel? download)
    {
        _downloading = false;
        if (InstalledPath is not null)
        {
            Action = Loc.Get("Catalog_Use");
            Status = Loc.Get("Catalog_StatusOnPc");
        }
        else if (download is null || download.State == DownloadState.Done)
        {
            Action = Loc.Get("Catalog_Download");
            Status = "";
        }
        else
        {
            _downloading = download.State is DownloadState.Downloading or DownloadState.Verifying;
            (Action, Status) = download.State switch
            {
                DownloadState.Paused => (Loc.Get("Catalog_Resume"), Loc.Get("Catalog_StatusPaused")),
                DownloadState.Failed => (Loc.Get("Catalog_Retry"), Loc.Get("Catalog_StatusFailed")),
                DownloadState.Verifying => (Loc.Get("Catalog_Downloading"), Loc.Get("Catalog_StatusVerifying")),
                _ => (Loc.Get("Catalog_Downloading"), Loc.Get("Catalog_StatusDownloading")),
            };
        }
        GoCommand.NotifyCanExecuteChanged();
    }

    private bool CanGo() => !_downloading;

    [RelayCommand(CanExecute = nameof(CanGo))]
    private void Go() => _owner.Go(this);
}

/// <summary>The catalog browser (docs/design-app.md 4.1, "Browse all models"): every catalog entry with its
/// estimated speed and fit on this PC and whether it is on this PC, filtered by family and size; entries that do not
/// run at a usable speed here are listed only with "Everything". Download starts the download in the landing
/// screen's list (the dialog stays open); Use closes the dialog and goes through the plan dialog.</summary>
public sealed partial class CatalogBrowserViewModel : ObservableObject
{
    /// <summary>The family filter's "everything" choice.</summary>
    public static string AllFamilies { get; } = Loc.Get("Catalog_AllFamilies");

    private readonly LandingViewModel _landing;
    private readonly List<CatalogRowViewModel> _all = [];

    public CatalogBrowserViewModel(LandingViewModel landing, LandingData data)
    {
        _landing = landing;
        Rough = data.Recommendation.Rough;
        foreach (Estimate e in data.Recommendation.All)
        {
            _all.Add(new CatalogRowViewModel(this, e, data.Installed.GetValueOrDefault(e.Entry.Id), Rough));
        }
        Families = [AllFamilies, .. _all.Select(r => r.Family).Distinct()];
        _landing.DownloadsChanged += OnDownloadsChanged;
        UpdateDownloads();
        Filter();
    }

    /// <summary>The family of a catalog entry: its name up to the first dash ("Qwen4-35B-A3B" is "Qwen4").</summary>
    public static string FamilyOf(CatalogEntry entry) =>
        entry.Name.IndexOf('-') is > 0 and int dash ? entry.Name[..dash] : entry.Name;

    /// <summary>Uncalibrated: every speed is a rough estimate.</summary>
    public bool Rough { get; }

    public IReadOnlyList<string> Families { get; }

    public IReadOnlyList<SizeFilter> Sizes => SizeFilter.All;

    [ObservableProperty]
    public partial string Family { get; set; } = AllFamilies;

    [ObservableProperty]
    public partial SizeFilter Size { get; set; } = SizeFilter.All[0];

    /// <summary>Also list the entries that do not run at a usable speed here (greyed).</summary>
    [ObservableProperty]
    public partial bool ShowEverything { get; set; }

    partial void OnFamilyChanged(string value) => Filter();

    partial void OnSizeChanged(SizeFilter value) => Filter();

    partial void OnShowEverythingChanged(bool value) => Filter();

    /// <summary>The rows the filters let through, highest rank first.</summary>
    public ObservableCollection<CatalogRowViewModel> Rows { get; } = [];

    /// <summary>"12 models · 3 more are too slow here (Everything shows them)".</summary>
    [ObservableProperty]
    public partial string Summary { get; private set; } = "";

    /// <summary>"Speeds are estimates for this PC" (rough when uncalibrated).</summary>
    public string SpeedNote => Rough
        ? Loc.Get("Catalog_SpeedNoteRough")
        : Loc.Get("Catalog_SpeedNote");

    /// <summary>The note on the speeds in parentheses (<see cref="Recommender.SpeculationNote"/>).</summary>
    public string SpeculationNote => Recommender.SpeculationNote;

    /// <summary>A model on this PC the user chose with Use: the landing screen offers it once the dialog has
    /// closed.</summary>
    public string? ChosenPath { get; private set; }

    /// <summary>The view model asks the dialog to close (after Use).</summary>
    public event Action? CloseRequested;

    private void Filter()
    {
        Rows.Clear();
        int hidden = 0;
        foreach (CatalogRowViewModel r in _all)
        {
            if ((Family != AllFamilies && r.Family != Family) || !Size.Contains(r.Entry.Size))
            {
                continue;
            }
            if (!r.RunsHere && !ShowEverything)
            {
                hidden++;
                continue;
            }
            Rows.Add(r);
        }
        string count = Rows.Count == 1 ? Loc.Get("Catalog_CountOne") : Loc.Format("Catalog_CountOther", Rows.Count);
        Summary = hidden == 0 ? count : Loc.Format("Catalog_SummaryHidden", count, hidden);
    }

    private void OnDownloadsChanged() => UpdateDownloads();

    private void UpdateDownloads()
    {
        foreach (CatalogRowViewModel r in _all)
        {
            r.Update(_landing.FindDownload(r.Entry.Id));
        }
    }

    internal void Go(CatalogRowViewModel row)
    {
        if (row.InstalledPath is { } path)
        {
            ChosenPath = path;
            CloseRequested?.Invoke();
            return;
        }
        _landing.DownloadAsync(row.Entry).Forget("the download");
        UpdateDownloads();
    }

    /// <summary>Stops following the landing screen's downloads (the dialog closed).</summary>
    public void Detach() => _landing.DownloadsChanged -= OnDownloadsChanged;
}
