using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Models;

namespace DirectLLM.App.ViewModels;

/// <summary>One file of a model in the browser (a catalog entry): its estimate and fit on this PC, and Download, Use or
/// the state of its download.</summary>
public sealed partial class CatalogVariantViewModel : ObservableObject
{
    private readonly CatalogBrowserViewModel _owner;

    internal CatalogVariantViewModel(CatalogBrowserViewModel owner, Estimate estimate, string? installedPath, QuantInfoViewModel info)
    {
        _owner = owner;
        Estimate = estimate;
        InstalledPath = installedPath;
        Info = info;
    }

    public Estimate Estimate { get; }
    public CatalogEntry Entry => Estimate.Entry;
    public string? InstalledPath { get; }

    /// <summary>"Q4_K_M · 4.9 bits/weight" and its explanation.</summary>
    public QuantInfoViewModel Info { get; }

    public string Size => Format.Bytes(Entry.Size);

    /// <summary>"Q4_K_M · 4.9 bits/weight · 4.7 GiB · Qwen": the variant in the row's menu.</summary>
    public string MenuText => $"{Info.Summary} · {Size} · {ModelNames.PublisherOf(Entry)}";

    /// <summary>The quantization menu's accessible name: the model and the variant shown.</summary>
    public string MenuName => Loc.Format("Catalog_VariantName", Entry.Name, Info.Summary);

    /// <summary>"41 tok/s" ("rough 41 tok/s" uncalibrated), or "?" when it cannot be planned.</summary>
    public string Speed => Estimate.Error is not null ? "?"
        : _owner.Rough ? Loc.Format("Catalog_SpeedRough", ShortSpeed)
        : Loc.Format("Catalog_Speed", ShortSpeed);

    private string ShortSpeed => Recommender.ShortSpeed(Estimate.ShownTokensPerSecond, Estimate.SpeculativeTokensPerSecond);

    /// <summary>"VRAM", "GPU + RAM", "GPU + RAM + disk", "RAM + disk" or "CPU".</summary>
    public string Fit => Estimate.Error is not null ? Loc.Get("Catalog_CannotPlan") : EstimateText.Fit(Estimate.Fit);

    /// <summary>The fit in words, as the cards say it (the tooltip).</summary>
    public string FitText => Estimate.Error ?? Loc.Format("Catalog_FitTooltip", EstimateText.FitSentence(Estimate));

    /// <summary>At least the floor speed here, plannable, and on the disk or fitting it.</summary>
    public bool RunsHere => Estimate.Error is null && Estimate.Counted >= Recommender.FloorTokensPerSecond &&
                            (InstalledPath is not null || Estimate.FitsDisk);

    /// <summary>Why the row is greyed: "too slow here", "not enough disk space", or the planner's error.</summary>
    public string? Note => Estimate.Error is not null ? Loc.Get("Catalog_CannotPlan")
        : Estimate.Counted < Recommender.FloorTokensPerSecond ? Loc.Get("Catalog_TooSlow")
        : InstalledPath is null && !Estimate.FitsDisk ? Loc.Get("Catalog_NoDisk") : null;

    public bool HasNote => Note is not null;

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

    /// <summary>The entry's download is in the list and not done: running, paused or failed.</summary>
    internal bool HasOpenDownload { get; private set; }

    internal void Update(DownloadViewModel? download)
    {
        _downloading = false;
        HasOpenDownload = false;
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
            HasOpenDownload = true;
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

/// <summary>One model in the browser: its catalog entries as variants, one of them shown.</summary>
public sealed partial class CatalogRowViewModel : ObservableObject
{
    private CatalogVariantViewModel? _chosen;

    internal CatalogRowViewModel(IReadOnlyList<CatalogVariantViewModel> variants)
    {
        Variants = variants;
        Default = DefaultOf(variants);
        Selected = Default;
    }

    /// <summary>The model's files, highest rank first.</summary>
    public IReadOnlyList<CatalogVariantViewModel> Variants { get; }

    /// <summary>The variant shown unless the user or a filter picks another (<see cref="DefaultOf"/>).</summary>
    public CatalogVariantViewModel Default { get; }

    /// <summary>The variant the row's columns and button are about.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(OtherDownloads), nameof(HasOtherDownloads))]
    public partial CatalogVariantViewModel Selected { get; private set; }

    public string Name => Default.Entry.Name;
    public string Family => CatalogBrowserViewModel.FamilyOf(Default.Entry);
    public bool HasChoice => Variants.Count > 1;
    public bool HasNoChoice => !HasChoice;

    /// <summary>The downloads of variants that are not shown: "Q8_0: Downloading".</summary>
    public string OtherDownloads => string.Join("\n", Variants.Where(v => v != Selected && v.HasOpenDownload)
        .Select(v => Loc.Format("Catalog_OtherDownload",
            Variants.Any(o => o != v && o.Entry.Quant == v.Entry.Quant) ? $"{v.Entry.Quant} ({ModelNames.PublisherOf(v.Entry)})" : v.Entry.Quant,
            v.Status)));

    public bool HasOtherDownloads => OtherDownloads.Length > 0;

    /// <summary>An installed variant that runs here, else the highest-rank one that runs here, else the highest-rank
    /// one. The rank puts the default quantization before larger ones, so a PC with room to spare is not moved to Q8_0
    /// by itself.</summary>
    internal static CatalogVariantViewModel DefaultOf(IReadOnlyList<CatalogVariantViewModel> variants) =>
        variants.FirstOrDefault(v => v.RunsHere && v.InstalledPath is not null) ?? variants.FirstOrDefault(v => v.RunsHere) ?? variants[0];

    /// <summary>A variant's text in the menu, the default marked.</summary>
    public string MenuTextOf(CatalogVariantViewModel variant) =>
        variant == Default ? Loc.Format("Catalog_VariantDefault", variant.MenuText) : variant.MenuText;

    /// <summary>The user picks a variant in the menu.</summary>
    [RelayCommand]
    public void Choose(CatalogVariantViewModel variant) => Selected = _chosen = variant;

    /// <summary>Shows a variant out of <paramref name="passing"/> (the ones the filters let through): the user's choice,
    /// else the default among them.</summary>
    internal void ShowOneOf(IReadOnlyList<CatalogVariantViewModel> passing) =>
        Selected = _chosen is not null && passing.Contains(_chosen) ? _chosen : DefaultOf(passing);

    internal void UpdateDownloads(Func<CatalogVariantViewModel, DownloadViewModel?> find)
    {
        foreach (CatalogVariantViewModel v in Variants)
        {
            v.Update(find(v));
        }
        OnPropertyChanged(nameof(OtherDownloads));
        OnPropertyChanged(nameof(HasOtherDownloads));
    }
}
