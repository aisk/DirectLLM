using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using DirectLLM.App.Services;
using DirectLLM.Models;

namespace DirectLLM.App.ViewModels;

/// <summary>A GGUF model of a repository in the Add dialog: one file or a shard set.</summary>
public sealed record HubFileViewModel(GgufChoice Choice)
{
    public string Name => Choice.Name;
    public string Quant => Choice.Quant ?? "";

    /// <summary>"19.9 GiB" or "34.7 GiB in 3 files".</summary>
    public string Size => Format.Bytes(Choice.Size) + (Choice.Files.Count > 1 ? $" in {Choice.Files.Count} files" : "");
}

/// <summary>"Add from Hugging Face" (docs/research/gui-design.md 4.4): a repository (<c>owner/name</c>,
/// <c>owner/name:QUANT</c>) or a <c>huggingface.co</c>/<c>hf.co</c> URL of a repository or a file; the repository's
/// GGUF files with their sizes; the header of the chosen one (a few MiB) checked against what this build runs and
/// planned on this PC; then Download (into the landing screen's list) or Use when it is already here.</summary>
public sealed partial class AddModelViewModel(IModelService models) : ObservableObject
{
    private CancellationTokenSource? _cts;
    private HubListing? _listing;
    private string? _preselectQuant, _preselectFile;

    /// <summary>What the user pasted.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(ListCommand))]
    public partial string Input { get; set; } = "";

    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(ListCommand), nameof(DownloadCommand))]
    public partial bool IsBusy { get; private set; }

    /// <summary>"Listing Qwen/Qwen3-8B-GGUF…", "Reading the header of …", or the listing's summary.</summary>
    [ObservableProperty]
    public partial string Status { get; private set; } = "Paste a repository such as Qwen/Qwen3-8B-GGUF, or a link to a repository or a GGUF file.";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasError))]
    public partial string? Error { get; private set; }

    public bool HasError => Error is not null;

    /// <summary>The repository's GGUF models (projector and draft-head files left out).</summary>
    public ObservableCollection<HubFileViewModel> Files { get; } = [];

    [ObservableProperty]
    public partial bool HasFiles { get; private set; }

    [ObservableProperty]
    public partial HubFileViewModel? Selected { get; set; }

    partial void OnSelectedChanged(HubFileViewModel? value)
    {
        Check = null;
        if (value is not null)
        {
            _ = CheckAsync(value);
        }
    }

    /// <summary>The header check of <see cref="Selected"/>.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasCheck), nameof(CheckText), nameof(PlanText), nameof(SourceText), nameof(ActionText),
        nameof(IsSupported))]
    [NotifyCanExecuteChangedFor(nameof(DownloadCommand))]
    public partial HubCheck? Check { get; private set; }

    public bool HasCheck => Check is not null;

    public bool IsSupported => Check is { Unsupported: null };

    /// <summary>"qwen35 · supported" or "Not supported: …".</summary>
    public string CheckText => Check switch
    {
        null => "",
        { Unsupported: { } why } => $"Cannot run here: {why}",
        { } c => $"Architecture {c.Architecture}: supported by this build",
    };

    /// <summary>"est. 41 tok/s · GPU, experts partly in RAM" from the plan on this PC.</summary>
    public string PlanText => Check?.Estimate is not { } e ? ""
        : e.Error is { } err ? $"Cannot be planned on this PC: {err}"
        : $"{(Check.Rough ? "rough est." : "est.")} {Recommender.Speed(e.TokensPerSecond)} tok/s  ·  {e.FitText}";

    /// <summary>Whether the file comes from the catalog (pinned) or from a pasted repository (verified against the
    /// endpoint's hash only).</summary>
    public string SourceText => Check switch
    {
        { Unsupported: not null } or null => "",
        { CatalogEntry: { } entry } => $"In the DirectLLM catalog ({entry.Id}): pinned to a commit and verified against the catalog's SHA-256.",
        _ => "Not from the DirectLLM catalog: verified against the SHA-256 that Hugging Face reports.",
    };

    /// <summary>"Use" when the file is already here, else "Download 4.7 GiB".</summary>
    public string ActionText => Check is { InstalledPath: not null } ? "Use"
        : Check?.Request is { } r ? $"Download {Format.Bytes(r.TotalBytes)}" : "Download";

    /// <summary>The checked file to download, once the user chose Download.</summary>
    public HubCheck? Accepted { get; private set; }

    /// <summary>The file already on this PC the user chose with Use.</summary>
    public string? ChosenPath { get; private set; }

    /// <summary>The view model asks the dialog to close (after Download or Use).</summary>
    public event Action? CloseRequested;

    private bool CanList() => !IsBusy && Input.Trim().Length > 0;

    /// <summary>Parses the input and lists the repository's GGUF files; a quant or file in the input is
    /// preselected (and checked), as is a repository's only model.</summary>
    [RelayCommand(CanExecute = nameof(CanList))]
    private async Task ListAsync()
    {
        Error = null;
        Files.Clear();
        HasFiles = false;
        Selected = null;
        Check = null;
        _listing = null;
        ModelReference? reference = ModelReference.Parse(Input);
        if (reference?.Repo is not { } repo)
        {
            Error = "Enter a repository (owner/name, optionally :QUANT) or a huggingface.co or hf.co link.";
            return;
        }
        CancellationToken ct = Restart();
        IsBusy = true;
        Status = $"Listing {repo}…";
        try
        {
            _listing = await models.ListRepositoryAsync(repo, reference.Revision, ct);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Error = $"Could not list {repo}: {e.Message}";
            Status = "";
            return;
        }
        catch (OperationCanceledException)
        {
            return;
        }
        finally
        {
            IsBusy = false;
        }
        foreach (GgufChoice c in _listing.Choices)
        {
            Files.Add(new HubFileViewModel(c));
        }
        HasFiles = Files.Count > 0;
        if (!HasFiles)
        {
            Error = $"{repo} has no GGUF model files.";
            Status = "";
            return;
        }
        Status = $"{repo} at {_listing.Commit[..Math.Min(10, _listing.Commit.Length)]}: {Files.Count} GGUF " +
                 (Files.Count == 1 ? "model" : "models") + ". Choose one to check it.";
        (_preselectQuant, _preselectFile) = (reference.Quant, reference.File);
        Selected = Preselect();
    }

    private HubFileViewModel? Preselect()
    {
        if (_listing is null)
        {
            return null;
        }
        try
        {
            GgufChoice choice = RepoFiles.Select(_listing.Choices, _listing.Repo, _preselectQuant, _preselectFile);
            return Files.FirstOrDefault(f => f.Choice == choice);
        }
        catch (DownloadException e)
        {
            // Asked for a quant or file that is not there: say so; nothing to preselect otherwise.
            if (_preselectQuant is not null || _preselectFile is not null)
            {
                Error = e.Message;
            }
            return null;
        }
    }

    private async Task CheckAsync(HubFileViewModel file)
    {
        if (_listing is not { } listing)
        {
            return;
        }
        CancellationToken ct = Restart();
        IsBusy = true;
        Error = null;
        Status = $"Reading the header of {file.Name} (a few MiB)…";
        try
        {
            HubCheck check = await models.CheckAsync(listing, file.Choice, ct);
            if (Selected == file)
            {
                Check = check;
                Status = check.InstalledPath is not null ? $"{file.Name} is already on this PC." : $"{file.Name}, {file.Size}.";
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception e)
        {
            if (Selected == file)
            {
                Error = $"Could not read {file.Name}: {e.Message}";
                Status = "";
            }
        }
        finally
        {
            if (Selected == file)
            {
                IsBusy = false;
            }
        }
    }

    private bool CanDownload() => !IsBusy && Check is { Unsupported: null, Request: not null };

    /// <summary>Download (or Use, when it is already on this PC): closes the dialog.</summary>
    [RelayCommand(CanExecute = nameof(CanDownload))]
    private void Download()
    {
        if (Check is not { } check)
        {
            return;
        }
        if (check.InstalledPath is { } path)
        {
            ChosenPath = path;
        }
        else
        {
            Accepted = check;
        }
        CloseRequested?.Invoke();
    }

    private CancellationToken Restart()
    {
        _cts?.Cancel();
        _cts?.Dispose();
        _cts = new CancellationTokenSource();
        return _cts.Token;
    }

    /// <summary>Stops a listing or header read in progress (the dialog closed).</summary>
    public void Cancel()
    {
        _cts?.Cancel();
        _cts?.Dispose();
        _cts = null;
    }
}
