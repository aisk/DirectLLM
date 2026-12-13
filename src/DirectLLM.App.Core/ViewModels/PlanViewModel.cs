using CommunityToolkit.Mvvm.ComponentModel;
using DirectLLM.App.Localization;
using DirectLLM.Hosting;

namespace DirectLLM.App.ViewModels;

/// <summary>The plan dialog (docs/design-app.md 3.5): the facts of <c>dllm plan</c> for a model that is not
/// in use yet, computed without loading it. A model that cannot be planned shows the error and only Cancel.</summary>
public sealed partial class PlanViewModel : ObservableObject
{
    public PlanViewModel(string path)
    {
        Path = path;
        Name = Gguf.GgufFile.ModelName(path);
    }

    public string Path { get; }
    public string Name { get; }
    public string Title => Loc.Format("Plan_Title", Name);

    [ObservableProperty]
    public partial bool IsBusy { get; set; } = true;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanUse))]
    public partial PlanSummary? Summary { get; set; }

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanUse))]
    public partial string? Error { get; set; }

    public bool CanUse => Summary is not null && Error is null;

    public string Model => Summary?.ModelLine ?? "";
    public string Device => Summary?.Device ?? "";
    public string Placement => Summary?.Placement ?? "";
    public string Vram => Summary?.Vram ?? "";
    public string Ram => Summary?.Ram ?? "";
    public string Context => Summary is { } s ? Loc.Format("Plan_ContextTokens", s.ContextSize) : "";
    public string Speed => Summary?.Speed ?? "";

    /// <summary>The planner's notes and the ones the dialog adds (larger than free RAM, not calibrated).</summary>
    public IReadOnlyList<string> Notes => Summary is not { } s ? [] :
        [
            .. s.LargerThanFreeRam ? [Loc.Get("Plan_LargerThanFreeRam")] : Array.Empty<string>(),
            .. s.Calibrated ? Array.Empty<string>() : [Loc.Get("Plan_NotCalibrated")],
            .. s.Notes,
        ];

    public bool HasNotes => Notes.Count > 0;

    /// <summary>Plans the model through <paramref name="host"/>; the dialog shows the result or the error.</summary>
    public async Task LoadAsync(IEngineHost host, CancellationToken ct = default)
    {
        IsBusy = true;
        try
        {
            Summary = await host.PlanAsync(Path, ct);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            Error = File.Exists(Path) ? Loc.Format("Plan_CannotUse", e.Message) : Loc.Get("Plan_FileNotFound");
        }
        finally
        {
            IsBusy = false;
        }
        OnPropertyChanged(string.Empty);
    }
}
