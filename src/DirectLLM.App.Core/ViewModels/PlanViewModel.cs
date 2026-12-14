using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using DirectLLM.App.Localization;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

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

    /// <summary>The For agents row (docs/design-agent-context.md 7.4): the window agents are told and, for an agent
    /// goal, the full-context speed and cold start, what the plan gave up, or why agents are short.</summary>
    public string Agents
    {
        get
        {
            if (Summary is not { } s)
            {
                return "";
            }
            AgentWindow w = s.Window;
            var lines = new List<string>();
            switch (s.AgentFit)
            {
                case AgentFit.Short:
                    lines.Add(Loc.Format("Plan_AgentsShort", s.ContextSize / 1024));
                    break;
                case AgentFit.Unfit:
                    lines.Add(Loc.Get("Plan_AgentsUnfit"));
                    break;
                case not null:
                    lines.Add(Loc.Format("Plan_Agents", w.Advertised, w.Output, Models.Recommender.Speed(s.FullTokensPerSecond),
                        Math.Round(s.ColdTurnSeconds).ToString(CultureInfo.CurrentCulture)));
                    if (s.AgentNote is { } paid)
                    {
                        lines.Add(Loc.Format("Plan_AgentsGaveUp", paid));
                    }
                    if (s.AgentWarnings.Count > 0)
                    {
                        lines.Add(Loc.Format("Plan_AgentsSlow", string.Join("; ", s.AgentWarnings)));
                    }
                    break;
                default:
                    lines.Add(s.AgentAlternative is { } alt
                        ? Loc.Format("Plan_AgentsHint", w.Advertised, w.Output, alt.Context, Models.Recommender.Speed(alt.TokensPerSecond))
                        : Loc.Format("Plan_AgentsWindow", w.Advertised, w.Output));
                    break;
            }
            return string.Join("\n", lines);
        }
    }

    /// <summary>The planner's notes and the ones the dialog adds (larger than free RAM, not calibrated).</summary>
    public IReadOnlyList<string> Notes => Summary is not { } s ? [] :
        [
            .. s.LargerThanFreeRam ? [Loc.Get("Plan_LargerThanFreeRam")] : Array.Empty<string>(),
            .. s.Calibrated ? Array.Empty<string>() : [Loc.Get("Plan_NotCalibrated")],
            .. s.Notes,
        ];

    public bool HasNotes => Notes.Count > 0;

    /// <summary>Plans the model through <paramref name="host"/>; the dialog shows the result or the error.</summary>
    internal async Task LoadAsync(IEngineHost host, CancellationToken ct = default)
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
