using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Gpu;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

namespace DirectLLM.App.ViewModels;

/// <summary>The plan dialog (docs/design-app.md, "Model menu and plan dialog"): the facts of <c>dllm plan</c> for a
/// model that is not in use yet, computed without loading it. A model that cannot be planned shows the error and only
/// Cancel.</summary>
public sealed partial class PlanViewModel : ObservableObject
{
    private readonly ModelLabel _label;

    public PlanViewModel(string path, ModelLabel label)
    {
        Path = path;
        _label = label;
    }

    public string Path { get; }
    public string Title => Loc.Format("Plan_Title", _label.Title);

    [ObservableProperty]
    public partial bool IsBusy { get; set; } = true;

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanUse))]
    public partial PlanSummary? Summary { get; set; }

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(CanUse))]
    public partial string? Error { get; set; }

    public bool CanUse => Summary is not null && Error is null;

    public string Model => Summary is not { } s ? ""
        : s.ExpertCount > 0
            ? Loc.Format("Plan_ModelMoe", s.ModelName, s.Architecture, s.LayerCount, s.ExpertCount, s.ExpertUsedCount, Models.Format.GiB(s.FileBytes, 2))
            : Loc.Format("Plan_Model", s.ModelName, s.Architecture, s.LayerCount, Models.Format.GiB(s.FileBytes, 2));

    /// <summary>A catalog model's quantization tag; empty for another file (its name has it).</summary>
    public string Quant => _label.Quant ?? "";
    public string Device => Summary is not { } s ? "" : s.Adapter ?? Loc.Get("Plan_CpuOnly");

    public string Placement
    {
        get
        {
            if (Summary is not { } s)
            {
                return "";
            }
            string layers = Loc.Format("Plan_Layers", s.GpuLayers, s.LayerCount);
            return s.Adapter is null ? Loc.Get("Plan_CpuOnly")
                : s.Experts is { } e ? string.Join(Loc.Get("Models_ListSeparator"), layers, ExpertsText(e)) : layers;
        }
    }

    public string Vram => Summary is not { } s ? ""
        : s.Adapter is null ? Loc.Get("Plan_VramNone")
        : Loc.Format("Plan_Vram", Models.Format.GiB(s.VramBytes), Models.Format.GiB(s.VramUsableBytes));

    public string Ram => Summary is not { } s ? ""
        : Loc.Format("Plan_Ram", Models.Format.GiB(s.RamBytes), Models.Format.GiB(s.RamFreeBytes));

    public string Context => Summary is { } s ? Loc.Format("Plan_ContextTokens", s.ContextSize) : "";

    /// <summary>The KV cache's type and its bytes at the plan's context; for q8 also what f16 would take, or why the
    /// model keeps f16.</summary>
    public string Kv => Summary is not { } s ? ""
        : s.KvRefusal is { } why ? Loc.Format("Plan_KvRefused", Models.Format.GiB(s.KvBytes, 2), why)
        : s.KvName == "q8" ? Loc.Format("Plan_KvQ8", Models.Format.GiB(s.KvBytes, 2), Models.Format.GiB(s.KvF16Bytes, 2))
        : Loc.Format("Plan_Kv", Models.Format.GiB(s.KvBytes, 2));

    /// <summary>The estimate of the plan's side, beside it the CPU's when the plan uses the GPU.</summary>
    public string Speed
    {
        get
        {
            if (Summary is not { } s)
            {
                return "";
            }
            string speed = EstimateText.Speed(s.EstimatedTokensPerSecond, s.EstimatedSpeculativeTokensPerSecond);
            speed = s.Calibrated ? Loc.Format("Plan_Speed", speed) : Loc.Format("Plan_SpeedRough", speed);
            speed = s.Adapter is null ? speed
                : Loc.Format("Plan_SpeedAndCpu", speed, Models.Recommender.Speed(s.EstimatedCpuTokensPerSecond));
            return s.NoDraftHead ? speed + "\n" + Loc.Get("Plan_NoDraftHead") : speed;
        }
    }

    /// <summary>The For agents row (docs/design.md, "Agent context in the app"): the window agents are told and, for
    /// an agent goal, the full-context speed and cold start, what the plan gave up, or why agents are short.</summary>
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
                    if (s.AgentCost is { } paid)
                    {
                        lines.Add(Loc.Format("Plan_AgentsGaveUp", CostText(paid)));
                    }
                    if (s.SlowAgentDecode)
                    {
                        lines.Add(Loc.Format("Plan_AgentsSlow", Loc.Format("Plan_SlowDecode", Models.Recommender.Speed(s.FullTokensPerSecond))));
                    }
                    if (s.SlowAgentPrefill)
                    {
                        lines.Add(Loc.Format("Plan_AgentsSlow", Loc.Format("Plan_SlowPrefill", Models.Recommender.Speed(s.ColdPrefillTokensPerSecond),
                            AgentTurn.ColdPromptTokens / 1000, Math.Round(s.ColdTurnSeconds))));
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

    /// <summary>"experts cached in VRAM (12 slots)".</summary>
    private static string ExpertsText(ExpertPlacement e) => e.Mode switch
    {
        ExpertMode.Resident => Loc.Get("Plan_ExpertsVram"),
        ExpertMode.Cache => Loc.Format("Plan_ExpertsCached", e.Slots),
        _ when e.PrefillSlots > 0 => Loc.Format("Plan_ExpertsCpuPrefill", e.PrefillSlots),
        _ => Loc.Get("Plan_ExpertsCpu"),
    };

    /// <summary>What an agent plan paid for its context, and the speeds before and after.</summary>
    private static string CostText(AgentCost cost)
    {
        string?[] parts =
        [
            cost.Layers == 1 ? Loc.Get("Plan_PaidLayer") : cost.Layers > 1 ? Loc.Format("Plan_PaidLayers", cost.Layers) : null,
            cost.Head ? Loc.Get("Plan_PaidHead") : null,
            cost.Experts is { } e ? Loc.Format("Plan_PaidExperts", ExpertsText(e.Now), ExpertsText(e.Auto)) : null,
            cost.Mtp ? Loc.Get("Plan_PaidDraftHead") : null,
            cost.NoMtp ? Loc.Get("Plan_PaidSpeculation") : null,
        ];
        return Loc.Format("Plan_Paid", string.Join(Loc.Get("Models_ListSeparator"), parts.OfType<string>()),
            Models.Recommender.Speed(cost.EmptyTokensPerSecond), Models.Recommender.Speed(cost.AutoEmptyTokensPerSecond),
            Models.Recommender.Speed(cost.FullTokensPerSecond));
    }

    /// <summary>The planner's notes (in English, as the engine writes them) and the ones the dialog adds (larger than free RAM, not calibrated).</summary>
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
