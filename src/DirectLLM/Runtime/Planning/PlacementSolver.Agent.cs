using DirectLLM.Gpu;
using System.Globalization;

namespace DirectLLM.Runtime;

/// <summary>The context of <c>--context auto:N</c> (docs/design-agent-context.md 3.2).</summary>
internal static partial class PlacementSolver
{
    /// <summary>The options of an <c>auto:N</c> plan: the context, its note, the agent fit and what it paid up front,
    /// and the variant of the options it was solved with (stage B may turn the MTP draft head or DirectML attention
    /// off).</summary>
    internal static PlanOptions ChooseAgentContext(ModelInventory inv, Func<int, HardwareInfo> hardware, PlanOptions o,
        int ceiling, int target)
    {
        static string F1(double x) => x.ToString("F1", CultureInfo.InvariantCulture);
        string goal = "auto:" + ContextSize.Short(target);
        (int auto, string autoNote) = ChooseContext(inv, hardware, o, ceiling);
        int floor = Math.Min(ContextSize.AutoFloor, ceiling);
        int aim = Math.Min(target, ceiling);
        int minimum = Math.Min(ContextSize.AgentMinimum, aim);
        PlacementPlan? Try(int ctx, PlanOptions with)
        {
            try
            {
                return Solve(inv, hardware(ctx), with with { ContextSize = ctx });
            }
            catch (OutOfVideoMemoryException)
            {
                return null;
            }
        }
        PlanOptions Done(int ctx, string note, AgentFit fit, string? paid = null, PlanOptions? variant = null) =>
            (variant ?? o) with
            {
                ContextSize = ctx, ContextNote = $"{goal}: {note}", AgentTarget = target, AgentFit = fit, AgentNote = paid,
            };
        AgentFit FitOf(int ctx, PlacementPlan? p) =>
            ctx < ContextSize.AgentShortFloor && ctx < aim ? AgentFit.Unfit
            : ctx < minimum ? AgentFit.Short
            : p is not null && p.AgentSpeedWarnings.Count > 0 ? AgentFit.Slow
            : AgentFit.Ok;

        PlacementPlan? at = Try(floor, o);
        if (at is null)
        {
            return Done(auto, autoNote, FitOf(auto, null));
        }
        HardwareInfo hw = hardware(floor);
        // Stage A: costs paid only as the context fills (a slower full context, expert slots lent to the KV).
        var candidates = new List<int>();
        for (int ctx = floor * 2; ctx < aim; ctx *= 2)
        {
            candidates.Add(ctx);
        }
        if (aim > floor)
        {
            candidates.Add(aim);
        }
        string? why = null; // why the next larger candidate was not taken
        int stageA = floor;
        PlacementPlan stageAPlan = at;
        foreach (int ctx in Enumerable.Reverse(candidates))
        {
            ulong hostKv = inv.SessionBytes(inv.Layers, ctx, o.Sessions) - inv.SessionBytes(at.GpuLayers, ctx, o.Sessions);
            PlacementPlan? p = null;
            string? miss =
                hw.RamAvailable > 0 && hostKv > HostKvFraction * hw.RamAvailable ? $"{ctx} would put the CPU layers' KV over a quarter of the free RAM"
                : (p = Try(ctx, o)) is null ? $"{ctx} does not fit"
                : p.GpuLayers != at.GpuLayers || p.HeadOnGpu != at.HeadOnGpu ? $"{ctx} would cost GPU layers ({p.GpuLayers}/{p.LayerCount}{(p.HeadOnGpu ? "" : ", head on CPU")})"
                : p.ExpertMode != at.ExpertMode ? $"{ctx} would change the expert mode ({p.ExpertModeText})"
                : at.DmlAttention && !p.DmlAttention ? $"{ctx} would cost DirectML prefill attention"
                : p.EstimatedEmptyTokensPerSecond < ContextSize.AgentEmptyShare * at.EstimatedEmptyTokensPerSecond
                    ? $"{ctx} would decode a short chat at {F1(p.EstimatedEmptyTokensPerSecond)} tok/s instead of {F1(at.EstimatedEmptyTokensPerSecond)}"
                : p.EstimatedFullTokensPerSecond * ContextSize.AgentSafetyFactor < ContextSize.AgentDecodeWarn
                    ? $"{ctx} would decode at {F1(p.EstimatedFullTokensPerSecond)} tok/s full"
                : null;
            if (miss is null)
            {
                stageA = ctx;
                stageAPlan = p!;
                break;
            }
            why = miss;
        }
        if (auto >= stageA && auto >= minimum)
        {
            // Plain auto already goes as far (a model with little KV per token past the target).
            PlacementPlan? autoPlan = auto == stageA ? stageAPlan : Try(auto, o);
            string note = auto > aim ? $"auto's {auto} is past the target" : NoteFor(auto, aim, target, inv.Config.ContextLength);
            return Done(auto, note, FitOf(auto, autoPlan));
        }
        if (stageA >= minimum)
        {
            return Done(stageA, NoteFor(stageA, aim, target, inv.Config.ContextLength) +
                                (stageA < aim && why is not null ? $"; {why}" : ""), FitOf(stageA, stageAPlan));
        }

        // Stage B, only below the minimum: at exactly the minimum, the variant with the shortest steady agent turn
        // that is above the speed floors (costs paid from the first token: GPU layers, the head, the expert mode,
        // the MTP draft head's VRAM, DirectML attention).
        IEnumerable<PlanOptions> Variants()
        {
            yield return o;
            if (o.Mtp)
            {
                yield return o with { Mtp = false };
            }
            if (o.Tuning.DmlAttention == DmlAttentionMode.Auto)
            {
                yield return o with { Tuning = o.Tuning with { DmlAttention = DmlAttentionMode.Off } };
                if (o.Mtp)
                {
                    yield return o with { Mtp = false, Tuning = o.Tuning with { DmlAttention = DmlAttentionMode.Off } };
                }
            }
        }
        (PlacementPlan Plan, PlanOptions Options)? Best(int ctx)
        {
            (PlacementPlan, PlanOptions)? best = null;
            foreach (PlanOptions v in Variants())
            {
                if (Try(ctx, v) is { } p && !p.BelowAgentFloors &&
                    (best is null || p.SteadyTurnSeconds < best.Value.Item1.SteadyTurnSeconds))
                {
                    best = (p, v);
                }
            }
            return best;
        }
        PlacementPlan autoAt = Try(auto, o) ?? at;
        if (Best(minimum) is { } b)
        {
            return Done(minimum, $"{minimum} for agents, paid up front ({why ?? "the larger context costs speed from the first token"})",
                AgentFit.Slow, Paid(b.Plan, autoAt), b.Options);
        }
        // Below the minimum: the largest candidate some variant holds above the floors, never below auto.
        PlacementPlan? m = Try(minimum, o);
        string unreachable = $"{minimum} for agents is not reachable at a usable speed" +
                             (m is null ? " (it does not fit)" : $": best {m.GpuLayers}/{m.LayerCount} layers{(m.HeadOnGpu ? "" : ", head on CPU")}, " +
                                 $"est. {F1(m.EstimatedFullTokensPerSecond)} tok/s full, prefill {m.EstimatedColdPrefillTokensPerSecond:F0} tok/s");
        foreach (int ctx in Enumerable.Reverse(candidates.Where(c => c < minimum && c > Math.Max(auto, stageA))))
        {
            if (Best(ctx) is { } below)
            {
                return Done(ctx, unreachable, FitOf(ctx, null), Paid(below.Plan, autoAt), below.Options);
            }
        }
        int fallback = Math.Max(auto, stageA);
        return Done(fallback, unreachable, FitOf(fallback, null));
    }

    /// <summary>Why the agent context stops where it does when nothing was paid up front.</summary>
    private static string NoteFor(int ctx, int aim, int target, int trained) =>
        ctx == trained && ctx < target ? "the model's trained length"
        : ctx == target ? "the target"
        : ctx == aim && ctx == ContextSize.AutoCeiling ? $"the auto ceiling (trained for {trained})"
        : ctx == aim ? "the ceiling"
        : $"the largest that costs nothing up front";

    /// <summary>What <paramref name="p"/> pays from the first token against the plan of plain auto
    /// (<paramref name="auto"/>): "3 layers and the output head on the CPU: est. 27.3 tok/s for a short chat instead of 76.1 (16.8 with the context full)";
    /// null when it pays nothing.</summary>
    private static string? Paid(PlacementPlan p, PlacementPlan auto)
    {
        var parts = new List<string>();
        if (p.GpuLayers < auto.GpuLayers)
        {
            parts.Add($"{auto.GpuLayers - p.GpuLayers} layer{(auto.GpuLayers - p.GpuLayers == 1 ? "" : "s")}");
        }
        if (auto.HeadOnGpu && !p.HeadOnGpu)
        {
            parts.Add("the output head");
        }
        string moved = parts.Count > 0 ? string.Join(" and ", parts) + " on the CPU" : "";
        var other = new List<string>();
        if (moved.Length > 0)
        {
            other.Add(moved);
        }
        if (p.ExpertMode != auto.ExpertMode)
        {
            other.Add($"experts {p.ExpertModeText} instead of {auto.ExpertModeText}");
        }
        if (auto.MtpOnGpu && !p.MtpOnGpu)
        {
            other.Add("the MTP draft head on the CPU");
        }
        if (auto.DmlAttention && !p.DmlAttention)
        {
            other.Add("no DirectML prefill attention");
        }
        return other.Count == 0 ? null
            : string.Create(CultureInfo.InvariantCulture,
                $"{string.Join(", ", other)}: est. {p.EstimatedEmptyTokensPerSecond:F1} tok/s for a short chat instead of " +
                $"{auto.EstimatedEmptyTokensPerSecond:F1} ({p.EstimatedFullTokensPerSecond:F1} with the context full)");
    }
}
