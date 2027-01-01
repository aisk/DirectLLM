using DirectLLM.Gpu;
using System.Globalization;

namespace DirectLLM.Runtime;

/// <summary>The context of <c>--context auto:N</c> and <c>auto:agents</c> (docs/design.md, "The agent context goal").</summary>
internal static partial class PlacementSolver
{
    /// <summary>The options of an <c>auto:N</c> plan: the context, its note, the agent fit and what it paid up front,
    /// and the variant of the options it was solved with (stage B may turn the MTP draft head or the prefill stream off).
    /// <paramref name="readSeconds"/>: the longest a full context past <see cref="ContextSize.AgentTarget"/> may take to
    /// be read from nothing (<see cref="ContextSize.Agents"/>); null for a target the user named. <paramref name="autoBatch"/>: the
    /// prefill batch is chosen after the context, so the reading time is that of the batch each context would get.</summary>
    internal static PlanOptions ChooseAgentContext(ModelInventory inv, Func<int, HardwareInfo> hardware, PlanOptions o,
        int ceiling, int target, double? readSeconds = null, bool autoBatch = false)
    {
        static string F1(double x) => x.ToString("F1", CultureInfo.InvariantCulture);
        string goal = readSeconds is null ? "auto:" + ContextSize.Short(target) : ContextSize.AgentsText;
        (int auto, string autoNote) = ChooseContext(inv, hardware, o, Math.Min(ceiling, ContextSize.AutoCeiling));
        int floor = Math.Min(ContextSize.AutoFloor, ceiling);
        int aim = Math.Min(target, ceiling);
        int minimum = Math.Min(ContextSize.AgentMinimum, aim);
        // The RAM split of KV first does not move the context; the speed warnings read the plan with it.
        PlacementPlan? Try(int ctx, PlanOptions with, bool split = false)
        {
            try
            {
                return Solve(inv, hardware(ctx), with with { ContextSize = ctx, KvFirst = split && o.KvFirst });
            }
            catch (OutOfVideoMemoryException)
            {
                return null;
            }
        }
        PlanOptions Done(int ctx, string note, AgentFit fit, AgentCost? paid = null, PlanOptions? variant = null) =>
            (variant ?? o) with
            {
                ContextSize = ctx, ContextNote = $"{goal}: {note}", AgentTarget = target, AgentFit = fit, AgentCost = paid,
            };
        AgentFit FitOf(int ctx, PlacementPlan? p) =>
            ctx < ContextSize.AgentShortFloor && ctx < aim ? AgentFit.Unfit
            : ctx < minimum ? AgentFit.Short
            : p is not null && (Try(ctx, o, split: true) ?? p).AgentSpeedWarnings.Count > 0 ? AgentFit.Slow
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
        double Reading(int ctx, PlacementPlan p)
        {
            PlanOptions v = autoBatch ? o with { MaxBatch = ChooseBatch(inv, hardware(ctx), o with { ContextSize = ctx }) } : o;
            return (Try(ctx, v) ?? p).ReadSeconds;
        }
        // Why stage A does not take ctx (null: it does), and its plan; Read: only because of the time to read it.
        (string? Miss, bool Read, PlacementPlan? Plan) Check(int ctx)
        {
            ulong hostKv = inv.SessionBytes(inv.Layers, ctx, o.Sessions) - inv.SessionBytes(at.GpuLayers, ctx, o.Sessions);
            PlacementPlan? p = null;
            string? miss =
                hw.RamAvailable > 0 && hostKv > HostKvFraction * hw.RamAvailable ? $"{ctx} would put the CPU layers' KV over a quarter of the free RAM"
                : (p = Try(ctx, o)) is null ? $"{ctx} does not fit"
                : p.GpuLayers != at.GpuLayers || p.HeadOnGpu != at.HeadOnGpu ? $"{ctx} would cost GPU layers ({p.GpuLayers}/{p.LayerCount}{(p.HeadOnGpu ? "" : ", head on CPU")})"
                : p.ExpertMode != at.ExpertMode ? $"{ctx} would change the expert mode ({p.ExpertModeText})"
                : p.EstimatedEmptyTokensPerSecond < ContextSize.AgentEmptyShare * at.EstimatedEmptyTokensPerSecond
                    ? $"{ctx} would decode a short chat at {F1(p.EstimatedEmptyTokensPerSecond)} tok/s instead of {F1(at.EstimatedEmptyTokensPerSecond)}"
                : p.EstimatedFullTokensPerSecond * ContextSize.AgentSafetyFactor < ContextSize.AgentDecodeWarn
                    ? $"{ctx} would decode at {F1(p.EstimatedFullTokensPerSecond)} tok/s full"
                : null;
            if (miss is null && readSeconds is { } limit && ctx > ContextSize.AgentTarget &&
                Reading(ctx, p!) is var read && read > limit)
            {
                return ($"{ctx} would take {F1(read / 60)} min to read from nothing (at most {limit / 60:F0})", true, p);
            }
            return (miss, false, p);
        }
        int above = 0; // the smallest candidate that only its reading time rules out
        bool byReading = false; // the next larger context is ruled out by that time
        foreach (int ctx in Enumerable.Reverse(candidates))
        {
            (string? miss, bool read, PlacementPlan? p) = Check(ctx);
            if (miss is null)
            {
                stageA = ctx;
                stageAPlan = p!;
                break;
            }
            why = miss;
            above = read ? ctx : 0;
            byReading = read;
        }
        // The reading time grows with every token, so its limit is met between two doublings, not at one.
        for (int step = ContextSize.AutoFloor; above - stageA > step;)
        {
            int ctx = stageA + (above - stageA) / (2 * step) * step;
            if (ctx == stageA)
            {
                break;
            }
            (string? miss, bool read, PlacementPlan? p) = Check(ctx);
            if (miss is null)
            {
                stageA = ctx;
                stageAPlan = p!;
            }
            else
            {
                above = ctx;
                why = miss;
                byReading = read;
            }
        }
        // What held the context under the aim: the rule it stops at, and what the next larger one would have cost.
        string Held(int ctx, string note) => (byReading ? "the largest within the reading time" : note) + (why is null ? "" : $"; {why}");
        if (auto >= stageA && auto >= minimum)
        {
            // Plain auto already goes as far (a model with little KV per token past the target).
            PlacementPlan? autoPlan = auto == stageA ? stageAPlan : Try(auto, o);
            string note = auto > aim ? $"auto's {auto} is past the target" : NoteFor(auto, aim, target, inv.Config.ContextLength);
            if (auto < aim)
            {
                note = auto == stageA ? Held(auto, note) : $"what auto gives; {why}";
            }
            return Done(auto, note, FitOf(auto, autoPlan));
        }
        if (stageA >= minimum)
        {
            string note = NoteFor(stageA, aim, target, inv.Config.ContextLength);
            return Done(stageA, stageA < aim ? Held(stageA, note) : note, FitOf(stageA, stageAPlan));
        }

        // Stage B, only below the minimum: at exactly the minimum, the variant with the shortest steady agent turn
        // that is above the speed floors (costs paid from the first token: GPU layers, the head, the expert mode,
        // the MTP draft head's VRAM).
        IEnumerable<PlanOptions> Variants()
        {
            yield return o;
            if (o.Mtp)
            {
                yield return o with { Mtp = false };
            }
            if (o.Debug.PrefillStream == PrefillStreamMode.Auto)
            {
                // The stream may have cost the layer that keeps decode above the floor.
                yield return o with { Debug = o.Debug with { PrefillStream = PrefillStreamMode.Off } };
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
                AgentFit.Slow, AgentCost.Of(b.Plan, autoAt), b.Options);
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
                return Done(ctx, unreachable, FitOf(ctx, null), AgentCost.Of(below.Plan, autoAt), below.Options);
            }
        }
        int fallback = Math.Max(auto, stageA);
        return Done(fallback, unreachable, FitOf(fallback, null));
    }

    /// <summary>Why the agent context stops where it does when nothing was paid up front.</summary>
    private static string NoteFor(int ctx, int aim, int target, int trained) =>
        ctx == trained && ctx < target ? "the model's trained length"
        : ctx == target ? "the target"
        : ctx == aim && ctx is ContextSize.AutoCeiling or ContextSize.AgentCeiling ? $"the auto ceiling (trained for {trained})"
        : ctx == aim ? "the ceiling"
        : $"the largest that costs nothing up front";
}
