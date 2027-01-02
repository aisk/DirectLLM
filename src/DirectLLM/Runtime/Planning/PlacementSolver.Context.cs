using System.Globalization;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime;

/// <summary>The context of <see cref="ContextSize.Auto"/>.</summary>
internal static partial class PlacementSolver
{
    /// <summary>Share of the free RAM the KV cache of the CPU layers may take when the context is chosen.</summary>
    public const double HostKvFraction = 0.25;

    /// <summary>The context of <see cref="ContextSize.Auto"/>: the largest of <see cref="ContextSize.AutoFloor"/>
    /// doubled up to <paramref name="ceiling"/> (and <paramref name="ceiling"/> itself) whose plan keeps the GPU
    /// layers, the output head and the expert mode of the plan at the floor (not DirectML attention, which only takes
    /// spare VRAM and gives way to a longer context), whose estimated
    /// time per token with the context full is within <see cref="ContextSize.AutoFullLimit"/> of the floor plan's,
    /// and whose KV cache of the CPU layers fits in <see cref="HostKvFraction"/> of the free RAM. The rule
    /// knows no family: what decode attention reads per cached key comes from the architecture
    /// (<see cref="DecodeAttentionBytes"/>), and the expert slots a larger KV cache takes lower the estimate through
    /// the hit curve. <paramref name="hardware"/> gives the hardware for a context (the DirectML attention probe
    /// depends on it). Returns the context and a note with the estimates that decided it.</summary>
    internal static (int Context, string Note) ChooseContext(ModelInventory inv, Func<int, HardwareInfo> hardware,
        PlanOptions o, int ceiling)
    {
        o = o with { KvFirst = false }; // the RAM split does not move the context
        int floor = Math.Min(ContextSize.AutoFloor, ceiling);
        PlacementPlan? Try(int ctx)
        {
            try
            {
                return Solve(inv, hardware(ctx), o with { ContextSize = ctx });
            }
            catch (OutOfVideoMemoryException)
            {
                return null;
            }
        }
        if (Try(floor) is not { } at)
        {
            return (floor, "auto");
        }
        if (ceiling <= floor)
        {
            return (floor, "auto: the model's trained length");
        }
        var candidates = new List<int>();
        for (int ctx = floor * 2; ctx < ceiling; ctx *= 2)
        {
            candidates.Add(ctx);
        }
        candidates.Add(ceiling);
        HardwareInfo hw = hardware(floor);
        double baseline = at.EstimatedTokensPerSecond;
        static string Pct(double x) => (x * 100).ToString("F0", CultureInfo.InvariantCulture) + "%";
        string Full(int ctx, double tps) =>
            $"{tps.ToString("F1", CultureInfo.InvariantCulture)} ({Pct(tps / baseline)}, " +
            $"{((1 / tps - 1 / baseline) * 1e3).ToString("+0.0;-0.0", CultureInfo.InvariantCulture)} ms a token) with {ctx} full";
        string? next = null; // why the next larger candidate was not taken
        foreach (int ctx in Enumerable.Reverse(candidates))
        {
            string? why = null;
            PlacementPlan? p = null;
            ulong hostKv = inv.SessionBytes(inv.Layers, ctx, o.Sessions) - inv.SessionBytes(at.GpuLayers, ctx, o.Sessions);
            if (hw.RamAvailable > 0 && hostKv > HostKvFraction * hw.RamAvailable)
            {
                why = $"{ctx} would put over {Pct(HostKvFraction)} of the free RAM in the CPU layers' KV";
            }
            else if ((p = Try(ctx)) is null)
            {
                why = $"{ctx} does not fit";
            }
            else if (p.GpuLayers != at.GpuLayers || p.HeadOnGpu != at.HeadOnGpu)
            {
                why = $"{ctx} would cost GPU layers ({p.GpuLayers}/{p.LayerCount}{(p.HeadOnGpu ? "" : ", head on CPU")})";
            }
            else if (p.ExpertMode != at.ExpertMode)
            {
                why = $"{ctx} would change the expert mode ({p.ExpertModeText})";
            }
            else if (1 / p.EstimatedFullTokensPerSecond > ContextSize.AutoFullLimit(1 / baseline))
            {
                why = Full(ctx, p.EstimatedFullTokensPerSecond);
            }
            if (why is null)
            {
                string reason = ctx < ceiling
                    ? $"the largest that, when full, keeps {Pct(ContextSize.AutoFullDecodeShare)} of the decode estimate at {floor} " +
                      $"or adds at most {(ContextSize.AutoFullExtraSeconds * 1e3).ToString(CultureInfo.InvariantCulture)} ms a token"
                    : ctx == inv.Config.ContextLength ? "the model's trained length"
                    : ctx == ContextSize.AutoCeiling ? $"the auto ceiling (trained for {inv.Config.ContextLength})"
                    : "the ceiling";
                // The empty estimate is a short chat's. An expert cache in VRAM has the slots that the GPU layers' KV takes
                // only as the context fills; the host's share of the KV is charged from the first token.
                return (ctx, $"auto: {reason}; est. decode {baseline.ToString("F1", CultureInfo.InvariantCulture)} tok/s at {floor}, " +
                             $"{p!.EstimatedEmptyTokensPerSecond.ToString("F1", CultureInfo.InvariantCulture)} empty and " +
                             Full(ctx, p.EstimatedFullTokensPerSecond) + (next is null ? "" : $"; {next}"));
            }
            next = why;
        }
        return (floor, $"auto: est. decode {baseline.ToString("F1", CultureInfo.InvariantCulture)} tok/s at {floor}; {next}");
    }

    /// <summary>The context and prefill batch of a GPU plan that leaves both to the planner. The context rule
    /// (<see cref="ChooseContext"/>) gives the largest context, the batch rule (<see cref="ChooseBatch"/>) the batch
    /// of each context; then the reference turn of the batch rule, the floor's prompt
    /// (<see cref="AgentTurn.ColdPromptTokens"/>, at most the floor less one token, so every candidate holds it) from
    /// position 0 and <see cref="BatchTurnDecodeTokens"/> decoded after it, weighs the two: the largest context of
    /// the context rule's ladder, from its choice down, whose plan at its batch takes
    /// that turn within <see cref="ContextSize.AutoFullLimit"/> of the floor's plan at its batch (a larger context may
    /// slow the tokens of a short turn as much as those of a full context). A larger KV
    /// cache can cost a slot cache's prefill batch: the batch rule keeps the expert mode and the decode estimate, so
    /// on a small card a context that keeps the cache only at a small batch prefills far slower than the floor, while
    /// with the KV lent to the cache a short turn decodes about the same at either.</summary>
    internal static (int Context, int Batch, string Note) ChooseContextAndBatch(ModelInventory inv,
        Func<int, HardwareInfo> hardware, PlanOptions o, int ceiling)
    {
        o = o with { KvFirst = false };
        (int context, string note) = ChooseContext(inv, hardware, o, ceiling);
        int Batch(int ctx) => ChooseBatch(inv, hardware(ctx), o with { ContextSize = ctx });
        int batch = Batch(context);
        int floor = Math.Min(ContextSize.AutoFloor, ceiling);
        if (context <= floor)
        {
            return (context, batch, note);
        }
        int prompt = Math.Min(AgentTurn.ColdPromptTokens, floor - 1);
        double Turn(int ctx, int b)
        {
            try
            {
                return ReferenceTurnSeconds(Solve(inv, hardware(ctx), o with { ContextSize = ctx, MaxBatch = b }), prompt);
            }
            catch (OutOfVideoMemoryException)
            {
                return double.PositiveInfinity;
            }
        }
        int floorBatch = Batch(floor);
        double reference = Turn(floor, floorBatch);
        if (!double.IsFinite(reference))
        {
            return (context, batch, note);
        }
        static string S(double s) => s.ToString("F1", CultureInfo.InvariantCulture);
        string? why = null; // why the larger context was not taken
        for (int ctx = context; ctx > floor; ctx = LowerRung(ctx, floor))
        {
            int b = ctx == context ? batch : Batch(ctx);
            double t = Turn(ctx, b);
            if (t <= ContextSize.AutoFullLimit(reference, BatchTurnDecodeTokens))
            {
                return ctx == context ? (ctx, b, note) : (ctx, b, $"auto: {why}");
            }
            why ??= $"{context} would take a {prompt}-token turn {S(t)} s at batch {b} against {S(reference)} s at " +
                    $"{floor} (batch {floorBatch}); by decode alone {(note.StartsWith("auto: ", StringComparison.Ordinal) ? note[6..] : note)}";
        }
        return (floor, floorBatch, $"auto: {why}");
    }

    /// <summary>The next smaller context of the context rule's ladder (the doublings of <paramref name="floor"/>)
    /// below <paramref name="ctx"/>.</summary>
    private static int LowerRung(int ctx, int floor)
    {
        int rung = floor;
        while (rung * 2 < ctx)
        {
            rung *= 2;
        }
        return rung;
    }

    /// <summary>Estimated seconds of a reference turn on <paramref name="p"/>: <paramref name="prompt"/> tokens
    /// prefilled from position 0, then <see cref="BatchTurnDecodeTokens"/> decoded at the keys halfway
    /// through them.</summary>
    internal static double ReferenceTurnSeconds(PlacementPlan p, int prompt)
    {
        double decode = p.Estimator?.At(prompt + BatchTurnDecodeTokens / 2) ?? 0;
        return p.Prefill is null || decode <= 0 ? double.PositiveInfinity
            : p.Prefill.Seconds(prompt, 0) + BatchTurnDecodeTokens / decode;
    }
}
