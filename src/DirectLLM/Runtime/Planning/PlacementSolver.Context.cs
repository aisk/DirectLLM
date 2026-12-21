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
    /// layers, the output head, the expert mode and DirectML attention of the plan at the floor, whose estimated
    /// decode speed with the context full keeps <see cref="ContextSize.AutoFullDecodeShare"/> of the floor plan's
    /// estimate, and whose KV cache of the CPU layers fits in <see cref="HostKvFraction"/> of the free RAM. The rule
    /// knows no family: what decode attention reads per cached key comes from the architecture
    /// (<see cref="DecodeAttentionBytes"/>), and the expert slots a larger KV cache takes lower the estimate through
    /// the hit curve. <paramref name="hardware"/> gives the hardware for a context (the DirectML attention probe
    /// depends on it). Returns the context and a note with the estimates that decided it.</summary>
    internal static (int Context, string Note) ChooseContext(ModelInventory inv, Func<int, HardwareInfo> hardware,
        PlanOptions o, int ceiling)
    {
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
            $"{tps.ToString("F1", CultureInfo.InvariantCulture)} ({Pct(tps / baseline)}) with {ctx} full";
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
            else if (p.DmlAttention != at.DmlAttention)
            {
                why = $"{ctx} would cost DirectML prefill attention";
            }
            else if (p.EstimatedFullTokensPerSecond < ContextSize.AutoFullDecodeShare * baseline)
            {
                why = Full(ctx, p.EstimatedFullTokensPerSecond);
            }
            if (why is null)
            {
                string reason = ctx < ceiling
                    ? $"the largest that keeps {Pct(ContextSize.AutoFullDecodeShare)} of the decode estimate at {floor} when full"
                    : ctx == inv.Config.ContextLength ? "the model's trained length"
                    : ctx == ContextSize.AutoCeiling ? $"the auto ceiling (trained for {inv.Config.ContextLength})"
                    : "the ceiling";
                // The empty estimate is a short chat's: the KV cache is allocated in full, so the expert slots it
                // takes cost every token, not only those of a long conversation.
                return (ctx, $"auto: {reason}; est. decode {baseline.ToString("F1", CultureInfo.InvariantCulture)} tok/s at {floor}, " +
                             $"{p!.EstimatedEmptyTokensPerSecond.ToString("F1", CultureInfo.InvariantCulture)} empty and " +
                             Full(ctx, p.EstimatedFullTokensPerSecond) + (next is null ? "" : $"; {next}"));
            }
            next = why;
        }
        return (floor, $"auto: est. decode {baseline.ToString("F1", CultureInfo.InvariantCulture)} tok/s at {floor}; {next}");
    }
}
