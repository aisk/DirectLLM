using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>DirectML attention: whether a plan can use it, its row ladder and its VRAM reservation.</summary>
internal static partial class PlacementSolver
{
    /// <summary>Row caps (rows per DirectML attention pass) Auto tries, fastest first: at 8K keys a 256-row pass
    /// costs 0.068 ms per row, 128 rows 0.086, 64 rows 0.103 (8B, RX 6800), while the temporary shrinks ~2x per
    /// step.</summary>
    public static readonly int[] DmlRowLadder = [DmlAttention.MaxRows, 128, DmlAttention.MinRows];

    /// <summary>Share of the estimated decode speed an expert cache may lose to the DirectML attention reservation
    /// (Auto): below it the cache keeps the VRAM.</summary>
    public const double DmlCacheTolerance = 0.02;

    /// <summary>The smallest key count of a prefill batch that uses DirectML attention: the debug key, else the
    /// adapter's default (<see cref="AdapterDefaults"/>).</summary>
    internal static int DmlAttentionMinKeys(HardwareInfo hw, PlanOptions o) =>
        o.Tuning.DmlAttentionMinKeys ?? hw.Defaults.DmlAttentionMinKeys;

    /// <summary>Why the plan cannot use DirectML attention at all (mode off, device or model unsupported, context
    /// below the threshold), else null.</summary>
    internal static string? DmlAttentionUnavailable(ModelConfig c, HardwareInfo hw, PlanOptions o)
    {
        if (o.Tuning.DmlAttention == DmlAttentionMode.Off)
        {
            return "off";
        }
        if (!hw.GpuAvailable)
        {
            return "no GPU";
        }
        if (hw.DmlAttentionUnsupported is { } why)
        {
            return why;
        }
        int minKeys = DmlAttentionMinKeys(hw, o);
        if (o.ContextSize < Math.Max(minKeys, DmlAttention.MinQueries))
        {
            return $"context {o.ContextSize} below the {minKeys}-key threshold";
        }
        if (o.Tuning.DmlAttention == DmlAttentionMode.Auto && !hw.DmlAttentionBeatsGroupedKernel &&
            GpuKernels.GroupedShape(c.HeadCount, c.HeadCountKv, c.HeadDim))
        {
            return "the own grouped kernel is as fast here; dml-attention=on forces it";
        }
        if (o.Tuning.DmlAttention == DmlAttentionMode.Auto && o.Tuning.TiledAttention != TiledAttentionMode.Off &&
            AttnTileConfig.Covers(c.HeadCount, c.HeadCountKv, c.HeadDim))
        {
            return "the own tiled kernel covers the shape; dml-attention=on forces it";
        }
        return null;
    }

    /// <summary>Most keys a DirectML attention pass sees at a context of <paramref name="contextSize"/>: the context,
    /// unless the family's attention layers switch to sparse attention past a fixed window
    /// (<see cref="IModelArchitecture.DmlKeyCapacity"/>); then the reservation is sized for that window and does not
    /// grow with the context.</summary>
    public static int DmlKeyCapacity(ModelConfig c, int contextSize) =>
        ModelArchitectures.Of(c).DmlKeyCapacity(c, contextSize);

    /// <summary>VRAM of DirectML attention with <paramref name="rows"/> rows per pass at a context of
    /// <paramref name="contextSize"/> keys: the execution temporary of the largest pass (as DirectML reported it
    /// when probed, <see cref="HardwareInfo.DmlAttentionBytes"/>, else <see cref="DmlAttention.EstimateTemporaryBytes"/>)
    /// plus its causal mask.</summary>
    public static ulong DmlAttentionReserve(ModelConfig c, HardwareInfo hw, int rows, int contextSize)
    {
        int capacity = DmlKeyCapacity(c, contextSize);
        int keys = DmlAttention.KeyBucket(capacity, capacity);
        ulong temp = hw.DmlAttentionBytes is { } measured && measured.TryGetValue((rows, keys), out ulong m)
            ? m
            : DmlAttention.EstimateTemporaryBytes(c.HeadCount, c.HeadCountKv, c.HeadDim, rows, keys);
        return temp + DmlAttention.MaskBytes(rows, keys);
    }
}
