using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>DirectML attention: whether a plan can use it and its VRAM reservation.</summary>
internal static partial class PlacementSolver
{
    /// <summary>The smallest key count of a prefill batch that uses DirectML attention: the debug key, else the
    /// adapter's default (<see cref="AdapterDefaults"/>).</summary>
    internal static int DmlAttentionMinKeys(HardwareInfo hw, PlanOptions o) =>
        o.Tuning.DmlAttentionMinKeys ?? hw.Defaults.DmlAttentionMinKeys;

    /// <summary>Why the plan does not reserve DirectML attention (the kernel paths keep the own kernels, the device or
    /// model is unsupported, the context is below the threshold), else null.</summary>
    internal static string? DmlAttentionUnavailable(ModelConfig c, HardwareInfo hw, PlanOptions o)
    {
        if (hw.Kernels.Paths.PrefillAttention != PrefillAttentionPath.Dml)
        {
            return "attn-prefill chose the own kernels";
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
        return null;
    }

    /// <summary>Most keys a DirectML attention pass sees at a context of <paramref name="contextSize"/>: the context,
    /// unless the family's attention layers switch to sparse attention past a fixed window
    /// (<see cref="IModelArchitecture.DmlKeyCapacity"/>); then the reservation is sized for that window and does not
    /// grow with the context.</summary>
    public static int DmlKeyCapacity(ModelConfig c, int contextSize) =>
        ModelArchitectures.Of(c).DmlKeyCapacity(c, contextSize);

    /// <summary>VRAM of DirectML attention with <see cref="DmlAttention.MaxRows"/> rows per pass at a context of
    /// <paramref name="contextSize"/> keys: the execution temporary of the largest pass (as DirectML reported it
    /// when probed, <see cref="HardwareInfo.DmlAttentionBytes"/>, else <see cref="DmlAttention.EstimateTemporaryBytes"/>)
    /// plus its causal mask.</summary>
    public static ulong DmlAttentionReserve(ModelConfig c, HardwareInfo hw, int contextSize)
    {
        const int rows = DmlAttention.MaxRows;
        int capacity = DmlKeyCapacity(c, contextSize);
        int keys = DmlAttention.KeyBucket(capacity, capacity);
        ulong temp = hw.DmlAttentionBytes is { } measured && measured.TryGetValue((rows, keys), out ulong m)
            ? m
            : DmlAttention.EstimateTemporaryBytes(c.HeadCount, c.HeadCountKv, c.HeadDim, rows, keys);
        return temp + DmlAttention.MaskBytes(rows, keys);
    }
}
