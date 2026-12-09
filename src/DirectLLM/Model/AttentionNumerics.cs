namespace DirectLLM.Model;

/// <summary>Numeric conventions both devices' attention follow, so CPU and GPU layers produce the same numbers.</summary>
public static class AttentionNumerics
{
    /// <summary>Batches of fewer tokens round their rotated queries to fp16 (when rounding is on,
    /// <c>CpuAttention.RoundQueryToF16</c>): llama.cpp's CPU flash attention converts Q to fp16 below its query tile
    /// of 64 and keeps it in fp32 from there.</summary>
    public const int RoundQueryBelow = 64;
}
