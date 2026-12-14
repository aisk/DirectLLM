namespace DirectLLM.Model;

/// <summary>Numeric conventions both devices' attention follow, so CPU and GPU layers produce the same numbers.</summary>
internal static class AttentionNumerics
{
    /// <summary>Batches of fewer tokens round their rotated queries to fp16 (when rounding is on,
    /// <see cref="AttentionTuning.RoundQueryToF16"/>): llama.cpp's CPU flash attention converts Q to fp16 below its
    /// query tile of 64 and keeps it in fp32 from there.</summary>
    public const int RoundQueryBelow = 64;

    /// <summary>Whether a batch of <paramref name="n"/> tokens rounds its queries under <paramref name="tuning"/>.</summary>
    public static bool RoundsQuery(this AttentionTuning tuning, int n) => tuning.RoundQueryToF16 && n < RoundQueryBelow;
}

/// <summary>Attention switches an engine's CPU and GPU backends share (one instance per engine, so two engines in a
/// process and tests that compare variants do not see each other's).</summary>
internal sealed record AttentionTuning
{
    public static AttentionTuning Default { get; } = new();

    /// <summary>For batches under <see cref="AttentionNumerics.RoundQueryBelow"/> tokens, round each query head to
    /// fp16 before the K dot products, as llama.cpp's CPU flash attention does there (its one-chunk path converts Q to
    /// the K cache type; its tiled path for &gt;= 64 queries keeps Q in fp32). On by default so outputs track
    /// llama.cpp closely; off: fp32 queries everywhere.</summary>
    public bool RoundQueryToF16 { get; init; } = true;

    /// <summary>Qwen4's QSA layers attend densely at every position, never through the indexer (tests: compare
    /// against the indexer below its budget).</summary>
    public bool ForceDenseQsa { get; init; }
}
