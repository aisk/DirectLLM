namespace DirectLLM.Model;

/// <summary>Attention switches an engine's CPU and GPU backends share (one instance per engine, so two engines in a
/// process and tests that compare variants do not see each other's).</summary>
internal sealed record AttentionTuning
{
    public static AttentionTuning Default { get; } = new();

    /// <summary>Qwen4's QSA layers attend densely at every position, never through the indexer (tests: compare
    /// against the indexer below its budget).</summary>
    public bool ForceDenseQsa { get; init; }

    /// <summary>The CSV file the GPU's QSA layers append their pool reuse to (<see cref="Gpu.QsaPoolTrace"/>; null:
    /// none).</summary>
    public string? QsaTrace { get; init; }
}
