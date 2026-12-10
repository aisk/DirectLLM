namespace DirectLLM.Runtime;

/// <summary>Whether generation drafts tokens with the model's multi-token-prediction head and verifies them in one
/// forward pass (<see cref="SpeculativeOptions"/>).</summary>
public enum SpeculativeMode
{
    /// <summary>The draft head is loaded for the families where speculation can pay
    /// (<see cref="IModelArchitecture.SpeculatesByDefault"/>), when the model has an MTP layer; generation then
    /// measures speculative and plain steps and keeps the faster (<see cref="SpeculationController"/>).</summary>
    Auto,

    /// <summary>On whenever the model has an MTP layer.</summary>
    On,

    /// <summary>Plain decoding; the MTP layer is not loaded.</summary>
    Off,
}

/// <summary>Speculative decoding with the model's MTP (nextn) layer: each decode step drafts up to
/// <see cref="Depth"/> tokens with the draft head (the MTP layer chained on its own output), then the trunk evaluates
/// the sampled token and the drafts in one batch and keeps the longest prefix it agrees with (greedy: the same
/// argmax; with temperature: speculative sampling). The output is the one plain decoding gives: token for token with
/// greedy sampling, in distribution otherwise.</summary>
public sealed record SpeculativeOptions
{
    /// <summary>Most drafts per step: the verify batch has Depth + 1 rows, and the recurrent layers roll back to any of
    /// them (<see cref="Model.CheckpointRing{TBuffer}.SpeculationSlots"/>).</summary>
    public const int MaxDepth = Model.CheckpointRing<object>.SpeculationSlots;

    public SpeculativeMode Mode { get; init; } = SpeculativeMode.Auto;

    /// <summary>Drafts per step, 1 to <see cref="MaxDepth"/>; 0 = the family's default
    /// (<see cref="IModelArchitecture.DefaultSpeculativeDepth"/>).</summary>
    public int Depth { get; init; }

    /// <summary>Vocabulary rows the draft head picks from (the first ones, the frequent tokens); 0 = the family's
    /// default (<see cref="IModelArchitecture.DraftVocabulary"/>), -1 = the whole vocabulary.</summary>
    public int DraftVocabulary { get; init; }
}
