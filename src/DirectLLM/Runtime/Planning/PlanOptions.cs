using DirectLLM.Gpu;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>Inputs of <see cref="PlacementSolver.Solve"/>: the <see cref="PlacementOptions"/> plus the context and
/// batch sizes the VRAM is reserved for.</summary>
public sealed record PlanOptions
{
    /// <summary>Placement choices (the solver reads GPU layers, expert mode/slots, decode miss policy, sessions and
    /// the host expert source/budget).</summary>
    public PlacementOptions Placement { get; init; } = new();

    /// <summary>KV cache capacity per session, in tokens (already clamped to the model).</summary>
    public int ContextSize { get; init; } = 4096;

    /// <summary>Tokens per forward step during prefill.</summary>
    public int MaxBatch { get; init; } = 256;

    /// <inheritdoc cref="PlacementOptions.GpuLayers"/>
    public int GpuLayers { get => Placement.GpuLayers; init => Placement = Placement with { GpuLayers = value }; }

    /// <inheritdoc cref="PlacementOptions.ExpertMode"/>
    public ExpertMode? ExpertMode { get => Placement.ExpertMode; init => Placement = Placement with { ExpertMode = value }; }

    /// <inheritdoc cref="PlacementOptions.MaxExpertSlots"/>
    public int MaxExpertSlots { get => Placement.MaxExpertSlots; init => Placement = Placement with { MaxExpertSlots = value }; }

    /// <inheritdoc cref="PlacementOptions.DecodeMissPolicy"/>
    public ExpertMissPolicy DecodeMissPolicy
    {
        get => Placement.DecodeMissPolicy;
        init => Placement = Placement with { DecodeMissPolicy = value };
    }

    /// <inheritdoc cref="PlacementOptions.Sessions"/>
    public int Sessions { get => Placement.Sessions; init => Placement = Placement with { Sessions = value }; }

    /// <inheritdoc cref="PlacementOptions.ExpertSource"/>
    public ExpertSource ExpertSource { get => Placement.ExpertSource; init => Placement = Placement with { ExpertSource = value }; }

    /// <inheritdoc cref="PlacementOptions.RamBudget"/>
    public long RamBudget { get => Placement.RamBudget; init => Placement = Placement with { RamBudget = value }; }
}
