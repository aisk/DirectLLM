using DirectLLM.Gpu;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>Inputs of <see cref="PlacementSolver.Solve"/>: the <see cref="PlacementOptions"/> plus the context and
/// batch sizes the VRAM is reserved for.</summary>
public sealed record PlanOptions
{
    /// <summary>Placement choices (the solver reads GPU layers, expert mode/slots, decode miss policy, sessions, the
    /// host expert source/budget and the DirectML attention mode and threshold). The placement properties below
    /// forward to it; in one initializer, set Placement before them (set after one of them, it throws <see cref="InvalidOperationException"/> instead of
    /// replacing it).</summary>
    public PlacementOptions Placement
    {
        get => _placement;
        init
        {
            _forwarded.ThrowIfSet(this, nameof(PlanOptions));
            _placement = value;
        }
    }

    private PlacementOptions _placement = new();
    private ForwardingMark _forwarded;

    private void Forward(PlacementOptions placement)
    {
        _placement = placement;
        _forwarded.Set(this);
    }

    /// <summary>KV cache capacity per session, in tokens (already clamped to the model).</summary>
    public int ContextSize { get; init; } = 4096;

    /// <summary>Tokens per forward step during prefill.</summary>
    public int MaxBatch { get; init; } = 256;

    /// <inheritdoc cref="PlacementOptions.GpuLayers"/>
    public int GpuLayers { get => Placement.GpuLayers; init => Forward(_placement with { GpuLayers = value }); }

    /// <inheritdoc cref="PlacementOptions.ExpertMode"/>
    public ExpertMode? ExpertMode { get => Placement.ExpertMode; init => Forward(_placement with { ExpertMode = value }); }

    /// <inheritdoc cref="PlacementOptions.MaxExpertSlots"/>
    public int MaxExpertSlots { get => Placement.MaxExpertSlots; init => Forward(_placement with { MaxExpertSlots = value }); }

    /// <inheritdoc cref="PlacementOptions.DecodeMissPolicy"/>
    public ExpertMissPolicy DecodeMissPolicy
    {
        get => Placement.DecodeMissPolicy;
        init => Forward(_placement with { DecodeMissPolicy = value });
    }

    /// <inheritdoc cref="PlacementOptions.Sessions"/>
    public int Sessions { get => Placement.Sessions; init => Forward(_placement with { Sessions = value }); }

    /// <inheritdoc cref="PlacementOptions.ExpertSource"/>
    public ExpertSource ExpertSource { get => Placement.ExpertSource; init => Forward(_placement with { ExpertSource = value }); }

    /// <inheritdoc cref="PlacementOptions.RamBudget"/>
    public long RamBudget { get => Placement.RamBudget; init => Forward(_placement with { RamBudget = value }); }

    /// <inheritdoc cref="PlacementOptions.DmlAttention"/>
    public DmlAttentionMode DmlAttention
    {
        get => Placement.DmlAttention;
        init => Forward(_placement with { DmlAttention = value });
    }

    /// <inheritdoc cref="PlacementOptions.PrefillStream"/>
    public PrefillStreamMode PrefillStream
    {
        get => Placement.PrefillStream;
        init => Forward(_placement with { PrefillStream = value });
    }
}
