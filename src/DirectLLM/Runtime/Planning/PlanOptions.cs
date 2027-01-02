namespace DirectLLM.Runtime;

/// <summary>Inputs of <see cref="PlacementSolver.Solve"/>: the mechanism overrides plus the context and batch sizes
/// and the sessions the VRAM is reserved for.</summary>
internal sealed record PlanOptions
{
    /// <summary>The overrides the solver reads (GPU layers, expert mode/slots, miss policies, the host expert
    /// source/arena, DirectML attention, the prefill stream).</summary>
    public DebugOptions Debug { get; init; } = new();

    /// <summary>KV cache capacity per session, in tokens.</summary>
    public int ContextSize { get; init; } = 4096;

    /// <summary>Keys in the cache the decode estimate assumes: half the context (a conversation halfway through
    /// it), so the estimate of a larger context is slower by the attention it reads (see
    /// <see cref="PlacementSolver.DecodeAttentionBytes"/>).</summary>
    public int DecodeKeys => ContextSize / 2;

    /// <summary>How <see cref="ContextSize"/> was chosen (null = it was given); copied into the plan.</summary>
    public string? ContextNote { get; init; }

    /// <summary>The target of <c>auto:N</c> the context was chosen for, its agent fit and what it paid up front (null
    /// for other goals); copied into the plan.</summary>
    public int? AgentTarget { get; init; }

    /// <summary>The goal was <see cref="Runtime.ContextSize.Agents"/>, not a target the user named; copied into the plan.</summary>
    public bool AgentsGoal { get; init; }

    public AgentFit? AgentFit { get; init; }
    public AgentCost? AgentCost { get; init; }

    /// <summary>Tokens per prefill batch.</summary>
    public int MaxBatch { get; init; } = 256;

    /// <summary>Sessions the GPU plan reserves KV cache VRAM for (<see cref="EngineOptions.Sessions"/>).</summary>
    public int Sessions { get; init; } = 1;

    /// <summary>The build loads the MTP draft head (speculative decoding): the solver puts it on the GPU when every
    /// layer is there and its VRAM costs the expert cache little (<see cref="PlacementPlan.MtpBytes"/>).</summary>
    public bool Mtp { get; init; }

    /// <summary>Beside a trunk that is wholly on the GPU the draft head runs on the GPU or not at all
    /// (<see cref="SpeculativeMode.Auto"/>, unless <c>mtp-device=cpu</c> asks for the CPU): a CPU head holds up every
    /// prompt batch, which its drafts do not earn back (docs/decisions.md, "No CPU draft head beside a GPU trunk").
    /// False: what does not fit goes to the CPU.</summary>
    public bool MtpOnGpuOnly { get; init; }

    /// <summary>The context and the batch were chosen without the draft head, which joins that plan
    /// (<see cref="PlacementSolver.WithDraftHead"/>): it may cost <see cref="PlacementSolver.MtpCacheTolerance"/> instead of
    /// <see cref="PlacementSolver.MtpPlannedCacheTolerance"/>, and the expert cache keeps its super-batches.</summary>
    public bool MtpJoins { get; init; }

    /// <summary>Why the plan has no draft head (<see cref="PlacementPlan.NoMtp"/>), decided before it is solved: the engine
    /// was built without one, or a context would take too long to read beside it
    /// (<see cref="PlacementSolver.WithDraftHead"/>). Null: the plan decides.</summary>
    public string? NoMtpNote { get; init; }

    /// <summary>The build speculates with one draft per step (<see cref="SpeculativeMode.Auto"/> or
    /// <see cref="SpeculativeMode.On"/>; null: plain decoding, or a depth the estimate does not model). The decode
    /// estimate stays the plain one; the plan adds the speculative one beside it
    /// (<see cref="PlacementPlan.Speculation"/>).</summary>
    public SpeculativeMode? Speculation { get; init; }

    /// <summary>The prefix cache's RAM budget (<see cref="EngineOptions.PrefixCacheBytes"/>): null = auto
    /// (<see cref="PlacementSolver.PrefixCacheAuto"/>), 0 = off, else the bytes.</summary>
    public long? PrefixCacheBytes { get; init; }

    /// <summary>A rebuild: the budget of parked conversations the load planned, which the plan keeps instead of
    /// splitting the RAM again (<see cref="PlacementSolver.KvFirstKeep"/>); null for a first build.</summary>
    public ulong? PrefixCacheAtLoad { get; init; }

    /// <summary>Conversations come before expert speed (<see cref="EngineOptions.KvFirst"/>): an automatic
    /// prefix cache budget may take RAM from the host experts (<see cref="PlacementSolver.KvFirstSplit"/>).</summary>
    public bool KvFirst { get; init; } = true;
}
