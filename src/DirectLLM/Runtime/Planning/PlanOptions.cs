using DirectLLM.Gpu;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

public sealed record PlanOptions
{
    /// <summary>Layers on the GPU, from the first; -1 = as many as fit.</summary>
    public int GpuLayers { get; init; } = -1;

    public int ContextSize { get; init; } = 4096;

    public int MaxBatch { get; init; } = 256;

    /// <summary>Force an expert mode for GPU MoE layers (null = solver decides).</summary>
    public ExpertMode? ExpertMode { get; init; }

    /// <summary>Cap on expert cache slots (0 = as many as fit).</summary>
    public int MaxExpertSlots { get; init; }

    public ExpertMissPolicy DecodeMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

    /// <summary>Sessions whose KV caches the plan reserves VRAM for (each session has its own).</summary>
    public int Sessions { get; init; } = 1;

    /// <summary>Host copy of the routed experts: mmap, arena, or decided by the solver.</summary>
    public ExpertSource ExpertSource { get; init; } = ExpertSource.Auto;

    /// <summary>Bytes of host RAM for the expert arena (0 = automatic). Setting it selects the arena unless the mmap
    /// is forced; with it a machine with less RAM can be simulated (reads bypass the page cache).</summary>
    public long RamBudget { get; init; }
}
