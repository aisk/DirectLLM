using DirectLLM.Gpu;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>Whether prefill attention over long contexts runs through DirectML (<see cref="DmlAttention"/>).</summary>
public enum DmlAttentionMode
{
    /// <summary>When the device supports it and the plan has VRAM to spare for its temporary (weights first).</summary>
    Auto,

    /// <summary>Whenever the device supports it; its VRAM is reserved like weights (may cost GPU layers).</summary>
    On,

    /// <summary>Own attention kernel only.</summary>
    Off,
}

/// <summary>Where the weights go: GPU layers, the expert placement of GPU MoE layers, the host expert tiers and the
/// GPU device. The one definition of these options and their defaults; <see cref="EngineOptions"/> and
/// <see cref="PlanOptions"/> embed it (their same-named properties forward here).</summary>
public sealed record PlacementOptions
{
    /// <summary>Layers placed on the GPU, counted from the first (like llama.cpp -ngl); -1 = all that fit. The output
    /// head runs on the GPU only when every layer does.</summary>
    public int GpuLayers { get; init; } = -1;

    /// <summary>DXGI adapter index (high-performance order); -1 = first hardware adapter.</summary>
    public int AdapterIndex { get; init; } = -1;

    /// <summary>Bytes of VRAM to occupy before planning and loading, to simulate a smaller card (0 = none).</summary>
    public long VramHog { get; init; }

    /// <summary>Force the expert placement of GPU MoE layers (null = planner).</summary>
    public ExpertMode? ExpertMode { get; init; }

    /// <summary>Cap on expert cache slots (0 = as many as fit).</summary>
    public int MaxExpertSlots { get; init; }

    /// <summary>Expert cache misses in decode: upload into VRAM, or compute on the CPU.</summary>
    public ExpertMissPolicy DecodeMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

    /// <summary>Expert cache misses in prefill.</summary>
    public ExpertMissPolicy PrefillMissPolicy { get; init; } = ExpertMissPolicy.Upload;

    /// <summary>Sessions the GPU plan reserves KV cache VRAM for (each session has its own). Creating more sessions
    /// than planned works while video memory lasts; past the budget it fails with
    /// <see cref="OutOfVideoMemoryException"/>.</summary>
    public int Sessions { get; init; } = 1;

    /// <summary>Host copy of the routed experts: the mmap (page cache), the host arena (fixed RAM budget, unbuffered
    /// SSD reads), or Auto (the planner: arena when the experts do not fit comfortably in free RAM or
    /// <see cref="RamBudget"/> is set).</summary>
    public ExpertSource ExpertSource { get; init; } = ExpertSource.Auto;

    /// <summary>Bytes of host RAM for the expert arena (0 = automatic). Setting it selects the arena unless the mmap
    /// is forced; it simulates a machine with less RAM: the arena reads bypass the page cache, so misses really go to
    /// the SSD.</summary>
    public long RamBudget { get; init; }

    /// <summary>DirectML prefill attention (see <see cref="DmlAttentionMode"/>; DLLM_DML_ATTENTION overrides it).</summary>
    public DmlAttentionMode DmlAttention { get; init; } = DmlAttentionMode.Auto;

    /// <summary>Smallest key count (pos0 + n) of a prefill batch that uses DirectML attention.</summary>
    public int DmlAttentionMinKeys { get; init; } = Gpu.DmlAttention.DefaultMinKeys;

    /// <summary>Advisory read-ahead of the next layer's experts into the arena (decode).</summary>
    public PrefetchMode Prefetch { get; init; } = PrefetchMode.Auto;

    /// <summary>Prefill of the CPU layers of a dense model's partial offload on the GPU by streaming their weights
    /// (<see cref="GpuLayerStream"/>).</summary>
    public PrefillStreamMode PrefillStream { get; init; } = PrefillStreamMode.Auto;
}

/// <summary>Whether prefill batches of a partial offload's CPU layers stream those layers' weights to the GPU.</summary>
public enum PrefillStreamMode
{
    /// <summary>Dense models with CPU layers: VRAM for one layer's weights and the KV of one layer is reserved like
    /// weights (it may cost a GPU layer: decode about 4% slower on Qwen3-8B with 17 GPU layers, prefill 5x faster).</summary>
    Auto,

    /// <summary>Prefill of the CPU layers stays on the CPU.</summary>
    Off,
}
