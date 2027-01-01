using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>Mechanism overrides: what the planner and the defaults decide unless a value here forces it. Users reach
/// them through the debug keys (<c>--debug key=value</c>, <c>DLLM_DEBUG</c>); the goal options (context, device,
/// limits) live on <see cref="EngineOptions"/>. Null and zero members leave the decision to the planner.</summary>
internal sealed record DebugOptions
{
    /// <summary>Layers placed on the GPU, counted from the first (null = all that fit). The output head runs on the
    /// GPU when every layer does, or beside a dense model's CPU layers when it fits. 0 runs everything on the CPU.</summary>
    public int? GpuLayers { get; init; }

    /// <summary>Where the output head goes (null = the planner decides): true beside whatever layers are on the GPU,
    /// false on the CPU. No debug key: a retry after running out of video memory and the rollback of a layer rebuild
    /// set it, so that they place exactly what they mean to.</summary>
    internal bool? HeadOnGpu { get; init; }

    /// <summary>Bytes of VRAM to occupy before planning and loading, to simulate a smaller card (0 = none). It
    /// occupies the memory physically, which a planning limit (<see cref="EngineOptions.VramLimit"/>) does not.</summary>
    public long VramHog { get; init; }

    /// <summary>Force the expert placement of GPU MoE layers (null = planner).</summary>
    public ExpertMode? ExpertMode { get; init; }

    /// <summary>Cap on expert cache slots (0 = as many as fit).</summary>
    public int MaxExpertSlots { get; init; }

    /// <summary>Expert cache misses in decode: upload into VRAM, or compute on the CPU.</summary>
    public ExpertMissPolicy DecodeMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

    /// <summary>Expert cache misses in prefill.</summary>
    public ExpertMissPolicy PrefillMissPolicy { get; init; } = ExpertMissPolicy.Upload;

    /// <summary>Expert cache misses of a speculative verify batch when decode misses run on the CPU
    /// (<see cref="Gpu.GpuMoeOptions.VerifyMissPolicy"/>).</summary>
    public ExpertMissPolicy VerifyMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

    /// <summary>A measurement of Cache-mode decode with every expert taken as cached (<see cref="Gpu.DecodeBound"/>;
    /// wrong output).</summary>
    internal Gpu.DecodeBound DecodeBound { get; init; } = Gpu.DecodeBound.Off;

    /// <summary>Background uploads per row a Cache-mode decode layer with CPU misses starts
    /// (<see cref="Gpu.GpuMoeOptions.CpuPolicyUploadsPerLayer"/>).</summary>
    public int DecodeUploads { get; init; } = 1;

    /// <summary>Admission of decode's background uploads (<see cref="Gpu.ExpertAdmission"/>): the half-life of the use
    /// counts in decode tokens (0: off, every upload the budget allows starts) and a prompt token's weight.</summary>
    public double DecodeAdmitHalfLife { get; init; } = Gpu.ExpertAdmission.DefaultHalfLife;
    public double DecodeAdmitPromptWeight { get; init; } = Gpu.ExpertAdmission.DefaultPromptWeight;

    /// <summary>No background upload starts after this many decode steps after a prompt (0: no stop;
    /// <see cref="Gpu.GpuMoeOptions.DecodeUploadsStop"/>).</summary>
    public int DecodeUploadsStop { get; init; }

    /// <summary>The routing trace file (<see cref="Model.RouteTrace"/>; null: none).</summary>
    public string? RouteTrace { get; init; }

    /// <summary>The plan may put the MTP draft head on the GPU (false: always on the CPU).</summary>
    public bool GpuMtp { get; init; } = true;

    /// <summary><see cref="SpeculativeMode.Auto"/>: decode steps between probes of the mode not in use (a
    /// speculative step while plain decoding is faster, a plain one while speculation is); 0 speculates on every step
    /// (<see cref="SpeculationController"/>).</summary>
    public int SpeculativeProbe { get; init; } = SpeculationController.DefaultProbeInterval;

    /// <summary>Host copy of the routed experts: the mmap (page cache), the host arena (fixed RAM budget, unbuffered
    /// SSD reads), or Auto (the planner: arena when the experts do not fit comfortably in free RAM, or when
    /// <see cref="ExpertArena"/> is set).</summary>
    public ExpertSource ExpertSource { get; init; } = ExpertSource.Auto;

    /// <summary>Bytes of host RAM for the expert arena (0 = automatic). Setting it selects the arena unless the mmap
    /// is forced; it simulates a machine with less RAM: the arena reads bypass the page cache, so misses really go to
    /// the SSD.</summary>
    public long ExpertArena { get; init; }

    /// <summary>Smallest key count (pos0 + n) of a prefill batch that uses DirectML attention where the kernel paths
    /// chose it (selector <c>attn-prefill</c>; null = the adapter's, from <see cref="AdapterDefaults"/>).</summary>
    public int? DmlAttentionMinKeys { get; init; }

    /// <summary>The tiled attention kernel for prefill batches (attn_tile.hlsl, see
    /// <see cref="Gpu.TiledAttentionMode"/>); auto by default.</summary>
    public Gpu.TiledAttentionMode TiledAttention { get; init; } = Gpu.TiledAttentionMode.Auto;

    /// <summary>Advisory read-ahead of the next layer's experts from the SSD into the arena (decode).</summary>
    public PrefetchMode Prefetch { get; init; } = PrefetchMode.Auto;

    /// <summary>Prefill of the CPU layers of a dense model's partial offload on the GPU by streaming their weights
    /// (<see cref="GpuLayerStream"/>).</summary>
    public PrefillStreamMode PrefillStream { get; init; } = PrefillStreamMode.Auto;

    /// <summary>When &gt; 0: stream exactly the prefill batches of at least this many tokens instead of deciding per
    /// batch from the cost model.</summary>
    public int PrefillStreamMinTokens { get; init; }

    /// <summary>Tokens per prefill batch (null = <see cref="DefaultPrefillBatch"/>).</summary>
    public int? PrefillBatch { get; init; }

    /// <summary>The prefill batch when none is forced.</summary>
    public const int DefaultPrefillBatch = 256;

    /// <summary>Tokens of a long prompt run layer by layer in prefill batches (<see cref="Model.Transformer.SuperBatchTokens"/>,
    /// GPU builds with every layer on the GPU): 0 = off (batch-major), null = auto (<see cref="AutoSuperBatchTokens"/>
    /// for a MoE model whose experts go through the VRAM expert cache when the sub-batches' hidden states take at most
    /// <see cref="PlacementSolver.AutoSuperBatchCacheShare"/> of it, else off).</summary>
    public int? SuperBatchTokens { get; init; }

    /// <summary>Route-ahead in super-batches (<see cref="Model.Transformer.RouteAhead"/>): a layer's first MoE block
    /// records the layer's other token mixers while it waits for its routing.</summary>
    public bool RouteAhead { get; init; } = true;

    /// <summary>Uploaded experts per GEMM pass of a prefill layer (<see cref="Gpu.GpuMoeOptions.PrefillPassExperts"/>).</summary>
    public int PrefillPassExperts { get; init; } = Gpu.GpuMoeOptions.DefaultPrefillPassExperts;

    /// <summary>Threads that copy a prefill layer's experts into staging; null: <see cref="Gpu.UploadThreads.Auto"/>.</summary>
    public Gpu.UploadThreads? UploadThreads { get; init; }

    /// <summary>Prefill expert uploads on the GPU's copy queue (<see cref="Gpu.GpuMoeOptions.CopyQueue"/>); null:
    /// <see cref="Gpu.AdapterDefaults.CopyQueueFor"/>.</summary>
    public bool? ExpertCopyQueue { get; init; }

    /// <summary>With the copy queue: decode's background uploads are copied on it too
    /// (<see cref="Gpu.GpuMoeOptions.DecodeCopyQueue"/>).</summary>
    public bool DecodeCopyQueue { get; init; } = true;

    /// <summary>The super-batch <c>super-batch=auto</c> takes.</summary>
    public const int AutoSuperBatchTokens = 4096;

    /// <summary>Per-layer (true) or global (false) LRU partitions of the VRAM expert cache (null = automatic).</summary>
    public bool? ExpertPerLayer { get; init; }

    /// <summary>Command allocators in flight (<see cref="GpuDeviceOptions.FramesInFlight"/>; null = the adapter's,
    /// from <see cref="AdapterDefaults"/>).</summary>
    public int? GpuFrames { get; init; }

    /// <summary>Microseconds to spin on a frame fence before blocking (<see cref="GpuDeviceOptions.FrameSpinMicroseconds"/>;
    /// null = the adapter's, from <see cref="AdapterDefaults"/>).</summary>
    public long? GpuFrameSpinMicroseconds { get; init; }

    /// <summary>Layers recorded per GPU submission for batches under <see cref="GpuBackend.LayerSubmitMinTokens"/>
    /// tokens (null = the adapter's, from <see cref="AdapterDefaults"/>).</summary>
    public int? GpuLayersPerSubmit { get; init; }

    /// <summary>Query-key pairs per attention submission (<see cref="Gpu.GpuKernels.AttentionWorkBudget"/>; null = from
    /// the calibrated rates, <see cref="SubmissionLimits.AttentionPairs"/>).</summary>
    public long? GpuAttentionBudget { get; init; }

    /// <summary>Compute units the GEMM tile choice assumes (null = the adapter's, from <see cref="AdapterDefaults"/>).</summary>
    public int? GpuComputeUnits { get; init; }

    /// <summary>Kernel-path candidates forced per selector (debug key <c>kernel=&lt;selector&gt;:&lt;candidate&gt;</c>,
    /// repeatable; the last one of a selector wins; <c>gemm-*:fp32</c> forces every selector the pattern matches), see
    /// <see cref="Selection.KernelChoices.Resolve"/>.</summary>
    public IReadOnlyList<Selection.KernelForce> Kernels { get; init; } = [];

    /// <summary>Every selector not forced by <see cref="Kernels"/> takes its default, the built-in choice
    /// without measurements or adapter rows (debug key <c>kernel=default</c>, for A/B runs and bug reports).</summary>
    public bool KernelDefaults { get; init; }

    /// <summary>What the first-use calibration of a host's load measures (debug key <c>calibration</c>).</summary>
    public CalibrationMode Calibration { get; init; } = CalibrationMode.Auto;

    /// <summary>Wall-clock seconds the first-use calibration's candidate stage may take per load (debug key
    /// <c>calibration-budget</c>; 0 skips the stage). Selectors that do not fit stay pending for the next load.</summary>
    public double CalibrationBudget { get; init; } = Selection.KernelCalibration.DefaultBudgetSeconds;

    /// <summary>Where the <c>dml-gemm</c> / <c>dml-gemm-q4</c> kernel paths chose DirectML, also the output projections
    /// (attn_output, ffn_down, ssm_out) of the layers (debug key <c>dml-gemm-outputs</c>); false keeps them on the own
    /// GEMM (and Q4_0 ones widened to Q8_0), for models whose large activations overflow DirectML's fp16 GEMM.</summary>
    public bool DmlGemmOutputs { get; init; } = true;

    /// <summary>Section timing (<see cref="CpuProfiler"/>); with <see cref="ProfileMode.All"/> also per-kernel GPU
    /// regions, whose barriers serialize the GPU, with <see cref="ProfileMode.Queue"/> the queue's busy and idle
    /// time (<see cref="Gpu.GpuQueueProfiler"/>), which leaves the schedule as it is.</summary>
    public ProfileMode Profile { get; init; } = ProfileMode.Off;

    /// <summary>Simulated int8 KV rows on the GPU (<see cref="Gpu.GpuKernels.KvSimulation"/>;
    /// docs/decisions.md, "KV cache as int8: measured, not built yet"): none by default.</summary>
    public Gpu.KvSimulation KvSimulation { get; init; }

    /// <summary>The format of the KV rows (<see cref="KvFormats.For"/>); only the CPU kernels read and write another
    /// than fp16. No debug key: tests set it.</summary>
    internal KvFormats Kv { get; init; } = KvFormats.F16;

    /// <summary><c>dllm run</c>: print the hidden-state checksums of every block.</summary>
    public bool Trace { get; init; }

    /// <summary><c>dllm run -p</c>: print the top N candidates after the prompt (0 = off).</summary>
    public int ShowTop { get; init; }

    /// <summary>The memory governor acts at step boundaries (reporting stays on either way).</summary>
    public bool MemoryGovernor { get; init; } = true;

    /// <summary>The engine rebuilds the model with fewer GPU layers when the expert cache cannot absorb VRAM pressure,
    /// and with more when memory returns (<see cref="Memory.LayerRebuildMonitor"/>).</summary>
    public bool MemoryRebuild { get; init; }

    /// <summary>The prefix cache (<see cref="EngineOptions.PrefixCacheBytes"/>); off overrides any budget.</summary>
    public bool PrefixCache { get; init; } = true;

    /// <summary>The prefix cache's anchors: copies of the recurrent states at template marks, every 4096 tokens and at
    /// wanted positions, so a hybrid model resumes a shared prefix (docs/design-prefix-cache.md, "Anchors").</summary>
    public bool PrefixAnchors { get; init; } = true;

    /// <summary>A long conversation may stay in VRAM while a short request runs beside it
    /// (<see cref="EngineOptions.KvFirst"/>); off parks it in RAM.</summary>
    public bool PrefixHold { get; init; } = true;

    /// <summary>The prefix cache's disk tier (<see cref="EngineOptions.PrefixCacheDiskBytes"/>); off overrides any
    /// budget.</summary>
    public bool PrefixDisk { get; init; } = true;

    /// <summary>The disk tier's write triggers (docs/design-prefix-cache.md, "Write triggers"); null: as the scope
    /// says.</summary>
    public PrefixCache.DiskTriggers? PrefixDiskWrite { get; init; }

    /// <summary>The disk tier's write cap for a UTC day, over <see cref="EngineOptions.PrefixCacheDiskWriteBytes"/> and
    /// without its exception for stable heads; null: as the option says.</summary>
    public long? PrefixDiskCap { get; init; }

    /// <summary>RAM the memory governor leaves to other programs: the RAM expert arena shrinks while less is
    /// available (<see cref="Memory.MemoryPolicy.RamReserve"/>).</summary>
    public long RamReserve { get; init; } = 2L << 30;

    /// <summary>The share of the free DXGI budget a plan may use (null: by the
    /// hardware, <see cref="HardwareInfo.EffectiveBudgetShare"/>).</summary>
    public double? VramBudgetShare { get; init; }

    /// <summary>Read D3DKMTQueryStatistics (undocumented; used only after its layout check passes).</summary>
    public bool Kmt { get; init; } = true;

    /// <summary>The CPU kernels' fast-path switches.</summary>
    public CpuTuning Cpu { get; init; } = CpuTuning.Default;

    /// <summary>The attention switches the CPU and GPU layers share (dense QSA).</summary>
    public AttentionTuning Attention { get; init; } = AttentionTuning.Default;
}

/// <summary>What <see cref="DebugOptions.Profile"/> times.</summary>
internal enum ProfileMode
{
    Off,

    /// <summary>CPU sections only.</summary>
    Cpu,

    /// <summary>CPU sections, and the busy and idle time of the GPU's compute queue.</summary>
    Queue,

    /// <summary>CPU sections and per-kernel GPU regions.</summary>
    All,
}

/// <summary>Whether prefill batches of a partial offload's CPU layers stream those layers' weights to the GPU.</summary>
internal enum PrefillStreamMode
{
    /// <summary>Dense models with CPU layers, discrete GPUs: VRAM for the largest part of a layer and a KV buffer is
    /// reserved when it fits next to the layers, or when it costs GPU layers but the cost model says a typical turn
    /// gains more prefill time than it loses decode time or a long prompt gets
    /// much faster for little decode (<see cref="PlacementSolver.StreamPaysOff"/>). Each prefill batch then streams or
    /// stays on the CPU, whichever the cost model says is faster.</summary>
    Auto,

    /// <summary>Prefill of the CPU layers stays on the CPU.</summary>
    Off,

    /// <summary>Always reserve (also on UMA adapters, also when it costs GPU layers) and stream every multi-token
    /// prefill batch the stream can take.</summary>
    On,
}
