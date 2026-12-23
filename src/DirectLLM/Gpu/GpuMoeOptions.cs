namespace DirectLLM.Gpu;

/// <summary>Where the routed experts of GPU layers run.</summary>
internal enum ExpertMode
{
    /// <summary>On the CPU from the mmap (attention, norms and router of the layer stay on the GPU).</summary>
    Cpu,

    /// <summary>Every expert resident in VRAM; routed ids never leave the GPU in decode.</summary>
    Resident,

    /// <summary>A VRAM slot cache over the experts (LRU); ids are read back per layer to find misses.</summary>
    Cache,
}

/// <summary>What the slot cache does with a miss.</summary>
internal enum ExpertMissPolicy
{
    /// <summary>Upload the expert into a slot (evicting the LRU one) and compute it on the GPU.</summary>
    Upload,

    /// <summary>Compute the miss on the CPU from the mmap while the GPU computes the hits; upload at most
    /// <see cref="GpuMoeOptions.CpuPolicyUploadsPerLayer"/> misses per layer so the cache still warms up.</summary>
    Cpu,
}

/// <summary>A measurement of Cache-mode decode with every routed expert taken as cached: its experts are read as slots
/// of one cache page per layer (wrong experts, the same reads per token; the output is wrong).</summary>
internal enum DecodeBound
{
    /// <summary>Normal decode: misses found from the routing read back per layer.</summary>
    Off,

    /// <summary>Every expert a hit, the routing still read back and waited for per layer: the cost of the misses.</summary>
    Hit,

    /// <summary>As <see cref="Hit"/>, the routing readback and the experts submitted apart, but the host does not wait
    /// for the readback: what the waits cost against the submission boundaries.</summary>
    HitNoWait,

    /// <summary>Every expert a hit and no readback: what a decode with neither misses nor route syncs reaches.</summary>
    NoSync,
}

internal sealed record GpuMoeOptions
{
    public ExpertMode Mode { get; init; } = ExpertMode.Cache;

    /// <summary>Slots of the expert cache (Cache mode).</summary>
    public int CacheSlots { get; init; }

    /// <summary>Cpu mode: VRAM slots for prefill only. Batches that run the grouped expert GEMM upload their experts
    /// into these slots (in passes when they do not all fit) and compute them on the GPU, as the Cache mode does with
    /// the Upload miss policy; decode keeps every expert on the CPU. 0 = prefill experts on the CPU too.</summary>
    public int PrefillCacheSlots { get; init; }

    public ExpertMissPolicy DecodeMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

    public ExpertMissPolicy PrefillMissPolicy { get; init; } = ExpertMissPolicy.Upload;

    /// <summary>Misses of a speculative verify (a decode batch of 2 to 4 rows) when <see cref="DecodeMissPolicy"/> is
    /// Cpu. Cpu (the default), as a plain step's: the rows pick about twice a token's distinct experts, and uploading
    /// them reads several hundred MiB per step when the cache is cold or small (Qwen4-35B-A3B, RX 6800, right after a
    /// 127K prompt: 1.5 GB/s of uploads, verify steps of 100-170 ms against 55 with CPU misses); on a 497-token chat
    /// the CPU misses also decoded faster (`on`: 55.5 against 51.3 tok/s).</summary>
    public ExpertMissPolicy VerifyMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

    /// <summary>A measurement in place of Cache-mode decode (<see cref="DecodeBound"/>; the output is wrong).</summary>
    public DecodeBound DecodeBound { get; init; } = DecodeBound.Off;

    /// <summary>Whether decode maps the routed ids to cache slots on the GPU and leaves the misses to the CPU: the decode
    /// the <see cref="DecodeReadbackPath"/> is about.</summary>
    public bool MapsDecode => Mode == ExpertMode.Cache && CacheSlots > 0 && DecodeMissPolicy == ExpertMissPolicy.Cpu &&
                              DecodeBound == DecodeBound.Off;

    public int CpuPolicyUploadsPerLayer { get; init; } = 1;

    /// <summary>No background upload starts after this many decode steps after a prompt (0: no stop): a measurement of
    /// what the uploads cost decode.</summary>
    public int DecodeUploadsStop { get; init; }

    /// <summary>Admission of decode's background uploads (<see cref="ExpertAdmission"/>): a miss is uploaded only when
    /// its decayed use count exceeds its victim's. The half-life of the counts in decode tokens (0: no admission, every
    /// upload <see cref="CpuPolicyUploadsPerLayer"/> allows starts) and what a prompt token's use weighs.</summary>
    public double AdmitHalfLife { get; init; } = ExpertAdmission.DefaultHalfLife;
    public double AdmitPromptWeight { get; init; } = ExpertAdmission.DefaultPromptWeight;

    /// <summary>Batches of at least this many tokens use the grouped expert GEMM; smaller ones one matvec per pair.</summary>
    public int GemmMinTokens { get; init; } = 8;

    /// <summary>Batches of at least this many tokens evict the most recently used unpinned slot on a full cache
    /// (see <see cref="ExpertSlotLru.Allocate"/>): prefill sweeps every expert in layer order.</summary>
    public int ScanMinTokens { get; init; } = 32;

    /// <summary>Per-layer LRU partitions instead of one global LRU (null = per layer when the cache holds fewer than
    /// two tokens' worth of experts: a global LRU smaller than one token's working set evicts each layer's experts
    /// just before the next token needs them).</summary>
    public bool? PerLayerCache { get; init; }

    /// <summary>Expert uploads between submissions, so the GPU copies while the CPU fills the next staging buffer.</summary>
    public int UploadsPerSubmit { get; init; } = 2;

    /// <summary>A prefill layer with uploads records and submits its expert GEMMs after the hits and after every this
    /// many uploaded experts, so the GPU computes while the CPU copies the rest (0: one pass after the last upload).</summary>
    public int PrefillPassExperts { get; init; } = DefaultPrefillPassExperts;

    /// <summary>Fitted on the RX 6800 (Qwen4-35B-A3B, 2K to 16K: 8 experts a pass 1392 tok/s, 16 1459, 24 1473, 32
    /// 1470).</summary>
    public const int DefaultPrefillPassExperts = 24;

    /// <summary>Threads that copy a prefill layer's experts into staging (null: <see cref="UploadThreads.Auto"/>).</summary>
    public UploadThreads? UploadThreads { get; init; }

    /// <summary>A prefill layer's expert uploads run on the device's copy queue (<see cref="GpuDevice.QueueCopy"/>),
    /// concurrently with the compute queue's GEMMs and attention, instead of in line with them.</summary>
    public bool CopyQueue { get; init; }

    /// <summary>With <see cref="CopyQueue"/>: the GPU copies of decode's background uploads run on the copy queue too,
    /// detached from the compute queue (<see cref="GpuMoeShared.CommitUploads"/>), instead of in line with the decode
    /// kernels.</summary>
    public bool DecodeCopyQueue { get; init; } = true;

    /// <summary>Largest slot page (each page is one buffer). 1 GiB like the weight arena chunks: Windows places a
    /// buffer whole, and with other processes holding VRAM, buffers of 1.5 GiB and up landed in system memory
    /// past about 8 GiB on a 16 GiB card while 1 GiB ones filled it (Qwen3-30B-A3B: 4 GiB pages, 31 tok/s; 1 GiB, 70+).</summary>
    public ulong MaxPageBytes { get; init; } = 1UL << 30;
}
