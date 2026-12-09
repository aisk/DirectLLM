namespace DirectLLM;

// In the root namespace (not DirectLLM.Runtime) on purpose: every layer (Cpu, Gpu, Storage, Runtime, the CLI) reads
// these knobs, and a root-namespace type adds no dependency between them.

/// <summary>Every DLLM_* environment variable, parsed once per process (the first time any knob is read). Nothing
/// sets these variables at run time, so reading them once is the same as reading them at each use.
///
/// | Variable | Type | Default | Effect |
/// |---|---|---|---|
/// | DLLM_PROFILE | flag (=1) | off | CPU section timing (<c>CpuProfiler</c>), printed after <c>dllm run</c>; also per-kernel GPU timestamp regions unless DLLM_PROFILE_GPU=0 |
/// | DLLM_PROFILE_GPU | flag (=0 turns off) | on | With DLLM_PROFILE=1: per-kernel GPU regions (their global barriers serialize the GPU) |
/// | DLLM_GPU_DECODE_LAYERS_PER_SUBMIT | int &gt; 0 | 4 | Layers recorded per GPU submission for batches under 16 tokens |
/// | DLLM_GPU_FRAMES | int &gt;= 2 | 8 | Command allocators in flight (default of <c>GpuDeviceOptions.FramesInFlight</c>) |
/// | DLLM_GPU_FRAME_SPIN_US | long &gt;= 0 | 500 | Microseconds to spin on a frame fence before blocking on an event |
/// | DLLM_GPU_COMPUTE_UNITS | int &gt; 0 | 60 | Compute units (AMD CUs, NVIDIA SMs) the GEMM tile and split-K choice assumes; D3D12 does not report them |
/// | DLLM_DML_ATTENTION | auto / on / off / int &gt; 0 | unset | The DirectML prefill attention mode when <c>--dml-attention</c> is auto (the flag wins); a number means on with that minimum key count (default 1536) |
/// | DLLM_PREFILL_STREAM_MIN_TOKENS | int &gt; 0 | unset | Prefill stream: stream exactly the batches of at least this many tokens instead of the per-batch cost decision |
/// | DLLM_EXPERT_PER_LAYER | 1 / 0 | auto | Force per-layer (1) or global (0) LRU partitions of the VRAM expert cache |
/// | DLLM_CPU_PREFETCH | flag (=0 turns off) | on | CPU decode: idle threads prefetch the next step's weights into the CPU caches (with CPU experts behind GPU layers: the next layer's predicted experts, while the CPU waits for the GPU) |
/// | DLLM_EXPERT_IO | "buffered" | unbuffered | Expert arena SSD reads through the OS page cache instead of unbuffered |
/// | DLLM_MEMORY_GOVERNOR | flag (=0 turns off) | on | The memory governor's checks at step boundaries (drops expert-cache pages found in system memory); reporting stays on |
/// | DLLM_KMT | flag (=0 turns off) | on | Read D3DKMTQueryStatistics (undocumented; used only after its layout check passes) |
/// | DLLM_HC_FUSED | flag (=0 turns off) | on | Qwen4 on the GPU: the fused hyper-connection mixer kernels in decode-sized batches (initial value of <c>GpuBackend.FuseHyperConnections</c>) |
/// | DLLM_TRACE | flag (=1) | off | <c>dllm run</c>: print the hidden-state checksums of every block to stderr |
/// | DLLM_API_KEY | string | none | <c>dllm serve</c>: bearer token when --api-key is not given |
/// | DLLM_SLOW_TESTS | flag (=1) | off | Tests: run the slow model parity tests |
/// | DLLM_NO_GPU | flag (=1) | off | Tests: skip the GPU tests |
/// | DLLM_MODELS_DIR | path | d:\downloads | Tests: directory of the GGUF test models |
/// | DLLM_LLAMA_BIN | path | llama.cpp build/bin next to the repo | Tests: llama.cpp binaries for reference logits |
/// | DLLM_REQUIRE_TEST_MODELS | flag (=1) | off | Tests: fail instead of skip when a generated test model (tools\gen-test-models.ps1) is missing |
/// </summary>
public static class EnvKnobs
{
    /// <summary>One documented variable.</summary>
    public sealed record Knob(string Name, string Type, string Default, string Effect);

    /// <summary>The table of the class summary, for printing.</summary>
    public static IReadOnlyList<Knob> All { get; } =
    [
        new("DLLM_PROFILE", "flag (=1)", "off", "CPU section timing, printed after dllm run; also per-kernel GPU regions unless DLLM_PROFILE_GPU=0"),
        new("DLLM_PROFILE_GPU", "flag (=0 turns off)", "on", "with DLLM_PROFILE=1: per-kernel GPU regions (their barriers serialize the GPU)"),
        new("DLLM_GPU_DECODE_LAYERS_PER_SUBMIT", "int > 0", "4", "layers recorded per GPU submission for batches under 16 tokens"),
        new("DLLM_GPU_FRAMES", "int >= 2", "8", "command allocators in flight"),
        new("DLLM_GPU_FRAME_SPIN_US", "long >= 0", "500", "microseconds to spin on a frame fence before blocking"),
        new("DLLM_GPU_COMPUTE_UNITS", "int > 0", "60", "compute units (AMD CUs, NVIDIA SMs) the GEMM tile choice assumes"),
        new("DLLM_DML_ATTENTION", "auto / on / off / int > 0", "unset", "the mode when --dml-attention is auto (the flag wins); a number = on, with that minimum key count"),
        new("DLLM_PREFILL_STREAM_MIN_TOKENS", "int > 0", "unset", "prefill stream: stream batches of at least this many tokens instead of the cost decision"),
        new("DLLM_EXPERT_PER_LAYER", "1 / 0", "auto", "force per-layer (1) or global (0) LRU partitions of the VRAM expert cache"),
        new("DLLM_CPU_PREFETCH", "flag (=0 turns off)", "on", "CPU decode: idle threads prefetch the next step's weights (and the next layer's predicted CPU experts) into the CPU caches"),
        new("DLLM_EXPERT_IO", "\"buffered\"", "unbuffered", "expert arena SSD reads through the OS page cache"),
        new("DLLM_MEMORY_GOVERNOR", "flag (=0 turns off)", "on", "the memory governor's checks at step boundaries (drops expert-cache pages found in system memory); reporting stays on"),
        new("DLLM_KMT", "flag (=0 turns off)", "on", "read D3DKMTQueryStatistics (undocumented; used only after its layout check passes)"),
        new("DLLM_HC_FUSED", "flag (=0 turns off)", "on", "Qwen4 on the GPU: the fused hyper-connection mixer kernels in decode-sized batches"),
        new("DLLM_TRACE", "flag (=1)", "off", "dllm run: print hidden-state checksums of every block"),
        new("DLLM_API_KEY", "string", "none", "dllm serve: bearer token when --api-key is not given"),
        new("DLLM_SLOW_TESTS", "flag (=1)", "off", "tests: run the slow model parity tests"),
        new("DLLM_NO_GPU", "flag (=1)", "off", "tests: skip the GPU tests"),
        new("DLLM_MODELS_DIR", "path", @"d:\downloads", "tests: directory of the GGUF test models"),
        new("DLLM_LLAMA_BIN", "path", @"llama.cpp build/bin next to the repo", "tests: llama.cpp binaries for reference logits"),
        new("DLLM_REQUIRE_TEST_MODELS", "flag (=1)", "off", @"tests: fail instead of skip when a generated test model (tools\gen-test-models.ps1) is missing"),
    ];

    private static string? Get(string name) => Environment.GetEnvironmentVariable(name);

    /// <summary>DLLM_PROFILE=1: initial value of <c>CpuProfiler.Enabled</c>.</summary>
    public static bool Profile { get; } = Get("DLLM_PROFILE") == "1";

    /// <summary>DLLM_CPU_PREFETCH (anything but "0" = on): initial value of <c>CpuBackend.IdlePrefetch</c>.</summary>
    public static bool CpuPrefetch { get; } = Get("DLLM_CPU_PREFETCH") != "0";

    /// <summary>DLLM_PROFILE_GPU (anything but "0" = on): per-kernel GPU regions when profiling.</summary>
    public static bool ProfileGpu { get; } = Get("DLLM_PROFILE_GPU") != "0";

    /// <summary>DLLM_GPU_DECODE_LAYERS_PER_SUBMIT (&gt; 0, default 4).</summary>
    public static int GpuDecodeLayersPerSubmit { get; } =
        int.TryParse(Get("DLLM_GPU_DECODE_LAYERS_PER_SUBMIT"), out int n) && n > 0 ? n : 4;

    /// <summary>DLLM_GPU_FRAMES (&gt;= 2, default 8).</summary>
    public static int GpuFrames { get; } = int.TryParse(Get("DLLM_GPU_FRAMES"), out int n) && n >= 2 ? n : 8;

    /// <summary>DLLM_GPU_FRAME_SPIN_US (&gt;= 0, default 500). Today GpuDevice reads it once per process (a static
    /// readonly field), so a value parsed once here keeps that.</summary>
    public static long GpuFrameSpinMicroseconds { get; } =
        long.TryParse(Get("DLLM_GPU_FRAME_SPIN_US"), out long us) && us >= 0 ? us : 500;

    /// <summary>DLLM_GPU_COMPUTE_UNITS (&gt; 0, default 60, the RX 6800): neither D3D12 nor DXGI reports the compute
    /// unit count, so GEMM tile selection assumes this many.</summary>
    public static int GpuComputeUnits { get; } =
        int.TryParse(Get("DLLM_GPU_COMPUTE_UNITS"), out int n) && n > 0 ? n : 60;

    /// <summary>DLLM_DML_ATTENTION: "auto", "on" or "off" (also "0"): the DirectML prefill attention mode when the options leave it at auto
    /// (<c>PlacementOptions.DmlAttention</c>); a number &gt; 0 means "on" with that minimum key count (else 0). Mode
    /// null = not set (or not understood).</summary>
    public static (string? Mode, int MinKeys) DmlAttention { get; } = ParseDmlAttention(Get("DLLM_DML_ATTENTION"));

    internal static (string? Mode, int MinKeys) ParseDmlAttention(string? v) => v?.Trim().ToLowerInvariant() switch
    {
        "auto" or "on" or "off" => (v.Trim().ToLowerInvariant(), 0),
        "0" => ("off", 0),
        _ when int.TryParse(v, out int k) && k > 0 => ("on", k),
        _ => (null, 0),
    };

    /// <summary>DLLM_PREFILL_STREAM_MIN_TOKENS (&gt; 0; 0 = unset): fixed minimum batch of the prefill stream.</summary>
    public static int PrefillStreamMinTokens { get; } =
        int.TryParse(Get("DLLM_PREFILL_STREAM_MIN_TOKENS"), out int n) && n > 0 ? n : 0;

    /// <summary>DLLM_EXPERT_PER_LAYER: "1" = per-layer partitions, "0" = global LRU, else null (automatic).</summary>
    public static bool? ExpertPerLayer { get; } = Get("DLLM_EXPERT_PER_LAYER") switch
    {
        "1" => true,
        "0" => false,
        _ => null,
    };

    /// <summary>DLLM_EXPERT_IO: unbuffered arena reads unless it is "buffered".</summary>
    public static bool ExpertIoUnbuffered { get; } = Get("DLLM_EXPERT_IO") != "buffered";

    /// <summary>DLLM_MEMORY_GOVERNOR (anything but "0" = on): the memory governor acts at step boundaries.</summary>
    public static bool MemoryGovernor { get; } = Get("DLLM_MEMORY_GOVERNOR") != "0";

    /// <summary>DLLM_KMT (anything but "0" = on): the memory probe reads D3DKMTQueryStatistics.</summary>
    public static bool Kmt { get; } = Get("DLLM_KMT") != "0";

    /// <summary>DLLM_TRACE=1: the CLI prints hidden-state checksums.</summary>
    public static bool Trace { get; } = Get("DLLM_TRACE") == "1";

    /// <summary>DLLM_HC_FUSED (anything but "0" = on): initial value of <c>GpuBackend.FuseHyperConnections</c>.</summary>
    public static bool HcFused { get; } = Get("DLLM_HC_FUSED") != "0";

    /// <summary>DLLM_API_KEY: the server's bearer token when none is given on the command line.</summary>
    public static string? ApiKey { get; } = Get("DLLM_API_KEY");

    /// <summary>DLLM_SLOW_TESTS=1 (tests only).</summary>
    public static bool SlowTests { get; } = Get("DLLM_SLOW_TESTS") == "1";

    /// <summary>DLLM_NO_GPU=1 (tests only).</summary>
    public static bool NoGpu { get; } = Get("DLLM_NO_GPU") == "1";

    /// <summary>DLLM_MODELS_DIR (tests only; null = the default directory).</summary>
    public static string? ModelsDir { get; } = Get("DLLM_MODELS_DIR");

    /// <summary>DLLM_LLAMA_BIN (tests only; null = the default directory).</summary>
    public static string? LlamaBin { get; } = Get("DLLM_LLAMA_BIN");

    /// <summary>DLLM_REQUIRE_TEST_MODELS=1 (tests only).</summary>
    public static bool RequireTestModels { get; } = Get("DLLM_REQUIRE_TEST_MODELS") == "1";
}
