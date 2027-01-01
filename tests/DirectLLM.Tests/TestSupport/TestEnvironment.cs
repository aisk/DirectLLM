using System.Globalization;

namespace DirectLLM.TestSupport;

/// <summary>The environment variables only the tests read (the engine reads none of them).
///
/// | Variable | Type | Default | Effect |
/// |---|---|---|---|
/// | DLLM_SLOW_TESTS | flag (=1) | off | run the slow model parity tests |
/// | DLLM_NETWORK_TESTS | flag (=1) | off | run the tests against the real Hugging Face Hub |
/// | DLLM_DISK_WRITE_TESTS | flag (=1) | off | run the tests that write real models' KV to disk |
/// | DLLM_NO_GPU | flag (=1) | off | skip the GPU tests |
/// | DLLM_WARP_TESTS | flag (=1) | off | run the WARP tests (also with DLLM_SLOW_TESTS=1; <see cref="WarpGate"/>) |
/// | DLLM_D3D12_DEBUG | flag (=1) | off | run the tests that open their own GPU device under the D3D12 debug layer, whose errors fail them; the other GPU tests skip |
/// | DLLM_MODELS_DIR | path | d:\downloads | directory of the GGUF test models |
/// | DLLM_MMPROJ_DIR | path | DLLM_MODELS_DIR\mmproj | directory of the vision encoders (mmproj GGUFs) |
/// | DLLM_LLAMA_BIN | path | llama.cpp build/bin next to the repo | llama.cpp binaries for reference logits |
/// | DLLM_NEEDLE_CONTEXT | int | 0 | context in tokens of the needle tests on the 35B hybrids and over both KV types; 0 skips them |
/// | DLLM_NEEDLE_DEPTHS | comma-separated numbers | 0.5 | where that test plants the needle, as fractions of the context |
/// | DLLM_REQUIRE | generated, small or all | none | fail instead of skip when a test model of that tier is missing (<see cref="ModelTier"/>) |
/// | DLLM_REQUIRE_TEST_MODELS | flag (=1) | off | the same as DLLM_REQUIRE=generated |
/// </summary>
public static class TestEnvironment
{
    private static string? Get(string name) => Environment.GetEnvironmentVariable(name);

    /// <summary>DLLM_SLOW_TESTS=1.</summary>
    public static bool SlowTests { get; } = Get("DLLM_SLOW_TESTS") == "1";

    /// <summary>DLLM_NETWORK_TESTS=1.</summary>
    public static bool NetworkTests { get; } = Get("DLLM_NETWORK_TESTS") == "1";

    /// <summary>DLLM_DISK_WRITE_TESTS=1.</summary>
    public static bool DiskWriteTests { get; } = Get("DLLM_DISK_WRITE_TESTS") == "1";

    /// <summary>DLLM_WARP_TESTS=1.</summary>
    public static bool WarpTests { get; } = Get("DLLM_WARP_TESTS") == "1";

    /// <summary>DLLM_NO_GPU=1.</summary>
    public static bool NoGpu { get; } = Get("DLLM_NO_GPU") == "1";

    /// <summary>DLLM_D3D12_DEBUG=1.</summary>
    public static bool D3D12Debug { get; } = Get("DLLM_D3D12_DEBUG") == "1";

    /// <summary>DLLM_MODELS_DIR (null = the default directory).</summary>
    public static string? ModelsDir { get; } = Get("DLLM_MODELS_DIR");

    /// <summary>DLLM_MMPROJ_DIR (null = the mmproj folder of the models directory).</summary>
    public static string? MmprojDir { get; } = Get("DLLM_MMPROJ_DIR");

    /// <summary>DLLM_LLAMA_BIN (null = the default directory).</summary>
    public static string? LlamaBin { get; } = Get("DLLM_LLAMA_BIN");

    /// <summary>DLLM_NEEDLE_CONTEXT (0 = skip the test).</summary>
    public static int NeedleContext { get; } = int.Parse(Get("DLLM_NEEDLE_CONTEXT") ?? "0", CultureInfo.InvariantCulture);

    /// <summary>DLLM_NEEDLE_DEPTHS.</summary>
    public static double[] NeedleDepths { get; } = (Get("DLLM_NEEDLE_DEPTHS") ?? "0.5").Split(',')
        .Select(d => double.Parse(d, CultureInfo.InvariantCulture)).ToArray();

    /// <summary>The raw DLLM_REQUIRE value (null when unset).</summary>
    public static string? Require { get; } = Get("DLLM_REQUIRE");

    /// <summary>DLLM_REQUIRE (or DLLM_REQUIRE_TEST_MODELS=1 for <see cref="ModelTier.Generated"/>); null for a value
    /// that is not a tier, which the test-model summary test reports.</summary>
    public static ModelTier? RequiredTier { get; } = Require switch
    {
        null or "" => Get("DLLM_REQUIRE_TEST_MODELS") == "1" ? ModelTier.Generated : ModelTier.None,
        _ => Enum.TryParse(Require, ignoreCase: true, out ModelTier t) && Enum.IsDefined(t) && !char.IsDigit(Require[0]) ? t : null,
    };
}

/// <summary>The test models a machine must have (DLLM_REQUIRE): with a tier set, a missing model of that tier fails
/// its tests instead of skipping them. Each tier includes the ones before it.</summary>
public enum ModelTier
{
    /// <summary>Nothing required: tests skip when their model is absent.</summary>
    None,

    /// <summary>The models built by tools\gen-test-models.ps1 (<see cref="TestModels.Generated"/>).</summary>
    Generated,

    /// <summary>Also the small downloaded models (<see cref="TestModels.Small"/>): Qwen3-0.6B and its quant mixes,
    /// Qwen3.5-0.8B with its encoders, the MXFP4 tiny Qwen4: a few GB, the models of most model tests.</summary>
    Small,

    /// <summary>Every model in <see cref="TestModels"/> (<see cref="TestModels.All"/>), the 30B/35B ones included,
    /// and the llama.cpp tools.</summary>
    All,
}
