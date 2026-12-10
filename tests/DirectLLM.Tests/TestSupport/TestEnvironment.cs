namespace DirectLLM.TestSupport;

/// <summary>The environment variables only the tests read (the engine reads none of them).
///
/// | Variable | Type | Default | Effect |
/// |---|---|---|---|
/// | DLLM_SLOW_TESTS | flag (=1) | off | run the slow model parity tests |
/// | DLLM_NO_GPU | flag (=1) | off | skip the GPU tests |
/// | DLLM_MODELS_DIR | path | d:\downloads | directory of the GGUF test models |
/// | DLLM_MMPROJ_DIR | path | DLLM_MODELS_DIR\mmproj | directory of the vision encoders (mmproj GGUFs) |
/// | DLLM_LLAMA_BIN | path | llama.cpp build/bin next to the repo | llama.cpp binaries for reference logits |
/// | DLLM_REQUIRE_TEST_MODELS | flag (=1) | off | fail instead of skip when a generated test model (tools\gen-test-models.ps1) is missing |
/// </summary>
public static class TestEnvironment
{
    private static string? Get(string name) => Environment.GetEnvironmentVariable(name);

    /// <summary>DLLM_SLOW_TESTS=1.</summary>
    public static bool SlowTests { get; } = Get("DLLM_SLOW_TESTS") == "1";

    /// <summary>DLLM_NO_GPU=1.</summary>
    public static bool NoGpu { get; } = Get("DLLM_NO_GPU") == "1";

    /// <summary>DLLM_MODELS_DIR (null = the default directory).</summary>
    public static string? ModelsDir { get; } = Get("DLLM_MODELS_DIR");

    /// <summary>DLLM_MMPROJ_DIR (null = the mmproj folder of the models directory).</summary>
    public static string? MmprojDir { get; } = Get("DLLM_MMPROJ_DIR");

    /// <summary>DLLM_LLAMA_BIN (null = the default directory).</summary>
    public static string? LlamaBin { get; } = Get("DLLM_LLAMA_BIN");

    /// <summary>DLLM_REQUIRE_TEST_MODELS=1.</summary>
    public static bool RequireTestModels { get; } = Get("DLLM_REQUIRE_TEST_MODELS") == "1";
}
