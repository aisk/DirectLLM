namespace DirectLLM.Tests;

/// <summary>Locations of the test models and llama.cpp reference tools. Tests that need them skip when absent.
/// Override with DLLM_MODELS_DIR and DLLM_LLAMA_BIN.</summary>
internal static class TestModels
{
    public static string ModelsDir => Environment.GetEnvironmentVariable("DLLM_MODELS_DIR") ?? @"d:\downloads";
    public static string LlamaBin => Environment.GetEnvironmentVariable("DLLM_LLAMA_BIN") ?? @"C:\Users\asaka\Source\llama.cpp\build\bin";

    public static string Qwen3_06B => Path.Combine(ModelsDir, "Qwen3-0.6B-Q8_0.gguf");
    public static string Qwen3_8B => Path.Combine(ModelsDir, "Qwen3-8B-Q4_K_M.gguf");
    public static string Qwen3_30B_A3B => Path.Combine(ModelsDir, "Qwen3-30B-A3B-Q4_K_M.gguf");

    public static string Require(string path)
    {
        Skip.IfNot(File.Exists(path), $"{path} not found");
        return path;
    }

    public static string RequireTool(string name)
    {
        string path = Path.Combine(LlamaBin, name);
        Skip.IfNot(File.Exists(path), $"{path} not found");
        return path;
    }

    public static string DataFile(string name) => Path.Combine(AppContext.BaseDirectory, "Data", name);

    public static string RepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir != null && !File.Exists(Path.Combine(dir, "DirectLLM.slnx")))
        {
            dir = Path.GetDirectoryName(dir);
        }
        return dir ?? throw new DirectoryNotFoundException("Repository root not found");
    }
}
