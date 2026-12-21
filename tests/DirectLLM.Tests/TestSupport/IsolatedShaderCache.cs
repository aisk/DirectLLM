using System.Runtime.CompilerServices;
using DirectLLM.Gpu;

namespace DirectLLM.TestSupport;

/// <summary>Points <see cref="ShaderCompiler.DefaultCacheDirectory"/> at a cache of the tests before any test of the
/// assembly runs, so the devices and engines the tests create never write the user's real shader cache (which the
/// installed app reads). The folder is kept between runs (<c>%TEMP%\dllm-tests\shaders</c>): a fresh one per run
/// would compile every kernel again.</summary>
internal static class IsolatedShaderCache
{
    public static string Folder { get; } = Path.Combine(Path.GetTempPath(), "dllm-tests", "shaders");

    [ModuleInitializer]
    internal static void Initialize() => ShaderCompiler.DefaultCacheDirectory = Folder;
}
