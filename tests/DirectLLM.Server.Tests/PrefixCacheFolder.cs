using System.Runtime.CompilerServices;

namespace DirectLLM.Server.Tests;

/// <summary>Keeps the prefix cache's disk tier of every engine this test process loads (and of the processes it
/// starts) out of the user's folder: a folder of this process under the temporary directory, deleted at exit.</summary>
internal static class PrefixCacheFolder
{
    public static string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "dllm-tests",
        "prefix-cache-" + Environment.ProcessId);

    [ModuleInitializer]
    internal static void Redirect()
    {
        if (string.IsNullOrEmpty(Environment.GetEnvironmentVariable("DIRECTLLM_PREFIX_CACHE_DIR")))
        {
            Environment.SetEnvironmentVariable("DIRECTLLM_PREFIX_CACHE_DIR", Path);
            AppDomain.CurrentDomain.ProcessExit += (_, _) =>
            {
                try
                {
                    Directory.Delete(Path, recursive: true);
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException)
                {
                }
            };
        }
    }
}
