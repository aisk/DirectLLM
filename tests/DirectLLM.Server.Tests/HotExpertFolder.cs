using System.Runtime.CompilerServices;
using DirectLLM.Runtime;

namespace DirectLLM.Server.Tests;

/// <summary>Keeps the hot-expert lists of every engine this test process loads out of the user's cache folder, so a
/// test's preload never depends on what an earlier run left behind: a folder of this process under the temporary
/// directory, deleted at exit.</summary>
internal static class HotExpertFolder
{
    public static string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "dllm-tests",
        "hot-experts-" + Environment.ProcessId);

    [ModuleInitializer]
    internal static void Redirect()
    {
        Engine.HotExpertDirectory ??= Path;
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            try
            {
                if (Directory.Exists(Path))
                {
                    Directory.Delete(Path, recursive: true);
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        };
    }
}
