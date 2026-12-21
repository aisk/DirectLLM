using System.Runtime.CompilerServices;
using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>Points the process's cache folders (<see cref="CachePaths.Default"/>) at folders of the tests before any
/// test of the assembly runs, so no engine, device or host the tests create reads or writes the user's real caches
/// (which the installed app reads): an empty root per test process for the calibration (a plan would otherwise depend
/// on whether, and on which build, the machine was calibrated), the hot-expert lists, the prefix cache's default disk
/// folder and the catalog override, deleted when the test host exits; and one shader cache kept between runs
/// (<c>%TEMP%\dllm-tests\shaders</c>: a fresh one per run would compile every kernel again). Tests that swap the
/// folders restore these.</summary>
internal static class IsolatedCaches
{
    public static string Root { get; private set; } = "";

    public static string Shaders { get; } = Path.Combine(Path.GetTempPath(), "dllm-tests", "shaders");

    [ModuleInitializer]
    internal static void Initialize()
    {
        Root = Directory.CreateTempSubdirectory("dllm-test-cache-").FullName;
        CachePaths.Default = new CachePaths(Root) { Shaders = Shaders };
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            try
            {
                Directory.Delete(Root, recursive: true);
            }
            catch (IOException)
            {
            }
            catch (UnauthorizedAccessException)
            {
            }
        };
    }
}
