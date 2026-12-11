using System.Runtime.CompilerServices;
using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>Points <see cref="HardwareCalibration.Directory"/> at an empty temporary folder before any test of the
/// assembly runs, so no engine load plans with the measurements in the user's real calibration folder (a plan would
/// otherwise depend on whether, and on which build, the machine was calibrated). Tests that swap the folder restore
/// this one. The folder is deleted when the test host exits.</summary>
internal static class IsolatedCalibration
{
    public static string Folder { get; private set; } = "";

    [ModuleInitializer]
    internal static void Initialize()
    {
        Folder = Directory.CreateTempSubdirectory("dllm-test-calibration-").FullName;
        HardwareCalibration.Directory = Folder;
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            try
            {
                Directory.Delete(Folder, recursive: true);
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
