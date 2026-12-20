using System.Diagnostics;

namespace DirectLLM.Gpu;

/// <summary>The DirectML runtime the engine ships: <c>DirectML.dll</c> next to the engine
/// (<see cref="AppContext.BaseDirectory"/>, copied there from the Microsoft.AI.DirectML package). Its version is part
/// of what a measured choice depends on (the calibration key), since a new DirectML changes its operators' speed.</summary>
internal static class DirectMLInfo
{
    private static readonly Lazy<string> LazyVersion = new(ReadVersion);

    /// <summary>The file version of <c>DirectML.dll</c> ("1.15.4.0"), or "none" when the file is absent.</summary>
    public static string Version => LazyVersion.Value;

    private static string ReadVersion()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "DirectML.dll");
        try
        {
            if (!File.Exists(path))
            {
                return "none";
            }
            FileVersionInfo v = FileVersionInfo.GetVersionInfo(path);
            return $"{v.FileMajorPart}.{v.FileMinorPart}.{v.FileBuildPart}.{v.FilePrivatePart}";
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return "unknown";
        }
    }
}
