using System.Diagnostics;
using System.Reflection;

namespace DirectLLM.App.Tests;

/// <summary>Starts the built app with <c>--smoke</c>: it shows the main window, runs a layout pass and exits 0, or
/// non-zero on an unhandled exception or a binding failure (docs/research/gui-design.md, test strategy). Skips when
/// the app is not built (the solution build builds it) or the session has no desktop.</summary>
public class SmokeLaunchTests
{
    internal static string? AppExe()
    {
        string config = typeof(SmokeLaunchTests).Assembly.GetCustomAttribute<AssemblyConfigurationAttribute>()?.Configuration ?? "Release";
        string? dir = AppContext.BaseDirectory;
        while (dir is not null && !File.Exists(Path.Combine(dir, "DirectLLM.slnx")))
        {
            dir = Path.GetDirectoryName(dir);
        }
        if (dir is null)
        {
            return null;
        }
        string exe = Path.Combine(dir, "src", "DirectLLM.App", "bin", config, "net10.0-windows10.0.19041.0", "win-x64", "DirectLLM.App.exe");
        return File.Exists(exe) ? exe : null;
    }

    [SkippableFact]
    public void AppStartsShowsTheWindowAndExitsCleanly()
    {
        string? exe = AppExe();
        Skip.If(exe is null, "DirectLLM.App is not built (dotnet build -c Release at the solution root)");
        Skip.IfNot(Environment.UserInteractive, "no interactive desktop");
        string data = Path.Combine(Path.GetTempPath(), "dllm-app-smoke-" + Guid.NewGuid().ToString("N"));
        try
        {
            var psi = new ProcessStartInfo(exe!) { UseShellExecute = false, RedirectStandardError = true };
            foreach (string a in new[] { "--smoke", "1", "--data-dir", data, "--models-dir", Path.Combine(data, "models") })
            {
                psi.ArgumentList.Add(a);
            }
            using Process p = Process.Start(psi)!;
            Task<string> stderr = p.StandardError.ReadToEndAsync();
            if (!p.WaitForExit(60_000))
            {
                p.Kill(entireProcessTree: true);
                Assert.Fail("the app did not exit within 60 s");
            }
            Assert.True(p.ExitCode == 0, $"exit code {p.ExitCode}: {stderr.Result}");
        }
        finally
        {
            if (Directory.Exists(data))
            {
                Directory.Delete(data, recursive: true);
            }
        }
    }
}
