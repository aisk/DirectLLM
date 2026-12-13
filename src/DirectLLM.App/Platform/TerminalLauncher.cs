using System.Diagnostics;
using DirectLLM.App.Agents;
using DirectLLM.App.Services;

namespace DirectLLM.App.Platform;

/// <summary>Starts an agent in a new console window (docs/design-app.md 11.2): <c>cmd.exe /d /k</c> running the
/// plan's command in the chosen folder, with the plan's variables in that process's environment only. The terminal
/// stays open after the agent ends, so its last output can be read. Windows Terminal, when it is the default console
/// host, hosts the window. The app keeps no handle on it.</summary>
public sealed class TerminalLauncher : ITerminalLauncher
{
    public Task LaunchAsync(LaunchPlan plan, string folder)
    {
        foreach (LaunchFile file in plan.Files)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(file.Path)!);
            File.WriteAllText(file.Path, file.Content);
        }
        var info = new ProcessStartInfo("cmd.exe", "/d /k " + plan.CommandLine)
        {
            UseShellExecute = false,
            CreateNoWindow = false,
            WorkingDirectory = folder,
        };
        foreach ((string name, string value) in plan.Variables)
        {
            info.Environment[name] = value;
        }
        Process.Start(info)?.Dispose();
        return Task.CompletedTask;
    }
}
