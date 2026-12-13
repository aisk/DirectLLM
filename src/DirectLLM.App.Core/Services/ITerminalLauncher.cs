using DirectLLM.App.Agents;

namespace DirectLLM.App.Services;

/// <summary>Starts an agent in a new terminal window (docs/design-app.md 11.2): writes the plan's app-owned files,
/// then runs its command in <paramref name="folder"/> with its variables in that one process's environment. The app
/// keeps no handle on the agent. Throws when the terminal cannot start.</summary>
public interface ITerminalLauncher
{
    Task LaunchAsync(LaunchPlan plan, string folder);
}
