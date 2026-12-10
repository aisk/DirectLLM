using System.Runtime.InteropServices;
using DirectLLM.App.Services;
using Windows.ApplicationModel;

namespace DirectLLM.App.Platform;

/// <summary>Start at sign-in (docs/research/gui-design.md 8.6): the packaged app's <c>windows.startupTask</c>
/// (declared disabled in Package.appxmanifest, enabled only when the user ticks the box). The unpackaged development
/// build has no startup task and registers nothing.</summary>
public static class StartupRegistration
{
    /// <summary>The id in Package.appxmanifest.</summary>
    public const string TaskId = "DirectLLMStartup";

    public static IStartupRegistration Create() => IsPackaged ? new PackagedStartup() : new NoStartupRegistration();

    /// <summary>The process runs with package identity (installed from the MSIX).</summary>
    public static bool IsPackaged
    {
        get
        {
            int length = 0;
            // APPMODEL_ERROR_NO_PACKAGE (15700) when the process has no identity.
            return GetCurrentPackageFullName(ref length, null) != 15700;
        }
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetCurrentPackageFullName(ref int packageFullNameLength, char[]? packageFullName);

    private sealed class PackagedStartup : IStartupRegistration
    {
        public bool IsAvailable => true;

        public string? Note { get; private set; }

        public async Task<bool> IsEnabledAsync()
        {
            StartupTask task = await StartupTask.GetAsync(TaskId);
            Note = NoteFor(task.State);
            return task.State is StartupTaskState.Enabled or StartupTaskState.EnabledByPolicy;
        }

        public async Task<bool> SetEnabledAsync(bool enabled)
        {
            StartupTask task = await StartupTask.GetAsync(TaskId);
            StartupTaskState state = task.State;
            if (enabled && state == StartupTaskState.Disabled)
            {
                state = await task.RequestEnableAsync();
            }
            else if (!enabled && state == StartupTaskState.Enabled)
            {
                task.Disable();
                state = task.State;
            }
            Note = NoteFor(state);
            return state is StartupTaskState.Enabled or StartupTaskState.EnabledByPolicy;
        }

        private static string? NoteFor(StartupTaskState state) => state switch
        {
            StartupTaskState.DisabledByUser => "Turned off in Task Manager > Startup apps; turn it on there.",
            StartupTaskState.DisabledByPolicy => "Turned off by a policy on this PC.",
            StartupTaskState.EnabledByPolicy => "Turned on by a policy on this PC.",
            _ => null,
        };
    }
}
