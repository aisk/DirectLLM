using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Microsoft.UI.Dispatching;
using Microsoft.Windows.AppLifecycle;

namespace DirectLLM.App;

/// <summary>One process per data folder (docs/design-app.md, "Lifecycle"): a second launch hands its activation to
/// the running one, which shows its window, and exits. A different <c>--data-dir</c> (screenshots, tests) is a
/// different instance.</summary>
internal static class SingleInstance
{
    /// <summary>True when this process is the instance for <paramref name="dataDir"/>; then <paramref name="show"/>
    /// runs on this thread whenever another launch is redirected here. False: the activation went to the running
    /// instance and this process should exit.</summary>
    /// <remarks>An instance that quits is no longer the running one (<see cref="Leave"/>): the next one waits here until it is
    /// gone, as it still uses the GPU and the data folder. When that takes too long it says so and returns false.</remarks>
    public static bool Claim(string dataDir, Action show)
    {
        string key = "DirectLLM-" + Convert.ToHexStringLower(
            SHA256.HashData(Encoding.UTF8.GetBytes(Path.GetFullPath(dataDir).ToUpperInvariant())))[..16];
        AppInstance instance = AppInstance.FindOrRegisterForKey(key);
        if (!instance.IsCurrent)
        {
            AppActivationArguments args = AppInstance.GetCurrent().GetActivatedEventArgs();
            // Off the UI thread: the redirection waits on a COM call that must not block the STA.
            Task.Run(() => instance.RedirectActivationToAsync(args).AsTask()).Wait(TimeSpan.FromSeconds(10));
            return false;
        }
        _handover = new Services.InstanceHandover(key);
        if (!_handover.Take(TimeSpan.FromSeconds(15)))
        {
            App.Log("the app that was quitting is still running after 15 s: this start ends");
            AppInstance.GetCurrent().UnregisterKey(); // a launch while the message is open waits for the old process too
            MessageBox(0, Localization.Loc.Get("App_StillQuitting"), "DirectLLM", 0x40); // MB_ICONINFORMATION
            return false;
        }
        DispatcherQueue queue = DispatcherQueue.GetForCurrentThread();
        instance.Activated += (_, _) => queue.TryEnqueue(() => show());
        return true;
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int MessageBox(nint window, string text, string caption, uint type);

    private static Services.InstanceHandover? _handover;

    /// <summary>This process quits: another launch starts the app again instead of waking this one, and runs
    /// <paramref name="hurry"/> here meanwhile.</summary>
    public static void Leave(Action hurry)
    {
        _handover?.OnHurry(hurry);
        AppInstance.GetCurrent().UnregisterKey();
    }
}
