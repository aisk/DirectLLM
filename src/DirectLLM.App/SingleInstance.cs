using System.Security.Cryptography;
using System.Text;
using Microsoft.UI.Dispatching;
using Microsoft.Windows.AppLifecycle;

namespace DirectLLM.App;

/// <summary>One process per data folder (docs/research/gui-design.md 6.2): a second launch hands its activation to
/// the running one, which shows its window, and exits. A different <c>--data-dir</c> (screenshots, tests) is a
/// different instance.</summary>
internal static class SingleInstance
{
    /// <summary>True when this process is the instance for <paramref name="dataDir"/>; then <paramref name="show"/>
    /// runs on this thread whenever another launch is redirected here. False: the activation went to the running
    /// instance and this process should exit.</summary>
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
        DispatcherQueue queue = DispatcherQueue.GetForCurrentThread();
        instance.Activated += (_, _) => queue.TryEnqueue(() => show());
        return true;
    }
}
