using DirectLLM.App.Services;
using Microsoft.Windows.AppNotifications;
using Microsoft.Windows.AppNotifications.Builder;

namespace DirectLLM.App.Platform;

/// <summary>Windows app notifications through the Windows App SDK's <see cref="AppNotificationManager"/> (toasts that
/// stay in the notification centre), with the tray icon's balloon as the fallback where they are not available: an
/// elevated process, a system without the notification platform, or a registration that fails.
///
/// Packaged, the package identity names the sender. Unpackaged (the development build), <see cref="AppNotificationManager.Register()"/>
/// registers the exe for the current user (an AppUserModelID and a COM activator under HKCU, named after the exe's
/// path), so toasts work without a package as well; clicking one starts or activates the app, which shows its
/// window.</summary>
internal sealed class Notifier : INotifier, IDisposable
{
    private readonly Func<TrayIcon?> _tray;
    private readonly Action<string> _log;
    private readonly bool _toasts;

    /// <param name="register">Register with the notification platform (off for smoke runs: no registration).</param>
    /// <param name="invoked">Runs (on a background thread) when the user clicks a notification.</param>
    public Notifier(Func<TrayIcon?> tray, Action<string> log, bool register, Action invoked)
    {
        _tray = tray;
        _log = log;
        if (!register)
        {
            return;
        }
        try
        {
            if (!AppNotificationManager.IsSupported())
            {
                log("notifications: app notifications are not supported here; using the tray icon's balloons");
                return;
            }
            AppNotificationManager manager = AppNotificationManager.Default;
            manager.NotificationInvoked += (_, _) => invoked();
            manager.Register();
            _toasts = true;
        }
        catch (Exception e)
        {
            log($"notifications: registration failed ({e.Message}); using the tray icon's balloons");
        }
    }

    /// <summary>Whether notifications go through <see cref="AppNotificationManager"/>.</summary>
    public bool UsesAppNotifications => _toasts;

    public void Show(string title, string message)
    {
        if (_toasts)
        {
            try
            {
                AppNotification n = new AppNotificationBuilder().AddText(title).AddText(message).BuildNotification();
                AppNotificationManager.Default.Show(n);
                if (n.Id != 0)
                {
                    _log($"notification: {title}");
                    return;
                }
                _log($"notifications: '{title}' was not shown (notifications may be off for the app); using a balloon");
            }
            catch (Exception e)
            {
                _log($"notifications: '{title}' failed ({e.Message}); using a balloon");
            }
        }
        _tray()?.Notify(title, message);
        _log($"notification (balloon): {title}");
    }

    /// <summary>Releases the activation server; the registration stays, so a notification clicked after the app
    /// exited starts it again.</summary>
    public void Dispose()
    {
        if (_toasts)
        {
            try
            {
                AppNotificationManager.Default.Unregister();
            }
            catch (Exception e)
            {
                _log($"notifications: unregister failed ({e.Message})");
            }
        }
    }
}
