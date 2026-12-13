using System.ComponentModel;
using DirectLLM.App.Localization;
using DirectLLM.App.Services;
using DirectLLM.Hosting;
using DirectLLM.Models;

namespace DirectLLM.App.ViewModels;

/// <summary>Which notifications the app sends (docs/design-app.md 6.3): a download finished, the model
/// loaded (or failed to), the server started. None while the window is in the foreground (the window shows the same
/// thing), and the same notification at most once per <see cref="MinInterval"/>.</summary>
public sealed class NotificationsViewModel
{
    /// <summary>The shortest time between two notifications with the same title.</summary>
    public static readonly TimeSpan MinInterval = TimeSpan.FromSeconds(10);

    private readonly ShellViewModel _shell;
    private readonly ServerViewModel _server;
    private readonly INotifier _notifier;
    private readonly Func<bool> _foreground;
    private readonly IClock _clock;
    private readonly Dictionary<string, DateTimeOffset> _last = [];
    private HostState _state;
    private bool _serverRunning;

    /// <param name="foreground">Whether the main window is visible and active.</param>
    public NotificationsViewModel(ShellViewModel shell, ServerViewModel server, LandingViewModel landing, INotifier notifier,
        Func<bool> foreground, IClock? clock = null)
    {
        _shell = shell;
        _server = server;
        _notifier = notifier;
        _foreground = foreground;
        _clock = clock ?? SystemClock.Instance;
        _state = shell.State;
        _serverRunning = server.IsRunning;
        shell.PropertyChanged += OnShellChanged;
        server.PropertyChanged += OnServerChanged;
        landing.DownloadFinished += OnDownloadFinished;
    }

    private void OnShellChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName != nameof(ShellViewModel.State))
        {
            return;
        }
        HostState previous = _state;
        _state = _shell.State;
        if (previous != HostState.Loading)
        {
            return;
        }
        if (_state is HostState.Ready or HostState.Generating)
        {
            Show(Loc.Format("Notify_Loaded", _shell.ModelName), _shell.StatusDetail);
        }
        else if (_state == HostState.Failed)
        {
            Show(Loc.Format("Notify_LoadFailed", _shell.ModelName), _shell.Error ?? Loc.Get("Notify_LoadFailedMessage"));
        }
    }

    private void OnServerChanged(object? sender, PropertyChangedEventArgs e)
    {
        if (e.PropertyName != nameof(ServerViewModel.IsRunning))
        {
            return;
        }
        bool was = _serverRunning;
        _serverRunning = _server.IsRunning;
        if (!was && _serverRunning)
        {
            Show(Loc.Get("Notify_ServerStarted"), Loc.Format("Notify_ServerStartedMessage", _server.StatusText, _server.Endpoint));
        }
    }

    private void OnDownloadFinished(DownloadViewModel download) =>
        Show(Loc.Format("Notify_DownloadReady", download.Name), Loc.Format("Notify_DownloadReadyMessage", Format.Bytes(download.Request.TotalBytes)));

    /// <summary>Shows a notification unless the window is in the foreground or the same one was just shown.</summary>
    public bool Show(string title, string message)
    {
        if (_foreground())
        {
            return false;
        }
        DateTimeOffset now = _clock.Now;
        if (_last.TryGetValue(title, out DateTimeOffset last) && now - last < MinInterval)
        {
            return false;
        }
        _last[title] = now;
        _notifier.Show(title, message);
        return true;
    }
}
