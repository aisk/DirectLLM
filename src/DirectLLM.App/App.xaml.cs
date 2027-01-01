using DirectLLM.App.Agents;
using DirectLLM.App.Services;
using DirectLLM.App.ViewModels;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;

namespace DirectLLM.App;

public partial class App : Application
{
    private MainWindow? _window;
    private AppServices? _services;
    private Platform.TrayIcon? _tray;
    private Platform.Notifier? _notifier;
    private bool _quitting;

    public App()
    {
        InitializeComponent();
        // The log is opened again in OnLaunched once the arguments name the data folder; until then it is the default
        // one, so an exception during startup is recorded too.
        AppLog.Open(Storage.AppPaths.DefaultDataDir);
        // An exception on the UI thread (an event handler, a continuation on the dispatcher): in normal use the
        // window stays and the error is in the log; a smoke run fails.
        UnhandledException += (_, e) =>
        {
            Fail($"unhandled exception{(_quitting ? " while quitting" : "")}: {e.Exception}");
            e.Handled = !Arguments.Smoke;
        };
        // An exception on any other thread ends the process: write the crash record first (and fail a smoke run).
        AppDomain.CurrentDomain.UnhandledException += (_, e) =>
        {
            Environment.ExitCode = 1;
            string? record = AppLog.Crash($"unhandled exception on a background thread{(_quitting ? " while quitting" : "")}",
                e.ExceptionObject as Exception);
            Console.Error.WriteLine($"fatal: {e.ExceptionObject}{(record is null ? "" : $" (crash record: {record})")}");
        };
        // A faulted task nobody awaited (one not passed through Forget): logged, and it does not end the process.
        TaskScheduler.UnobservedTaskException += (_, e) =>
        {
            AppLog.Error("unobserved task exception", e.Exception.GetBaseException());
            e.SetObserved();
        };
        // A stowed exception (0xC000027B) ends the process without either handler when WinUI fails fast, for
        // example once the window is closed. The exceptions thrown while quitting are logged as they are thrown,
        // so the log names the one that was stowed.
        AppDomain.CurrentDomain.FirstChanceException += (_, e) =>
        {
            if (_quitting && !_inFirstChance && e.Exception is not OperationCanceledException &&
                Interlocked.Increment(ref _quitExceptions) <= 20)
            {
                _inFirstChance = true; // Log's own I/O errors are first-chance exceptions too
                try
                {
                    Log($"quit: exception thrown: {e.Exception.GetType().FullName}: {e.Exception.Message} " +
                        $"(HRESULT 0x{e.Exception.HResult:X8}){Environment.NewLine}{Environment.StackTrace}");
                }
                finally
                {
                    _inFirstChance = false;
                }
            }
        };
    }

    private int _quitExceptions;

    [ThreadStatic]
    private static bool _inFirstChance;

    public static AppArguments Arguments { get; private set; } = new();

    /// <summary>Sets a non-zero exit code (the smoke test reads it) and writes the reason to stderr and the log.</summary>
    public static void Fail(string reason)
    {
        Environment.ExitCode = 1;
        Console.Error.WriteLine("error: " + reason);
        Log("error: " + reason);
    }

    /// <summary>Appends a line to the app's log, <c>logs\app.log</c> in the data folder (<see cref="AppLog"/>: the
    /// engine's load lines, errors).</summary>
    public static void Log(string line) => AppLog.Write(line);

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        try
        {
            Arguments = AppArguments.Parse(Environment.GetCommandLineArgs().Skip(1).ToArray());
        }
        catch (ArgumentException e)
        {
            Console.Error.WriteLine("warning: " + e.Message);
        }
        if (Arguments.DataDir is { } dataDir)
        {
            AppLog.Open(dataDir);
        }
        Log($"DirectLLM {BuildInfo.Version} started");
        // Before any window or view model reads a string: --lang, else Settings > Language, else Windows'.
        string? language = Arguments.Language ?? Localization.AppLanguages.Normalize(
            new Storage.SettingsStore(new Storage.AppPaths(Arguments.DataDir ?? Storage.AppPaths.DefaultDataDir).SettingsFile).Load().Language);
        Platform.UiLanguage.Apply(language);
        // The packaged app's startup task (Start at sign-in) starts it in the tray; it can pass no arguments.
        if (Microsoft.Windows.AppLifecycle.AppInstance.GetCurrent().GetActivatedEventArgs().Kind ==
            Microsoft.Windows.AppLifecycle.ExtendedActivationKind.StartupTask)
        {
            Arguments = Arguments with { Tray = true };
        }
        if (Arguments.Smoke)
        {
            DebugSettings.BindingFailed += (_, e) => Fail("binding failed: " + e.Message);
        }
        if (!SingleInstance.Claim(Arguments.DataDir ?? Storage.AppPaths.DefaultDataDir, ShowWindow))
        {
            Exit(); // the running instance shows its window
            return;
        }
        DispatcherQueue queue = DispatcherQueue.GetForCurrentThread();
        _services = new AppServices(Arguments, queue, EnsureWindow);
        _tray = new Platform.TrayIcon(_services.Tray, "DirectLLM-" + (Arguments.DataDir ?? Storage.AppPaths.DefaultDataDir));
        // Smoke runs register nothing with the notification platform.
        _notifier = new Platform.Notifier(() => _tray, Log, register: !Arguments.Smoke,
            invoked: () => queue.TryEnqueue(ShowWindow));
        Log(_notifier.UsesAppNotifications ? "notifications: app notifications" : "notifications: tray balloons");
        // Kept alive by its subscriptions to the shell, the server and the landing screen.
        _ = new NotificationsViewModel(_services.Shell, _services.ServerView, _services.Landing, _notifier,
            () => _window is { } w && w.AppWindow.IsVisible && w.IsForeground);
        _services.Tray.OpenRequested += () =>
        {
            ShowWindow();
            _services.Shell.Page = AppPage.Server;
        };
        _services.Tray.MoreModelsRequested += () =>
        {
            ShowWindow();
            _window!.ShowModels();
        };
        _services.Tray.QuitRequested += () => RequestQuitAsync().Forget("quit");
        _services.ServerView.ConfirmStop = ConfirmServerStopAsync;
        _services.Tray.RefreshStartupAsync().Forget("reading the startup task");
        StartAsync().Forget("restoring the model and the server");
        if (!Arguments.Tray)
        {
            ShowWindow();
        }
    }

    /// <summary>The main window, created on first use.</summary>
    private MainWindow EnsureWindow()
    {
        if (_window is null)
        {
            _window = new MainWindow(_services!);
            _window.AppWindow.Closing += (sender, e) =>
            {
                if (_quitting)
                {
                    return;
                }
                e.Cancel = true;
                if (_services!.Tray.HidesOnClose(_services.Downloading))
                {
                    _window.AppWindow.Hide();
                    if (_services.Tray.TakeHideNotice())
                    {
                        _notifier?.Show(Localization.Loc.Get("App_TrayNoticeTitle"), Localization.Loc.Get("App_TrayNoticeMessage"));
                    }
                }
                else
                {
                    RequestQuitAsync().Forget("quit");
                }
            };
            StartWindowAsync(_window).Forget("starting the window");
        }
        return _window;
    }

    /// <summary>Shows the window (creating it the first time) and brings it to the front.</summary>
    private void ShowWindow()
    {
        if (_quitting)
        {
            return; // started again just before this process stopped being the running one
        }
        MainWindow window = EnsureWindow();
        window.IsForeground = true;
        window.AppWindow.Show();
        window.Activate();
    }

    /// <summary>Asks what to do with a desktop app that is connected to the server, in the window (Stop and Quit may
    /// come from the tray); true at once when there is none.</summary>
    private async Task<bool> ConfirmServerStopAsync()
    {
        if (!_services!.Agents.HasConnectedDesktop)
        {
            return true;
        }
        ShowWindow();
        await _window!.WhenLoaded;
        return await _services.Agents.ConfirmServerStopAsync();
    }

    private bool _askingToQuit;

    /// <summary>Quit as the user asks for it: a running server's connected desktop apps are asked about first.</summary>
    private async Task RequestQuitAsync()
    {
        if (_quitting)
        {
            _services?.Host.CutSaveShort(); // asked again: do not wait for the conversations to be saved
            return;
        }
        if (_askingToQuit)
        {
            return;
        }
        _askingToQuit = true;
        try
        {
            if (_services is { ServerView.IsRunning: true } && !await ConfirmServerStopAsync())
            {
                return;
            }
        }
        finally
        {
            _askingToQuit = false;
        }
        await QuitAsync();
    }

    /// <summary>Stops the server, disposes the engine, removes the tray icon and exits.</summary>
    private async Task QuitAsync()
    {
        if (_quitting)
        {
            return;
        }
        _quitting = true;
        Log("quit: started");
        _notifier?.Dispose();
        // The icon stays while the services shut down, which may save conversations for up to a minute: Quit again cuts
        // that short.
        if (_services is { } services)
        {
            services.Tray.IsQuitting = true;
            SingleInstance.Leave(services.Host.CutSaveShort);
        }
        // Hidden, not closed, while the services shut down: continuations of work still running (the landing
        // screen's survey, a download) may update bound properties on this thread meanwhile, which must not reach a
        // closed XAML tree. Closed right before Exit, with no await in between.
        _window?.AppWindow.Hide();
        if (_services is not null)
        {
            await _services.DisposeAsync();
        }
        _tray?.Dispose();
        Log("quit: services stopped; closing the window");
        _window?.Close();
        Exit();
    }

    private readonly TaskCompletionSource _started = new();

    /// <summary>Restores the model in use and the server (window or not).</summary>
    private async Task StartAsync()
    {
        AppServices s = _services!;
        try
        {
            if (s.Arguments.Demo && s.Shell.Settings.Load.Context is null)
            {
                // What a code agent needs, so the demo shows no context warning.
                s.Shell.Settings.Load = s.Shell.Settings.Load with
                {
                    Context = AgentCatalog.SuggestedContext.ToString(System.Globalization.CultureInfo.InvariantCulture),
                };
            }
            await s.Shell.StartAsync(s.Arguments.Use);
            if (s.Arguments.Demo && !s.ServerView.IsRunning)
            {
                await s.ServerView.StartAsync();
            }
            else if (!s.Arguments.Smoke)
            {
                await s.ServerView.RestoreAsync();
            }
            if (s.Arguments.DemoRequests)
            {
                s.Shell.Requests.FillDemo(); // after the server's start, which resets the totals
            }
        }
        finally
        {
            _started.TrySetResult();
        }
    }

    /// <summary>Surveys the PC for the landing screen once the window shows, then runs the screenshot arguments.</summary>
    private async Task StartWindowAsync(MainWindow window)
    {
        AppServices s = _services!;
        AppArguments a = s.Arguments;
        await window.WhenLoaded;
        await _started.Task;
        if (a.Page is { } page)
        {
            s.Shell.Page = page;
        }
        Task survey = s.Landing.RefreshAsync();
        if (a.Catalog)
        {
            await survey;
            s.Landing.BrowseCatalogCommand.ExecuteAsync(null).Forget("opening the catalog");
        }
        if (a.AddModel is not null)
        {
            await survey; // the check says Use for a model the survey found on this PC
            s.Landing.OpenAddModelAsync(a.AddModel).Forget("opening Add model");
        }
        if (a.Load || (a.Demo && s.Shell.HasModel))
        {
            await s.Shell.LoadNowCommand.ExecuteAsync(null);
        }
        if (a.Plan is not null)
        {
            await s.Shell.ChooseModelAsync(a.Plan);
        }
        if (a.About)
        {
            window.ShowSettings(about: true);
        }
        if (a.Send is not null)
        {
            ChatViewModel chat = s.Sessions.NewChat();
            chat.Input = a.Send;
            if (a.Attach is not null)
            {
                chat.AddImage(await File.ReadAllBytesAsync(a.Attach), Path.GetExtension(a.Attach));
            }
            await chat.SendCommand.ExecuteAsync(null);
        }
        if (a.Smoke)
        {
            ExitAfter(a.SmokeDuration);
        }
    }

    // Held in a field: a DispatcherQueueTimer that only a local refers to can be collected before it ticks.
    private DispatcherQueueTimer? _exitTimer;

    private void ExitAfter(TimeSpan delay)
    {
        _exitTimer = DispatcherQueue.GetForCurrentThread().CreateTimer();
        _exitTimer.Interval = delay;
        _exitTimer.IsRepeating = false;
        _exitTimer.Tick += (_, _) => QuitAsync().Forget("quit");
        _exitTimer.Start();
    }
}
