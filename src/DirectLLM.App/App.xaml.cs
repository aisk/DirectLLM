using DirectLLM.App.ViewModels;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;

namespace DirectLLM.App;

public partial class App : Application
{
    private MainWindow? _window;
    private AppServices? _services;
    private Platform.TrayIcon? _tray;
    private bool _quitting;

    public App()
    {
        InitializeComponent();
        UnhandledException += (_, e) =>
        {
            Fail($"unhandled exception: {e.Exception}");
            // In normal use the window stays; the error is in the log. A smoke run fails.
            e.Handled = !Arguments.Smoke;
        };
    }

    public static AppArguments Arguments { get; private set; } = new();

    /// <summary>Sets a non-zero exit code (the smoke test reads it) and writes the reason to stderr and the log.</summary>
    public static void Fail(string reason)
    {
        Environment.ExitCode = 1;
        Console.Error.WriteLine("error: " + reason);
        Log("error: " + reason);
    }

    private static readonly Lock LogLock = new();

    /// <summary>Appends a line to <c>app.log</c> in the data folder (the engine's load lines, errors).</summary>
    public static void Log(string line)
    {
        try
        {
            string dir = Arguments.DataDir ?? Storage.AppPaths.DefaultDataDir;
            lock (LogLock)
            {
                Directory.CreateDirectory(dir);
                File.AppendAllText(Path.Combine(dir, "app.log"), $"{DateTime.Now:yyyy-MM-dd HH:mm:ss.fff} {line}{Environment.NewLine}");
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
        }
    }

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
        _services = new AppServices(Arguments, DispatcherQueue.GetForCurrentThread(), EnsureWindow);
        _tray = new Platform.TrayIcon(_services.Tray, "DirectLLM-" + (Arguments.DataDir ?? Storage.AppPaths.DefaultDataDir));
        _services.Tray.OpenRequested += ShowWindow;
        _services.Tray.MoreModelsRequested += () =>
        {
            ShowWindow();
            _window!.ShowModels();
        };
        _services.Tray.QuitRequested += () => _ = QuitAsync();
        _ = _services.Tray.RefreshStartupAsync();
        _ = StartAsync();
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
                        _tray?.Notify("DirectLLM is still running in the tray",
                            "The server keeps listening. Quit from the tray icon's menu.");
                    }
                }
                else
                {
                    _ = QuitAsync();
                }
            };
            _ = StartWindowAsync(_window);
        }
        return _window;
    }

    /// <summary>Shows the window (creating it the first time) and brings it to the front.</summary>
    private void ShowWindow()
    {
        MainWindow window = EnsureWindow();
        window.AppWindow.Show();
        window.Activate();
    }

    /// <summary>Stops the server, disposes the engine, removes the tray icon and exits.</summary>
    private async Task QuitAsync()
    {
        if (_quitting)
        {
            return;
        }
        _quitting = true;
        _tray?.Dispose();
        _window?.Close();
        if (_services is not null)
        {
            await _services.DisposeAsync();
        }
        Exit();
    }

    private readonly TaskCompletionSource _started = new();

    /// <summary>Restores the model in use and the server (window or not).</summary>
    private async Task StartAsync()
    {
        AppServices s = _services!;
        try
        {
            await s.Shell.StartAsync(s.Arguments.Use);
            if (!s.Arguments.Smoke)
            {
                await s.ServerView.RestoreAsync();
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
        _ = s.Landing.RefreshAsync();
        if (a.Load)
        {
            await s.Shell.LoadNowCommand.ExecuteAsync(null);
        }
        if (a.Plan is not null)
        {
            await s.Shell.ChooseModelAsync(a.Plan);
        }
        if (a.Settings)
        {
            window.ShowSettings();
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
        _exitTimer.Tick += (_, _) => _ = QuitAsync();
        _exitTimer.Start();
    }
}
