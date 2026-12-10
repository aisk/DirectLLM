using DirectLLM.App.ViewModels;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;

namespace DirectLLM.App;

public partial class App : Application
{
    private MainWindow? _window;
    private AppServices? _services;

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
        if (Arguments.Smoke)
        {
            DebugSettings.BindingFailed += (_, e) => Fail("binding failed: " + e.Message);
        }
        _services = new AppServices(Arguments, DispatcherQueue.GetForCurrentThread(), EnsureWindow);
        MainWindow window = EnsureWindow();
        window.Activate();
        _ = StartAsync(window);
    }

    /// <summary>The main window, created on first use.</summary>
    private MainWindow EnsureWindow()
    {
        if (_window is null)
        {
            _window = new MainWindow(_services!);
            _window.Closed += async (_, _) =>
            {
                await _services!.DisposeAsync();
            };
        }
        return _window;
    }

    /// <summary>Restores the model in use and the server, surveys the PC, then runs the screenshot arguments.</summary>
    private async Task StartAsync(MainWindow window)
    {
        AppServices s = _services!;
        AppArguments a = s.Arguments;
        await window.WhenLoaded;
        await s.Shell.StartAsync(a.Use);
        _ = s.Landing.RefreshAsync();
        if (!a.Smoke)
        {
            await s.ServerView.RestoreAsync();
        }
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
        _exitTimer.Tick += (_, _) =>
        {
            _window?.Close();
            Exit();
        };
        _exitTimer.Start();
    }
}
