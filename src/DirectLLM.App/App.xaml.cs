using Microsoft.UI.Xaml;

namespace DirectLLM.App;

public partial class App : Application
{
    private MainWindow? _window;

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
        _window = new MainWindow(Arguments);
        _window.Activate();
    }
}
