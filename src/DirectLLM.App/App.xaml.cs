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

    /// <summary>Sets a non-zero exit code (the smoke test reads it) and writes the reason to stderr.</summary>
    public static void Fail(string reason)
    {
        Environment.ExitCode = 1;
        Console.Error.WriteLine("error: " + reason);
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
