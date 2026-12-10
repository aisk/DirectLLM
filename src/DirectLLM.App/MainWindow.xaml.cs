using DirectLLM.App.Platform;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Models;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace DirectLLM.App;

public sealed partial class MainWindow : Window
{
    private readonly AppArguments _args;
    private readonly EngineHost _host;

    public MainWindow(AppArguments args)
    {
        _args = args;
        Paths = new AppPaths(args.DataDir ?? AppPaths.DefaultDataDir);
        Library = new ModelLibrary(args.ModelsDir);
        _host = new EngineHost(new EngineHostOptions { Log = line => System.Diagnostics.Debug.WriteLine(line) });
        var dialogs = new Dialogs(this);
        Shell = new ShellViewModel(_host, new UiDispatcher(DispatcherQueue.GetForCurrentThread()), dialogs,
            new SettingsStore(Paths.SettingsFile));
        InitializeComponent();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);
        AppWindow.TitleBar.PreferredHeightOption = TitleBarHeightOption.Tall;
        (int w, int h) = args.Size ?? (1100, 760);
        double scale = GetDpiScale();
        AppWindow.Resize(new Windows.Graphics.SizeInt32((int)(w * scale), (int)(h * scale)));
        Pane.Content = BuildLanding();
        Root.Loaded += async (_, _) =>
        {
            Shell.LibraryModels = SafeModels();
            await Shell.StartAsync(args.Use);
            if (args.Load)
            {
                await Shell.LoadNowCommand.ExecuteAsync(null);
            }
            if (args.Plan is not null)
            {
                await Shell.ChooseModelAsync(args.Plan);
            }
            if (args.Smoke)
            {
                ExitAfter(args.SmokeDuration);
            }
        };
        Closed += async (_, _) => await _host.DisposeAsync();
    }

    public ShellViewModel Shell { get; }
    public AppPaths Paths { get; }
    public ModelLibrary Library { get; }

    private IReadOnlyList<string> SafeModels()
    {
        try
        {
            return Library.Models();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    private UIElement BuildLanding()
    {
        var open = new Button { Content = "Open a GGUF…", Command = Shell.OpenModelFileCommand };
        var load = new Button { Content = "Load now", Command = Shell.LoadNowCommand, Style = (Style)Application.Current.Resources["AccentButtonStyle"] };
        var unload = new Button { Content = "Unload", Command = Shell.UnloadCommand };
        return new StackPanel
        {
            Padding = new Thickness(32, 16, 32, 32),
            Spacing = 12,
            Children =
            {
                new TextBlock { Text = "DirectLLM", Style = (Style)Application.Current.Resources["TitleTextBlockStyle"] },
                new TextBlock
                {
                    Text = "Runs language models on this PC. Everything stays on this computer.",
                    TextWrapping = TextWrapping.Wrap,
                    Foreground = (Microsoft.UI.Xaml.Media.Brush)Application.Current.Resources["TextFillColorSecondaryBrush"],
                },
                new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8, Children = { open, load, unload } },
            },
        };
    }

    /// <summary>The model menu: the models the app knows (the one in use checked), Open a GGUF, Load now, Unload.</summary>
    private void ModelMenu_Opening(object sender, object e)
    {
        Shell.RefreshChoices();
        ModelMenu.Items.Clear();
        foreach (ModelChoice choice in Shell.Choices)
        {
            var item = new ToggleMenuFlyoutItem
            {
                Text = $"{choice.Name}  ·  {choice.Size}",
                IsChecked = choice.InUse,
                IsEnabled = choice.Exists,
                Command = Shell.ChooseModelCommand,
                CommandParameter = choice.Path,
            };
            ToolTipService.SetToolTip(item, choice.Path);
            ModelMenu.Items.Add(item);
        }
        if (Shell.Choices.Count > 0)
        {
            ModelMenu.Items.Add(new MenuFlyoutSeparator());
        }
        ModelMenu.Items.Add(new MenuFlyoutItem { Text = "Open a GGUF…", Command = Shell.OpenModelFileCommand, Icon = new FontIcon { Glyph = "" } });
        ModelMenu.Items.Add(new MenuFlyoutItem { Text = "Load now", Command = Shell.LoadNowCommand, Icon = new FontIcon { Glyph = "" } });
        ModelMenu.Items.Add(new MenuFlyoutItem { Text = "Unload", Command = Shell.UnloadCommand, Icon = new FontIcon { Glyph = "" } });
    }

    private double GetDpiScale()
    {
        uint dpi = GetDpiForWindow(WinRT.Interop.WindowNative.GetWindowHandle(this));
        return dpi == 0 ? 1 : dpi / 96.0;
    }

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    private static extern uint GetDpiForWindow(nint hwnd);

    private void ExitAfter(TimeSpan delay)
    {
        DispatcherQueueTimer timer = DispatcherQueue.CreateTimer();
        timer.Interval = delay;
        timer.IsRepeating = false;
        timer.Tick += (_, _) =>
        {
            Close();
            Application.Current.Exit();
        };
        timer.Start();
    }
}
