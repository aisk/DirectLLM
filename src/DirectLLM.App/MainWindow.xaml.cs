using DirectLLM.App.Platform;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.App.Views;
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
        _host = new EngineHost(new EngineHostOptions { Log = App.Log });
        var dialogs = new Dialogs(this);
        var ui = new UiDispatcher(DispatcherQueue.GetForCurrentThread());
        Shell = new ShellViewModel(_host, ui, dialogs,
            new SettingsStore(Paths.SettingsFile));
        InitializeComponent();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);
        AppWindow.TitleBar.PreferredHeightOption = TitleBarHeightOption.Tall;
        (int w, int h) = args.Size ?? (1100, 760);
        double scale = GetDpiScale();
        AppWindow.Resize(new Windows.Graphics.SizeInt32((int)(w * scale), (int)(h * scale)));
        Landing = new LandingViewModel(new ModelService(Library, () => Shell.Settings.HuggingFaceEndpoint), Shell, ui);
        _landingView = new LandingView(Landing);
        Pane.Content = _landingView;
        Root.Loaded += async (_, _) =>
        {
            await Shell.StartAsync(args.Use);
            _ = Landing.RefreshAsync();
            if (args.Load)
            {
                await Shell.LoadNowCommand.ExecuteAsync(null);
            }
            if (args.Plan is not null)
            {
                await Shell.ChooseModelAsync(args.Plan);
            }
            if (args.Send is not null)
            {
                ChatViewModel chat = NewChat();
                chat.Input = args.Send;
                await chat.SendCommand.ExecuteAsync(null);
            }
            if (args.Smoke)
            {
                ExitAfter(args.SmokeDuration);
            }
        };
        Closed += async (_, _) =>
        {
            await _host.DisposeAsync();
        };
    }

    public ShellViewModel Shell { get; }
    public LandingViewModel Landing { get; }
    public AppPaths Paths { get; }
    public ModelLibrary Library { get; }

    private readonly LandingView _landingView;

    /// <summary>The conversation shown, or null on the models screen.</summary>
    private ChatViewModel? _chat;

    private ChatViewModel NewChat()
    {
        DateTimeOffset now = DateTimeOffset.Now;
        var chat = new ChatViewModel(new Conversation { Created = now, Updated = now }, _host, Shell);
        ShowChat(chat);
        return chat;
    }

    private void ShowChat(ChatViewModel chat)
    {
        _chat = chat;
        Pane.Content = new ChatView(chat);
    }

    private void ShowModels()
    {
        _chat = null;
        Pane.Content = _landingView;
    }

    private void NewChat_Click(object sender, RoutedEventArgs e) => NewChat();

    private void Models_Click(object sender, RoutedEventArgs e) => ShowModels();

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

    // Held in a field: a DispatcherQueueTimer that only a local refers to can be collected before it ticks.
    private DispatcherQueueTimer? _exitTimer;

    private void ExitAfter(TimeSpan delay)
    {
        _exitTimer = DispatcherQueue.CreateTimer();
        _exitTimer.Interval = delay;
        _exitTimer.IsRepeating = false;
        _exitTimer.Tick += (_, _) =>
        {
            Close();
            Application.Current.Exit();
        };
        _exitTimer.Start();
    }
}
