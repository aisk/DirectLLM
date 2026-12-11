using DirectLLM.App.Services;
using DirectLLM.App.ViewModels;
using DirectLLM.App.Views;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace DirectLLM.App;

public sealed partial class MainWindow : Window
{
    private readonly AppServices _app;
    private readonly LandingView _landingView;
    private SettingsView? _settingsView;
    private readonly DispatcherQueueTimer _statusTimer;

    public MainWindow(AppServices app)
    {
        _app = app;
        Shell = app.Shell;
        Sessions = app.Sessions;
        Landing = app.Landing;
        Status = app.Shell.Status;
        Sessions.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName == nameof(SessionsViewModel.Current))
            {
                ShowCurrent();
            }
            else if (e.PropertyName == nameof(SessionsViewModel.CurrentItem))
            {
                SessionList.SelectedItem = Sessions.CurrentItem;
            }
        };
        InitializeComponent();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);
        AppWindow.TitleBar.PreferredHeightOption = TitleBarHeightOption.Tall;
        double scale = GetDpiScale();
        SetMinimumSize(scale);
        (int w, int h) = app.Arguments.Size ?? (1100, 760);
        AppWindow.Resize(new Windows.Graphics.SizeInt32((int)(w * scale), (int)(h * scale)));
        Controls.MarkdownView.OpenLink = async uri =>
        {
            if (await app.Dialogs.ConfirmAsync("Open this link?", uri.ToString(), "Open"))
            {
                await Windows.System.Launcher.LaunchUriAsync(uri);
            }
        };
        _landingView = new LandingView(Landing);
        Pane.Content = _landingView;

        // The status bar's memory figures: once a second while the window is visible (none in the tray).
        _statusTimer = DispatcherQueue.CreateTimer();
        _statusTimer.Interval = TimeSpan.FromSeconds(1);
        _statusTimer.Tick += (_, _) =>
        {
            Shell.Refresh();
            Status.TickAsync().Forget("the status bar");
        };
        AppWindow.Changed += (_, e) =>
        {
            if (e.DidVisibilityChange)
            {
                UpdateTimer();
            }
        };
        Activated += (_, e) =>
        {
            IsForeground = e.WindowActivationState != WindowActivationState.Deactivated;
            UpdateTimer();
        };
        // Hiding the window for Quit queues a deactivation and a visibility change that may be dispatched after
        // Close: their handlers must not touch the closed window's AppWindow.
        Closed += (_, _) =>
        {
            _closed = true;
            _statusTimer.Stop();
        };
        Root.Loaded += (_, _) =>
        {
            // The minimum is in physical pixels: follow the window to a monitor of another scale.
            Root.XamlRoot.Changed += (_, _) => SetMinimumSize(Root.XamlRoot.RasterizationScale);
            _loaded.TrySetResult();
        };
    }

    /// <summary>The smallest window the layout is made for, in device-independent pixels: the side pane, a
    /// conversation with its input row and the status bar all fit without clipping.</summary>
    private const int MinimumWidth = 800, MinimumHeight = 560;

    private double _minimumScale;

    private void SetMinimumSize(double scale)
    {
        if (!_closed && scale != _minimumScale && AppWindow.Presenter is OverlappedPresenter presenter)
        {
            _minimumScale = scale;
            presenter.PreferredMinimumWidth = (int)Math.Ceiling(MinimumWidth * scale);
            presenter.PreferredMinimumHeight = (int)Math.Ceiling(MinimumHeight * scale);
        }
    }

    private readonly TaskCompletionSource _loaded = new();

    /// <summary>Completes when the window's content is loaded (dialogs need its XamlRoot).</summary>
    public Task WhenLoaded => _loaded.Task;

    public ShellViewModel Shell { get; }
    public LandingViewModel Landing { get; }

    /// <summary>The window is the active one (or was just shown and not yet deactivated): notifications are not
    /// needed then.</summary>
    public bool IsForeground { get; set; }
    public SessionsViewModel Sessions { get; }
    public StatusViewModel Status { get; }

    private bool _closed;

    private void UpdateTimer()
    {
        if (_closed)
        {
            return;
        }
        if (AppWindow.IsVisible)
        {
            if (!_statusTimer.IsRunning)
            {
                _statusTimer.Start();
                Status.TickAsync().Forget("the status bar");
            }
        }
        else
        {
            _statusTimer.Stop();
        }
    }

    /// <summary>Shows the current conversation, or the models screen.</summary>
    public void ShowCurrent()
    {
        Pane.Content = Sessions.Current is { } chat ? new ChatView(chat) : _landingView;
        SessionList.SelectedItem = Sessions.CurrentItem;
    }

    /// <summary>Shows the settings page.</summary>
    public void ShowSettings(bool about = false)
    {
        _app.Settings.Reset();
        Pane.Content = _settingsView ??= new SettingsView(_app.Settings);
        SessionList.SelectedItem = null;
        if (about)
        {
            _settingsView.ScrollToAbout();
        }
    }

    /// <summary>Shows the models screen (the landing screen).</summary>
    public void ShowModels()
    {
        Sessions.ShowModels();
        ShowCurrent();
    }

    private void NewChat_Click(object sender, RoutedEventArgs e) => Sessions.NewChat();

    private void Models_Click(object sender, RoutedEventArgs e) => ShowModels();

    private void Settings_Click(object sender, RoutedEventArgs e) => ShowSettings();

    private void SessionList_ItemClick(object sender, ItemClickEventArgs e)
    {
        Sessions.Open((SessionItemViewModel)e.ClickedItem);
        ShowCurrent();
    }

    private void Notice_Closed(InfoBar sender, InfoBarClosedEventArgs args) => Status.DismissNotice();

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
        ModelMenu.Items.Add(new MenuFlyoutItem { Text = "Open a GGUF…", Command = Shell.OpenModelFileCommand, Icon = new FontIcon { Glyph = "" } });
        ModelMenu.Items.Add(new MenuFlyoutItem { Text = "Load now", Command = Shell.LoadNowCommand, Icon = new FontIcon { Glyph = "" } });
        ModelMenu.Items.Add(new MenuFlyoutItem { Text = "Unload", Command = Shell.UnloadCommand, Icon = new FontIcon { Glyph = "" } });
    }

    private double GetDpiScale()
    {
        uint dpi = GetDpiForWindow(WinRT.Interop.WindowNative.GetWindowHandle(this));
        return dpi == 0 ? 1 : dpi / 96.0;
    }

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    private static extern uint GetDpiForWindow(nint hwnd);
}
