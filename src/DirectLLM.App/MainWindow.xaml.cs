using DirectLLM.App.Localization;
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
    private ServerView? _serverView;
    private AgentsView? _agentsView;
    private readonly DispatcherQueueTimer _statusTimer;

    public MainWindow(AppServices app)
    {
        _app = app;
        Shell = app.Shell;
        Sessions = app.Sessions;
        Landing = app.Landing;
        Status = app.Shell.Status;
        Dashboard = app.Dashboard;
        Shell.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName == nameof(ShellViewModel.Page))
            {
                ShowPage();
            }
        };
        Sessions.PropertyChanged += (_, e) =>
        {
            if (e.PropertyName == nameof(SessionsViewModel.Current))
            {
                // Opening a conversation (Use on the Models page, --send) goes to the Chat page.
                if (Sessions.Current is not null && Shell.Page != AppPage.Chat)
                {
                    Shell.Page = AppPage.Chat;
                }
                else if (Shell.Page == AppPage.Chat)
                {
                    ShowPage();
                }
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
        // The exe embeds the icon too (ApplicationIcon); this sets it on the window for the taskbar and Alt+Tab.
        AppWindow.SetIcon(Path.Combine(AppContext.BaseDirectory, "Assets", "DirectLLM.ico"));
        double scale = GetDpiScale();
        SetMinimumSize(scale);
        ShowTitleIcon(scale);
        (int w, int h) = app.Arguments.Size ?? (1100, 760);
        AppWindow.Resize(new Windows.Graphics.SizeInt32((int)(w * scale), (int)(h * scale)));
        Controls.MarkdownView.OpenLink = async uri =>
        {
            if (await app.Dialogs.ConfirmAsync(Loc.Get("Main_OpenLinkTitle"), uri.ToString(), Loc.Get("Main_OpenLinkButton")))
            {
                await Windows.System.Launcher.LaunchUriAsync(uri);
            }
        };
        _landingView = new LandingView(Landing);
        ShowPage();

        // The status bar's memory figures: once a second while the window is visible (none in the tray).
        _statusTimer = DispatcherQueue.CreateTimer();
        _statusTimer.Interval = TimeSpan.FromSeconds(1);
        _statusTimer.Tick += (_, _) =>
        {
            Shell.Refresh();
            Status.TickAsync().Forget("the status bar");
            Dashboard.Tick();
            Sessions.Current?.RefreshAgentNotice();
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
            Root.XamlRoot.Changed += (_, _) =>
            {
                SetMinimumSize(Root.XamlRoot.RasterizationScale);
                ShowTitleIcon(Root.XamlRoot.RasterizationScale);
            };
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

    private int _titleIconSize;

    /// <summary>The title bar's 16-pixel icon from the pixel-fitted drawing for the scale (16, 20 or 24 px at 100%,
    /// 125% and 150%, their doubles above), not a scaled one, which would be soft.</summary>
    private void ShowTitleIcon(double scale)
    {
        int[] sizes = [16, 20, 24, 32, 40, 48];
        int size = sizes.FirstOrDefault(s => s >= Math.Round(16 * scale), sizes[^1]);
        if (size != _titleIconSize)
        {
            _titleIconSize = size;
            TitleIcon.Source = new Microsoft.UI.Xaml.Media.Imaging.BitmapImage(new Uri($"ms-appx:///Assets/Square44x44Logo.targetsize-{size}.png"));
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
    public ServerDashboardViewModel Dashboard { get; }

    public Microsoft.UI.Xaml.Media.Brush DotBrush(ServerDot dot) => ServerView.DotBrushOf(dot);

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

    /// <summary>Shows <see cref="ShellViewModel.Page"/>: the side pane marks it, the conversations show on the Chat
    /// page only, and the model menu on the Server and Chat pages.</summary>
    private void ShowPage()
    {
        AppPage page = Shell.Page;
        foreach ((Button nav, AppPage p) in new[]
                 {
                     (ServerNav, AppPage.Server), (AgentsNav, AppPage.Agents), (ChatNav, AppPage.Chat), (ModelsNav, AppPage.Models),
                     (SettingsNav, AppPage.Settings),
                 })
        {
            nav.Background = p == page
                ? (Microsoft.UI.Xaml.Media.Brush)Application.Current.Resources["SubtleFillColorSecondaryBrush"]
                : new Microsoft.UI.Xaml.Media.SolidColorBrush(Microsoft.UI.Colors.Transparent);
        }
        ChatPane.Visibility = page == AppPage.Chat ? Visibility.Visible : Visibility.Collapsed;
        bool modelMenu = page is AppPage.Server or AppPage.Chat;
        ModelButton.Visibility = ModelState.Visibility = modelMenu ? Visibility.Visible : Visibility.Collapsed;
        PageTitle.Text = page switch
        {
            AppPage.Server => Loc.Get("Main_PageServer"),
            AppPage.Agents => Loc.Get("Main_PageAgents"),
            AppPage.Chat => Loc.Get("Main_PageChat"),
            AppPage.Models => Loc.Get("Main_PageModels"),
            _ => Loc.Get("Main_PageSettings"),
        };
        // The Models and Settings pages have titles of their own.
        Header.Visibility = page is AppPage.Models or AppPage.Settings ? Visibility.Collapsed : Visibility.Visible;
        switch (page)
        {
            case AppPage.Server:
                Pane.Content = _serverView ??= new ServerView(Dashboard);
                Dashboard.Tick();
                break;
            case AppPage.Agents:
                Pane.Content = _agentsView ??= new AgentsView(_app.Agents);
                _app.Agents.EnsureDetectedAsync().Forget("detecting agents");
                _app.Agents.RefreshCards();
                break;
            case AppPage.Chat:
                // The Chat page with no conversation open starts a new one.
                ChatViewModel chat = Sessions.Current ?? Sessions.NewChat();
                if (Pane.Content is not ChatView view || view.Chat != chat)
                {
                    Pane.Content = new ChatView(chat);
                }
                chat.RefreshAgentNotice();
                SessionList.SelectedItem = Sessions.CurrentItem;
                break;
            case AppPage.Models:
                Pane.Content = _landingView;
                break;
            case AppPage.Settings:
                _app.Settings.Reset();
                Pane.Content = _settingsView ??= new SettingsView(_app.Settings);
                break;
        }
    }

    /// <summary>Shows the settings page (scrolled to About).</summary>
    public void ShowSettings(bool about = false)
    {
        Shell.Page = AppPage.Settings;
        if (about)
        {
            _settingsView?.ScrollToAbout();
        }
    }

    /// <summary>Shows the models screen.</summary>
    public void ShowModels() => Shell.Page = AppPage.Models;

    private void Nav_Click(object sender, RoutedEventArgs e) => Shell.Page = Enum.Parse<AppPage>((string)((Button)sender).Tag);

    private void NewChat_Click(object sender, RoutedEventArgs e)
    {
        Sessions.NewChat();
        ShowPage();
    }

    private void SessionList_ItemClick(object sender, ItemClickEventArgs e)
    {
        Sessions.Open((SessionItemViewModel)e.ClickedItem);
        ShowPage();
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
        ModelMenu.Items.Add(new MenuFlyoutItem { Text = Loc.Get("Main_MenuOpenGguf"), Command = Shell.OpenModelFileCommand, Icon = new FontIcon { Glyph = "" } });
        ModelMenu.Items.Add(new MenuFlyoutItem { Text = Loc.Get("Main_MenuLoadNow"), Command = Shell.LoadNowCommand, Icon = new FontIcon { Glyph = "" } });
        ModelMenu.Items.Add(new MenuFlyoutItem { Text = Loc.Get("Main_MenuUnload"), Command = Shell.UnloadCommand, Icon = new FontIcon { Glyph = "" } });
    }

    private double GetDpiScale()
    {
        uint dpi = GetDpiForWindow(WinRT.Interop.WindowNative.GetWindowHandle(this));
        return dpi == 0 ? 1 : dpi / 96.0;
    }

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    private static extern uint GetDpiForWindow(nint hwnd);
}
