using DirectLLM.App.Platform;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Models;
using DirectLLM.Server;
using Microsoft.UI.Dispatching;

namespace DirectLLM.App;

/// <summary>The app's objects, built once per process (docs/research/gui-design.md 7.4: no DI container): the engine
/// host, the server, the stores and the view models. The main window and the tray icon are two views of them; the
/// window may not exist (a tray-only start) or be created later.</summary>
public sealed class AppServices : IAsyncDisposable
{
    public AppServices(AppArguments args, DispatcherQueue queue, Func<Microsoft.UI.Xaml.Window> window)
    {
        Arguments = args;
        Paths = new AppPaths(args.DataDir ?? AppPaths.DefaultDataDir);
        Ui = new UiDispatcher(queue);
        Dialogs = new Dialogs(window);
        Host = new EngineHost(new EngineHostOptions { Log = App.Log });
        Server = new HostedServer(Host);
        Secrets = new DpapiSecrets();
        Startup = StartupRegistration.Create();
        Shell = new ShellViewModel(Host, Ui, Dialogs, new SettingsStore(Paths.SettingsFile));
        Models = new ModelService(() => Library, () => Shell.Settings.HuggingFaceEndpoint,
            () => Shell.Settings.ScanFolders(Library.Root),
            () => Shell.Settings.HuggingFaceToken is { } t ? Secrets.Unprotect(t) : null);
        Sessions = new SessionsViewModel(new ConversationStore(Paths.ConversationsDir), Host, Shell, Dialogs, models: Models);
        Sessions.Load();
        ServerView = new ServerViewModel(Server, Shell, Secrets, ClipboardService.Instance, Ui);
        Landing = new LandingViewModel(Models, Shell, Ui, Dialogs, calibrateFirst: !args.Smoke);
        Settings = new SettingsViewModel(Shell, ServerView, Secrets, Dialogs, Startup);
        Settings.FoldersChanged += () => Landing.RefreshAsync().Forget("surveying the models");
        Landing.FoldersChanged += Settings.Reset;
        Tray = new TrayViewModel(Shell, ServerView, Startup);
    }

    public AppArguments Arguments { get; }
    public AppPaths Paths { get; }
    public UiDispatcher Ui { get; }
    public Dialogs Dialogs { get; }
    public EngineHost Host { get; }
    public HostedServer Server { get; }
    public ISecrets Secrets { get; }
    public IStartupRegistration Startup { get; }
    public ShellViewModel Shell { get; }
    public SessionsViewModel Sessions { get; }
    public ServerViewModel ServerView { get; }
    public ModelService Models { get; }
    public LandingViewModel Landing { get; }
    public SettingsViewModel Settings { get; }
    public TrayViewModel Tray { get; }

    /// <summary>A download is running (closing the window then hides it to the tray).</summary>
    public bool Downloading => Landing.Downloads.Any(d => d.State == DownloadState.Downloading);

    /// <summary>The download folder: <c>--models-dir</c>, else the settings', else the default.</summary>
    public ModelLibrary Library => _library is { } l && l.Root == LibraryRoot ? l : _library = new ModelLibrary(LibraryRoot);

    private ModelLibrary? _library;

    private string LibraryRoot => Path.GetFullPath(Arguments.ModelsDir ?? Shell.Settings.ModelsFolder ?? ModelLibrary.DefaultRoot);

    private bool _disposed;

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        await Server.DisposeAsync();
        await Host.DisposeAsync();
    }
}
