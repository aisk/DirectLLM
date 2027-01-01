using DirectLLM.App.Agents;
using DirectLLM.App.Agents.Config;
using DirectLLM.App.Platform;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Models;
using DirectLLM.Server;
using Microsoft.UI.Dispatching;

namespace DirectLLM.App;

/// <summary>The app's objects, built once per process (docs/design-app.md, "View models": no DI container): the engine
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
        Secrets = new DpapiSecrets();
        Startup = StartupRegistration.Create();
        // The model folders live in the file dllm shares; a separate data folder (tests, screenshots) keeps its own.
        string foldersFile = args.DataDir is null ? ModelLocations.DefaultConfigFile : Path.Combine(Paths.DataDir, "models.json");
        Shell = new ShellViewModel(Host, Ui, Dialogs, new SettingsStore(Paths.SettingsFile, foldersFile));
        // The request log watches the server's requests (docs/design-app.md, "Server page").
        Server = new HostedServer(Host, Shell.Requests);
        Models = new ModelService(() => Locations, () => Shell.Settings.HuggingFaceEndpoint,
            () => Shell.Settings.HuggingFaceToken is { } t ? Secrets.Unprotect(t) : null, Paths.CatalogOverride, () => Shell.Settings.Load.KvFirst ?? true,
            () => LoadSettings.ParseKvType(Shell.Settings.Load.KvType));
        Shell.Names.Match = Models.EntryOf;
        Shell.RefreshChoices();
        Sessions = new SessionsViewModel(new ConversationStore(Paths.ConversationsDir), Host, Shell, Dialogs, models: Models);
        Sessions.Load();
        ServerView = new ServerViewModel(Server, Shell, Secrets, ClipboardService.Instance, Ui);
        Landing = new LandingViewModel(Models, Shell, Ui, Dialogs, calibrateFirst: !args.Smoke);
        Dashboard = new ServerDashboardViewModel(ServerView, Dialogs, ClipboardService.Instance, Ui, Landing);
        Dashboard.NavigateRequested += page => Shell.Page = page;
        var detector = new AgentDetector(AgentEnvironment.Instance);
        Agents = new AgentsViewModel((agent, ct) =>
            {
                if (args.DemoAgents && DemoDetections.TryGetValue(agent.Id, out AgentDetection? demo))
                {
                    return Task.FromResult(demo);
                }
                return args.DemoAgents ? Task.FromResult(AgentDetection.None) : detector.DetectAsync(agent, ct);
            },
            AgentEnvironment.Instance, new TerminalLauncher(), new AppliedConfigStore(Path.Combine(Paths.DataDir, "agents"), SystemClock.Instance), Dashboard, Dialogs,
            ClipboardService.Instance, Ui, Path.Combine(Paths.DataDir, "agents"))
        {
            Packaged = StartupRegistration.IsPackaged,
            ForgetDetections = detector.Forget,
        };
        Agents.NavigateRequested += page => Shell.Page = page;
        Dashboard.EndpointChanged = Agents.OfferUpdateAllAsync;
        Settings = new SettingsViewModel(Shell, ServerView, Secrets, Dialogs, Startup, new PrefixDiskFolders(() => Host.Current?.Engine)) { RemoveAgentConfigs = Agents.RevertAllAsync };
        Settings.FoldersChanged += () => Landing.RefreshAsync().Forget("surveying the models");
        Landing.FoldersChanged += Settings.Reset;
        Tray = new TrayViewModel(Shell, ServerView, Startup) { Agents = Agents };
        // Unloads an idle model (Settings > Startup; off by default), in the tray too.
        IdleUnloader idle = new(Host, () => Shell.Settings.IdleUnloadMinutes, SystemClock.Instance);
        _idleTimer = new Timer(_ => Ui.Post(() => idle.Check()), null, TimeSpan.FromMinutes(1), TimeSpan.FromMinutes(1));
    }

    public AppArguments Arguments { get; }
    public AppPaths Paths { get; }
    public UiDispatcher Ui { get; }
    public Dialogs Dialogs { get; }
    internal EngineHost Host { get; }
    internal HostedServer Server { get; }
    public ISecrets Secrets { get; }
    public IStartupRegistration Startup { get; }
    public ShellViewModel Shell { get; }
    public SessionsViewModel Sessions { get; }
    public ServerViewModel ServerView { get; }
    public ModelService Models { get; }
    public LandingViewModel Landing { get; }
    public SettingsViewModel Settings { get; }
    public TrayViewModel Tray { get; }
    public ServerDashboardViewModel Dashboard { get; }
    public AgentsViewModel Agents { get; }

    private readonly Timer _idleTimer;

    /// <summary>What <c>--demo-agents</c> shows (screenshots): a few agents found, the rest not, nothing run.</summary>
    private static readonly Dictionary<string, AgentDetection> DemoDetections = new()
    {
        ["claude-code"] = new(true, null, "2.1.346", "demo"),
        ["codex"] = new(true, null, "0.174.0", "demo"),
        ["opencode"] = new(true, null, "2.4.3", "demo"),
        ["crush"] = new(true, null, "0.105.0", "demo"),
        ["codex-desktop"] = new(true, null, "26.1218.6710", "demo"),
        ["claude-code-vscode"] = new(true, null, "2.1.346", "VS Code extension"),
    };

    /// <summary>A download is running (closing the window then hides it to the tray).</summary>
    public bool Downloading => Landing.Downloads.Any(d => d.State == DownloadState.Downloading);

    /// <summary>The model folders (<see cref="ModelLocations"/>): the download folder (<c>--models-dir</c>, else the
    /// settings', else the default), the model folders of the settings and <see cref="ModelLocations.PathVariable"/>'s.</summary>
    public ModelLocations Locations => Shell.Settings.Locations(Arguments.ModelsDir, environment: true);

    private bool _disposed;

    public async ValueTask DisposeAsync()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        await _idleTimer.DisposeAsync();
        await Server.DisposeAsync();
        // Not on the UI thread: an idle host releases its model on the calling thread, which may save conversations for a minute.
        await Task.Run(async () => await Host.DisposeAsync());
    }
}
