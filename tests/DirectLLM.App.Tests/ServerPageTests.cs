using System.Net;
using DirectLLM.App.Agents;
using DirectLLM.App.Agents.Config;
using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;
using DirectLLM.Runtime;

namespace DirectLLM.App.Tests;

/// <summary>The page model, the request log, the Server page, the Agents page, the tray's agent entries and the idle
/// unload (docs/design-app.md, "Main window" and "Tray and server"), over fakes: no server, no engine, no
/// agent.</summary>
public class ServerPageTests
{
    private static readonly DateTimeOffset T0 = new(2026, 12, 13, 14, 0, 0, TimeSpan.Zero);

    private sealed class Setup : IDisposable
    {
        public TempDir Dir { get; } = new();
        public FakeEngineHost Host { get; } = new();
        public FakeDialogs Dialogs { get; } = new();
        public FakeServer Server { get; } = new();
        public FakeClipboard Clipboard { get; } = new();
        public ManualClock Clock { get; } = new(T0);
        public ShellViewModel Shell { get; }
        public ServerViewModel ServerView { get; }
        public ServerDashboardViewModel Dashboard { get; }

        public Setup()
        {
            Shell = new ShellViewModel(Host, ImmediateDispatcher.Instance, Dialogs, new SettingsStore(Path.Combine(Dir.Path, "settings.json")), Clock);
            ServerView = new ServerViewModel(Server, Shell, new FakeSecrets(), Clipboard, ImmediateDispatcher.Instance)
            {
                LocalAddresses = () => [IPAddress.Parse("192.168.1.20"), IPAddress.Parse("fd00::20")],
            };
            Dashboard = new ServerDashboardViewModel(ServerView, Dialogs, Clipboard, ImmediateDispatcher.Instance) { PortIsFree = p => p != 3557 };
        }

        public IRequestObserver Observer => Shell.Requests;

        public void Dispose() => Dir.Dispose();
    }

    // ---- Pages ----

    [Fact]
    public void TheWindowOpensOnTheServerPageAndNavigates()
    {
        using var s = new Setup();
        Assert.Equal(AppPage.Server, s.Shell.Page);
        s.Shell.NavigateCommand.Execute(AppPage.Agents);
        Assert.Equal(AppPage.Agents, s.Shell.Page);
    }

    [Theory]
    [InlineData(new[] { "--page", "agents" }, AppPage.Agents)]
    [InlineData(new[] { "--page", "Chat" }, AppPage.Chat)]
    [InlineData(new[] { "--settings" }, AppPage.Settings)]
    [InlineData(new[] { "--about" }, AppPage.Settings)]
    [InlineData(new[] { "--catalog" }, AppPage.Models)]
    [InlineData(new[] { "--add-model", "Qwen/Qwen3-0.6B-GGUF" }, AppPage.Models)]
    [InlineData(new[] { "--send", "hi" }, AppPage.Chat)]
    public void PageArguments(string[] args, AppPage page) => Assert.Equal(page, AppArguments.Parse(args).Page);

    [Fact]
    public void ABadPageIsRefused()
    {
        Assert.Throws<ArgumentException>(() => AppArguments.Parse(["--page", "nowhere"]));
        Assert.Throws<ArgumentException>(() => AppArguments.Parse(["--page", "1"]));
        Assert.Null(AppArguments.Parse([]).Page);
        Assert.True(AppArguments.Parse(["--demo-agents", "--demo-requests"]) is { DemoAgents: true, DemoRequests: true });
        // A demo starts the server and loads the model, except in the smoke run.
        Assert.True(AppArguments.Parse(["--demo-requests"]).Demo);
        Assert.True(AppArguments.Parse(["--demo-agents"]).Demo);
        Assert.False(AppArguments.Parse(["--smoke", "--demo-agents"]).Demo);
        Assert.False(AppArguments.Parse([]).Demo);
    }

    // ---- The request log ----

    private static void Request(IRequestObserver o, long id, string agent, int status = 200, string? code = null, int prompt = 1000, int output = 50)
    {
        o.Started(new RequestStart(id, T0, "POST", "/v1/messages", agent));
        o.Progress(id, RequestPhase.Decode, prompt, 0, 10);
        o.Finished(new RequestRecord
        {
            Id = id, Status = status, ErrorCode = code, ErrorMessage = code, FinishReason = code is null ? "stop" : null, Duration = TimeSpan.FromSeconds(2),
            Stats = code is null ? new GenerationStats { PromptTokens = prompt, ReusedTokens = prompt / 2, GeneratedTokens = output, DecodeEvals = output, DecodeSeconds = 1, PrefillSeconds = 1 } : null,
        });
    }

    [Fact]
    public void TheLogKeepsTheLast200AndCountsSinceStart()
    {
        var clock = new ManualClock(T0);
        var log = new RequestLog(clock);
        for (int i = 0; i < 205; i++)
        {
            Request(log, i, "claude-cli/2.1.346", status: i % 50 == 0 ? 400 : 200, code: i % 50 == 0 ? "context_length_exceeded" : null);
        }
        Assert.Equal(RequestLog.Capacity, log.Rows.Count);
        Assert.Equal(204, log.Rows[0].Id); // newest first
        Assert.Equal(205, log.TotalRequests);
        Assert.Equal(5, log.TotalErrors);
        Assert.Equal(200 * 50 + 5 * 10, log.TotalOutputTokens); // the failed ones count what they wrote
        Assert.Equal("Claude Code", log.Rows[0].Client);
        Assert.Equal(500, log.Rows[0].CachedTokens);
        Assert.Equal(50, log.LastDecodeTokensPerSecond);
        log.ResetTotals();
        Assert.Equal(0, log.TotalRequests);
        Assert.Equal(RequestLog.Capacity, log.Rows.Count);
        log.Clear();
        Assert.Empty(log.Rows);
    }

    [Fact]
    public void RunningRequestsShowTheirPhaseAndChangesAreThrottled()
    {
        var clock = new ManualClock(T0);
        var log = new RequestLog(clock);
        int raised = 0;
        log.Changed += () => raised++;
        IRequestObserver o = log;
        o.Started(new RequestStart(1, T0, "POST", "/v1/responses", "codex_cli_rs/0.174.0"));
        Assert.Equal(1, raised);
        Assert.Equal(1, log.WaitingCount);
        int version = log.Version;
        o.Progress(1, RequestPhase.Prefill, 12_000, 0, 0);
        o.Progress(1, RequestPhase.Decode, 12_000, 0, 5);
        Assert.Equal(1, raised); // within 250 ms: held back, but the version moved
        Assert.True(log.Version > version);
        Assert.Equal(RequestPhase.Decode, log.Active!.Phase);
        Assert.Equal(1, log.RunningCount);
        clock.Advance(TimeSpan.FromMilliseconds(300));
        o.Progress(1, RequestPhase.Decode, 12_000, 0, 40);
        Assert.Equal(2, raised);
        o.Finished(new RequestRecord { Id = 1, Status = 200, Duration = TimeSpan.FromSeconds(1) });
        Assert.Equal(3, raised); // a finished request is always raised
        Assert.Null(log.Active);
    }

    [Fact]
    public void ChatTurnsAreLogged()
    {
        var log = new RequestLog(new ManualClock(T0));
        long id = log.ChatStarted();
        Assert.Equal("Chat", log.Active!.Client);
        log.ChatFinished(id, new GenerationStats { PromptTokens = 20, GeneratedTokens = 5 });
        Assert.Equal("chat", log.Rows.Single().Endpoint);
        string tsv = RequestLog.ToTsv(log.Rows);
        Assert.StartsWith("time\tclient", tsv);
        Assert.Contains("\tChat\tchat\t200\t20\t", tsv);
    }

    [Fact]
    public async Task TheChatsOwnTurnIsARowOfTheLog()
    {
        using var s = new Setup();
        await s.Shell.UseAsync(s.Dir.File("m.gguf"));
        var chat = new ChatViewModel(new Conversation(), s.Host, s.Shell, s.Clock);
        chat.Input = "hi";
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Contains(s.Shell.Requests.Rows, r => r.Client == "Chat" && r.Status == 200);
    }

    // ---- The Server page ----

    [Fact]
    public async Task TheServerCardStartsStopsAndAsksWhileRequestsRun()
    {
        using var s = new Setup();
        Assert.Equal("Server is off", s.Dashboard.ServerState);
        Assert.Equal(ServerDot.Off, s.Dashboard.Dot);
        await s.Dashboard.ToggleCommand.ExecuteAsync(null);
        Assert.True(s.Server.IsRunning);
        Assert.Equal("Server is running", s.Dashboard.ServerState);
        Assert.Equal(ServerDot.Listening, s.Dashboard.Dot);
        Assert.Null(s.Server.Host); // 127.0.0.1

        s.Observer.Started(new RequestStart(1, T0, "POST", "/v1/messages", "claude-cli/2.1"));
        s.Observer.Progress(1, RequestPhase.Decode, 100, 0, 1);
        s.Dashboard.Tick();
        Assert.Equal(ServerDot.Serving, s.Dashboard.Dot);
        s.Dialogs.Confirm = false;
        await s.Dashboard.ToggleCommand.ExecuteAsync(null);
        Assert.True(s.Server.IsRunning); // the user kept it
        Assert.Equal("Stop the server?", s.Dialogs.Confirms.Last());
        s.Dialogs.Confirm = true;
        await s.Dashboard.ToggleCommand.ExecuteAsync(null);
        Assert.False(s.Server.IsRunning);
        Assert.False(s.Shell.Settings.ServerOn);
    }

    [Fact]
    public async Task APortInUseOffersAnotherPort()
    {
        using var s = new Setup();
        s.Server.BusyPort = 3556;
        await s.Dashboard.ToggleCommand.ExecuteAsync(null);
        Assert.True(s.Dashboard.HasServerError);
        Assert.Equal(ServerDot.Failed, s.Dashboard.Dot);
        Assert.Equal("Port 3556 is in use.", s.Dashboard.ServerState);
        await s.Dashboard.TryAnotherPortCommand.ExecuteAsync(null);
        Assert.True(s.Server.IsRunning);
        Assert.Equal(3558, s.Server.Port); // 3557 is taken too
        Assert.Equal("3558", s.Dashboard.Port);
        Assert.Equal(3558, s.Shell.Settings.Port);
    }

    [Fact]
    public async Task ThePortBoxAppliesOnEnterAndRestartsARunningServer()
    {
        using var s = new Setup();
        await s.ServerView.StartAsync();
        int changed = 0;
        s.Dashboard.EndpointChanged = () =>
        {
            changed++;
            return Task.CompletedTask;
        };
        s.Dashboard.Port = "80";
        await s.Dashboard.ApplyPortCommand.ExecuteAsync(null);
        Assert.NotNull(s.Dashboard.PortError);
        s.Dashboard.Port = "4000";
        await s.Dashboard.ApplyPortCommand.ExecuteAsync(null);
        Assert.Null(s.Dashboard.PortError);
        Assert.Equal(4000, s.Server.Port);
        Assert.Equal("http://127.0.0.1:4000/v1", s.ServerView.Endpoint);
        Assert.Equal("http://127.0.0.1:4000", s.ServerView.AnthropicEndpoint);
        Assert.Equal(1, changed);
    }

    [Fact]
    public async Task NetworkAccessListensOnEveryInterfaceWithAKey()
    {
        using var s = new Setup();
        await s.ServerView.StartAsync();
        s.Dialogs.Confirm = false;
        await s.Dashboard.SetNetworkAccessAsync(true);
        Assert.False(s.ServerView.NetworkAccess); // refused: nothing changes
        s.Dialogs.Confirm = true;
        await s.Dashboard.SetNetworkAccessAsync(true);
        Assert.True(s.ServerView.NetworkAccess);
        Assert.Equal("::", s.Server.Host);
        Assert.NotNull(s.Server.ApiKey); // a key was generated
        Assert.Equal(["http://192.168.1.20:3556/v1", "http://[fd00::20]:3556/v1"], s.ServerView.NetworkEndpoints);
        Assert.Equal("Listening on every network interface, port 3556", s.ServerView.StatusText);
        await s.ServerView.SetApiKeyAsync(null);
        Assert.NotNull(s.ServerView.ApiKey); // the key stays while network access is on
        Assert.Equal("http://127.0.0.1:3556/v1", s.ServerView.Endpoint); // agents on this PC keep loopback
        await s.Dashboard.SetNetworkAccessAsync(false);
        Assert.Null(s.Server.Host);
        Assert.Empty(s.ServerView.NetworkEndpoints);
    }

    [Fact]
    public async Task LoadAtServerStartLoadsTheModel()
    {
        using var s = new Setup();
        await s.Shell.UseAsync(s.Dir.File("m.gguf"));
        await s.ServerView.StartAsync();
        Assert.Equal(0, s.Host.Loads);
        await s.ServerView.StopAsync();
        s.Shell.Settings.LoadOnServerStart = true;
        await s.ServerView.StartAsync();
        Assert.Equal(1, s.Host.Loads);
    }

    [Fact]
    public async Task TheModelCardAndTheContextWarning()
    {
        using var s = new Setup();
        Assert.True(s.Dashboard.ShowGetModel);
        string model = s.Dir.File("Qwen3-0.6B-Q8_0.gguf");
        await s.Shell.UseAsync(model);
        Assert.False(s.Dashboard.ShowGetModel);
        Assert.Equal("Qwen3-0.6B-Q8_0 · Not loaded", s.Dashboard.ModelLine);
        await s.Host.LoadAsync(); // the fake loads with a 4096 context
        s.Shell.Refresh();
        Assert.Equal(4096, s.Dashboard.Context);
        Assert.True(s.Dashboard.HasContextWarning);
        Assert.Contains("ctx 4096", s.Dashboard.ModelDetail);

        // Reload for agents: the plan dialog with the agent goal; Use saves it and reloads the loaded model.
        Assert.True(s.Dashboard.CanReloadForAgents);
        s.Host.Plan = new PlanSummary
        {
            ModelId = "m", ModelLine = "", InventoryLine = "", HardwareLine = "",
            ContextSize = 65536, EstimatedTokensPerSecond = 100, EstimatedCpuTokensPerSecond = 10, Calibrated = true, PlanText = "",
        };
        s.Dialogs.PlanChoice = PlanChoice.Cancel;
        await s.Dashboard.ReloadForAgentsCommand.ExecuteAsync(null);
        Assert.Null(s.Shell.Settings.Load.Context); // Automatic, as before
        s.Dialogs.PlanChoice = PlanChoice.Use;
        await s.Dashboard.ReloadForAgentsCommand.ExecuteAsync(null);
        Assert.Equal("auto:agents", s.Shell.Settings.Load.Context); // the server is off: Automatic would load for chat
        Assert.Equal(2, s.Host.Loads);
        Assert.Equal(s.Host.Loaded!.ContextSize, s.Dashboard.Context); // the reload's context, not the number asked for
        Assert.Equal(AgentFit.Ok, s.Dashboard.Fit);
        Assert.False(s.Dashboard.HasContextWarning);
    }

    [Fact]
    public void TheLogSaysWhereThePromptsCachedTokensCameFrom()
    {
        var log = new RequestLog(new ManualClock(T0));
        IRequestObserver o = log;
        (int Reused, PrefixSource Source, int Lost)[] cases = [(17_934, PrefixSource.Live, 0), (17_934, PrefixSource.Restored, 0), (17_934, PrefixSource.Disk, 0),
            (0, PrefixSource.None, 17_200)];
        for (int i = 0; i < cases.Length; i++)
        {
            o.Started(new RequestStart(i + 1, T0, "POST", "/v1/messages", "claude-cli/2.1.346"));
            o.Finished(new RequestRecord
            {
                Id = i + 1, Status = 200, FinishReason = "end_turn",
                Stats = new GenerationStats
                {
                    PromptTokens = 18_412, ReusedTokens = cases[i].Reused, PrefixSource = cases[i].Source, LostTokens = cases[i].Lost,
                },
            });
        }
        string[] prompts = log.Rows.Reverse().Select(r => new RequestRowViewModel(r).Prompt).ToArray();
        Assert.Equal(["18.4K prompt (17.9K cached)", "18.4K prompt (17.9K restored from RAM)", "18.4K prompt (17.9K restored from disk)",
            "18.4K prompt (evicted from RAM)"], prompts);
        string[] tsv = RequestLog.ToTsv(log.Rows.Reverse()).Trim().Split(Environment.NewLine);
        Assert.Equal(6, Array.IndexOf(tsv[0].Split('\t'), "prefix"));
        Assert.Equal(["live", "restored", "disk", "evicted"], tsv.Skip(1).Select(l => l.Split('\t')[6]));
    }

    [Fact]
    public void TheLogShowsAConversationHeldInVram()
    {
        var log = new RequestLog(new ManualClock(T0));
        IRequestObserver o = log;
        o.Started(new RequestStart(9, T0, "POST", "/v1/messages", "claude-cli/2.1.346"));
        o.Finished(new RequestRecord
        {
            Id = 9, Status = 200, FinishReason = "end_turn",
            Stats = new GenerationStats { PromptTokens = 200, GeneratedTokens = 8, HeldTokens = 41_200, HeldBytes = 3L << 29 },
        });
        Assert.StartsWith("41.2K tok held in VRAM (1.5 GiB) · 8 tok", new RequestRowViewModel(log.Rows.First()).Detail);
        string[] held = RequestLog.ToTsv(log.Rows.Take(1)).Trim().Split(Environment.NewLine);
        Assert.Equal("41200", held[1].Split('\t')[Array.IndexOf(held[0].Split('\t'), "held")]);
    }

    [Fact]
    public void TheLogRowsCopyAndClear()
    {
        using var s = new Setup();
        s.Shell.Requests.FillDemo();
        s.Dashboard.Tick();
        Assert.Equal(6, s.Dashboard.Rows.Count);
        RequestRowViewModel running = s.Dashboard.Rows[0];
        Assert.True(running.IsRunning);
        Assert.Equal("writing", running.Status);
        RequestRowViewModel failed = s.Dashboard.Rows.First(r => r.Failed);
        Assert.Equal("400", failed.Status);
        Assert.Contains("context_length_exceeded", failed.Detail);
        Assert.True(failed.HasError);
        Assert.Equal("18.4K prompt (17.9K cached)", s.Dashboard.Rows.Last().Prompt);
        Assert.Contains("1 running", s.Dashboard.NowLine);
        Assert.StartsWith("Since start: 5 requests", s.Dashboard.TotalsLine);
        s.Dashboard.CopyLogCommand.Execute(null);
        Assert.Equal(7, s.Clipboard.Text!.Trim().Split('\n').Length);
        s.Dashboard.ClearLogCommand.Execute(null);
        Assert.Single(s.Dashboard.Rows); // the running one stays
    }

    // ---- The Agents page ----

    private static PlanSummary PlanWith(int context) => new()
    {
        ModelId = "m", ModelLine = "", InventoryLine = "", HardwareLine = "",
        ContextSize = context, EstimatedTokensPerSecond = 100, EstimatedCpuTokensPerSecond = 10, Calibrated = true, PlanText = "",
    };

    /// <summary>The Agents page over a fake host. With <paramref name="planned"/>, a model is in use and its plan
    /// gives that context; without, no model is in use.</summary>
    private sealed class AgentsSetup : IDisposable
    {
        public Setup S { get; } = new();
        public FakeAgentEnvironment Env { get; } = new();
        public FakeLauncher Launcher { get; } = new();
        public Dictionary<string, AgentDetection> Found { get; } = [];
        public AgentsViewModel Agents { get; }

        public AgentsSetup(int? planned = 65_536)
        {
            if (planned is { } context)
            {
                S.Host.Plan = PlanWith(context);
                S.Shell.UseAsync(S.Dir.File("Qwen3-8B-Q4_K_M.gguf")).GetAwaiter().GetResult();
            }
            Agents = new AgentsViewModel((a, _) => Task.FromResult(Found.GetValueOrDefault(a.Id, AgentDetection.None)), Env, Launcher,
                new AppliedConfigStore(Path.Combine(S.Dir.Path, "agents"), S.Clock), S.Dashboard, S.Dialogs, S.Clipboard,
                ImmediateDispatcher.Instance, Path.Combine(S.Dir.Path, "agents")) { Clock = S.Clock };
        }

        public async Task<string> FolderAsync(string agent, string exe, string version)
        {
            Found[agent] = new AgentDetection(true, Env.Touch(Path.Combine(Env.Bin, exe)), version, "command");
            await Agents.EnsureDetectedAsync();
            return Directory.CreateDirectory(Path.Combine(S.Dir.Path, "project")).FullName;
        }

        public AgentCardViewModel Card(string id) => Agents.Cards.Single(c => c.Id == id);

        public void Dispose()
        {
            Env.Dispose();
            S.Dispose();
        }
    }

    [Fact]
    public async Task DetectionFillsTheCardsInstalledFirst()
    {
        using var a = new AgentsSetup();
        a.Found["codex"] = new AgentDetection(true, Path.Combine(a.Env.Bin, "codex.exe"), "0.174.0", "command");
        Assert.True(a.Card("codex").IsDetecting);
        await a.Agents.EnsureDetectedAsync();
        Assert.Equal("codex", a.Agents.Cards[0].Id);
        AgentCardViewModel codex = a.Card("codex");
        Assert.Equal("0.174.0 · installed", codex.StatusText);
        Assert.True(codex.CanLaunch);
        Assert.True(codex.CanApply);
        AgentCardViewModel claude = a.Card("claude-code");
        Assert.Equal("not installed", claude.StatusText);
        Assert.False(claude.HasLaunch);
        Assert.True(claude.ShowInstall);
        Assert.True(claude.ShowsSnippet);
        Assert.True(a.Agents.ServerOff);
        Assert.True(a.Agents.HasStripWarning);
    }

    [Fact]
    public async Task LaunchStartsTheServerAsksForAFolderAndRemembersIt()
    {
        using var a = new AgentsSetup();
        string exe = a.Env.Touch(Path.Combine(a.Env.Bin, "claude.exe"));
        a.Found["claude-code"] = new AgentDetection(true, exe, "2.1.346", "command");
        await a.Agents.EnsureDetectedAsync();
        string folder = Directory.CreateDirectory(Path.Combine(a.S.Dir.Path, "project")).FullName;
        a.S.Dialogs.PickedFolder = null;
        await a.Card("claude-code").LaunchCommand.ExecuteAsync(null);
        Assert.Empty(a.Launcher.Launches); // no folder chosen
        a.S.Dialogs.PickedFolder = folder;
        await a.Card("claude-code").LaunchCommand.ExecuteAsync(null);
        (LaunchPlan plan, string where) = Assert.Single(a.Launcher.Launches);
        Assert.Equal(folder, where);
        Assert.True(a.S.Server.IsRunning); // Launch started the server
        Assert.Equal("http://127.0.0.1:3556", plan.Variables["ANTHROPIC_BASE_URL"]);
        Assert.Equal([folder], a.S.Shell.Settings.AgentFolders);
        Assert.Equal("claude-code", a.S.Shell.Settings.LaunchedAgents.Single().Id);

        // The next plain click uses the last folder without asking.
        a.S.Dialogs.PickedFolder = null;
        await a.Card("claude-code").LaunchCommand.ExecuteAsync(null);
        Assert.Equal(2, a.Launcher.Launches.Count);

        // The tray lists it and launches it in that folder.
        var tray = new TrayViewModel(a.S.Shell, a.S.ServerView, new FakeStartup(false)) { Agents = a.Agents };
        TrayItem item = tray.Menu.Single(i => i.Action == TrayAction.LaunchAgent);
        Assert.Equal("Launch Claude Code", item.Text);
        await tray.RunAsync(item);
        Assert.Equal(3, a.Launcher.Launches.Count);
        Assert.Equal(folder, a.Launcher.Launches[2].Folder);
    }

    [Fact]
    public async Task ALaunchThatFailsOffersTheCommandAndAGoneExecutableIsReported()
    {
        using var a = new AgentsSetup();
        string exe = a.Env.Touch(Path.Combine(a.Env.Bin, "codex.exe"));
        a.Found["codex"] = new AgentDetection(true, exe, "0.174.0", "command");
        await a.Agents.EnsureDetectedAsync();
        string folder = Directory.CreateDirectory(Path.Combine(a.S.Dir.Path, "p")).FullName;
        a.Launcher.Fail = new System.ComponentModel.Win32Exception("The system cannot find the file specified");
        await a.Agents.LaunchAsync(a.Card("codex"), folder);
        Assert.StartsWith("codex -m directllm -c ", a.S.Clipboard.Text);
        Assert.Empty(a.S.Shell.Settings.AgentFolders);

        a.Launcher.Fail = null;
        File.Delete(exe);
        a.Found.Remove("codex");
        await a.Agents.LaunchAsync(a.Card("codex"), folder);
        Assert.Equal("Codex is no longer installed.", a.Agents.Error);
        Assert.False(a.Card("codex").IsInstalled);
    }

    [Fact]
    public async Task CrushApplyUpdateAndRevert()
    {
        using var a = new AgentsSetup();
        a.Found["crush"] = new AgentDetection(true, a.Env.Touch(Path.Combine(a.Env.Bin, "crush.exe")), "0.105.0", "command");
        await a.Agents.EnsureDetectedAsync();
        AgentCardViewModel crush = a.Card("crush");
        Assert.True(crush.CanLaunch); // the launch brings its own app-owned configuration
        Assert.Null(crush.LaunchHint);

        a.S.Dialogs.ConfigChoice = ConfigChoice.Cancel;
        await crush.ApplyCommand.ExecuteAsync(null);
        string file = AgentCatalog.CrushFile(a.Env);
        Assert.False(File.Exists(file)); // cancelled: nothing written
        a.S.Dialogs.ConfigChoice = ConfigChoice.Apply;
        await crush.ApplyCommand.ExecuteAsync(null);
        Assert.True(File.Exists(file));
        Assert.Equal(ConfigState.Applied, crush.Config);
        Assert.Equal("0.105.0 · installed · config applied", crush.StatusText);

        // A port change makes it out of date; Update all writes it again.
        await a.S.ServerView.SetPortAsync(4000);
        a.Agents.RefreshCards();
        Assert.Equal(ConfigState.OutOfDate, crush.Config);
        Assert.True(crush.CanUpdate);
        await a.Agents.OfferUpdateAllAsync();
        Assert.Equal(ConfigState.Applied, crush.Config);
        Assert.Contains("127.0.0.1:4000", File.ReadAllText(file));

        await crush.RevertCommand.ExecuteAsync(null);
        Assert.False(File.Exists(file)); // the app created it, so Revert deletes it
        Assert.Equal(ConfigState.None, crush.Config);
    }

    [Fact]
    public async Task RemoveAllRevertsEveryConfiguration()
    {
        using var a = new AgentsSetup();
        a.Found["crush"] = new AgentDetection(true, "crush.exe", "0.105.0", "command");
        a.Found["codex"] = new AgentDetection(true, "codex.exe", "0.174.0", "command");
        await a.Agents.EnsureDetectedAsync();
        await a.Card("crush").ApplyCommand.ExecuteAsync(null);
        await a.Card("codex").ApplyCommand.ExecuteAsync(null);
        Assert.True(File.Exists(AgentCatalog.CodexProfileFile(a.Env)));
        string result = await a.Agents.RevertAllAsync();
        Assert.Equal("Removed: Crush, Codex.", result);
        Assert.False(File.Exists(AgentCatalog.CodexProfileFile(a.Env)));
        Assert.False(File.Exists(AgentCatalog.CrushFile(a.Env)));
    }

    [Fact]
    public async Task SnippetAndDetailsMaskNothingTheyShouldNotShow()
    {
        using var a = new AgentsSetup();
        await a.S.ServerView.SetApiKeyAsync("sk-local-abcdef1234");
        a.Found["claude-code"] = new AgentDetection(true, "claude.exe", "2.1.346", "command");
        await a.Agents.EnsureDetectedAsync();
        await a.Card("claude-code").DetailsCommand.ExecuteAsync(null);
        Assert.DoesNotContain("sk-local", a.S.Dialogs.Texts.Last().Text);
        Assert.Contains("ANTHROPIC_AUTH_TOKEN=••••••••1234", a.S.Dialogs.Texts.Last().Text);
        await a.Card("zed").SnippetCommand.ExecuteAsync(null);
        Assert.Contains("\"api_url\": \"http://127.0.0.1:3556/v1\"", a.S.Dialogs.Texts.Last().Text);
    }

    [Fact]
    public void ThePackagedAppOffersOnlySnippetsForFilesUnderAppData()
    {
        using var a = new AgentsSetup();
        var packaged = new AgentsViewModel((_, _) => Task.FromResult(new AgentDetection(true, "x", "1.0")), a.Env, a.Launcher,
            new AppliedConfigStore(Path.Combine(a.S.Dir.Path, "agents"), a.S.Clock), a.S.Dashboard, a.S.Dialogs, a.S.Clipboard,
            ImmediateDispatcher.Instance, a.S.Dir.Path) { Packaged = true };
        AgentCardViewModel zed = packaged.Cards.Single(c => c.Id == "zed");
        Assert.Null(packaged.PatchFor(zed, packaged.ContextFor(zed)));
        AgentCardViewModel crush = packaged.Cards.Single(c => c.Id == "crush");
        Assert.NotNull(packaged.PatchFor(crush, packaged.ContextFor(crush)));
    }

    // ---- The desktop apps and the page's layout ----

    [Fact]
    public async Task AgentsNotOnThisPcAreFoldedAndTheFolderIsShownBeforeLaunch()
    {
        using var a = new AgentsSetup();
        Assert.True(a.Agents.IsLooking);
        a.Found["codex"] = new AgentDetection(true, a.Env.Touch(Path.Combine(a.Env.Bin, "codex.exe")), "0.174.0", "command");
        a.Found["claude-desktop"] = new AgentDetection(true, "claude", null, "package");
        await a.Agents.EnsureDetectedAsync();
        Assert.False(a.Agents.IsLooking);
        Assert.Equal(["claude-code", "codex"], a.Agents.FoundCards.Select(c => c.Id)); // Claude Code for its desktop app
        Assert.Equal(a.Agents.Cards.Count - 2, a.Agents.OtherCards.Count);
        Assert.False(a.Agents.OthersExpanded);

        AgentCardViewModel codex = a.Card("codex");
        Assert.Null(codex.LaunchFolder);
        Assert.Equal("Choose a folder…", codex.LaunchFolderText);
        string folder = Directory.CreateDirectory(Path.Combine(a.S.Dir.Path, "project")).FullName;
        codex.UseFolderCommand.Execute(folder);
        Assert.Empty(a.Launcher.Launches); // choosing a folder launches nothing
        Assert.Equal(("project", folder), (codex.LaunchFolderText, codex.LaunchFolderTip));
        await codex.LaunchCommand.ExecuteAsync(null);
        Assert.Equal(folder, a.Launcher.Launches.Single().Folder);
    }

    [Fact]
    public async Task RescanForgetsVersionsAndSaysItIsDetecting()
    {
        using var a = new AgentsSetup();
        var gate = new TaskCompletionSource<AgentDetection>();
        int forgotten = 0;
        AgentDetection found = new(true, "codex.exe", "0.174.0", "command");
        Task<AgentDetection> next = Task.FromResult(found);
        var agents = new AgentsViewModel((d, _) => d.Id == "codex" ? next : Task.FromResult(AgentDetection.None), a.Env, a.Launcher,
            new AppliedConfigStore(Path.Combine(a.S.Dir.Path, "agents"), a.S.Clock), a.S.Dashboard, a.S.Dialogs, a.S.Clipboard,
            ImmediateDispatcher.Instance, a.S.Dir.Path) { ForgetDetections = () => forgotten++ };
        await agents.EnsureDetectedAsync();
        AgentCardViewModel codex = agents.Cards.Single(c => c.Id == "codex");
        next = gate.Task;
        Task rescan = agents.RescanCommand.ExecuteAsync(null);
        Assert.Equal(1, forgotten);
        Assert.True(codex.IsDetecting);
        Assert.Equal("detecting…", codex.StatusText);
        Assert.Contains(codex, agents.FoundCards); // the card stays where it is
        gate.SetResult(found with { Version = "0.180.0" });
        await rescan;
        Assert.Equal("0.180.0 · installed", codex.StatusText);
    }

    [Fact]
    public async Task TheChatGptAppIsConnectedAndRestoredApartFromLaunch()
    {
        using var a = new AgentsSetup();
        a.Found["codex"] = new AgentDetection(true, a.Env.Touch(Path.Combine(a.Env.Bin, "codex.exe")), "0.174.0", "command");
        a.Found["codex-desktop"] = new AgentDetection(true, @"shell:AppsFolder\x!App", "26.1218.6710", "package");
        string file = AgentCatalog.CodexConfigFile(a.Env);
        const string own = "model = \"gpt-6.1-sol\"\n";
        a.Env.Touch(file, own);
        await a.Agents.EnsureDetectedAsync();
        AgentCardViewModel codex = a.Card("codex"), app = codex.Desktop!;
        await a.Agents.LaunchAsync(codex, a.S.Dir.Path);
        Assert.Equal(own, File.ReadAllText(file)); // Launch changes no default

        await app.ApplyCommand.ExecuteAsync(null);
        Assert.Contains("Codex in a terminal", a.S.Dialogs.Previews.Last().Warning);
        Assert.Contains("model = \"directllm\"", File.ReadAllText(file));
        Assert.Equal("26.1218.6710 · installed · connected to DirectLLM", app.StatusText);
        Assert.Equal(ConfigState.None, codex.Config); // the profile file is another configuration

        // A port change offers to update it like any other.
        await a.S.ServerView.SetPortAsync(4000);
        await a.Agents.OfferUpdateAllAsync();
        Assert.Contains(":4000/v1", File.ReadAllText(file));

        app.OpenCommand.Execute(null);
        Assert.Equal("codex://threads/new?path=" + Uri.EscapeDataString(a.S.Dir.Path), a.S.Dialogs.OpenedFiles.Last());
        await app.RevertCommand.ExecuteAsync(null);
        Assert.Equal(own, File.ReadAllText(file));
        Assert.Equal(ConfigState.None, app.Config);
    }

    [Theory]
    [InlineData(DialogAnswer.Cancel)]
    [InlineData(DialogAnswer.Secondary)]
    [InlineData(DialogAnswer.Primary)]
    public async Task StoppingTheServerAsksAboutAConnectedDesktopApp(DialogAnswer answer)
    {
        using var a = new AgentsSetup();
        a.S.ServerView.ConfirmStop = a.Agents.ConfirmServerStopAsync;
        a.Found["codex-desktop"] = new AgentDetection(true, "x", "26.1", "package");
        string file = AgentCatalog.CodexConfigFile(a.Env);
        a.Env.Touch(file, "model = \"mine\"\n");
        await a.Agents.EnsureDetectedAsync();
        await a.S.ServerView.StartAsync();
        await a.S.Dashboard.ToggleCommand.ExecuteAsync(null);
        Assert.False(a.S.Server.IsRunning); // nothing connected: nothing asked
        Assert.Empty(a.S.Dialogs.Confirms);

        await a.S.ServerView.StartAsync();
        await a.Card("codex").Desktop!.ApplyCommand.ExecuteAsync(null);
        a.S.Dialogs.Answer = answer;
        var tray = new TrayViewModel(a.S.Shell, a.S.ServerView, new FakeStartup(false)) { Agents = a.Agents };
        await tray.RunAsync(tray.Menu.Single(i => i.Action == TrayAction.StopServer));
        Assert.Single(a.S.Dialogs.Confirms);
        Assert.Equal(answer == DialogAnswer.Cancel, a.S.Server.IsRunning);
        Assert.Equal(answer == DialogAnswer.Primary, File.ReadAllText(file) == "model = \"mine\"\n");
    }

    /// <summary>A restore that cannot be written keeps the server on and shows the page that says why.</summary>
    [Fact]
    public async Task ARestoreThatFailsKeepsTheServerRunning()
    {
        using var a = new AgentsSetup();
        a.S.ServerView.ConfirmStop = a.Agents.ConfirmServerStopAsync;
        string file = AgentCatalog.CodexConfigFile(a.Env);
        a.Found["codex-desktop"] = new AgentDetection(true, "x", "26.1", "package");
        a.Env.Touch(file, "model = \"mine\"\n");
        await a.Agents.EnsureDetectedAsync();
        await a.S.ServerView.StartAsync();
        await a.Card("codex").Desktop!.ApplyCommand.ExecuteAsync(null);
        AppPage? shown = null;
        a.Agents.NavigateRequested += p => shown = p;
        File.SetAttributes(file, FileAttributes.ReadOnly);
        try
        {
            await a.S.ServerView.RequestStopAsync();
        }
        finally
        {
            File.SetAttributes(file, FileAttributes.Normal);
        }
        Assert.True(a.S.Server.IsRunning);
        Assert.Equal(AppPage.Agents, shown);
        Assert.Contains("read-only", a.Agents.Error);
    }

    [Fact]
    public async Task ClaudeDesktopGetsAFileToImport()
    {
        using var a = new AgentsSetup();
        await a.Agents.EnsureDetectedAsync();
        AgentCardViewModel app = a.Card("claude-code").Desktop!;
        Assert.True(app.CanExport);
        Assert.False(app.CanApply);
        await app.ExportCommand.ExecuteAsync(null);
        Assert.Empty(a.S.Dialogs.Texts); // cancelled
        a.S.Dialogs.SavedFile = Path.Combine(a.S.Dir.Path, "c.json");
        await app.ExportCommand.ExecuteAsync(null);
        Assert.Contains("inferenceGatewayBaseUrl", File.ReadAllText(a.S.Dialogs.SavedFile));
        Assert.Contains("Import configuration", a.S.Dialogs.Texts.Single().Caption);
    }

    // ---- What agents are told (docs/design.md, "Promised contexts and stale agents") ----
    // F1 to F4 in the names are the faults this fixed: F1 a made-up window (65536) while the plan was not known, F2 a
    // load that chose another context than agents were told, F3 the context that was asked for shown instead of the
    // planned one, F4 no hint that a launched agent holds an old window.

    [Fact]
    public async Task F1_WithNoModelNothingIsToldAndLaunchWaitsForThePlan()
    {
        using var a = new AgentsSetup(planned: null);
        string folder = await a.FolderAsync("claude-code", "claude.exe", "2.1.346");
        AgentCardViewModel claude = a.Card("claude-code");

        // No model: no window, so no launch, snippet or config, and the card says why (no 65536 fallback).
        Assert.Null(a.Agents.Endpoint);
        Assert.False(claude.CanLaunch);
        Assert.False(claude.CanTell);
        Assert.Equal(Localization.Loc.Get("Agents_NeedsModel"), claude.LaunchHint);
        await a.Agents.LaunchAsync(claude, folder);
        await claude.SnippetCommand.ExecuteAsync(null);
        Assert.Empty(a.Launcher.Launches);
        Assert.Empty(a.S.Dialogs.Texts);
        Assert.Equal(Localization.Loc.Get("Agents_NeedsModel"), a.Agents.Error);

        // A model whose plan has not come back: Launch waits for it and tells its window.
        a.S.Host.Plan = PlanWith(40_960);
        a.S.Host.PlanGate = new TaskCompletionSource();
        await a.S.Shell.UseAsync(a.S.Dir.File("Qwen3-8B-Q4_K_M.gguf"));
        Assert.Null(a.Agents.Window);
        Assert.Contains("planning the context", a.Agents.StripText);
        Assert.True(claude.CanLaunch); // waits rather than refuses
        Task launch = a.Agents.LaunchAsync(claude, folder);
        Assert.False(launch.IsCompleted);
        Assert.Empty(a.Launcher.Launches);
        a.S.Host.PlanGate.SetResult();
        await launch;
        (LaunchPlan plan, _) = Assert.Single(a.Launcher.Launches);
        Assert.Equal("38400", plan.Variables["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]);
        Assert.Contains("window 38400 of 40960 · output 8192", a.Agents.StripText);
    }

    [Fact]
    public async Task F1_AFailedPlanTurnsTheActionsOffWithTheReason()
    {
        using var a = new AgentsSetup(planned: null);
        string folder = await a.FolderAsync("codex", "codex.exe", "0.174.0");
        await a.S.Shell.UseAsync(a.S.Dir.File("broken.gguf")); // the fake's plan fails: Host.Plan is null
        AgentCardViewModel codex = a.Card("codex");
        Assert.Null(a.Agents.Window);
        Assert.False(codex.CanLaunch);
        Assert.False(codex.CanApply);
        Assert.False(codex.CanTell);
        Assert.Contains("not a GGUF file", codex.LaunchHint);
        Assert.True(a.Agents.HasPlanProblem);
        Assert.DoesNotContain("planning the context", a.Agents.StripText);
        await a.Agents.LaunchAsync(codex, folder);
        await codex.ApplyCommand.ExecuteAsync(null);
        await codex.SnippetCommand.ExecuteAsync(null);
        Assert.Empty(a.Launcher.Launches);
        Assert.Empty(a.S.Dialogs.Previews);
        Assert.Empty(a.S.Dialogs.Texts);
        Assert.False(File.Exists(AgentCatalog.CodexProfileFile(a.Env)));
        Assert.Contains("not a GGUF file", a.Agents.Error);

        // A plan that works turns them back on.
        a.S.Host.Plan = PlanWith(32_768);
        await a.S.Shell.UseAsync(a.S.Dir.File("Qwen3.5-9B-Q4_K_M.gguf"));
        Assert.True(codex.CanLaunch);
        Assert.False(a.Agents.HasPlanProblem);
    }

    [Fact]
    public async Task F2_TheContextToldToAgentsIsPromisedToTheNextLoad()
    {
        using var a = new AgentsSetup(planned: 32_768);
        string folder = await a.FolderAsync("claude-code", "claude.exe", "2.1.346");
        Assert.Null(a.S.Shell.ActivePromise);
        await a.Agents.LaunchAsync(a.Card("claude-code"), folder);
        Assert.Equal("30720", a.Launcher.Launches.Single().Plan.Variables["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]);
        Assert.Equal(32_768, a.S.Shell.ActivePromise!.Context);
        Assert.Contains("ctx 32768 promised to agents", a.S.Dashboard.ModelDetail);

        // Less video memory is free at the load: plain auto would pick 16K, the load asks for the promised 32K.
        a.S.Host.Plan = PlanWith(16_384);
        a.S.Host.LoadContext = 16_384;
        await a.S.Host.LoadAsync();
        a.S.Shell.Refresh();
        Assert.Equal(32_768, a.S.Host.Loaded!.ContextSize);
        Assert.Equal(32_768, a.S.Dashboard.Context);
        Assert.False(a.Agents.HasStale);

        // A change of the load settings ends the promise.
        a.S.Shell.Settings.Load = a.S.Shell.Settings.Load with { Threads = 4 };
        Assert.Null(a.S.Shell.ActivePromise);
    }

    [Fact]
    public async Task F2_ALoadThatFailsWithThePromiseBreaksItAndTheAgentIsToldToRestart()
    {
        using var a = new AgentsSetup(planned: 32_768);
        string folder = await a.FolderAsync("claude-code", "claude.exe", "2.1.346");
        await a.Agents.LaunchAsync(a.Card("claude-code"), folder);
        a.S.Host.Plan = PlanWith(16_384);
        a.S.Host.FailLoad = "out of video memory";
        await Assert.ThrowsAsync<ModelUnavailableException>(() => a.S.Host.LoadAsync());
        Assert.True(a.S.Shell.Promise!.Broken);
        Assert.Null(a.S.Shell.ActivePromise);
        // The next load goes by the goal: planned again, 16K, less than Claude Code was told.
        Assert.Equal(16_384, a.S.Dashboard.Context);
        Assert.True(a.Agents.HasStale);
        Assert.Contains("Claude Code (started ", a.Agents.StaleText);
        Assert.Contains("was told a window of 30720 tokens; the model now gives agents 15360", a.Agents.StaleText);
    }

    /// <summary>Automatic context (unset) aims at agents while the server is on (docs/design.md,
    /// "Agent context in the app"): the host's options carry auto:agents, and the plan is taken again when the server
    /// starts or stops.</summary>
    [Fact]
    public async Task AutomaticContextFollowsTheServerSwitch()
    {
        using var a = new AgentsSetup(planned: null);
        a.S.Host.Plan = PlanWith(8192); // what plain auto gives
        a.S.Host.TrainedContext = 40_960;
        a.S.Host.AgentContext = 65_536;
        await a.S.Shell.UseAsync(a.S.Dir.File("Qwen3-8B-Q4_K_M.gguf"));
        a.S.Shell.Refresh();
        Assert.Null(a.S.Shell.Settings.Load.Context);
        Assert.False(a.S.Shell.AutomaticForAgents);
        Assert.Equal(ContextSize.Auto, a.S.Host.OptionsFor!("m.gguf").Context);
        Assert.Equal(8192, a.S.Dashboard.Context);
        Assert.Null(a.S.Dashboard.Fit);
        Assert.True(a.S.Dashboard.CanReloadForAgents);

        await a.S.ServerView.StartCommand.ExecuteAsync(null);
        Assert.True(a.S.Server.IsRunning);
        Assert.True(a.S.Shell.AutomaticForAgents);
        Assert.Equal(ContextSize.Agents, a.S.Host.OptionsFor("m.gguf").Context);
        Assert.Equal(40_960, a.S.Dashboard.Context); // planned again with the agent goal
        Assert.Equal(AgentFit.Ok, a.S.Dashboard.Fit);
        Assert.False(a.S.Dashboard.HasContextWarning);
        Assert.Null(a.S.Shell.Settings.Load.Context); // still Automatic

        // An explicit For chat stays for chat with the server on.
        a.S.Shell.Settings.Load = a.S.Shell.Settings.Load with { Context = "auto" };
        a.S.Shell.Save();
        Assert.False(a.S.Shell.AutomaticForAgents);
        Assert.Equal(ContextSize.Auto, a.S.Host.OptionsFor("m.gguf").Context);
    }

    [Theory]
    [InlineData(AgentFit.Slow, "Slow for code agents: est. 30 tok/s with the context full.")]
    [InlineData(AgentFit.Short, "Code agents get only 40K here; Claude Code's own prompt is 20.5K.")]
    [InlineData(AgentFit.Unfit, "This model cannot serve code agents on this PC.")]
    public async Task TheModelCardSaysWhatAgentsGet(Enum fitArg, string line)
    {
        AgentFit fit = (AgentFit)fitArg;
        using var a = new AgentsSetup(planned: null);
        a.S.Host.Plan = PlanWith(8192);
        a.S.Host.TrainedContext = 40_960;
        a.S.Host.AgentContext = 65_536;
        a.S.Host.AgentGoalFit = fit;
        a.S.Shell.Settings.Load = a.S.Shell.Settings.Load with { Context = "auto:64K" };
        await a.S.Shell.UseAsync(a.S.Dir.File("Qwen3-8B-Q4_K_M.gguf"));
        await a.S.Host.LoadAsync();
        a.S.Shell.Refresh();
        Assert.Equal(fit, a.S.Dashboard.Fit);
        Assert.Equal(line, a.S.Dashboard.ContextWarning);
        Assert.False(a.S.Dashboard.CanReloadForAgents); // already loaded for agents: only Models for agents…
    }

    [Fact]
    public async Task EachCardSaysTheRoomAfterTheAgentsOwnPrompt()
    {
        using var a = new AgentsSetup(planned: 65_536);
        await a.FolderAsync("claude-code", "claude.exe", "2.1.346");
        a.S.Shell.Refresh();
        // 65536: window 61440, output 8192, input 53248; Claude Code's own prompt is 20.5K.
        Assert.Equal("About 32K tokens of conversation after its own 20.5K prompt", a.Card("claude-code").RoomText);
        Assert.StartsWith("About 32K tokens", a.Card("claude-code").NotesText);
        Assert.Equal("About 44K tokens of conversation after its own 9.1K prompt", a.Card("codex").RoomText);
        Assert.Null(a.Card("zed").RoomText); // not recorded

        using var small = new AgentsSetup(planned: 16_384);
        await small.FolderAsync("claude-code", "claude.exe", "2.1.346");
        Assert.Equal("The window (15360 tokens) is too small for Claude Code's own 20.5K prompt", small.Card("claude-code").RoomText);
    }

    [Fact]
    public async Task F3_ReloadForAgentsShowsWhatThePlanGivesNotWhatWasAsked()
    {
        using var a = new AgentsSetup(planned: 8192);
        a.S.Host.TrainedContext = 40_960; // Qwen3
        a.S.Host.AgentContext = 65_536;
        Assert.True(a.S.Dashboard.HasContextWarning);
        await a.S.Dashboard.ReloadForAgentsCommand.ExecuteAsync(null);
        Assert.Equal("auto:agents", a.S.Shell.Settings.Load.Context);
        Assert.Equal(40_960, a.S.Dashboard.Context); // the planner's clamp, not 65536
        Assert.Equal(0, a.S.Host.Loads); // not loaded: Use only saves
        string folder = await a.FolderAsync("codex", "codex.exe", "0.174.0");
        await a.Agents.LaunchAsync(a.Card("codex"), folder);
        Assert.EndsWith("-c model_context_window=38400", a.Launcher.Launches.Single().Plan.CommandLine);
    }

    [Fact]
    public async Task F4_ASmallerWindowAfterALaunchAsksForARestartOnThePageAndInTheTray()
    {
        using var a = new AgentsSetup(planned: 65_536);
        string folder = await a.FolderAsync("claude-code", "claude.exe", "2.1.346");
        a.Found["codex"] = new AgentDetection(true, a.Env.Touch(Path.Combine(a.Env.Bin, "codex.exe")), "0.174.0", "command");
        await a.Agents.RescanCommand.ExecuteAsync(null);
        AgentCardViewModel claude = a.Card("claude-code"), codex = a.Card("codex");
        await a.Agents.LaunchAsync(claude, folder);
        await codex.ApplyCommand.ExecuteAsync(null);
        Assert.Equal(61_440, a.Agents.Store.Find("codex")!.Window); // the manifest records the window
        var tray = new TrayViewModel(a.S.Shell, a.S.ServerView, new FakeStartup(false)) { Agents = a.Agents };
        Assert.False(a.Agents.HasStale);
        Assert.DoesNotContain(tray.Menu, i => i.Text?.Contains("needs a restart") == true);

        // Another model, with a smaller context: the promise was for the other model.
        a.S.Host.Plan = PlanWith(16_384);
        await a.S.Shell.UseAsync(a.S.Dir.File("Qwen3-30B-A3B-Q4_K_M.gguf"));
        Assert.Equal(16_384, a.S.Dashboard.Context);
        Assert.True(a.Agents.HasStale);
        Assert.Contains("Claude Code (started ", a.Agents.StaleText);
        Assert.Contains("was told a window of 61440 tokens; the model now gives agents 15360. Restart it.", a.Agents.StaleText);
        Assert.True(claude.NeedsRestart);
        Assert.Contains("restart needed", claude.StatusText);
        Assert.Equal(ConfigState.OutOfDate, codex.Config); // the applied configuration offers Update
        TrayItem stale = tray.Menu.Single(i => i.Text == "Claude Code needs a restart: the context is smaller");
        Assert.False(stale.Enabled);

        // Launching it again tells it the new window and clears the line.
        await a.Agents.LaunchAsync(claude, folder);
        Assert.Equal("15360", a.Launcher.Launches[^1].Plan.Variables["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]);
        Assert.False(a.Agents.HasStale);
        Assert.False(claude.NeedsRestart);
        Assert.DoesNotContain(tray.Menu, i => i.Text?.Contains("needs a restart") == true);

        // A larger window needs no message; a smaller one again can be dismissed.
        a.S.Host.Plan = PlanWith(131_072);
        await a.S.Shell.UseAsync(a.S.Dir.File("Qwen4-35B-A3B-Q4_K_M.gguf"));
        Assert.False(a.Agents.HasStale);
        a.S.Host.Plan = PlanWith(8192);
        await a.S.Shell.UseAsync(a.S.Dir.File("Qwen3-0.6B-Q8_0.gguf"));
        Assert.True(a.Agents.HasStale);
        a.Agents.DismissStaleCommand.Execute(null);
        Assert.False(a.Agents.HasStale);

        // A smaller context saved in the settings while the model is not loaded is planned at once.
        await a.Agents.LaunchAsync(claude, folder);
        Assert.Equal("7168", a.Launcher.Launches[^1].Plan.Variables["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]);
        a.S.Shell.Settings.Load = a.S.Shell.Settings.Load with { Context = "4096" };
        a.S.Shell.Save();
        Assert.Equal(4096, a.S.Dashboard.Context);
        Assert.True(a.Agents.HasStale);
    }

    // ---- Idle unload ----

    [Fact]
    public async Task TheModelUnloadsAfterTheIdleMinutes()
    {
        using var s = new Setup();
        await s.Shell.UseAsync(s.Dir.File("m.gguf"));
        int minutes = 0;
        var idle = new IdleUnloader(s.Host, () => minutes, s.Clock);
        await s.Host.LoadAsync();
        s.Clock.Advance(TimeSpan.FromHours(1));
        Assert.False(idle.Check()); // off
        minutes = 10;
        s.Host.Pending = 1;
        Assert.False(idle.Check()); // a request runs
        s.Host.Pending = 0;
        s.Clock.Advance(TimeSpan.FromMinutes(9));
        Assert.False(idle.Check());
        s.Clock.Advance(TimeSpan.FromMinutes(2));
        Assert.True(idle.Check());
        Assert.Equal(HostState.Unloaded, s.Host.State);
        Assert.False(idle.Check());
    }
}
