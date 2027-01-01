using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;
using DirectLLM.Hosting;

namespace DirectLLM.App.Tests;

internal sealed class FakeStartup(bool available) : IStartupRegistration
{
    public bool Enabled { get; private set; }
    public bool IsAvailable => available;
    public string? Note => available ? null : "Available in the installed app";
    public Task<bool> IsEnabledAsync() => Task.FromResult(Enabled);

    public Task<bool> SetEnabledAsync(bool enabled)
    {
        Enabled = enabled;
        return Task.FromResult(enabled);
    }
}

public class TrayViewModelTests
{
    private static (TrayViewModel Tray, ShellViewModel Shell, FakeServer Server, FakeEngineHost Host, FakeClipboard Clipboard, FakeStartup Startup)
        Make(TempDir dir, bool startupAvailable = false)
    {
        var host = new FakeEngineHost();
        var shell = new ShellViewModel(host, ImmediateDispatcher.Instance, new FakeDialogs(), new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        var server = new FakeServer();
        var clipboard = new FakeClipboard();
        var serverView = new ServerViewModel(server, shell, new FakeSecrets(), clipboard, ImmediateDispatcher.Instance);
        var startup = new FakeStartup(startupAvailable);
        return (new TrayViewModel(shell, serverView, startup), shell, server, host, clipboard, startup);
    }

    private static string[] Texts(TrayViewModel tray) => tray.Menu.Select(i => i.Text ?? "-").ToArray();

    [Fact]
    public void WithNoModelTheMenuSaysSo()
    {
        using var dir = new TempDir();
        var (tray, _, _, _, _, _) = Make(dir);
        Assert.Equal(["DirectLLM - No model", "Server off", "-", "Open DirectLLM", "Start server", "Copy endpoint URL", "-",
            "More models…", "-", "Start at sign-in (installed app only)", "Quit DirectLLM"], Texts(tray));
        Assert.Equal(TrayIconState.Off, tray.IconState);
        Assert.False(tray.Menu.Single(i => i.Action == TrayAction.StartAtSignIn).Enabled);
    }

    /// <summary>While the app quits, which may take the time to save conversations, the icon offers only to quit at once.</summary>
    [Fact]
    public async Task WhileQuittingOnlyQuitIsLeft()
    {
        using var dir = new TempDir();
        var (tray, _, server, _, _, _) = Make(dir);
        TrayItem start = tray.Menu.Single(i => i.Action == TrayAction.StartServer);
        int opened = 0, quit = 0;
        tray.OpenRequested += () => opened++;
        tray.QuitRequested += () => quit++;
        tray.IsQuitting = true;
        Assert.Equal(["Quit DirectLLM"], Texts(tray));
        await tray.RunAsync(start); // from a menu that was open
        await tray.RunAsync(new TrayItem("Open", TrayAction.Open));
        await tray.RunAsync(Assert.Single(tray.Menu));
        Assert.Equal((false, 0, 1), (server.IsRunning, opened, quit));
    }

    [Fact]
    public async Task TheMenuFollowsTheModelAndTheServer()
    {
        using var dir = new TempDir();
        var (tray, shell, server, host, clipboard, _) = Make(dir);
        string a = dir.File("Qwen3-0.6B-Q8_0.gguf"), b = dir.File("Qwen3.5-0.8B-Q8_0.gguf");
        shell.Settings.OpenedModels.Add(b);
        await shell.UseAsync(a);
        int changes = 0;
        tray.Changed += () => changes++;
        Assert.Equal(TrayIconState.Off, tray.IconState); // a model, but the server is off

        await tray.RunAsync(tray.Menu.Single(i => i.Action == TrayAction.StartServer));
        Assert.True(server.IsRunning);
        Assert.Equal("Listening on 127.0.0.1:3556", tray.Menu[1].Text);
        Assert.Equal("DirectLLM - Qwen3-0.6B-Q8_0 (not loaded)\nListening on 127.0.0.1:3556", tray.ToolTip);
        Assert.Contains(tray.Menu, i => i.Action == TrayAction.StopServer);
        Assert.Equal(TrayIconState.Serving, tray.IconState);
        Assert.True(changes > 0);

        await tray.RunAsync(tray.Menu.Single(i => i.Action == TrayAction.LoadNow));
        Assert.Equal(1, host.Loads);
        shell.Refresh();
        Assert.Contains(tray.Menu, i => i.Action == TrayAction.Unload);

        TrayItem[] models = tray.Menu.Where(i => i.Action == TrayAction.UseModel).ToArray();
        Assert.Equal([true, false], models.Select(m => m.Checked == true));
        await tray.RunAsync(models[1]); // no plan dialog: the model in use changes and nothing loads
        Assert.Equal(b, host.ModelPath);
        Assert.Equal(1, host.Loads);
        Assert.Equal(b, tray.Menu.Single(i => i.Checked == true && i.Action == TrayAction.UseModel).Path);

        await tray.RunAsync(tray.Menu.Single(i => i.Action == TrayAction.CopyEndpoint));
        Assert.Equal("http://127.0.0.1:3556/v1", clipboard.Text);
    }

    [Fact]
    public async Task OpenMoreModelsAndQuitAreRaised()
    {
        using var dir = new TempDir();
        var (tray, _, _, _, _, _) = Make(dir);
        var raised = new List<string>();
        tray.OpenRequested += () => raised.Add("open");
        tray.MoreModelsRequested += () => raised.Add("models");
        tray.QuitRequested += () => raised.Add("quit");
        foreach (TrayAction action in new[] { TrayAction.Open, TrayAction.MoreModels, TrayAction.Quit })
        {
            await tray.RunAsync(tray.Menu.Single(i => i.Action == action));
        }
        Assert.Equal(["open", "models", "quit"], raised);
    }

    [Fact]
    public async Task StartAtSignInTogglesWhereAvailable()
    {
        using var dir = new TempDir();
        var (tray, _, _, _, _, startup) = Make(dir, startupAvailable: true);
        await tray.RefreshStartupAsync();
        TrayItem item = tray.Menu.Single(i => i.Action == TrayAction.StartAtSignIn);
        Assert.Equal("Start at sign-in", item.Text);
        Assert.False(item.Checked);
        await tray.RunAsync(item);
        Assert.True(startup.Enabled);
        Assert.True(tray.Menu.Single(i => i.Action == TrayAction.StartAtSignIn).Checked);
    }

    [Fact]
    public async Task ClosingHidesOnlyWhileServingOrDownloading()
    {
        using var dir = new TempDir();
        var (tray, shell, _, _, _, _) = Make(dir);
        Assert.False(tray.HidesOnClose(downloading: false)); // nothing to keep running: quit
        Assert.True(tray.HidesOnClose(downloading: true));
        await tray.RunAsync(tray.Menu.Single(i => i.Action == TrayAction.StartServer));
        Assert.True(tray.HidesOnClose(downloading: false));
        shell.Settings.KeepInTray = false;
        Assert.False(tray.HidesOnClose(downloading: true));

        Assert.True(tray.TakeHideNotice());
        Assert.False(tray.TakeHideNotice()); // the first time only
    }

    [Fact]
    public void TrayArgumentsParse()
    {
        Assert.True(AppArguments.Parse(["--tray"]).Tray);
        Assert.False(AppArguments.Parse([]).Tray);
    }
}
