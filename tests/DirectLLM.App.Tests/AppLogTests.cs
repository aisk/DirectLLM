using DirectLLM.App.Services;
using DirectLLM.App.Storage;
using DirectLLM.App.ViewModels;

namespace DirectLLM.App.Tests;

/// <summary>The app's rolling log, crash records and <see cref="TaskExtensions.Forget"/>. The tests that open the
/// static <see cref="AppLog"/> are in this one class, so they do not run in parallel with each other.</summary>
public class AppLogTests
{
    [Fact]
    public void RollingLogKeepsOnePreviousFile()
    {
        using var dir = new TempDir();
        var log = new RollingLog(Path.Combine(dir.Path, "logs", "app.log"), maxBytes: 200);
        for (int i = 0; i < 20; i++)
        {
            log.Write($"line {i:D2} " + new string('x', 30));
        }
        Assert.True(File.Exists(log.Path));
        Assert.Equal(Path.Combine(dir.Path, "logs", "app.1.log"), log.PreviousPath);
        Assert.True(File.Exists(log.PreviousPath));
        Assert.True(new FileInfo(log.Path).Length <= 200);
        Assert.True(new FileInfo(log.PreviousPath).Length <= 200);
        Assert.Contains("line 19", File.ReadAllText(log.Path));
        Assert.Equal(2, Directory.GetFiles(Path.Combine(dir.Path, "logs")).Length);
    }

    [Fact]
    public async Task ForgetLogsFaultsAndCrashLeavesARecord()
    {
        using var dir = new TempDir();
        AppLog.Open(dir.Path);
        Assert.Equal(Path.Combine(dir.Path, "logs"), AppLog.Folder);

        var failing = new TaskCompletionSource();
        failing.Task.Forget("the test task");
        failing.SetException(new InvalidOperationException("boom"));
        var cancelled = new TaskCompletionSource();
        cancelled.Task.Forget("the cancelled task");
        cancelled.SetCanceled();
        Task.CompletedTask.Forget("done");
        await Task.Delay(50);
        string text = File.ReadAllText(Path.Combine(dir.Path, "logs", "app.log"));
        Assert.Contains("error: the test task: System.InvalidOperationException: boom", text);
        Assert.DoesNotContain("the cancelled task", text);

        for (int i = 0; i < AppLog.CrashRecordsKept + 2; i++)
        {
            File.WriteAllText(Path.Combine(dir.Path, "logs", $"crash-2000010{i}-000000.log"), "old");
        }
        string? record = AppLog.Crash("unhandled exception", new InvalidOperationException("fatal one"));
        Assert.NotNull(record);
        string crash = File.ReadAllText(record);
        Assert.Contains($"DirectLLM {BuildInfo.Version} crashed", crash);
        Assert.Contains("System.InvalidOperationException: fatal one", crash);
        Assert.Contains("fatal: unhandled exception", File.ReadAllText(Path.Combine(dir.Path, "logs", "app.log")));
        string[] records = Directory.GetFiles(Path.Combine(dir.Path, "logs"), "crash-*.log");
        Assert.Equal(AppLog.CrashRecordsKept, records.Length);
        Assert.Contains(record, records);
    }

    [Fact]
    public void SettingsOpensTheLogFolder()
    {
        using var dir = new TempDir();
        var dialogs = new FakeDialogs();
        var shell = new ShellViewModel(new FakeEngineHost(), ImmediateDispatcher.Instance, dialogs,
            new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        var secrets = new FakeSecrets();
        var server = new ServerViewModel(new FakeServer(), shell, secrets, new FakeClipboard(), ImmediateDispatcher.Instance);
        string folder = Path.Combine(dir.Path, "logs");
        var settings = new SettingsViewModel(shell, server, secrets, dialogs, new NoStartupRegistration()) { LogFolder = folder };
        Assert.True(settings.HasLogFolder);
        settings.OpenLogFolderCommand.Execute(null);
        Assert.Equal([folder], dialogs.OpenedFolders);
        Assert.True(Directory.Exists(folder));
    }

    [Fact]
    public void AboutOpensTheShippedNotices()
    {
        using var dir = new TempDir();
        var dialogs = new FakeDialogs();
        var shell = new ShellViewModel(new FakeEngineHost(), ImmediateDispatcher.Instance, dialogs,
            new SettingsStore(Path.Combine(dir.Path, "settings.json")));
        var secrets = new FakeSecrets();
        var server = new ServerViewModel(new FakeServer(), shell, secrets, new FakeClipboard(), ImmediateDispatcher.Instance);
        // Without the file next to the app (a development layout that lost it), the repository's copy online.
        var settings = new SettingsViewModel(shell, server, secrets, dialogs, new NoStartupRegistration())
        {
            NoticesPath = Path.Combine(dir.Path, SettingsViewModel.NoticesFile),
        };
        Assert.Contains("BSD 3-Clause", settings.LicenseText);
        settings.OpenNoticesCommand.Execute(null);
        string notices = dir.File(SettingsViewModel.NoticesFile, "# Third-party notices");
        settings = new SettingsViewModel(shell, server, secrets, dialogs, new NoStartupRegistration()) { NoticesPath = notices };
        settings.OpenNoticesCommand.Execute(null);
        Assert.Equal([SettingsViewModel.NoticesUrl, notices], dialogs.OpenedFiles);
    }
}
