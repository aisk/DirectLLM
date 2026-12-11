using System.Globalization;

namespace DirectLLM.App.Services;

/// <summary>A text log with a size cap: a line that would take the file past <see cref="MaxBytes"/> first renames it
/// to <c>name.1.ext</c> (replacing the previous one), so at most two files of about that size exist. Thread-safe;
/// each line is appended and closed at once, so a crash right after a write leaves it on disk.</summary>
public sealed class RollingLog(string path, long maxBytes = RollingLog.DefaultMaxBytes)
{
    public const long DefaultMaxBytes = 2L << 20;

    private readonly Lock _lock = new();

    public string Path { get; } = System.IO.Path.GetFullPath(path);
    public long MaxBytes { get; } = maxBytes > 0 ? maxBytes : throw new ArgumentOutOfRangeException(nameof(maxBytes));

    /// <summary>The file the log rolled over into last (<c>app.1.log</c> for <c>app.log</c>).</summary>
    public string PreviousPath => System.IO.Path.Combine(System.IO.Path.GetDirectoryName(Path)!,
        System.IO.Path.GetFileNameWithoutExtension(Path) + ".1" + System.IO.Path.GetExtension(Path));

    /// <summary>Appends <paramref name="line"/> with a timestamp. A file system error drops the line: the log must
    /// never take the app down.</summary>
    public void Write(string line)
    {
        string text = $"{DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff", CultureInfo.InvariantCulture)} {line}{Environment.NewLine}";
        lock (_lock)
        {
            try
            {
                Directory.CreateDirectory(System.IO.Path.GetDirectoryName(Path)!);
                var file = new FileInfo(Path);
                if (file.Exists && file.Length > 0 && file.Length + text.Length > MaxBytes)
                {
                    File.Move(Path, PreviousPath, overwrite: true);
                }
                File.AppendAllText(Path, text);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
            }
        }
    }
}

/// <summary>The app's log (<c>logs\app.log</c> under the data folder, <see cref="RollingLog"/>) and crash records
/// (<c>logs\crash-*.log</c>). Local only: nothing in it is sent anywhere. Until <see cref="Open"/> is called (the
/// tests) lines are dropped.</summary>
public static class AppLog
{
    /// <summary>Crash records kept; older ones are deleted when a new one is written.</summary>
    public const int CrashRecordsKept = 5;

    private static RollingLog? _log;

    /// <summary>The folder with the log files, or null before <see cref="Open"/>.</summary>
    public static string? Folder { get; private set; }

    /// <summary>Starts logging to <c>logs</c> under <paramref name="dataDir"/>.</summary>
    public static void Open(string dataDir, long maxBytes = RollingLog.DefaultMaxBytes)
    {
        string folder = Path.Combine(Path.GetFullPath(dataDir), "logs");
        _log = new RollingLog(Path.Combine(folder, "app.log"), maxBytes);
        Folder = folder;
    }

    public static void Write(string line) => _log?.Write(line);

    public static void Error(string what, Exception e) => Write($"error: {what}: {e}");

    /// <summary>Writes the exception that is ending the process to the log and to its own
    /// <c>crash-yyyyMMdd-HHmmss.log</c>, which a later roll-over of the log does not remove. Returns the record's
    /// path, or null when it could not be written.</summary>
    public static string? Crash(string what, Exception? e)
    {
        Write($"fatal: {what}: {e}");
        if (Folder is not { } folder)
        {
            return null;
        }
        try
        {
            Directory.CreateDirectory(folder);
            DateTime now = DateTime.Now;
            string path = Path.Combine(folder, $"crash-{now.ToString("yyyyMMdd-HHmmss", CultureInfo.InvariantCulture)}.log");
            File.WriteAllText(path,
                $"DirectLLM {BuildInfo.Version} crashed at {now.ToString("yyyy-MM-dd HH:mm:ss.fff", CultureInfo.InvariantCulture)}{Environment.NewLine}" +
                $"{Environment.OSVersion}, .NET {Environment.Version}, {Environment.ProcessorCount} logical processors{Environment.NewLine}" +
                $"{what}{Environment.NewLine}{Environment.NewLine}{e}{Environment.NewLine}");
            foreach (string old in Directory.GetFiles(folder, "crash-*.log").Order(StringComparer.Ordinal).SkipLast(CrashRecordsKept))
            {
                File.Delete(old);
            }
            return path;
        }
        catch (Exception x) when (x is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }
}

public static class TaskExtensions
{
    /// <summary>Lets <paramref name="task"/> run without awaiting it, and logs its exception (<see cref="AppLog"/>)
    /// if it faults, naming it <paramref name="what"/>. Cancellation is not an error.</summary>
    public static void Forget(this Task task, string what)
    {
        ArgumentNullException.ThrowIfNull(task);
        if (task.IsCompletedSuccessfully)
        {
            return;
        }
        task.ContinueWith(static (t, state) => AppLog.Error((string)state!, t.Exception!.GetBaseException()),
            what, CancellationToken.None, TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);
    }
}
