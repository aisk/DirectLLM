using DirectLLM.App.Agents;
using DirectLLM.App.Services;

namespace DirectLLM.App.Tests;

/// <summary>A machine for agent tests: a user profile, local and roaming app data under a temporary folder, its own
/// variables (PATH included), real files there, and scripted <c>--version</c> output. Nothing reads the real
/// profile, and nothing is started.</summary>
internal sealed class FakeAgentEnvironment : IAgentEnvironment, IDisposable
{
    private readonly TempDir _dir = new();

    public FakeAgentEnvironment()
    {
        Directory.CreateDirectory(UserProfile);
        Directory.CreateDirectory(LocalAppData);
        Directory.CreateDirectory(RoamingAppData);
        Variables["PATHEXT"] = ".COM;.EXE;.BAT;.CMD";
        Variables["PATH"] = Bin;
        Directory.CreateDirectory(Bin);
    }

    public string Root => _dir.Path;
    public string UserProfile => Path.Combine(Root, "home");
    public string LocalAppData => Path.Combine(Root, "local");
    public string RoamingAppData => Path.Combine(Root, "roaming");

    /// <summary>A folder on the fake PATH.</summary>
    public string Bin => Path.Combine(Root, "bin");

    public Dictionary<string, string> Variables { get; } = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>What <c>exe --version</c> prints, by file name; null: it hangs until the timeout.</summary>
    public Dictionary<string, string?> Versions { get; } = new(StringComparer.OrdinalIgnoreCase);

    public List<string> Runs { get; } = [];

    /// <summary>Creates an empty file (an executable to find), with its parents.</summary>
    public string Touch(string path, string text = "")
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, text);
        return path;
    }

    public string? Variable(string name) => Variables.GetValueOrDefault(name);
    public bool FileExists(string path) => File.Exists(path);
    public bool DirectoryExists(string path) => Directory.Exists(path);

    public IEnumerable<string> Directories(string path, string pattern) =>
        Directory.Exists(path) ? Directory.GetDirectories(path, pattern) : [];

    public string? ReadText(string path) => File.Exists(path) ? File.ReadAllText(path) : null;

    public async Task<string?> RunAsync(string exe, string arguments, TimeSpan timeout, CancellationToken ct = default)
    {
        Runs.Add($"{Path.GetFileName(exe)} {arguments}");
        if (Versions.TryGetValue(Path.GetFileName(exe), out string? output))
        {
            if (output is null)
            {
                try
                {
                    await Task.Delay(timeout, ct);
                }
                catch (OperationCanceledException)
                {
                }
                return null;
            }
            return output;
        }
        return null;
    }

    public void Dispose() => _dir.Dispose();
}

/// <summary>Records launches instead of starting anything.</summary>
internal sealed class FakeLauncher : ITerminalLauncher
{
    public List<(LaunchPlan Plan, string Folder)> Launches { get; } = [];

    /// <summary>A launch throws this.</summary>
    public Exception? Fail { get; set; }

    public Task LaunchAsync(LaunchPlan plan, string folder)
    {
        if (Fail is not null)
        {
            throw Fail;
        }
        Launches.Add((plan, folder));
        return Task.CompletedTask;
    }
}
