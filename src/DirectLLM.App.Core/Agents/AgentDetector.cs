using System.Collections.Concurrent;
using System.Text.RegularExpressions;

namespace DirectLLM.App.Agents;

/// <summary>The machine as detection sees it (docs/design-app.md 11.7): folders, files, variables and running a
/// command with a timeout. The app's implementation reads this PC; tests fake it with a temporary folder.</summary>
public interface IAgentEnvironment
{
    /// <summary><c>%USERPROFILE%</c>.</summary>
    string UserProfile { get; }

    /// <summary><c>%LOCALAPPDATA%</c>.</summary>
    string LocalAppData { get; }

    /// <summary><c>%APPDATA%</c>.</summary>
    string RoamingAppData { get; }

    /// <summary>An environment variable of the app's process, or null.</summary>
    string? Variable(string name);

    bool FileExists(string path);
    bool DirectoryExists(string path);

    /// <summary>Subfolders of <paramref name="path"/> whose names match <paramref name="pattern"/> (empty when it does
    /// not exist).</summary>
    IEnumerable<string> Directories(string path, string pattern);

    /// <summary>A file's text, or null when it cannot be read.</summary>
    string? ReadText(string path);

    /// <summary>Runs <paramref name="exe"/> with <paramref name="arguments"/> and returns its standard output, or null
    /// when it fails, or does not end within <paramref name="timeout"/> (it is then killed).</summary>
    Task<string?> RunAsync(string exe, string arguments, TimeSpan timeout, CancellationToken ct = default);
}

/// <summary>What detection found: installed or not, where, which version, and how it was found.</summary>
public sealed record AgentDetection(bool Installed, string? Executable = null, string? Version = null, string? FoundAs = null)
{
    public static AgentDetection None { get; } = new(false);

    /// <summary>The major version, or null.</summary>
    public int? Major => Version is { } v && int.TryParse(v.Split('.')[0], out int m) ? m : null;

    /// <summary>The version is at least <paramref name="required"/> (an unknown version counts as recent).</summary>
    public bool AtLeast(Version required) => Version is null || !System.Version.TryParse(Version, out Version? v) || v >= required;
}

/// <summary>Runs each definition's probes (docs/design-app.md 11.7): an executable on the PATH or in a known folder
/// (its <c>--version</c> with a 5 s timeout, once per executable and session), a VS Code extension folder, or a
/// desktop program's file. A configuration folder alone does not count. Reads names and versions only; writes
/// nothing.</summary>
public sealed partial class AgentDetector(IAgentEnvironment env)
{
    public static readonly TimeSpan VersionTimeout = TimeSpan.FromSeconds(5);

    private readonly ConcurrentDictionary<string, Task<string?>> _versions = new(StringComparer.OrdinalIgnoreCase);

    public IAgentEnvironment Environment => env;

    /// <summary>Forgets the cached versions (Rescan).</summary>
    public void Forget() => _versions.Clear();

    public async Task<AgentDetection> DetectAsync(AgentDefinition agent, CancellationToken ct = default)
    {
        if (agent.Support != AgentSupport.Supported)
        {
            return AgentDetection.None;
        }
        foreach (string name in agent.Executables)
        {
            if (FindExecutable(name, agent.KnownFolders(env)) is { } exe)
            {
                string? version = await _versions.GetOrAdd(exe, e => VersionAsync(e, ct)).ConfigureAwait(false);
                return new AgentDetection(true, exe, version, "command");
            }
        }
        if (agent.VsCodeExtension is { } ext)
        {
            string folder = Path.Combine(env.UserProfile, ".vscode", "extensions");
            if (env.Directories(folder, ext + "-*").Select(Path.GetFileName).OrderDescending(StringComparer.OrdinalIgnoreCase).FirstOrDefault() is { } found)
            {
                return new AgentDetection(true, null, VersionIn(found![(ext.Length + 1)..]), "VS Code extension");
            }
        }
        foreach (string file in agent.ProgramFiles(env))
        {
            if (env.FileExists(file))
            {
                return new AgentDetection(true, file, null, "program");
            }
        }
        return AgentDetection.None;
    }

    /// <summary>The first <paramref name="name"/> with a PATHEXT extension on the PATH, then in
    /// <paramref name="known"/>.</summary>
    public string? FindExecutable(string name, IEnumerable<string> known)
    {
        string[] exts = (env.Variable("PATHEXT") ?? ".COM;.EXE;.BAT;.CMD").Split(';', StringSplitOptions.RemoveEmptyEntries);
        IEnumerable<string> folders = (env.Variable("PATH") ?? "").Split(';', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(f => f.Trim('"')).Concat(known);
        foreach (string folder in folders)
        {
            foreach (string ext in exts)
            {
                string candidate;
                try
                {
                    candidate = Path.Combine(folder, name + ext.ToLowerInvariant());
                }
                catch (ArgumentException)
                {
                    break; // a PATH entry with invalid characters
                }
                if (env.FileExists(candidate))
                {
                    return candidate;
                }
            }
        }
        return null;
    }

    private async Task<string?> VersionAsync(string exe, CancellationToken ct)
    {
        string? output = await env.RunAsync(exe, "--version", VersionTimeout, ct).ConfigureAwait(false);
        return output is null ? null : VersionIn(output);
    }

    /// <summary>The first dotted version number in <paramref name="text"/> ("2.1.346 (Claude Code)" is 2.1.346), or
    /// null.</summary>
    public static string? VersionIn(string text) => VersionPattern().Match(text) is { Success: true } m ? m.Value : null;

    [GeneratedRegex(@"\d+\.\d+(\.\d+)?")]
    private static partial Regex VersionPattern();
}
