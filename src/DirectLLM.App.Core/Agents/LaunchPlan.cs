using System.Text;
using DirectLLM.App.Localization;

namespace DirectLLM.App.Agents;

/// <summary>A file a launch writes before it starts the agent: an app-owned file the agent reads.</summary>
public sealed record LaunchFile(string Path, string Content);

/// <summary>How to start an agent (docs/design-app.md 11.2): the command and its arguments, the variables put in
/// that one process's environment, and the app-owned files to write first. The folder is chosen at launch. The key
/// travels in a variable, never in the arguments.</summary>
public sealed record LaunchPlan
{
    public required string Command { get; init; }
    public IReadOnlyList<string> Arguments { get; init; } = [];
    public IReadOnlyDictionary<string, string> Variables { get; init; } = new Dictionary<string, string>();
    public IReadOnlyList<LaunchFile> Files { get; init; } = [];

    /// <summary>The command line the terminal runs ("codex --profile directllm").</summary>
    public string CommandLine => string.Join(' ', new[] { Command }.Concat(Arguments).Select(Quote));

    /// <summary>What the card's Details show: the command, the variables (secrets masked with
    /// <paramref name="endpoint"/>) and the files.</summary>
    public string Describe(AgentEndpoint endpoint)
    {
        var text = new StringBuilder();
        text.AppendLine(Loc.Format("Agents_Plan_Runs", CommandLine));
        if (Variables.Count > 0)
        {
            text.AppendLine(Loc.Get("Agents_Plan_Variables"));
            foreach ((string name, string value) in Variables.OrderBy(v => v.Key, StringComparer.Ordinal))
            {
                text.AppendLine($"  {name}={endpoint.Mask(value)}");
            }
        }
        foreach (LaunchFile f in Files)
        {
            text.AppendLine(Loc.Format("Agents_Plan_WritesFile", f.Path));
        }
        return text.ToString().TrimEnd();
    }

    /// <summary>An argument as cmd.exe reads it: quoted when it has spaces.</summary>
    public static string Quote(string arg) => arg.Length > 0 && !arg.Any(c => c is ' ' or '\t' or '"' or '&' or '|' or '<' or '>' or '^')
        ? arg : "\"" + arg.Replace("\"", "\"\"") + "\"";
}
