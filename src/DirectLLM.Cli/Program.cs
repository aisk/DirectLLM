using System.CommandLine;
using System.Text;
using DirectLLM.Cli.Commands;

namespace DirectLLM.Cli;

public static class Program
{
    public static int Main(string[] args)
    {
        Console.OutputEncoding = new UTF8Encoding(false);
        Console.InputEncoding = new UTF8Encoding(false);
        ParseResult parsed = BuildRoot().Parse(args);
        // Failures reach CommandSupport.Run, which prints an expected one as one "error:" line, not a stack trace.
        var config = new InvocationConfiguration
        {
            EnableDefaultExceptionHandler = false,
            ProcessTerminationTimeout = OwnsCtrlC(parsed) ? null : TerminationTimeout(parsed),
        };
        return CommandSupport.Run(() => parsed.Invoke(config), Console.Error);
    }

    /// <summary>How long Ctrl+C waits for a command to finish before the process exits: 2 s, and 10 s for serve,
    /// whose unload writes the open conversations to the disk prefix cache for up to 5 s (trigger T5).</summary>
    internal static TimeSpan TerminationTimeout(ParseResult parsed) =>
        TimeSpan.FromSeconds(parsed.CommandResult.Command.Name == "serve" ? 10 : 2);

    /// <summary>The interactive chat handles Ctrl+C itself (it stops a reply, not the program), so System.CommandLine
    /// must not turn it into cancellation and a forced exit.</summary>
    internal static bool OwnsCtrlC(ParseResult parsed) =>
        parsed.Errors.Count == 0 && parsed.CommandResult.Command.Name == "run" && parsed.GetValue(RunCommand.Prompt) is null;

    /// <summary>The <c>dllm</c> command tree: the user commands and the hidden <c>dev</c> group.</summary>
    internal static RootCommand BuildRoot()
    {
        var root = new RootCommand("dllm - DirectLLM local inference") { CliOptions.ModelsDir };
        root.Subcommands.Add(RunCommand.Create());
        root.Subcommands.Add(ServeCommand.Create());
        root.Subcommands.Add(PlanCommand.Create());
        root.Subcommands.Add(InspectCommand.Create());
        root.Subcommands.Add(CalibrateCommand.Create());
        root.Subcommands.Add(CacheCommand.Create());
        root.Subcommands.Add(ModelCommands.Pull());
        root.Subcommands.Add(ModelCommands.List());
        root.Subcommands.Add(ModelCommands.Folders());
        root.Subcommands.Add(ModelCommands.Recommend());
        root.Subcommands.Add(DevCommand.Create());
        return root;
    }
}
