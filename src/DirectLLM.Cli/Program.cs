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
        return parsed.Invoke(new InvocationConfiguration { ProcessTerminationTimeout = OwnsCtrlC(parsed) ? null : TimeSpan.FromSeconds(2) });
    }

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
        root.Subcommands.Add(ModelCommands.Pull());
        root.Subcommands.Add(ModelCommands.List());
        root.Subcommands.Add(ModelCommands.Folders());
        root.Subcommands.Add(ModelCommands.Recommend());
        root.Subcommands.Add(DevCommand.Create());
        return root;
    }
}
