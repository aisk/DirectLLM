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
        return BuildRoot().Parse(args).Invoke();
    }

    /// <summary>The <c>dllm</c> command tree: the user commands and the hidden <c>dev</c> group.</summary>
    internal static RootCommand BuildRoot()
    {
        var root = new RootCommand("dllm - DirectLLM local inference");
        root.Subcommands.Add(RunCommand.Create());
        root.Subcommands.Add(ServeCommand.Create());
        root.Subcommands.Add(PlanCommand.Create());
        root.Subcommands.Add(InspectCommand.Create());
        root.Subcommands.Add(CalibrateCommand.Create());
        root.Subcommands.Add(DevCommand.Create());
        return root;
    }
}
