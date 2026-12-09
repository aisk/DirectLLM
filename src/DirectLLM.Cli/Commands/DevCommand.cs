using System.CommandLine;
using System.Diagnostics;
using System.Text;
using DirectLLM.Gguf;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm dev</c>: developer tools, hidden from the root help.</summary>
internal static class DevCommand
{
    public static Command Create()
    {
        var cmd = new Command("dev", "Developer tools (tokenize, parity)") { Hidden = true };
        cmd.Subcommands.Add(Tokenize());
        cmd.Subcommands.Add(Parity());
        // The help of a hidden command prints nothing, so `dllm dev` lists the tools itself.
        cmd.SetAction(_ =>
        {
            Console.WriteLine("Developer tools: dllm dev <tool> --help");
            foreach (Command c in cmd.Subcommands)
            {
                Console.WriteLine($"  {c.Name,-10} {c.Description}");
            }
        });
        return cmd;
    }

    private static Command Tokenize()
    {
        var prompt = new Option<string>("--prompt", "-p") { Required = true };
        var noSpecial = new Option<bool>("--no-parse-special");
        var ids = new Option<bool>("--ids") { Description = "Print only the id list" };
        var cmd = new Command("tokenize", "Tokenize a prompt") { CliOptions.Model, prompt, noSpecial, ids };
        cmd.SetAction(r =>
        {
            using GgufFile f = GgufFile.Open(r.GetValue(CliOptions.Model)!);
            BpeTokenizer tok = BpeTokenizer.FromGguf(f);
            List<int> t = tok.Encode(r.GetValue(prompt)!, !r.GetValue(noSpecial));
            if (r.GetValue(ids))
            {
                Console.WriteLine($"[{string.Join(", ", t)}]");
                return;
            }
            foreach (int id in t)
            {
                Console.WriteLine($"{id,6} -> '{Encoding.UTF8.GetString(tok.TokenBytes(id))}'");
            }
            Console.WriteLine($"Total number of tokens: {t.Count}");
        });
        return cmd;
    }

    private static Command Parity()
    {
        var file = new Option<string>("--kl-base") { Description = "Logits file from llama-perplexity --kl-divergence-base", Required = true };
        var chunks = new Option<int>("--chunks") { DefaultValueFactory = _ => int.MaxValue };
        var cmd = CliOptions.WithDeviceOptions(new Command("parity", "Teacher-forced logits comparison against llama.cpp")
            { CliOptions.Model, file, chunks, CliOptions.Threads, CliOptions.Batch });
        cmd.SetAction(r =>
        {
            var reference = new LlamaLogitsFile(r.GetValue(file)!);
            using Engine engine = Engine.Load(r.GetValue(CliOptions.Model)!,
                CliOptions.ToEngineOptions(r, contextSize: Math.Max(reference.NCtx, 16)));
            Console.Error.WriteLine(engine.DeviceSummary);
            var sw = Stopwatch.StartNew();
            ParityReport report = LogitsParity.Compare(engine, reference, r.GetValue(chunks));
            Console.WriteLine($"{report} ({sw.Elapsed.TotalSeconds:F1}s)");
        });
        return cmd;
    }
}
