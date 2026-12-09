using System.CommandLine;
using System.Text;
using DirectLLM.Cpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm run</c>: one reply to <c>-p</c>, or without it an interactive chat.</summary>
internal static class RunCommand
{
    public static readonly Option<string?> Prompt = new("--prompt", "-p") { Description = "Answer this prompt and exit (default: interactive chat)" };
    public static readonly Option<string?> System = new("--system") { Description = "System prompt" };
    public static readonly Option<bool> Raw = new("--raw") { Description = "Complete the prompt as plain text, without the chat template (needs -p)" };
    public static readonly Option<int> ShowTop = new("--show-top") { Description = "Print the top N candidates after the prompt (debug; needs -p)" };

    public static Command Create()
    {
        var cmd = new Command("run", "Generate from a prompt (-p), or chat interactively (/clear, /stats, /quit)")
        {
            CliOptions.Model, Prompt, System, Raw, CliOptions.MaxTokens, ShowTop, CliOptions.Threads, CliOptions.Ctx, CliOptions.Batch,
        };
        CliOptions.With(cmd, CliOptions.Sampling);
        CliOptions.WithDeviceOptions(cmd);
        cmd.Validators.Add(r =>
        {
            if (r.GetValue(Prompt) is null && (r.GetValue(Raw) || r.GetValue(ShowTop) > 0))
            {
                r.AddError("--raw and --show-top need a prompt (-p)");
            }
        });
        cmd.SetAction((r, ct) =>
        {
            using Engine engine = CommandSupport.LoadEngine(r);
            using Session session = engine.CreateSession();
            if (EnvKnobs.Trace)
            {
                engine.Model.Trace = (name, h) =>
                {
                    Console.Error.WriteLine($"{name} sum = {h.Span.ToArray().Sum(x => (double)x):F6}");
                    foreach (int t in new[] { 0, 1, 2, h.NTokens - 2, h.NTokens - 1 }.Where(t => t >= 0 && t < h.NTokens).Distinct())
                    {
                        Span<float> row = h.Row(t);
                        Console.Error.WriteLine($"   [{t}] {row[0]:F4} {row[1]:F4} {row[2]:F4} ... {row[^3]:F4} {row[^2]:F4} {row[^1]:F4}");
                    }
                };
            }
            int result = r.GetValue(Prompt) is string prompt ? OneShot(r, engine, session, prompt, ct) : Interactive(r, engine, session, ct);
            return Task.FromResult(result);
        });
        return cmd;
    }

    /// <summary>The model's preset for the thinking mode under the sampling flags (raw text: thinking off).</summary>
    private static SamplingOptions Sampling(ParseResult r, Engine engine, bool thinking) =>
        CliOptions.ToSampling(r).Apply(engine.Architecture.DefaultSampling(thinking));

    private static int OneShot(ParseResult r, Engine engine, Session session, string prompt, CancellationToken ct)
    {
        bool raw = r.GetValue(Raw);
        ReasoningEffort effort = CliOptions.Effort(r);
        List<int> tokens;
        if (raw)
        {
            tokens = engine.Tokenizer.Encode(prompt, parseSpecial: true, addBos: engine.Tokenizer.AddBos);
        }
        else
        {
            var messages = new List<ChatMessage>();
            if (r.GetValue(System) is string sys)
            {
                messages.Add(ChatMessage.System(sys));
            }
            messages.Add(ChatMessage.User(prompt));
            tokens = session.BuildChatPrompt(messages, effort);
        }
        SamplingOptions sampling = Sampling(r, engine, !raw && effort.Thinks());
        var gen = new GenerationOptions { MaxTokens = r.GetValue(CliOptions.MaxTokens), RenderSpecial = raw };
        if (raw)
        {
            Console.Write(prompt);
        }
        if (r.GetValue(ShowTop) is int top and > 0)
        {
            float[] logits = session.Sync(tokens, out _, ct);
            double[] lp = LogitsParity.LogSoftmax(logits);
            foreach (int id in Enumerable.Range(0, lp.Length).OrderByDescending(i => lp[i]).Take(top))
            {
                Console.Error.WriteLine($"  {id,6} {logits[id],9:F4} logp {lp[id],8:F4} '{Encoding.UTF8.GetString(engine.Tokenizer.TokenBytes(id))}'");
            }
        }
        string? prefillProfile = null;
        Stream(session.Generate(tokens, sampling, gen, ct), colour: !raw, onFirst: () =>
        {
            if (CpuProfiler.Enabled)
            {
                // The first piece comes right after the prompt: report prefill and decode separately.
                prefillProfile = CpuProfiler.Report();
                CpuProfiler.Reset();
            }
        });
        Console.WriteLine();
        CommandSupport.PrintStats(session.LastStats);
        if (engine.ExpertStats is { } total)
        {
            Console.Error.WriteLine($"expert cache total: {total}, {total.Syncs} route syncs");
        }
        CommandSupport.PrintMemory(engine);
        if (CpuProfiler.Enabled)
        {
            if (prefillProfile is not null)
            {
                Console.Error.WriteLine("profile, prompt and first token:");
                Console.Error.WriteLine(prefillProfile);
                Console.Error.WriteLine("profile, decode:");
            }
            Console.Error.WriteLine(CpuProfiler.Report());
        }
        return 0;
    }

    private static int Interactive(ParseResult r, Engine engine, Session session, CancellationToken ct)
    {
        ReasoningEffort effort = CliOptions.Effort(r);
        SamplingOptions sampling = Sampling(r, engine, effort.Thinks());
        var gen = new GenerationOptions { MaxTokens = r.GetValue(CliOptions.MaxTokens), RenderSpecial = false };
        var history = new List<ChatMessage>();
        if (r.GetValue(System) is string sys)
        {
            history.Add(ChatMessage.System(sys));
        }
        Console.Error.WriteLine("Type a message. Commands: /clear /stats /quit");
        while (!ct.IsCancellationRequested)
        {
            Console.Write("\n> ");
            string? line = Console.ReadLine();
            if (line == null || line.Trim() == "/quit")
            {
                break;
            }
            if (line.Trim() == "/clear")
            {
                history.RemoveAll(m => m.Role != "system");
                session.Clear();
                continue;
            }
            if (line.Trim() == "/stats")
            {
                CommandSupport.PrintStats(session.LastStats);
                Console.Error.WriteLine($"KV: {session.Kv.Length}/{session.Kv.Capacity} tokens, {session.Kv.Bytes / (1024.0 * 1024):F0} MiB");
                if (engine.ExpertStats is { } cache)
                {
                    Console.Error.WriteLine($"expert cache total: {cache}, {cache.Syncs} route syncs");
                }
                CommandSupport.PrintMemory(engine);
                continue;
            }
            if (line.Length == 0)
            {
                continue;
            }
            history.Add(ChatMessage.User(line));
            using var turnCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            ConsoleCancelEventHandler onCancel = (_, e) => { e.Cancel = true; turnCts.Cancel(); };
            Console.CancelKeyPress += onCancel;
            var replyText = new StringBuilder();
            var reasoningText = new StringBuilder();
            try
            {
                List<int> tokens = session.BuildChatPrompt(history, effort);
                Stream(session.Generate(tokens, sampling, gen, turnCts.Token), colour: true, reply: replyText, reasoning: reasoningText);
            }
            catch (OperationCanceledException)
            {
                Console.Error.Write(" [interrupted]");
            }
            finally
            {
                Console.CancelKeyPress -= onCancel;
                Console.ResetColor();
            }
            Console.WriteLine();
            // The reasoning goes separately (the think tags are control tokens in some vocabularies and do not
            // render), so every template sees the reply as it was generated.
            string thought = reasoningText.ToString().Replace("<think>", "").Replace("</think>", "").Trim();
            history.Add(new ChatMessage("assistant", replyText.ToString().Trim(), thought));
            CommandSupport.PrintStats(session.LastStats);
        }
        return 0;
    }

    /// <summary>Writes the pieces to stdout, the reasoning dimmed when <paramref name="colour"/> is set and stdout is a
    /// console, and collects the reply and the reasoning.</summary>
    private static void Stream(IEnumerable<TokenPiece> pieces, bool colour, Action? onFirst = null, StringBuilder? reply = null,
        StringBuilder? reasoning = null)
    {
        colour &= !Console.IsOutputRedirected;
        bool first = true, inReasoning = false;
        try
        {
            foreach (TokenPiece piece in pieces)
            {
                if (first)
                {
                    onFirst?.Invoke();
                    first = false;
                }
                if (colour && piece.IsReasoning != inReasoning)
                {
                    Console.ForegroundColor = piece.IsReasoning ? ConsoleColor.DarkGray : ConsoleColor.Gray;
                    inReasoning = piece.IsReasoning;
                }
                Console.Write(piece.Text);
                (piece.IsReasoning ? reasoning : reply)?.Append(piece.Text);
            }
        }
        finally
        {
            if (colour)
            {
                Console.ResetColor();
            }
        }
    }
}
