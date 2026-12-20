using System.CommandLine;
using System.Diagnostics;
using System.Globalization;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm dev prefix-swap</c>: what parking a conversation in host RAM and restoring it costs against the
/// prefill it replaces (docs/design-prefix-cache.md, phase 1). For each length: prefill that many tokens, time the
/// park (the readback of <see cref="Session.Park"/>) and the restore (<see cref="Session.Resume"/>), then the
/// prefill of the same prompt from an empty cache, and check that the restored state gives the logits a fresh
/// prefill gives.</summary>
internal static class PrefixSwapCommand
{
    public static Command Create()
    {
        var tokens = new Option<string>("--tokens")
        {
            Description = "Prompt lengths in tokens, comma-separated (K = 1024)",
            DefaultValueFactory = _ => "17K",
        };
        var repeat = new Option<int>("--repeat") { Description = "Parks and restores per length (the best is reported)", DefaultValueFactory = _ => 3 };
        var cmd = new Command("prefix-swap", "Time parking a conversation in RAM and restoring it against its prefill")
        {
            CliOptions.Model, tokens, repeat, CliOptions.Threads, CliOptions.Ctx,
        };
        CliOptions.WithLoadOptions(cmd);
        cmd.SetAction((r, ct) =>
        {
            int[] lengths = CtxBenchCommand.ParsePoints(r.GetValue(tokens)!);
            int n = Math.Max(1, r.GetValue(repeat));
            ContextSize ctx = r.GetValue(CliOptions.Ctx);
            if (ctx.IsAuto)
            {
                ctx = ContextSize.Tokens(lengths[^1] + 64);
            }
            using Engine engine = CommandSupport.LoadEngineQuietly(r, ctx, measurement: true);
            using Session session = engine.CreateSession();
            Console.WriteLine($"model: {engine.Config.Name}, {engine.DeviceSummary}");
            Console.WriteLine("| Tokens | State | Park s | Park GB/s | Restore s | Restore GB/s | Prefill s | Prefill tok/s | (Park + restore) / prefill | Logits |");
            Console.WriteLine("|---|---|---|---|---|---|---|---|---|---|");
            var random = new Random(1);
            foreach (int length in lengths)
            {
                if (length > engine.ContextSize)
                {
                    Console.Error.WriteLine($"{length}: past the context {engine.ContextSize}, skipped");
                    continue;
                }
                int[] prompt = RandomText(engine.Tokenizer, length, random);
                session.Clear();
                // Warm-up prefill (shaders, KV growth), then the timed one from an empty cache.
                float[] reference = session.Sync(prompt, out _, ct);
                session.Clear();
                var sw = Stopwatch.StartNew();
                reference = session.Sync(prompt, out _, ct);
                double prefill = sw.Elapsed.TotalSeconds;

                double park = double.MaxValue, restore = double.MaxValue;
                SessionSnapshot? snapshot = null;
                for (int i = 0; i < n; i++)
                {
                    using (engine.Gate.Enter())
                    {
                        snapshot = null;
                        GC.Collect();
                        sw.Restart();
                        snapshot = session.Park();
                        park = Math.Min(park, sw.Elapsed.TotalSeconds);
                    }
                    session.Clear();
                    using (engine.Gate.Enter())
                    {
                        sw.Restart();
                        session.Resume(snapshot);
                        engine.Model.FlushDevices();
                        restore = Math.Min(restore, sw.Elapsed.TotalSeconds);
                    }
                }
                // The restored state continues like the prefilled one: the prompt's last token again.
                float[] restored = session.Sync(prompt, out _, ct);
                double diff = 0;
                for (int i = 0; i < reference.Length; i++)
                {
                    diff = Math.Max(diff, Math.Abs(reference[i] - restored[i]));
                }
                long bytes = snapshot!.Bytes;
                Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                    $"| {length} | {bytes / (double)(1 << 20):F0} MiB | {park:F3} | {bytes / park / 1e9:F2} | {restore:F3} | {bytes / restore / 1e9:F2} | {prefill:F2} | {length / prefill:F0} | {(park + restore) / prefill:F3} | {(diff == 0 ? "bit-exact" : $"max diff {diff:G3}")} |"));
            }
            return Task.FromResult(0);
        });
        return cmd;
    }

    /// <summary><paramref name="length"/> random text tokens (the content does not change the cost).</summary>
    private static int[] RandomText(BpeTokenizer tok, int length, Random random)
    {
        var text = new List<int>();
        for (int id = 0; id < tok.VocabSize && text.Count < 50_000; id++)
        {
            if (tok.TypeOf(id) == TokenType.Normal)
            {
                text.Add(id);
            }
        }
        var prompt = new int[length];
        for (int i = 0; i < length; i++)
        {
            prompt[i] = text[random.Next(text.Count)];
        }
        return prompt;
    }
}
