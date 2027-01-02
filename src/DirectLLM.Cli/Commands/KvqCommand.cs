using System.CommandLine;
using System.Diagnostics;
using System.Globalization;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm dev kvq</c>: the quality of an int8 KV cache, simulated or real (<c>--kv-type q8</c>), against fp16 (docs/decisions.md,
/// "KV cache as int8: an option, off by default"). The model is loaded once per variant, a value of the debug key kv-sim or <c>type:q8</c> (fp16
/// first, as the reference); each run reads the same text (the repository's docs in path order) teacher-forced and
/// scores the windows of <c>--positions</c> tokens that end at each <c>--at</c> key count: top-1 agreement with fp16
/// and the KL divergence of the variant from it. With <c>--needle</c> it then asks for a fact planted at 10%, 50% and
/// 90% of a prompt as long as the largest key count, as the long-context tests do.</summary>
internal static class KvqCommand
{
    private const string Code = "73914";
    private const string Needle = "Note for the reader: the access code for the blue door is " + Code + ".";
    private const string Question = "What is the access code for the blue door? Answer with the number only.";

    public static Command Create()
    {
        var at = new Option<string>("--at")
        {
            Description = "Key counts the scored windows end at, comma-separated (K = 1024)",
            DefaultValueFactory = _ => "4K,16K,32K",
        };
        var positions = new Option<int>("--positions") { Description = "Scored positions per window", DefaultValueFactory = _ => 256 };
        var variants = new Option<string>("--variants")
        {
            Description = "What to compare with fp16, comma-separated: kv-sim values, and type:q8 for the q8 KV cache itself",
            DefaultValueFactory = _ => "kv-rot,kv,k-rot,k,v-rot,v",
        };
        var needle = new Option<bool>("--needle") { Description = "Also run the needle test at the largest key count" };
        var cmd = new Command("kvq", "Quality of an int8 KV cache, simulated or real, against fp16: top-1, KL, needle")
        {
            CliOptions.Model, at, positions, variants, needle, CliOptions.Threads,
        };
        CliOptions.WithLoadOptions(cmd);
        cmd.SetAction(r =>
        {
            CancellationToken ct = CancellationToken.None;
            int[] points = CtxBenchCommand.ParsePoints(r.GetValue(at)!);
            int window = Math.Max(1, r.GetValue(positions));
            int longest = points.Max();
            string text = Haystack();
            string[] runs = ["off", .. r.GetValue(variants)!.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)];
            var reference = new Dictionary<int, float[][]>();
            Console.WriteLine("| Variant | Keys | Top-1 | KL mean | KL median | KL max |");
            Console.WriteLine("|---|---|---|---|---|---|");
            var needles = new List<string>();
            for (int run = 0; run < runs.Length; run++)
            {
                // The first run is the reference; "off" among the variants loads fp16 again and measures the
                // run-to-run noise the variants are compared against.
                string variant = runs[run];
                bool isReference = run == 0;
                EngineOptions options = CliOptions.ToEngineOptions(r, ContextSize.Tokens(longest + 64), measurement: true);
                bool real = variant == "type:q8";
                options = options with
                {
                    KvType = real ? KvType.Q8 : KvType.F16,
                    // A stored prefix of another variant must not be restored: the prefix cache is off.
                    Debug = DebugKeys.Apply(options.Debug, $"kv-sim={(real ? "off" : variant)}") with { PrefixCache = false, PrefixDisk = false },
                    Log = _ => { },
                };
                var sw = Stopwatch.StartNew();
                using Engine engine = Engine.Load(r.GetValue(CliOptions.Model)!, options);
                if (isReference)
                {
                    if (runs.Contains("type:q8") && KvFormats.Refusal(KvType.Q8, engine.Config.HeadDim) is { } refusal)
                    {
                        Console.Error.WriteLine($"error: type:q8 would compare f16 with f16 ({refusal})");
                        return 1;
                    }
                    Console.Error.WriteLine($"{engine.Config.Name}: {engine.DeviceSummary}");
                }
                int vocab = engine.Config.VocabSize;
                int[] tokens = engine.Tokenizer.Encode(text, parseSpecial: false).Take(longest).ToArray();
                using (Session s = engine.CreateSession())
                {
                    int pos = 0;
                    foreach (int point in points.Order())
                    {
                        int start = Math.Max(pos, point - window);
                        if (start > pos)
                        {
                            s.Eval(tokens.AsSpan(pos, start - pos), ct);
                        }
                        float[] logits = s.EvalAll(tokens.AsSpan(start, point - start), ct);
                        pos = point;
                        int rows = point - start;
                        var lp = new float[rows][];
                        var row = new double[vocab];
                        for (int i = 0; i < rows; i++)
                        {
                            LogitsParity.LogSoftmax(logits.AsSpan(i * vocab, vocab), row);
                            lp[i] = row.Select(x => (float)x).ToArray();
                        }
                        if (isReference)
                        {
                            reference[point] = lp;
                            continue;
                        }
                        float[][] baseLp = reference[point];
                        var kls = new double[rows];
                        int agree = 0;
                        for (int i = 0; i < rows; i++)
                        {
                            float[] p = baseLp[i], q = lp[i];
                            double kl = 0;
                            int topP = 0, topQ = 0;
                            for (int v = 0; v < vocab; v++)
                            {
                                kl += Math.Exp(p[v]) * (p[v] - q[v]);
                                topP = p[v] > p[topP] ? v : topP;
                                topQ = q[v] > q[topQ] ? v : topQ;
                            }
                            kls[i] = kl;
                            agree += topP == topQ ? 1 : 0;
                        }
                        Array.Sort(kls);
                        Console.WriteLine($"| {(variant == "off" ? "off (again)" : variant)} | {point} | {(double)agree / rows:P1} | {kls.Average():E2} | " +
                                          $"{kls[rows / 2]:E2} | {kls[^1]:E2} |");
                    }
                }
                if (r.GetValue(needle))
                {
                    needles.Add($"{variant}: {FindNeedle(engine, tokens.Length > 0 ? longest : 0, ct)} ({sw.Elapsed.TotalSeconds:F0} s)");
                }
            }
            foreach (string line in needles)
            {
                Console.WriteLine("needle " + line);
            }
            return 0;
        });
        return cmd;
    }

    /// <summary>The needle at 10%, 50% and 90% of a prompt of about <paramref name="context"/> tokens: "found" per
    /// depth, else the answer.</summary>
    private static string FindNeedle(Engine engine, int context, CancellationToken ct)
    {
        BpeTokenizer tok = engine.Tokenizer;
        List<int> hay = tok.Encode(Haystack(), parseSpecial: false);
        int budget = context - 160;
        var results = new List<string>();
        foreach (double depth in new[] { 0.1, 0.5, 0.9 })
        {
            int at = (int)(budget * depth);
            string text = tok.Decode(hay.Take(at), special: false) + "\n\n" + Needle + "\n\n" +
                          tok.Decode(hay.Skip(at).Take(budget - at), special: false) + "\n\n" + Question;
            using Session s = engine.CreateSession();
            IReadOnlyList<int> prompt = s.BuildChatPrompt([ChatMessage.User(text)], ReasoningEffort.Off);
            string answer = string.Concat(s.Generate(prompt, SamplingOptions.Greedy,
                new GenerationOptions { MaxTokens = 12, RenderSpecial = false }, ct).Select(p => p.Text)).Trim();
            results.Add(string.Create(CultureInfo.InvariantCulture,
                $"{depth:P0} {(answer.Contains(Code, StringComparison.Ordinal) ? "found" : $"'{answer}'")}"));
        }
        return string.Join(", ", results);
    }

    /// <summary>The repository's docs in path order, repeated past 1.2 M characters (as the long-context tests).</summary>
    private static string Haystack()
    {
        string dir = FindDocs() ?? throw new DirectoryNotFoundException("the repository's docs folder was not found");
        string once = string.Concat(Directory.EnumerateFiles(dir, "*.md", SearchOption.AllDirectories)
            .Order(StringComparer.Ordinal).Select(f => File.ReadAllText(f) + "\n\n"));
        var text = new System.Text.StringBuilder(once);
        while (text.Length < 1_200_000)
        {
            text.Append(once);
        }
        return text.ToString();
    }

    private static string? FindDocs()
    {
        for (string? d = AppContext.BaseDirectory; d is not null; d = Path.GetDirectoryName(d))
        {
            if (File.Exists(Path.Combine(d, "docs", "design.md")))
            {
                return Path.Combine(d, "docs");
            }
        }
        return null;
    }
}
