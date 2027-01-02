using System.CommandLine;
using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Commands;

/// <summary><c>dllm dev ctxbench</c>: prefill and decode speed as the context fills. One ascending pass over real
/// text: prefill up to each fill point (timed per segment and in total), decode there, continue from the session's
/// tokens (the decoded ones included) to the next point.</summary>
internal static class CtxBenchCommand
{
    public static Command Create()
    {
        var text = new Option<string[]>("--text")
        {
            Description = "Text to fill the context with: files, or directories whose *.md and *.txt files are read in path order (repeatable)",
            Required = true,
            AllowMultipleArgumentsPerToken = true,
        };
        var points = new Option<string>("--points")
        {
            Description = "Fill points in tokens, comma-separated (K = 1024); points past the context are dropped",
            DefaultValueFactory = _ => "1K,4K,8K,16K,32K",
        };
        var decode = new Option<int>("--decode") { Description = "Tokens to decode at each point", DefaultValueFactory = _ => 64 };
        var json = new Option<bool>("--json") { Description = "Print the points as JSON instead of the Markdown table" };
        var cmd = new Command("ctxbench", "Prefill and decode tok/s as the context fills (model x context matrix)")
        {
            CliOptions.Model, text, points, decode, json, CliOptions.Threads, CliOptions.Ctx,
        };
        CliOptions.WithLoadOptions(cmd);
        cmd.SetAction((r, ct) =>
        {
            int[] fill = ParsePoints(r.GetValue(points)!);
            int nDecode = Math.Max(1, r.GetValue(decode));
            DebugOptions debug = CliOptions.ToDebugOptions(r);
            if (debug.Profile != ProfileMode.Off)
            {
                CpuProfiler.Enabled = true;
            }
            // Room for the last point, its decode and the decoded tokens of the earlier points.
            ContextSize ctx = r.GetValue(CliOptions.Ctx);
            if (ctx.IsAuto)
            {
                ctx = ContextSize.Tokens(fill[^1] + (fill.Length + 1) * (nDecode + 8));
            }
            using Engine engine = CommandSupport.LoadEngineQuietly(r, ctx, measurement: true);
            string corpus = ReadText(r.GetValue(text)!);
            List<int> all = engine.Tokenizer.Encode(corpus, false);
            Console.Error.WriteLine($"text: {corpus.Length} chars, {all.Count} tokens");
            using Session session = engine.CreateSession();
            var sampling = debug.Attention.QsaTrace is null ? SamplingOptions.Greedy : new SamplingOptions { Temperature = 1.0f, TopP = 0.95f, TopK = 64, Seed = 7 };
            var prompt = new List<int>();
            int textPos = 0;
            double prefillTotal = 0;
            int prefillTokens = 0;
            bool asJson = r.GetValue(json);
            var rows = new JsonArray();
            if (!asJson)
            {
                Console.WriteLine("| Context | Segment | Prefill tok/s (segment) | Prefill tok/s (all) | Est. prefill (segment / all) | Decode tok/s | Est. tok/s | Est. at measured hits | Decoded | Expert hits (est.) |");
                Console.WriteLine("|---|---|---|---|---|---|---|---|---|---|");
            }
            foreach (int point in fill)
            {
                if (point + nDecode + 1 > engine.ContextSize)
                {
                    Console.Error.WriteLine($"{point}: past the context {engine.ContextSize}, skipped");
                    continue;
                }
                prompt.Clear();
                prompt.AddRange(session.Tokens);
                int segment = point - prompt.Count;
                if (segment <= 0)
                {
                    continue;
                }
                if (textPos + segment > all.Count)
                {
                    Console.Error.WriteLine($"{point}: the text has {all.Count} tokens, not enough; stopping");
                    break;
                }
                prompt.AddRange(all.Skip(textPos).Take(segment));
                textPos += segment;
                CpuProfiler.Reset();
                bool first = true;
                string? prefillProfile = null;
                var reply = new StringBuilder();
                foreach (TokenPiece piece in session.Generate(prompt, sampling,
                             new GenerationOptions { MaxTokens = nDecode, RenderSpecial = true }, ct))
                {
                    if (first && CpuProfiler.Enabled)
                    {
                        prefillProfile = CpuProfiler.Report();
                        CpuProfiler.Reset();
                    }
                    first = false;
                    reply.Append(piece.Text);
                }
                if (debug.Attention.QsaTrace is not null)
                {
                    Console.Error.WriteLine($"reply at {Fmt(point)}: {reply.Replace('\n', ' ')}");
                }
                GenerationStats s = session.LastStats;
                int decoded = s.DecodeEvals;
                // The plan's decode estimate with the keys the decoded tokens saw on average.
                double? estimate = engine.Placement?.Estimator?.At(point + decoded / 2);
                // The same with the measured hit rate: the rest of the cost model on its own.
                double? measuredHit = s.DecodeExperts is { } m && m.Hits + m.Misses > 0 ? m.HitRate : null;
                double? estimateAtHit = measuredHit is null || engine.Placement?.ExpertMode != ExpertMode.Cache
                    ? null : engine.Placement.Estimator?.At(point + decoded / 2, measuredHit);
                prefillTotal += s.PrefillSeconds;
                prefillTokens += s.PromptTokens - s.ReusedTokens;
                // The plan's prefill estimate of the segment (from where it started) and of the whole prompt from 0.
                // The load preloads no hot experts here, so the first segment starts with the expert cache empty.
                int seg = s.PromptTokens - s.ReusedTokens;
                PrefillTerms? estTerms = engine.Placement?.Prefill?.Terms(seg, point - seg, cold: point == seg);
                double? estPrefill = engine.Placement?.EstimatedPrefillTokensPerSecond(seg, point - seg, cold: point == seg);
                double? estPrefillAll = engine.Placement?.EstimatedPrefillTokensPerSecond(point, 0, cold: true);
                string hits = s.DecodeExperts is { } e && e.Hits + e.Misses > 0
                    ? string.Create(CultureInfo.InvariantCulture, $"{e.HitRate:P1}")
                    : "-";
                if (asJson)
                {
                    rows.Add(new JsonObject
                    {
                        ["point"] = Fmt(point),
                        ["context"] = point,
                        ["segmentTokens"] = s.PromptTokens - s.ReusedTokens,
                        ["prefillSeconds"] = s.PrefillSeconds,
                        ["prefillTokensPerSecond"] = s.PrefillTokensPerSecond,
                        ["prefillAllTokensPerSecond"] = prefillTokens / prefillTotal,
                        ["estimatedPrefillTokensPerSecond"] = estPrefill,
                        ["estimatedPrefillAllTokensPerSecond"] = estPrefillAll,
                        ["decodeTokens"] = decoded,
                        ["decodeSeconds"] = s.DecodeSeconds,
                        ["decodeTokensPerSecond"] = s.DecodeTokensPerSecond,
                        ["estimatedTokensPerSecond"] = estimate,
                        ["estimatedAtMeasuredHitsTokensPerSecond"] = estimateAtHit,
                        ["estimatedHitRate"] = engine.Placement?.EstimatedHitRate,
                        ["cpuLayerRate"] = s.DecodeExperts is { } y && y.Syncs > 0 ? y.CpuLayerRate : null,
                        ["expertHitRate"] = s.DecodeExperts is { } x && x.Hits + x.Misses > 0 ? x.HitRate : null,
                        // The segment's expert uploads (with the hits, what the prefill estimate's upload term prices).
                        ["prefillExpertHitRate"] = s.PrefillExperts is { } px && px.Hits + px.Misses > 0 ? px.HitRate : null,
                        ["prefillUploadedBytes"] = s.PrefillExperts?.UploadedBytes,
                        ["estimatedPrefillUploadSeconds"] = estTerms?.Uploads,
                        ["estimatedPrefillUploadedBytes"] = estTerms?.UploadedBytes,
                    });
                }
                else
                {
                    Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                        $"| {Fmt(point)} | {s.PromptTokens - s.ReusedTokens} | {s.PrefillTokensPerSecond:F0} | {prefillTokens / prefillTotal:F0} | {F0(estPrefill)} / {F0(estPrefillAll)} | {s.DecodeTokensPerSecond:F1} | {F1(estimate)} | {F1(estimateAtHit)} | {decoded} | {hits}{(engine.Placement is { ExpertMode: ExpertMode.Cache } pl ? $" ({pl.EstimatedHitRate:P1})" : "")}{(s.DecodeExperts is { Syncs: > 0 } z ? $", CPU layers {z.CpuLayerRate:P0}" : "")} |"));
                }
                if (engine.MemoryStatus?.Snapshot is { VramBudget: > 0 } mem)
                {
                    static string M(ulong? b) => b is { } x ? $"{x >> 20}" : "?";
                    Console.Error.WriteLine($"memory at {Fmt(point)}: demoted {M(mem.KmtDemoted)} MiB ({M(mem.KmtDemotedCritical)} high " +
                        $"priority), physically free {M(mem.PhysicalFree)} MiB, DXGI {M(mem.VramUsage)}/{M(mem.VramBudget)} MiB");
                }
                if (CpuProfiler.Enabled)
                {
                    Console.Error.WriteLine($"profile at {Fmt(point)}, prefill:");
                    Console.Error.WriteLine(prefillProfile);
                    Console.Error.WriteLine($"profile at {Fmt(point)}, decode:");
                    Console.Error.WriteLine(CpuProfiler.Report());
                }
            }
            if (asJson)
            {
                var doc = new JsonObject
                {
                    ["model"] = engine.Config.Name,
                    ["contextSize"] = engine.ContextSize,
                    ["textTokens"] = all.Count,
                    ["decodePerPoint"] = nDecode,
                    ["points"] = rows,
                };
                Console.WriteLine(doc.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
            }
            return Task.FromResult(0);
        });
        return cmd;
    }

    private static string F1(double? v) => v is { } x ? x.ToString("F1", CultureInfo.InvariantCulture) : "-";
    private static string F0(double? v) => v is { } x && x > 0 ? x.ToString("F0", CultureInfo.InvariantCulture) : "-";

    private static string Fmt(int tokens) =>
        tokens % 1024 == 0 ? $"{tokens / 1024}K" : tokens.ToString(CultureInfo.InvariantCulture);

    internal static int[] ParsePoints(string s)
    {
        int[] points = s.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(p => ContextSize.Parse(p).Value ?? throw new ArgumentException($"--points: '{p}' is not a token count"))
            .Distinct().Order().ToArray();
        return points.Length > 0 ? points : throw new ArgumentException("--points: no fill point");
    }

    /// <summary>The files and the *.md / *.txt files of the directories, in path order, joined by blank lines.</summary>
    internal static string ReadText(IEnumerable<string> paths)
    {
        var sb = new StringBuilder();
        foreach (string path in paths)
        {
            IEnumerable<string> files = Directory.Exists(path)
                ? Directory.EnumerateFiles(path, "*", SearchOption.AllDirectories)
                    .Where(f => f.EndsWith(".md", StringComparison.OrdinalIgnoreCase) ||
                                f.EndsWith(".txt", StringComparison.OrdinalIgnoreCase))
                    .Order(StringComparer.Ordinal)
                : [path];
            foreach (string f in files)
            {
                sb.Append(File.ReadAllText(f)).Append("\n\n");
            }
        }
        return sb.ToString();
    }
}
