using System.CommandLine;
using System.Diagnostics;
using System.Globalization;
using DirectLLM.Cli.Chat;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using System.Text.Json.Nodes;

namespace DirectLLM.Cli.Commands;

/// <summary>What several commands share: loading the engine and printing generation statistics.</summary>
internal static class CommandSupport
{
    /// <summary>Loads the model with a "Loading …" status line on a terminal and the engine's notes dropped (warnings
    /// and memory governor actions kept), then prints a short summary: the model, where it runs, the memory it takes.</summary>
    public static Engine LoadEngineQuietly(ParseResult r, ContextSize? contextSize = null)
    {
        string path = r.GetValue(CliOptions.Model)!;
        AutoCalibration.Ensure(CliOptions.ToEngineOptions(r, contextSize), path, Console.Error.WriteLine);
        var status = new StatusLine(Console.Error, Terminal.StderrColour);
        status.Show($"Loading {Path.GetFileName(path)}…");
        var sw = Stopwatch.StartNew();
        Engine engine;
        try
        {
            // Placement and upload details are for --verbose; warnings and the memory governor's actions still matter.
            engine = Engine.Load(path, CliOptions.ToEngineOptions(r, contextSize) with
            {
                Log = line =>
                {
                    if (line.StartsWith("warning", StringComparison.OrdinalIgnoreCase) || line.StartsWith("memory:", StringComparison.Ordinal))
                    {
                        status.Line(line);
                    }
                },
            });
        }
        finally
        {
            status.Clear();
        }
        foreach (string line in Summary(engine, sw.Elapsed))
        {
            Console.Error.WriteLine(line);
        }
        return engine;
    }

    /// <summary>Two lines: the model and context, then where it runs and the memory it takes.</summary>
    public static IEnumerable<string> Summary(Engine engine, TimeSpan loadTime)
    {
        ModelConfig c = engine.Config;
        yield return string.Create(CultureInfo.InvariantCulture,
            $"{c.Name} ({c.Architecture}{(c.IsMoe ? $", {c.ExpertCount} experts top-{c.ExpertUsedCount}" : "")}) · ctx {engine.ContextSize} · loaded in {loadTime.TotalSeconds:F1}s");
        string where = engine.Placement is { } p
            ? $"gpu: {p.GpuLayers}/{p.LayerCount} layers on {p.Adapter}{(p.HeadOnGpu ? " + output head" : "")}" +
              (p.IsMoe && p.GpuLayers > 0 ? $", experts {p.ExpertModeText}" : "")
            : $"cpu: {engine.Threads} threads";
        if (engine.ArenaSummary is { } arena)
        {
            where += $", {arena}";
        }
        yield return where + " · " + MemoryLine(engine);
    }

    private static string MemoryLine(Engine engine)
    {
        static string G(ulong bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / (double)(1L << 30):F1} GiB");
        if (engine.MemoryStatus is { } m)
        {
            MemorySnapshot s = m.Snapshot;
            return engine.Placement is null ? $"RAM {G(s.WorkingSet)}" : $"VRAM {G(s.ProcessDedicated ?? s.VramUsage)}, RAM {G(s.WorkingSet)}";
        }
        using var self = Process.GetCurrentProcess();
        return $"RAM {G((ulong)self.WorkingSet64)}";
    }

    public static Engine LoadEngine(ParseResult r)
    {
        AutoCalibration.Ensure(CliOptions.ToEngineOptions(r), r.GetValue(CliOptions.Model), Console.Error.WriteLine);
        var sw = Stopwatch.StartNew();
        var engine = Engine.Load(r.GetValue(CliOptions.Model)!, CliOptions.ToEngineOptions(r));
        ModelConfig c = engine.Config;
        Console.Error.WriteLine($"Loaded {c.Name} ({c.Architecture}, {c.LayerCount} layers, n_embd {c.EmbeddingLength}" +
            (c.IsMoe ? $", {c.ExpertCount} experts top-{c.ExpertUsedCount}" : "") +
            $") in {sw.Elapsed.TotalSeconds:F2}s, ctx {engine.ContextSize}, {engine.DeviceSummary}");
        PrintMemory(engine);
        return engine;
    }

    /// <summary>The memory report (<see cref="Engine.MemoryStatus"/>): the signals, the expert cache pages, what the
    /// governor did.</summary>
    public static void PrintMemory(Engine engine)
    {
        if (engine.MemoryStatus is { } m)
        {
            Console.Error.WriteLine(m.Describe());
        }
    }

    /// <summary>The statistics of a reply on stderr, culture-invariant: the text lines, or with
    /// <paramref name="json"/> one JSON object (<see cref="StatsJson"/>).</summary>
    public static void PrintStats(GenerationStats s, bool json = false)
    {
        foreach (string line in json ? [StatsJson(s).ToJsonString()] : StatsLines(s))
        {
            Console.Error.WriteLine(line);
        }
    }

    /// <summary>The text lines of <see cref="PrintStats"/>, in the invariant culture whatever the user's.</summary>
    public static IEnumerable<string> StatsLines(GenerationStats s)
    {
        yield return string.Create(CultureInfo.InvariantCulture,
            $"prompt: {s.PromptTokens} tokens ({s.ReusedTokens} reused) in {s.PrefillSeconds:F2}s = {s.PrefillTokensPerSecond:F1} tok/s | " +
            $"decode: {s.GeneratedTokens} tokens, {s.DecodeTokensPerSecond:F2} tok/s | finish: {s.FinishReason?.ToString().ToLowerInvariant()}");
        if (s.DraftedTokens > 0)
        {
            yield return string.Create(CultureInfo.InvariantCulture,
                $"speculative: {s.SpeculativeSteps} steps ({s.PlainSteps} plain), {s.AcceptedDrafts}/{s.DraftedTokens} drafts accepted ({s.AcceptanceRate:P0})");
        }
        if (s.PrefillExperts is { } p)
        {
            yield return $"prefill {p}";
        }
        if (s.DecodeExperts is { } d)
        {
            yield return $"decode {d}";
        }
    }

    /// <summary>The statistics of a reply as one JSON object (dllm run --json): token counts, seconds and rates of the
    /// prefill and the decode, the finish reason, and the speculation and expert-cache counters when they apply.</summary>
    public static JsonObject StatsJson(GenerationStats s)
    {
        var o = new JsonObject
        {
            ["promptTokens"] = s.PromptTokens,
            ["reusedTokens"] = s.ReusedTokens,
            ["prefillSeconds"] = s.PrefillSeconds,
            ["prefillTokensPerSecond"] = s.PrefillTokensPerSecond,
            ["generatedTokens"] = s.GeneratedTokens,
            ["decodeTokens"] = s.DecodeEvals,
            ["decodeSeconds"] = s.DecodeSeconds,
            ["decodeTokensPerSecond"] = s.DecodeTokensPerSecond,
            ["finish"] = s.FinishReason?.ToString().ToLowerInvariant(),
        };
        if (s.DraftedTokens > 0)
        {
            o["speculative"] = new JsonObject
            {
                ["steps"] = s.SpeculativeSteps,
                ["plainSteps"] = s.PlainSteps,
                ["drafted"] = s.DraftedTokens,
                ["accepted"] = s.AcceptedDrafts,
            };
        }
        if (s.PrefillExperts is { } p)
        {
            o["prefillExperts"] = Experts(p);
        }
        if (s.DecodeExperts is { } d)
        {
            o["decodeExperts"] = Experts(d);
        }
        return o;
    }

    private static JsonObject Experts(ExpertStatsSnapshot e) => new()
    {
        ["hits"] = e.Hits,
        ["misses"] = e.Misses,
        ["hitRate"] = e.HitRate,
        ["uploadedBytes"] = e.UploadedBytes,
        ["cpuExperts"] = e.CpuExperts,
        ["tokens"] = e.Tokens,
    };
}
