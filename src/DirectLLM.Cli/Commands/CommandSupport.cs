using System.CommandLine;
using System.Diagnostics;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Cli.Commands;

/// <summary>What several commands share: loading the engine and printing generation statistics.</summary>
internal static class CommandSupport
{
    public static Engine LoadEngine(ParseResult r)
    {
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

    public static void PrintStats(GenerationStats s)
    {
        Console.Error.WriteLine(
            $"prompt: {s.PromptTokens} tokens ({s.ReusedTokens} reused) in {s.PrefillSeconds:F2}s = {s.PrefillTokensPerSecond:F1} tok/s | " +
            $"decode: {s.GeneratedTokens} tokens, {s.DecodeTokensPerSecond:F2} tok/s | finish: {s.FinishReason?.ToString().ToLowerInvariant()}");
        if (s.PrefillExperts is { } p)
        {
            Console.Error.WriteLine($"prefill {p}");
        }
        if (s.DecodeExperts is { } d)
        {
            Console.Error.WriteLine($"decode {d}");
        }
    }
}
