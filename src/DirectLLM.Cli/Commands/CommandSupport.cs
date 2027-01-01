using System.CommandLine;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json.Nodes;
using DirectLLM.Cli.Chat;
using DirectLLM.Gpu;
using DirectLLM.Hosting;
using DirectLLM.Hosting.Chat;
using DirectLLM.Model;
using DirectLLM.Models;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Constraints;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Cli.Commands;

/// <summary>What several commands share: the error handling, loading the engine and printing generation statistics.</summary>
internal static class CommandSupport
{
    /// <summary>The exit code of a failure <see cref="ErrorMessage"/> words.</summary>
    public const int ErrorExitCode = 1;

    /// <summary>The exit code of a command stopped with Ctrl+C.</summary>
    public const int CancelledExitCode = 130;

    /// <summary>Runs a command (<paramref name="command"/>, the parsed command line's invocation): an expected failure
    /// prints <c>error: ...</c> on <paramref name="error"/> and returns <see cref="ErrorExitCode"/>, a cancellation
    /// returns <see cref="CancelledExitCode"/>, and any other exception (a bug) prints its stack trace and returns
    /// <see cref="ErrorExitCode"/>.</summary>
    public static int Run(Func<int> command, TextWriter error)
    {
        try
        {
            return command();
        }
        catch (OperationCanceledException)
        {
            return CancelledExitCode;
        }
        catch (Exception e)
        {
            error.WriteLine(ErrorMessage(e) is { } message ? $"error: {message}" : $"Unhandled exception: {e}");
            return ErrorExitCode;
        }
    }

    /// <summary>The line <c>dllm</c> prints for an expected failure: the model cannot be loaded or run here, a file
    /// cannot be read, the context is full, a download failed. Null for any other exception: a bug, whose stack trace
    /// is worth showing. The engine's messages name no flag, so the advice on which flag to change is added here.</summary>
    public static string? ErrorMessage(Exception e) => e switch
    {
        ModelUnavailableException m => m.Message + (m.InnerException is { } inner ? Advice(inner) : ""),
        UnsupportedModelException or VisionUnavailableException or ModelOutOfMemoryException => e.Message + Advice(e),
        ContextOverflowException or EngineFaultedException or DeviceRemovedException or OutOfVideoMemoryException
            or ChatTurnException or ImageInputException or JsonSchemaException
            or DownloadException or HuggingFaceException or HttpRequestException
            or IOException or UnauthorizedAccessException or InvalidDataException => e.Message,
        _ => null,
    };

    /// <summary>What to try next for a load failure, after its message; empty when there is nothing to change.</summary>
    private static string Advice(Exception e) => e switch
    {
        VisionUnavailableException { Reason: VisionUnavailableReason.NeedsMmproj } =>
            " Pass the model's mmproj GGUF with --mmproj.",
        VisionUnavailableException { Reason: VisionUnavailableReason.InvalidMmproj } =>
            " Pass the mmproj GGUF made for this model with --mmproj, or --mmproj none to load it without images.",
        UnsupportedModelException { Device: ComputeDevice.Gpu } => " --device cpu runs it on the CPU.",
        ModelOutOfMemoryException { Memory: MemoryKind.Video } =>
            " A smaller --context or --vram-limit, or --device cpu, may fit.",
        ModelOutOfMemoryException => " A smaller --context or --ram-limit may fit.",
        _ => "",
    };

    /// <summary>The line before a conversation is saved at the end, with how not to wait for it.</summary>
    public static string WithSavingHint(string line) =>
        line.StartsWith(Runtime.PrefixCache.DiskPrefixStore.SavingPrefix, StringComparison.Ordinal) ? line + " (Ctrl+C cuts it short)" : line;

    /// <summary>Loads the model with a "Loading …" status line on a terminal and the engine's notes dropped (warnings
    /// and memory governor actions kept), then prints a short summary: the model, where it runs, the memory it takes.
    /// <paramref name="measurement"/>: a dev measurement command (<see cref="CliOptions.ToLoadSettings"/>).</summary>
    public static Engine LoadEngineQuietly(ParseResult r, ContextSize? contextSize = null, bool measurement = false)
    {
        string path = r.GetValue(CliOptions.Model)!;
        AutoCalibration.Ensure(CliOptions.ToEngineOptions(r, contextSize, measurement), path, Console.Error.WriteLine);
        var status = new StatusLine(Console.Error, Terminal.StderrColour);
        status.Show($"Loading {Path.GetFileName(path)}…");
        var sw = Stopwatch.StartNew();
        Engine engine;
        try
        {
            // Placement and upload details are for --verbose; warnings and the memory governor's actions still matter.
            engine = Engine.Load(path, CliOptions.ToEngineOptions(r, contextSize, measurement) with
            {
                Log = line =>
                {
                    if (line.StartsWith("warning", StringComparison.OrdinalIgnoreCase) || line.StartsWith("memory:", StringComparison.Ordinal) ||
                        line.StartsWith(Runtime.PrefixCache.DiskPrefixStore.SavingPrefix, StringComparison.Ordinal))
                    {
                        status.Line(WithSavingHint(line));
                    }
                },
            });
        }
        finally
        {
            status.Clear();
        }
        foreach (string line in LoadSummary.From(engine, sw.Elapsed).Lines())
        {
            Console.Error.WriteLine(line);
        }
        return engine;
    }

    /// <summary>Loads the model with every engine line on stderr (--verbose), then the load summary
    /// (<see cref="LoadSummary"/>, as <c>dllm serve</c> and the app write it) and the memory report.</summary>
    public static Engine LoadEngine(ParseResult r)
    {
        AutoCalibration.Ensure(CliOptions.ToEngineOptions(r), r.GetValue(CliOptions.Model), Console.Error.WriteLine);
        var sw = Stopwatch.StartNew();
        var engine = Engine.Load(r.GetValue(CliOptions.Model)!, CliOptions.ToEngineOptions(r) with
        {
            Log = line => Console.Error.WriteLine(WithSavingHint(line)),
        });
        foreach (string line in LoadSummary.From(engine, sw.Elapsed).Lines())
        {
            Console.Error.WriteLine(line);
        }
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
        if (s.HeldTokens > 0)
        {
            yield return string.Create(CultureInfo.InvariantCulture, $"held in VRAM: {s.HeldTokens} tokens ({s.HeldBytes >> 20} MiB)");
        }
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
        if (s.HeldTokens > 0)
        {
            o["heldTokens"] = s.HeldTokens;
            o["heldBytes"] = s.HeldBytes;
        }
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
