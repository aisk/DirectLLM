using System.Diagnostics;
using System.Globalization;
using DirectLLM.Model;
using DirectLLM.Models;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Hosting;

/// <summary>What a load produced, as the CLI's two "loaded" lines and as the parts the app shows: the model and
/// context, where it runs, the memory it takes.</summary>
public sealed record LoadSummary
{
    /// <summary>"Qwen3 0.6B Instruct (qwen3)".</summary>
    public required string Model { get; init; }

    public required int ContextSize { get; init; }
    public required TimeSpan LoadTime { get; init; }

    /// <summary>"GPU 28/28 layers" or "CPU, 8 threads".</summary>
    public required string Placement { get; init; }

    /// <summary>The CLI's placement text: "gpu: 28/28 layers on AMD Radeon RX 6800 + output head" or "cpu: 8 threads",
    /// with the expert mode and the RAM arena.</summary>
    public required string Where { get; init; }

    /// <summary>"VRAM 0.8 GiB, RAM 0.8 GiB".</summary>
    public required string Memory { get; init; }

    /// <summary>How well the load serves code agents (an <c>auto:N</c> load's plan; null otherwise).</summary>
    internal AgentFit? AgentFit { get; init; }

    /// <summary>The plan's decode estimate with the context full, tok/s (0 for a CPU-only load).</summary>
    public double FullTokensPerSecond { get; init; }

    public static LoadSummary From(Engine engine, TimeSpan loadTime)
    {
        ModelConfig c = engine.Config;
        string where = engine.Placement is { } p
            ? $"gpu: {p.GpuLayers}/{p.LayerCount} layers on {p.Adapter}{(p.HeadOnGpu ? " + output head" : "")}" +
              (p.IsMoe && p.GpuLayers > 0 ? $", experts {p.ExpertModeText}" : "")
            : $"cpu: {engine.Threads} threads";
        if (engine.ArenaSummary is { } arena)
        {
            where += $", {arena}";
        }
        return new LoadSummary
        {
            Model = $"{c.Name} ({c.Architecture}{(c.IsMoe ? $", {c.ExpertCount} experts top-{c.ExpertUsedCount}" : "")})",
            ContextSize = engine.ContextSize,
            LoadTime = loadTime,
            Placement = engine.Placement is { } q ? $"GPU {q.GpuLayers}/{q.LayerCount} layers" : $"CPU, {engine.Threads} threads",
            Where = where,
            Memory = MemoryLine(engine),
            AgentFit = engine.Placement?.AgentFit,
            FullTokensPerSecond = engine.Placement?.Shown.EstimatedFullTokensPerSecond ?? 0,
        };
    }

    /// <summary>The CLI's two lines.</summary>
    public IEnumerable<string> Lines()
    {
        yield return string.Create(CultureInfo.InvariantCulture,
            $"{Model} · ctx {ContextSize} · loaded in {LoadTime.TotalSeconds:F1}s");
        yield return Where + " · " + Memory;
    }

    private static string MemoryLine(Engine engine)
    {
        if (engine.MemoryStatus is { } m)
        {
            MemorySnapshot s = m.Snapshot;
            return engine.Placement is null ? $"RAM {Format.GiB(s.WorkingSet)}" : $"VRAM {Format.GiB(s.ProcessDedicated ?? s.VramUsage)}, RAM {Format.GiB(s.WorkingSet)}";
        }
        using var self = Process.GetCurrentProcess();
        return $"RAM {Format.GiB((ulong)self.WorkingSet64)}";
    }
}
