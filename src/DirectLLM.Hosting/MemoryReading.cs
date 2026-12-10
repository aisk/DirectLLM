using DirectLLM.Runtime.Memory;

namespace DirectLLM.Hosting;

/// <summary>The memory figures the app's status bar shows (docs/research/gui-design.md 5): video memory from the
/// loaded model's governor (DXGI usage and budget), RAM from the system. Without a loaded GPU model only RAM is
/// known.</summary>
public sealed record MemoryReading
{
    /// <summary>Video memory this process uses (dedicated), when a model runs on the GPU.</summary>
    public ulong? VramUsed { get; init; }

    /// <summary>The DXGI budget for this process.</summary>
    public ulong? VramBudget { get; init; }

    public ulong RamAvailable { get; init; }
    public ulong RamTotal { get; init; }

    /// <summary>Something of ours was moved to system memory (the model runs slower).</summary>
    public bool Demoted { get; init; }

    /// <summary>Expert-cache pages live and built, when the model has a cache.</summary>
    public int? PagesLive { get; init; }

    public int? Pages { get; init; }

    /// <summary>The governor's report (<see cref="MemoryStatus.Describe"/>), one line per item; null without one.</summary>
    public string? Report { get; init; }

    /// <summary>A reading from the loaded model's <paramref name="status"/> (null: none) and the system's RAM.</summary>
    public static MemoryReading From(MemoryStatus? status)
    {
        SystemMemory.Info ram = SystemMemory.Query();
        if (status is null)
        {
            return new MemoryReading { RamAvailable = ram.Available, RamTotal = ram.Total };
        }
        MemorySnapshot s = status.Snapshot;
        ElasticStatus? pages = status.Items.FirstOrDefault(i => i.Tier == MemoryTier.Vram);
        return new MemoryReading
        {
            VramUsed = s.VramBudget > 0 ? s.ProcessDedicated ?? s.VramUsage : null,
            VramBudget = s.VramBudget > 0 ? s.VramBudget : null,
            RamAvailable = s.RamAvailable > 0 ? s.RamAvailable : ram.Available,
            RamTotal = s.RamTotal > 0 ? s.RamTotal : ram.Total,
            Demoted = status.Demoted,
            PagesLive = pages?.LiveUnits,
            Pages = pages?.Units,
            Report = status.Describe(),
        };
    }
}
