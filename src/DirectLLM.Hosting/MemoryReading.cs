using DirectLLM.Runtime.Memory;

namespace DirectLLM.Hosting;

/// <summary>The memory figures the app's status bar shows (docs/design-app.md, "Status bar"): video memory from the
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

    /// <summary>The governor's report (<see cref="MemoryStatus.Describe"/>), one line per item, and the prefix
    /// cache's line; null without either.</summary>
    public string? Report { get; init; }

    /// <summary>The prefix cache's parked conversations, their bytes and its budget, and what is held in VRAM; null without
    /// either and without a disk tier.</summary>
    internal Runtime.PrefixCacheStatus? PrefixCache { get; init; }

    /// <summary>"prefix cache: 2 parked conversations, 1.6 of 8.0 GiB of RAM; 41200 tokens held in VRAM (1.3 GiB)"; without
    /// a RAM budget the first part says whether conversations go to disk.</summary>
    internal static string Describe(Runtime.PrefixCacheStatus p)
    {
        var parts = new List<string>();
        if (p.BudgetBytes > 0)
        {
            parts.Add($"{p.Entries} parked {(p.Entries == 1 ? "conversation" : "conversations")}, " +
                      $"{Models.Format.GiBNumber((ulong)p.Bytes)} of {Models.Format.GiBNumber((ulong)p.BudgetBytes)} GiB of RAM");
        }
        else if (p.Disk)
        {
            parts.Add("no RAM for parked conversations, long ones go to disk");
        }
        if (p.HeldTokens > 0)
        {
            parts.Add($"{p.HeldTokens} tokens held in VRAM ({Models.Format.GiBNumber((ulong)p.HeldBytes)} GiB)");
        }
        return "prefix cache: " + string.Join("; ", parts);
    }

    /// <summary>A reading from the loaded model's <paramref name="status"/> (null: none), its prefix cache
    /// (<paramref name="prefixCache"/>, null: off) and the system's RAM.</summary>
    internal static MemoryReading From(MemoryStatus? status, Runtime.PrefixCacheStatus? prefixCache = null)
    {
        SystemMemory.Info ram = SystemMemory.Query();
        if (status is null)
        {
            return new MemoryReading
            {
                RamAvailable = ram.Available, RamTotal = ram.Total, PrefixCache = prefixCache,
                Report = prefixCache is null ? null : Describe(prefixCache),
            };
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
            Report = status.Describe() + (prefixCache is null ? "" : Environment.NewLine + Describe(prefixCache)),
            PrefixCache = prefixCache,
        };
    }
}
