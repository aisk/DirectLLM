namespace DirectLLM.Runtime.PrefixCache;

/// <summary>When the disk tier writes a prefix (docs/design-prefix-cache-tiers.md 7.1).</summary>
[Flags]
internal enum DiskTriggers
{
    None = 0,

    /// <summary>T1, stable head: the prefix up to the end of the system block (which holds the tools), written after
    /// the first request that prefilled it.</summary>
    StableHead = 1,

    /// <summary>T2, seen twice: a prefix two conversations arrived at.</summary>
    SeenTwice = 2,

    /// <summary>T3, returned to: a parked conversation that was restored at least once.</summary>
    ReturnedTo = 4,

    /// <summary>T4, evicted: a parked conversation the RAM budget evicted.</summary>
    Evicted = 8,

    /// <summary>T5, unload: the live conversation and the unwritten parked ones, at a graceful unload or exit.</summary>
    Unload = 16,

    /// <summary>System prompts and tools only.</summary>
    Heads = StableHead | SeenTwice,

    /// <summary>Conversations too (the default).</summary>
    All = Heads | ReturnedTo | Evicted | Unload,
}

/// <summary>What the disk tier keeps (the app's "Keep on disk" setting, docs/design-prefix-cache-tiers.md 12).</summary>
public enum PrefixDiskScope
{
    /// <summary>System prompts and tools only: triggers T1 and T2.</summary>
    Heads,

    /// <summary>Conversations too: every trigger.</summary>
    Conversations,
}

/// <summary>Parses the <c>prefix-disk-write</c> debug key: <c>all</c>, <c>none</c>, or triggers <c>T1</c> to
/// <c>T5</c> separated by <c>+</c> or <c>,</c>.</summary>
internal static class DiskTriggersParser
{
    public static DiskTriggers Parse(string value)
    {
        string v = value.Trim().ToLowerInvariant();
        if (v is "all" or "")
        {
            return DiskTriggers.All;
        }
        if (v is "none" or "off")
        {
            return DiskTriggers.None;
        }
        DiskTriggers t = DiskTriggers.None;
        foreach (string part in v.Split(['+', ',', ' '], StringSplitOptions.RemoveEmptyEntries))
        {
            t |= part switch
            {
                "t1" => DiskTriggers.StableHead,
                "t2" => DiskTriggers.SeenTwice,
                "t3" => DiskTriggers.ReturnedTo,
                "t4" => DiskTriggers.Evicted,
                "t5" => DiskTriggers.Unload,
                _ => throw new ArgumentException($"'{part}' is not a disk write trigger (T1 to T5, all or none)"),
            };
        }
        return t;
    }
}
