namespace DirectLLM.Runtime.PrefixCache;

/// <summary>When the disk tier writes a prefix (docs/design-prefix-cache.md, "Write triggers").</summary>
[Flags]
internal enum DiskTriggers
{
    None = 0,

    /// <summary>T1, stable head: the prefix up to the end of the system block (which holds the tools), written after
    /// the first request that prefilled it.</summary>
    StableHead = 1,

    /// <summary>T2, seen twice: a prefix two conversations arrived at.</summary>
    SeenTwice = 2,

    /// <summary>T3, returned to: a parked conversation that a request returned to.</summary>
    ReturnedTo = 4,

    /// <summary>T4, evicted: a parked conversation that the RAM budget or RAM pressure evicted, by the rule of
    /// <see cref="Replaced"/> (<see cref="Session.NotWorthWriting"/>).</summary>
    Evicted = 8,

    /// <summary>T5, unload: the live conversation and the unwritten parked ones, at a graceful unload or exit.</summary>
    Unload = 16,

    /// <summary>T6, replaced: a conversation that leaves VRAM when the RAM budget cannot keep it: the live one a request
    /// replaces (<see cref="Session.Displace"/>), or the held one that gives way. What needs the VRAM waits for the
    /// write.</summary>
    Replaced = 32,

    /// <summary>System prompts and tools only.</summary>
    Heads = StableHead | SeenTwice,

    /// <summary>Conversations too (the default).</summary>
    All = Heads | ReturnedTo | Evicted | Unload | Replaced,
}

/// <summary>What the disk tier keeps (the app's "Keep on disk" setting,
/// docs/design-prefix-cache.md, "Write triggers").</summary>
public enum PrefixDiskScope
{
    /// <summary>System prompts and tools only: triggers T1 and T2.</summary>
    Heads,

    /// <summary>Conversations too: every trigger.</summary>
    Conversations,
}

/// <summary>Parses the <c>prefix-disk-write</c> debug key: <c>all</c>, <c>none</c>, or triggers <c>T1</c> to
/// <c>T6</c> separated by <c>+</c> or <c>,</c>.</summary>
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
                "t6" => DiskTriggers.Replaced,
                _ => throw new ArgumentException($"'{part}' is not a disk write trigger (T1 to T6, all or none)"),
            };
        }
        return t;
    }
}
