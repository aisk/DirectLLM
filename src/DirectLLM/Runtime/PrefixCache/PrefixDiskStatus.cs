namespace DirectLLM.Runtime.PrefixCache;

/// <summary>The disk tier's figures: folder, files and bytes of this model, budget (all models), read rate, hits and
/// misses of this process, bytes written today, whether its index is loaded.</summary>
internal sealed record PrefixDiskStatus(string Path, int Files, long Bytes, long BudgetBytes, double? ReadBytesPerSecond,
    long Hits, long Misses, long WrittenToday, bool Ready);
