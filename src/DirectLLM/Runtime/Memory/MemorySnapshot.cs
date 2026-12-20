namespace DirectLLM.Runtime.Memory;

/// <summary>One reading of the memory signals (docs/design-memory.md 2.2 and 2.4). A null field is a
/// signal this machine or probe does not provide.</summary>
internal readonly record struct MemorySnapshot
{
    /// <summary>DXGI, this process: local (VRAM) budget and usage, non-local (system memory) budget and usage.
    /// Accounting, not placement: a demoted buffer may still count as local.</summary>
    public ulong VramBudget { get; init; }
    public ulong VramUsage { get; init; }
    public ulong NonLocalBudget { get; init; }
    public ulong NonLocalUsage { get; init; }

    /// <summary>The adapter's dedicated memory (DXGI_ADAPTER_DESC1).</summary>
    public ulong AdapterDedicatedTotal { get; init; }

    /// <summary>PDH <c>GPU Adapter Memory</c>: dedicated and shared memory in use by all processes.</summary>
    public ulong? AdapterDedicatedUsed { get; init; }
    public ulong? AdapterSharedUsed { get; init; }

    /// <summary>PDH <c>GPU Process Memory</c> of this process: where its memory really is (dedicated = VRAM, shared
    /// = system memory, demoted buffers included).</summary>
    public ulong? ProcessDedicated { get; init; }
    public ulong? ProcessShared { get; init; }

    /// <summary>D3DKMTQueryStatistics, this process's local segment group: usage and bytes demoted (sum over the
    /// priority classes). Null when the call is unavailable or failed its layout check.</summary>
    public ulong? KmtUsage { get; init; }
    public ulong? KmtDemoted { get; init; }

    /// <summary>The part of <see cref="KmtDemoted"/> in the high and maximum priority classes: buffers the engine
    /// cannot shrink (dense weights, KV, scratch; the expert-cache pages sit below normal priority,
    /// <see cref="Gpu.GpuDevice.ElasticPriority"/>). Null when D3DKMT is unavailable.</summary>
    public ulong? KmtDemotedCritical { get; init; }

    /// <summary>The demoted bytes in the classes below high: the expert-cache pages.</summary>
    public ulong? KmtDemotedElastic => KmtDemoted is { } all && KmtDemotedCritical is { } c ? all - Math.Min(all, c) : null;

    /// <summary>RAM: available physical memory, total, commit headroom, this process's working set.</summary>
    public ulong RamAvailable { get; init; }
    public ulong RamTotal { get; init; }
    public ulong CommitAvailable { get; init; }
    public ulong WorkingSet { get; init; }

    /// <summary>Whether Windows' low-memory resource notification (<c>CreateMemoryResourceNotification</c>) is
    /// signaled: available RAM is under the system's low threshold (null = not read).</summary>
    public bool? RamLowNotified { get; init; }

    /// <summary><see cref="System.Diagnostics.Stopwatch"/> ticks of the reading.</summary>
    public long Timestamp { get; init; }

    /// <summary>Dedicated memory no process holds: total - adapter-wide usage; null when unknown.</summary>
    public ulong? PhysicalFree => AdapterDedicatedUsed is { } used && AdapterDedicatedTotal > 0
        ? AdapterDedicatedTotal - Math.Min(used, AdapterDedicatedTotal)
        : null;

    /// <summary>Dedicated memory other processes hold (adapter-wide usage minus ours, as PDH counts both).</summary>
    public ulong? OthersDedicated => AdapterDedicatedUsed is { } all && ProcessDedicated is { } ours
        ? all - Math.Min(all, ours)
        : null;

    /// <summary>One line for logs and <c>/stats</c>.</summary>
    public string Describe()
    {
        static string G(ulong b) => $"{b / (double)(1UL << 30):F1}";
        var parts = new List<string>();
        if (VramBudget > 0)
        {
            parts.Add($"DXGI {G(VramUsage)}/{G(VramBudget)} GiB budget, non-local {G(NonLocalUsage)} GiB");
        }
        if (PhysicalFree is { } free)
        {
            parts.Add($"adapter {G(AdapterDedicatedUsed!.Value)}/{G(AdapterDedicatedTotal)} GiB used by all processes " +
                      $"({G(free)} GiB physically free)");
        }
        if (ProcessDedicated is { } d && ProcessShared is { } s)
        {
            parts.Add($"ours {G(d)} GiB dedicated + {G(s)} GiB shared");
        }
        if (KmtDemoted is { } demoted)
        {
            parts.Add(KmtDemotedCritical is > 0
                ? $"demoted {G(demoted)} GiB ({G(KmtDemotedCritical.Value)} GiB of it high priority)"
                : $"demoted {G(demoted)} GiB");
        }
        if (RamTotal > 0)
        {
            parts.Add($"RAM {G(RamAvailable)}/{G(RamTotal)} GiB free, commit headroom {G(CommitAvailable)} GiB, " +
                      $"working set {G(WorkingSet)} GiB" + (RamLowNotified == true ? " (Windows signals low memory)" : ""));
        }
        return string.Join("; ", parts);
    }
}

/// <summary>A source of <see cref="MemorySnapshot"/>s. <see cref="WindowsMemoryProbe"/> reads the machine; tests
/// script one.</summary>
internal interface IMemoryProbe : IDisposable
{
    MemorySnapshot Sample();

    /// <summary>Whether an event asked for an early sample since the last call (DXGI's budget changed, Windows signaled
    /// low memory), and clears it.
    /// The governor then samples at the next step boundary instead of waiting out its interval.</summary>
    bool TakeSignal() => false;

    /// <summary>Which signals this probe provides, and why the missing ones are missing.</summary>
    string Sources { get; }
}
