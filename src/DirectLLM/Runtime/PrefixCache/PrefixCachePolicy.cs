namespace DirectLLM.Runtime.PrefixCache;

/// <summary>The thresholds of the prefix cache's decision
/// (docs/design-prefix-cache.md, "The park and restore rule").</summary>
internal sealed record PrefixCacheOptions
{
    /// <summary>An entry is restored only when it keeps at least this many more tokens than the live state: what the
    /// upload has to beat.</summary>
    public int MinRestoreGain { get; init; } = 512;

    /// <summary>The live state is parked only when the request would lose at least this many of its tokens.</summary>
    public int MinParkTokens { get; init; } = 512;

    /// <summary>A request continues the live conversation when it keeps all of the previous prompt but this many
    /// tokens: the tail it drops is the reply, which chat templates re-render, and is never parked.</summary>
    public int ContinuationSlack { get; init; } = 64;

    /// <summary>Most entries in the store.</summary>
    public int MaxEntries { get; init; } = 16;

    /// <summary>A replaced conversation whose park would take more host bytes than this (or than the budget) is held in
    /// VRAM while the request runs in a temporary KV, when that fits (<see cref="EngineOptions.KvFirst"/>). Below it a
    /// park takes a fraction of a second and costs the expert cache nothing.</summary>
    public long HoldMinBytes { get; init; } = 1L << 30;

    /// <summary>Without a RAM budget nothing can be parked and any size could be held; only a conversation that loses this
    /// many tokens is (docs/decisions.md, "Held conversations without RAM").</summary>
    public int NoRamHoldMinTokens { get; init; } = 2048;

    /// <summary>The same where an expert cache gives up VRAM for the temporary KV: the request then also misses
    /// experts.</summary>
    public int NoRamHoldMinTokensBesideExperts { get; init; } = 4096;

    /// <summary>A held conversation that nobody returned to for this long leaves VRAM when RAM or disk can take it; when
    /// neither can, it stays held and is tried again after as long.</summary>
    public TimeSpan HoldLimit { get; init; } = TimeSpan.FromMinutes(30);

    /// <summary>Commit headroom that a park leaves, and as much available RAM: entries are evicted to keep both, the least
    /// recently used first (<see cref="Session.MakeRoom"/>), and a state that would go below either is not parked. The memory
    /// governor takes no entry while both are there.</summary>
    public ulong CommitReserve { get; init; } = 4UL << 30;

    /// <summary>From how many bytes of entries that left the store an idle engine collects them
    /// (<see cref="PrefixStore.DeadBytes"/>).</summary>
    public long ReleaseDeadBytes { get; init; } = 64L << 20;
}

/// <summary>The live state as the policy sees it: numbers only.</summary>
/// <param name="Length">Positions in the live cache.</param>
/// <param name="Keep">Tokens of the prompt the live state can keep (the common prefix, at most the prompt length
/// minus one, settled to a length every layer restores).</param>
/// <param name="Common">The raw common prefix of the prompt and the live log (at most the prompt length minus one).</param>
/// <param name="PromptLength">The prompt of the request that last ran on it.</param>
/// <param name="Bytes">Host bytes a park would take (an estimate).</param>
/// <param name="Covered">Whether an entry already holds the whole live state.</param>
internal readonly record struct LiveView(int Length, int Keep, int Common, int PromptLength, long Bytes, bool Covered);

/// <summary>An entry as the policy sees it: its id and the tokens of the prompt it can keep (settled to one of its
/// restore points).</summary>
internal readonly record struct EntryView(long Id, int Keep);

/// <summary>Why a live state that would lose enough tokens is not parked.</summary>
internal enum NotParked
{
    /// <summary>It is parked, or loses too little.</summary>
    No,

    /// <summary>The prompt continues it: only the last reply goes, which the prompt renders again.</summary>
    Continuation,

    /// <summary>An entry holds all of it already.</summary>
    Covered,

    /// <summary>It is larger than the whole budget.</summary>
    OverBudget,
}

/// <summary>What <see cref="PrefixCachePolicy.Decide"/> chose: park the live state first, then restore an entry
/// (0: none), and why, for the log.</summary>
internal readonly record struct PrefixDecision(bool ParkLive, long RestoreEntryId, string Reason, NotParked NotParked = NotParked.No);

/// <summary>When to park the live state and when to restore an entry
/// (docs/design-prefix-cache.md, "The park and restore rule"). Pure, tested like
/// <see cref="Memory.MemoryPolicy"/>.</summary>
internal static class PrefixCachePolicy
{
    /// <param name="budget">The store's budget in bytes (a state larger than it is not parked).</param>
    /// <param name="cachePrompt">False: reuse nothing (no restore, the live state is cleared), but still park what is
    /// replaced.</param>
    public static PrefixDecision Decide(in LiveView live, IReadOnlyList<EntryView> entries, bool cachePrompt,
        long budget, PrefixCacheOptions o)
    {
        int keepLive = cachePrompt ? live.Keep : 0;
        EntryView? best = null;
        if (cachePrompt)
        {
            foreach (EntryView e in entries)
            {
                if (best is not { } b || e.Keep > b.Keep)
                {
                    best = e;
                }
            }
        }
        bool restore = best is { } r && r.Keep >= keepLive + o.MinRestoreGain;
        int loss = restore ? live.Length : live.Length - keepLive;
        // A continuation drops only the previous reply (re-rendered by the next prompt): nothing worth parking.
        bool continuation = cachePrompt && live.Common >= live.PromptLength - o.ContinuationSlack;
        NotParked notParked = loss < o.MinParkTokens ? NotParked.No
            : continuation ? NotParked.Continuation
            : live.Covered ? NotParked.Covered
            : live.Bytes > budget ? NotParked.OverBudget
            : NotParked.No;
        bool park = loss >= o.MinParkTokens && notParked == NotParked.No;
        string? why = notParked switch
        {
            NotParked.Continuation => "continuation",
            NotParked.Covered => "covered",
            NotParked.OverBudget => "over budget",
            _ => null,
        };
        string reason = (restore, park) switch
        {
            (true, true) => $"park {live.Length}, restore {best!.Value.Keep}",
            (true, false) => $"restore {best!.Value.Keep}" + (why is null ? "" : $" ({why}, live not parked)"),
            (false, true) => $"park {live.Length}",
            _ => why is null ? "live kept" : $"live kept ({why})",
        };
        return new PrefixDecision(park, restore ? best!.Value.Id : 0, reason, notParked);
    }
}
