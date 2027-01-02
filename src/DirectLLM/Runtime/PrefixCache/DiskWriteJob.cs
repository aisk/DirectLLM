using DirectLLM.Model;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>The disk tier's thresholds (docs/design-prefix-cache.md, "Write triggers", "Restore from disk"). Tests
/// lower them.</summary>
internal sealed record DiskTierOptions
{
    /// <summary>Where the volume's read rate is cached (<see cref="CostCalibration"/>); null: the process
    /// default.</summary>
    public string? CalibrationDirectory { get; init; }

    /// <summary>Shorter prefixes are not written.</summary>
    public int MinDiskTokens { get; init; } = 2048;

    /// <summary>A prefix is written only when its prefill takes this much longer than reading it back.</summary>
    public double MinDiskGainSeconds { get; init; } = 2;

    /// <summary>A restore from disk must save at least this much over prefilling.</summary>
    public double MinDiskRestoreSeconds { get; init; } = 1;

    /// <summary>A restore from disk may cost at most this share of the prefill it replaces; the read stops at that
    /// deadline.</summary>
    public double RestoreCostShare { get; init; } = 0.5;

    /// <summary>Files unused for this long are deleted.</summary>
    public int MaxAgeDays { get; init; } = 30;

    /// <summary>T3: a conversation restored from RAM is written this long after the restore.</summary>
    public double ReturnWriteDelaySeconds { get; init; } = 10;

    /// <summary>T5: the time at unload for the conversations that the rule of T6 would not write, together. Also what the memory
    /// governor writes at once on an idle engine (<see cref="Engine.EvictForRam"/>).</summary>
    public double WaitedWriteSeconds { get; init; } = 5;

    /// <summary>T5: the time at unload for all conversations together. One that the rule of T6 would write gets
    /// <see cref="SpillCostShare"/> of the prefill it saves within it.</summary>
    public double UnloadTotalSeconds { get; init; } = 60;

    /// <summary>A write of this many bytes or more counts in <see cref="DiskPrefixStore.WriteBytesPerSecond"/>.</summary>
    public long WriteRateSampleBytes { get; init; } = 16L << 20;

    /// <summary>Host memory the queued jobs may hold whatever the RAM tier's budget is (a larger budget allows more). A
    /// conversation above it is written straight from the live cache.</summary>
    public long MaxQueuedBytes { get; init; } = 1L << 30;

    /// <summary>The same without a RAM budget: the PC has no RAM to spare then.</summary>
    public long MaxQueuedBytesWithoutRam { get; init; } = 256L << 20;

    /// <summary>The bound on the queued jobs beside a RAM budget of <paramref name="budget"/>.</summary>
    public long QueueLimit(long budget) => budget > 0 ? MaxQueuedBytes : MaxQueuedBytesWithoutRam;

    /// <summary>The bound for parked conversations (T3, T4) on their way: of a large budget a quarter.</summary>
    public long EvictionQueue(long budget) => Math.Max(QueueLimit(budget), budget / 4);

    /// <summary>T4 and T6: a conversation that nobody returned to yet is written only when reading it again takes this long. Else
    /// every sub-agent's would be, which ends with its task.</summary>
    public double SpillUnprovenSeconds { get; init; } = 30;

    /// <summary>T3: a conversation whose copy is over <see cref="EvictionQueue"/> is written while the day's writes stay under this
    /// share of the cap.</summary>
    public double LargeReturnCapShare { get; init; } = 0.5;

    /// <summary>T4 and T6: such a conversation is written only while the day's writes, its own included, stay under this share of the
    /// cap, so that those somebody returns to find room.</summary>
    public double SpillUnprovenCapShare { get; init; } = 0.5;

    /// <summary>A write that a request waits for (T6, and T4 when the queue has no room) may be estimated at this share of the prefill it saves.</summary>
    public double SpillCostShare { get; init; } = 0.25;

    /// <summary>The longest a request waits for its writes together; less when twice their estimates are less.</summary>
    public double SpillSeconds { get; init; } = 60;

    /// <summary>The cap on a UTC day's writes, counted for the whole folder (<see cref="DiskWriteLedger"/>); null: twice
    /// the budget. Past it only stable heads are written.</summary>
    public long? MaxWriteBytesPerDay { get; init; }

    /// <summary>The day's cap holds for stable heads too (the debug key <c>prefix-disk-cap</c>).</summary>
    public bool HardWriteCap { get; init; }

    /// <summary>A file written or read within this many minutes is not evicted to make room for a write.</summary>
    public double ProtectRecentMinutes { get; init; } = 60;

    /// <summary>Journals larger than this are compacted into the index.</summary>
    public long CompactJournalBytes { get; init; } = 1 << 20;

    /// <summary>The volume keeps at least max(this, <see cref="FreeSpaceShare"/> of its size) free.</summary>
    public long FreeSpaceFloor { get; init; } = 8L << 30;

    /// <summary>The share of the volume's size that stays free.</summary>
    public double FreeSpaceShare { get; init; } = 0.05;
}

/// <summary>Per layer the rows of positions [<paramref name="first"/>, <paramref name="end"/>) of a conversation and of its
/// draft head (null without one): states that hold at least those. They are read before the next call.</summary>
internal delegate (KvLayerState[] Main, KvLayerState[]? Draft) DiskRowSource(int first, int end);

/// <summary>What the writes that one request waits for took so far: they share one deadline and one cost check.</summary>
internal sealed class DiskWaits
{
    /// <summary>Seconds waited, for the writer thread to make way included.</summary>
    public double Waited { get; set; }

    /// <summary>Seconds of the writes alone, and what they were estimated at.</summary>
    public double Writing { get; set; }
    public double Estimated { get; set; }

    /// <summary>The prefill that what was written saves.</summary>
    public double Prefill { get; set; }
}

/// <summary>What a write that a request waits for may take (<see cref="DiskPrefixStore.WriteNow"/>).</summary>
internal sealed record DiskWriteLimits
{
    /// <summary>What was waited before; the limits below hold for all of it together.</summary>
    public DiskWaits Waits { get; init; } = new();

    /// <summary>The writes may be estimated at this share of the prefills they save.</summary>
    public double CostShare { get; init; } = double.PositiveInfinity;

    /// <summary>The day's writes may reach this share of their cap with it.</summary>
    public double CapShare { get; init; } = 1;

    /// <summary>The writes stop after twice their estimates or the share of the prefills (<see cref="CostShare"/>), whichever
    /// is longer, at least a second, and at most this.</summary>
    public required double Seconds { get; init; }

    /// <summary><see cref="AtUnload"/>: a write estimated at over half of <see cref="Seconds"/> may take twice its estimate, up
    /// to this.</summary>
    public double LongestSeconds { get; init; }

    /// <summary>Stops the write after the file in flight; at once <see cref="AtUnload"/>.</summary>
    public CancellationToken Cancellation { get; init; }

    /// <summary>The cancellation stops it before its next block instead, and the file in flight is given up.</summary>
    public bool CancelInFile { get; init; }

    /// <summary>The write of an unload: announced in the log, all of <see cref="Seconds"/> may be used, and on a hybrid model
    /// nothing is started that cannot reach an anchor in that time. Its result says what can be restored even when nothing
    /// was written, and IO errors are results too.</summary>
    public bool AtUnload { get; init; }
}

/// <summary>A conversation to write at unload: the tokens its next prompt likely shares, whether a request returned to it,
/// and its write within limits.</summary>
internal sealed record UnloadSave(int Tokens, bool Returned, Func<DiskWriteLimits, DiskWriteResult> Write)
{
    /// <summary>It is in the session's caches, which a device loss takes along, not in RAM.</summary>
    public bool Live { get; init; }

    /// <summary>Of a live one: the parked conversations it goes on with from where they resume.</summary>
    public IReadOnlyList<PrefixEntry> Continues { get; init; } = [];

    /// <summary>Of a parked one: the live ones that continue it. It is not written once one of them is on disk as far as its
    /// <see cref="Tokens"/>.</summary>
    public IReadOnlyList<UnloadSave> ContinuedBy { get; init; } = [];

    /// <summary>What the next load can restore of it once it is saved whole; 0 otherwise.</summary>
    public int SavedTo { get; set; }
}

/// <summary>What a write did: the bytes written, the longest prefix of the conversation the folder can restore afterwards
/// as far as the write knows, and why that is not all of it (null: it is).</summary>
internal readonly record struct DiskWriteResult(long Bytes, int Position, string? Refusal)
{
    /// <summary>A background write that made way for one a request waits for: it goes on later.</summary>
    public bool Yielded { get; init; }

    /// <summary>Refused for what the prefix saves, not for what the disk or the time allows.</summary>
    public bool NotWorth { get; init; }
}

/// <summary>How a job that the writer may be at ends early (<see cref="DiskWriteJob.Stop"/>).</summary>
internal enum DiskJobStop
{
    /// <summary>It goes on, also after it made way.</summary>
    None,

    /// <summary>After the file at hand, for good: the entry left the RAM tier.</summary>
    AfterFile,

    /// <summary>Before the next block, and the file at hand is given up: RAM is critically short.</summary>
    NextBlock,
}

/// <summary>What the writer writes (docs/design-prefix-cache.md, "Write triggers"): rows [0, <see cref="Length"/>) of
/// an immutable host state (a parked snapshot or a readback of the live cache) or of the live cache itself
/// (<see cref="DiskPrefixStore.WriteNow"/>), named by the prompt's chain hashes, and anchors at positions up to it.</summary>
internal sealed class DiskWriteJob
{
    private DiskRowSource? _rows;
    private IReadOnlyList<(int Position, UInt128 Hash, float[]?[] States)> _anchors = [];

    public required DiskRowSource Rows
    {
        get => _rows ?? throw new InvalidOperationException("the job gave its states back");
        init => _rows = value;
    }

    public required KvRowLayout[] Layouts { get; init; }

    /// <summary>The draft head's layouts; null when it has no rows for the whole prefix.</summary>
    public KvRowLayout[]? DraftLayouts { get; init; }

    /// <summary>The rows of whole host states.</summary>
    public static DiskRowSource RowsOf(KvCacheState main, KvCacheState? draft = null) => (_, _) => (main.Layers, draft?.Layers);

    /// <summary>The prefix written.</summary>
    public required int Length { get; init; }

    /// <summary>The chain's root (the folder's salt).</summary>
    public required UInt128 Root { get; init; }

    /// <summary>Chain hashes at every block boundary up to <see cref="Length"/> (at least Length / 256 of them).</summary>
    public required UInt128[] Boundaries { get; init; }

    /// <summary>The chain hash at <see cref="Length"/>.</summary>
    public required UInt128 EndHash { get; init; }

    /// <summary>Anchors at positions up to <see cref="Length"/>: position, chain hash, states per layer.</summary>
    public IReadOnlyList<(int Position, UInt128 Hash, float[]?[] States)> Anchors
    {
        get => _anchors;
        init => _anchors = value;
    }

    /// <summary>The recurrent states at <see cref="Length"/> when <see cref="Anchors"/> has none there (null: no such anchor
    /// is wanted). Called once, after every row is written: a live cache has to be cut to <see cref="Length"/> for them, which
    /// a write that is refused or stopped must not cost it.</summary>
    public Func<float[]?[]>? TailStates { get; init; }

    public required DiskTriggers Trigger { get; init; }

    /// <summary>The day's writes may reach this share of their cap with it.</summary>
    public double CapShare { get; init; } = 1;

    /// <summary>Not written before this time (T3).</summary>
    public DateTimeOffset NotBefore { get; init; }

    /// <summary>The model's prefill rate when the job was made (the files' <c>saved</c> seconds).</summary>
    public required double PrefillTokensPerSecond { get; init; }

    public bool HasMedia { get; init; }

    /// <summary>The same conversation up to the anchor at <paramref name="position"/>.</summary>
    public DiskWriteJob Until(int position, UInt128 hash) => new()
    {
        Rows = Rows, Layouts = Layouts, DraftLayouts = DraftLayouts, Length = position, Root = Root, Boundaries = Boundaries,
        EndHash = hash, Anchors = Anchors.Where(a => a.Position <= position).ToList(), Trigger = Trigger,
        PrefillTokensPerSecond = PrefillTokensPerSecond, HasMedia = HasMedia, CapShare = CapShare,
    };

    /// <summary>The entry of the RAM tier (<see cref="PrefixEntry.Id"/>) whose states the job reads; 0: it has its own. Such a
    /// job counts nothing in the queue (<see cref="HostBytes"/>), since the tier's budget has the bytes, and must end when the
    /// entry leaves the tier (<see cref="DiskPrefixStore.Withdraw"/>).</summary>
    public long EntryId { get; init; }

    /// <summary>The bytes of that entry.</summary>
    public long EntryBytes { get; init; }

    /// <summary>Under the queue's lock: whether the job is to end, and the writer must not put it back when it made way.</summary>
    public DiskJobStop Stop { get; set; }

    /// <summary>Under the queue's lock: the entry left the tier while the writer was at the job, which alone holds its bytes
    /// now.</summary>
    public bool EntryLeft { get; set; }

    /// <summary>Gives the states back: the writer is done with them.</summary>
    public void Forget()
    {
        _rows = null;
        _anchors = [];
    }

    /// <summary>Called on the writer thread once the job no longer holds its states.</summary>
    public Action? Released { get; set; }

    /// <summary>Host bytes the job holds (the queue's bound).</summary>
    public long HostBytes { get; init; }

    /// <summary>The chain hash at a block boundary, at 0 or at <see cref="Length"/>; 0 (no name) elsewhere.</summary>
    public UInt128 HashAt(int position) => position == 0 ? Root
        : position == Length ? EndHash
        : position % DiskFormat.BlockTokens == 0 && position / DiskFormat.BlockTokens <= Boundaries.Length
            ? Boundaries[position / DiskFormat.BlockTokens - 1]
            : 0;
}

/// <summary>Where a prompt's prefix is on disk: per restorable position the files to read
/// (docs/design-prefix-cache.md, "Restore from disk").</summary>
internal sealed class DiskPlan
{
    /// <summary>The extents in chain order with the blocks of each that the prompt matches.</summary>
    public List<(DiskNode Extent, int Blocks)> Extents { get; } = new();

    /// <summary>Restorable positions, ascending, with the anchor read there (hybrid) and the bytes a restore to them reads.</summary>
    public List<DiskCandidate> Candidates { get; } = new();

    public bool Empty => Candidates.Count == 0;
}

internal readonly record struct DiskCandidate(int Position, long Bytes, int Files, DiskNode? Anchor)
{
    /// <summary>The extents to read, in chain order, with the blocks of each.</summary>
    public IReadOnlyList<(DiskNode Extent, int Blocks)> Pieces { get; init; } = [];
}

/// <summary>The restore decision for the disk (docs/design-prefix-cache.md, "Restore from disk"): pure.</summary>
internal static class DiskRestorePolicy
{
    /// <summary>The candidate with the largest gain over prefilling from <paramref name="keepLive"/>, if it saves at
    /// least <see cref="DiskTierOptions.MinDiskRestoreSeconds"/> and <paramref name="minTokens"/> tokens and costs at
    /// most <see cref="DiskTierOptions.RestoreCostShare"/> of the prefill it replaces; else null with the reason.</summary>
    public static DiskCandidate? Choose(DiskPlan plan, int keepLive, int minTokens, PrefixRates rates, DiskTierOptions o,
        out double cost, out double prefill, out string? refusal)
    {
        DiskCandidate? best = null;
        double bestGain = double.NegativeInfinity;
        cost = prefill = 0;
        refusal = null;
        foreach (DiskCandidate c in plan.Candidates)
        {
            if (c.Position < keepLive + minTokens)
            {
                continue;
            }
            if (Accepts(c.Position - keepLive, c.Bytes, c.Files, rates, o, out double k, out double p))
            {
                double gain = p - k;
                if (gain > bestGain)
                {
                    (best, bestGain, cost, prefill) = (c, gain, k, p);
                }
            }
            else if (best is null)
            {
                (cost, prefill) = (k, p);
                refusal = Estimate(k, p);
            }
        }
        if (best is not null)
        {
            refusal = null;
        }
        return best;
    }

    /// <summary>Whether reading <paramref name="bytes"/> in <paramref name="files"/> files is worth it for
    /// <paramref name="tokens"/> tokens that are prefilled otherwise. A write asks the same of its whole prefix, so nothing is
    /// written that a restore would refuse.</summary>
    public static bool Accepts(int tokens, long bytes, int files, PrefixRates rates, DiskTierOptions o, out double cost,
        out double prefill)
    {
        prefill = PrefixScore.Prefill(tokens, rates.PrefillTokensPerSecond);
        cost = PrefixScore.Transfer(bytes, Math.Min(rates.DiskBytesPerSecond ?? 1e9, rates.UploadBytesPerSecond)) +
               files * rates.DiskLatencySeconds;
        return prefill - cost >= o.MinDiskRestoreSeconds && cost <= o.RestoreCostShare * prefill;
    }

    public static string Estimate(double cost, double prefill) => $"estimated {cost:F1} s against a {prefill:F1} s prefill";
}
