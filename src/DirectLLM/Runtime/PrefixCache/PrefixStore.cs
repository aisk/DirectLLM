namespace DirectLLM.Runtime.PrefixCache;

/// <summary>A parked session state and its bookkeeping.</summary>
internal sealed class PrefixEntry(long id, SessionSnapshot snapshot)
{
    public long Id { get; } = id;
    public SessionSnapshot Snapshot { get; } = snapshot;

    /// <summary>A counter, not a clock: the RAM tier's LRU order, so tests stay deterministic.</summary>
    public long LastUsed { get; set; }

    /// <summary>Times the entry was restored (its hit count).</summary>
    public int Restores { get; set; }

    /// <summary>When the entry was parked or last restored (for a disk tier's eviction score, which weighs recency,
    /// hits and size).</summary>
    public DateTimeOffset LastUsedTime { get; set; } = DateTimeOffset.UtcNow;
}

/// <summary>Why an entry left the store.</summary>
internal enum EvictionReason
{
    /// <summary>A newer entry holds the same conversation further on.</summary>
    Superseded,

    /// <summary>The store's budget or entry count.</summary>
    OverBudget,

    /// <summary>Available RAM or commit headroom ran low.</summary>
    RamPressure,
}

/// <summary>Entries that left the store, for the log and the request statistics.</summary>
internal readonly record struct Eviction(int Entries, long Tokens, long Bytes, EvictionReason Reason);

/// <summary>The parked session states of one engine (docs/design-prefix-cache.md 5.2, 5.8): immutable snapshots in host
/// memory, bounded by <see cref="BudgetBytes"/> and <see cref="PrefixCacheOptions.MaxEntries"/>. Not thread-safe: used
/// under the engine gate (<see cref="Bytes"/> and <see cref="Count"/> may be read from any thread).</summary>
internal sealed class PrefixStore(long budgetBytes, PrefixCacheOptions options)
{
    private readonly List<PrefixEntry> _entries = new();
    private readonly Queue<(ulong Hash, int Length)> _evicted = new();
    private long _nextId = 1;
    private long _clock;
    private long _bytes;
    private int _count;

    public PrefixCacheOptions Options { get; } = options;

    /// <summary>The most bytes the entries may hold (a ceiling, not a reservation). Lowering it does not evict;
    /// <see cref="ShrinkTo"/> does.</summary>
    public long BudgetBytes { get; set; } = budgetBytes;

    public long Bytes => Interlocked.Read(ref _bytes);

    public int Count => Volatile.Read(ref _count);

    public IReadOnlyList<PrefixEntry> Entries => _entries;

    /// <summary>Tokens compared to tell an evicted conversation's prompt (<see cref="WasEvicted"/>).</summary>
    public const int EvictedPrefix = 256;

    /// <summary>Evicted conversations remembered for <see cref="WasEvicted"/>.</summary>
    private const int EvictedKept = 16;

    /// <summary>Whether <paramref name="snapshot"/> could be parked on its own (it fits the budget).</summary>
    public bool Fits(long bytes) => bytes <= BudgetBytes;

    /// <summary>Adds a parked state as the newest entry. First the entries it supersedes go (their tokens are a prefix
    /// of its tokens and it can resume where their conversation continues, <see cref="Supersedes"/>), then, while
    /// over the budget or the entry count, the entries <paramref name="coveredByLive"/> says the live state holds,
    /// then the least recently used. The new entry is never evicted by its own add, nor is
    /// <paramref name="protect"/> (an entry about to be restored).</summary>
    public PrefixEntry Add(SessionSnapshot snapshot, Func<SessionSnapshot, bool>? coveredByLive, List<Eviction> evicted,
        PrefixEntry? protect = null)
    {
        snapshot.Identity ??= Identity;
        var entry = new PrefixEntry(_nextId++, snapshot) { LastUsed = ++_clock };
        RemoveWhere(e => e != protect && Supersedes(snapshot, e.Snapshot, Options.ContinuationSlack),
            EvictionReason.Superseded, evicted);
        _entries.Add(entry);
        _bytes += snapshot.Bytes;
        _count = _entries.Count;
        Trim(BudgetBytes, Options.MaxEntries, entry, protect, coveredByLive, EvictionReason.OverBudget, evicted);
        return entry;
    }

    /// <summary>Marks <paramref name="entry"/> restored (most recently used).</summary>
    public void Touch(PrefixEntry entry)
    {
        entry.LastUsed = ++_clock;
        entry.Restores++;
        entry.LastUsedTime = DateTimeOffset.UtcNow;
    }

    /// <summary>What every entry of this store can only be restored into (null in tests): parked states are stamped
    /// with it.</summary>
    public SnapshotIdentity? Identity { get; init; }

    public void Remove(PrefixEntry entry)
    {
        if (_entries.Remove(entry))
        {
            _bytes -= entry.Snapshot.Bytes;
            _count = _entries.Count;
        }
    }

    /// <summary>Evicts entries until they hold at most <paramref name="bytes"/>: covered ones first, then the least
    /// recently used, keeping <paramref name="keep"/> (null: none). Returns the bytes freed.</summary>
    public long ShrinkTo(long bytes, PrefixEntry? keep, EvictionReason reason, List<Eviction> evicted,
        Func<SessionSnapshot, bool>? coveredByLive = null)
    {
        long before = _bytes;
        Trim(bytes, Options.MaxEntries, keep, null, coveredByLive, reason, evicted);
        return before - _bytes;
    }

    /// <summary>The newest entry (the most recently parked or restored), or null.</summary>
    public PrefixEntry? Newest => _entries.Count == 0 ? null : _entries.MaxBy(e => e.LastUsed);

    /// <summary>Drops every entry.</summary>
    public void Clear(EvictionReason reason, List<Eviction> evicted) => RemoveWhere(_ => true, reason, evicted);

    /// <summary>Whether a conversation evicted from the store started with the first <see cref="EvictedPrefix"/>
    /// tokens of <paramref name="prompt"/> (so the request lost a prefix it would have matched); its length, else 0.</summary>
    public int WasEvicted(IReadOnlyList<int> prompt)
    {
        if (prompt.Count < EvictedPrefix || _evicted.Count == 0)
        {
            return 0;
        }
        ulong hash = Hash(prompt);
        foreach ((ulong h, int length) in _evicted)
        {
            if (h == hash)
            {
                return length;
            }
        }
        return 0;
    }

    /// <summary>Whether <paramref name="newer"/> makes <paramref name="older"/> useless: its tokens start with all of
    /// the older's, and it can resume at the older's prompt (less <paramref name="slack"/>), where the older's
    /// conversation continues (its tokens after the prompt are the reply, which the next prompt re-renders). For a
    /// model without recurrent layers that is any prefix.</summary>
    public static bool Supersedes(SessionSnapshot newer, SessionSnapshot older, int slack)
    {
        if (older.Length > newer.Length || !newer.Tokens[..older.Length].SequenceEqual(older.Tokens))
        {
            return false;
        }
        for (int i = 0; i < older.Length; i++)
        {
            if (newer.MediaKey(i) != older.MediaKey(i))
            {
                return false;
            }
        }
        int need = Math.Min(older.Length, older.PromptLength > 0 ? older.PromptLength : older.Length) - slack;
        return newer.SettledLength(older.Length) >= need;
    }

    private void Trim(long bytes, int maxEntries, PrefixEntry? keep, PrefixEntry? keep2,
        Func<SessionSnapshot, bool>? covered, EvictionReason reason, List<Eviction> evicted)
    {
        while ((_bytes > bytes || _entries.Count > maxEntries) && _entries.Any(e => e != keep && e != keep2))
        {
            PrefixEntry victim = _entries.Where(e => e != keep && e != keep2)
                .OrderByDescending(e => covered?.Invoke(e.Snapshot) == true)
                .ThenBy(e => e.LastUsed)
                .First();
            Evict(victim, reason, evicted);
        }
    }

    private void RemoveWhere(Func<PrefixEntry, bool> match, EvictionReason reason, List<Eviction> evicted)
    {
        foreach (PrefixEntry e in _entries.Where(match).ToList())
        {
            Evict(e, reason, evicted);
        }
    }

    private void Evict(PrefixEntry e, EvictionReason reason, List<Eviction> evicted)
    {
        Remove(e);
        evicted.Add(new Eviction(1, e.Snapshot.Length, e.Snapshot.Bytes, reason));
        if (reason != EvictionReason.Superseded && e.Snapshot.Length >= EvictedPrefix)
        {
            _evicted.Enqueue((Hash(e.Snapshot.Main.Log), e.Snapshot.Length));
            while (_evicted.Count > EvictedKept)
            {
                _evicted.Dequeue();
            }
        }
    }

    private static ulong Hash(IReadOnlyList<int> tokens)
    {
        ulong h = 14695981039346656037UL; // FNV-1a over the first EvictedPrefix tokens
        for (int i = 0; i < EvictedPrefix; i++)
        {
            h = (h ^ (uint)tokens[i]) * 1099511628211UL;
        }
        return h;
    }
}
