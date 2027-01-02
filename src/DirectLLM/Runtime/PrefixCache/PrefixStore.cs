using DirectLLM.Model;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>A parked session state and its bookkeeping: hits, uses as a decayed count with wall-clock times from
/// the store's clock, creation time; the snapshot carries its token count, prompt length, bytes and restore points.</summary>
internal sealed class PrefixEntry(long id, SessionSnapshot snapshot, DateTimeOffset now)
{
    public long Id { get; } = id;
    public SessionSnapshot Snapshot { get; } = snapshot;

    /// <summary>A logical counter (ties and tests); the order is the score's (<see cref="PrefixStore"/>).</summary>
    public long LastUsed { get; set; }

    /// <summary>Times the entry was restored (its hit count).</summary>
    public int Restores { get; set; }

    /// <summary>When it was parked.</summary>
    public DateTimeOffset Created { get; } = now;

    /// <summary>Uses in the RAM tier: the park, each restore, and each request that reused the live state it covers.</summary>
    public UseCount Uses { get; set; } = UseCount.First(now);

    /// <summary>When the entry was parked or last used.</summary>
    public DateTimeOffset LastUsedTime => Uses.Last;

    /// <summary>A request returned to the conversation after it left the live cache: before the park
    /// (<see cref="SessionSnapshot.Returned"/>) or to this entry. A restore of a prefix that another conversation shares is
    /// no return.</summary>
    public bool Returned { get; set; } = snapshot.Returned;

    /// <summary>Whether the disk tier holds the entry's prefix up to its resume point (it is cheap to lose).</summary>
    public bool OnDisk { get; set; }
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

/// <summary>The parked session states of one engine (docs/design-prefix-cache.md, "Parked conversations") and the
/// anchors captured on prefixes ("Anchors" there): immutable host copies bounded together by
/// <see cref="BudgetBytes"/> (and the entries by <see cref="PrefixCacheOptions.MaxEntries"/>). Over the budget the
/// lowest score goes first (<see cref="PrefixScore"/>): entries the live state covers save nothing and go first,
/// then by use count, recency, the prefill they save and their bytes. Not thread-safe: used under the engine gate
/// (<see cref="Bytes"/> and <see cref="Count"/> may be read from any thread).</summary>
internal sealed class PrefixStore(long budgetBytes, PrefixCacheOptions options)
{
    private readonly List<PrefixEntry> _entries = new();
    private readonly Dictionary<UInt128, PrefixAnchor> _anchors = new();
    private readonly Queue<(UInt128 Hash, int Length)> _evicted = new();
    private readonly Queue<(UInt128 Hash, int Resume)> _gone = new();
    private readonly LinkedList<UInt128> _wanted = new();
    // By the layers: a queued write holds them, not the snapshot.
    private readonly List<(WeakReference<KvLayerState[]> Layers, long Bytes)> _dead = new();
    private long _nextId = 1;
    private long _clock;
    private long _bytes;
    private int _count;

    public PrefixCacheOptions Options { get; } = options;

    /// <summary>The most bytes the entries and anchors may hold (a ceiling, not a reservation). Lowering it does not
    /// evict; <see cref="ShrinkTo"/> and <see cref="Resize"/> do.</summary>
    public long BudgetBytes { get; set; } = budgetBytes;

    /// <summary>What the anchors may hold when the budget is smaller. The disk tier sets it: it writes a hybrid
    /// conversation's anchors, and without one it restores nothing. 0: the anchors only share the budget.</summary>
    public long AnchorFloorBytes { get; set; }

    /// <summary>The floor with a disk tier: four anchors of the 35B models.</summary>
    public const long DiskAnchorBytes = 256L << 20;

    /// <summary>The most bytes the anchors may hold.</summary>
    public long AnchorLimitBytes => Math.Max(BudgetBytes, AnchorFloorBytes);

    /// <summary>Evicts what is over the budget (the anchors' floor aside).</summary>
    public void KeepBudget(List<Eviction> evicted)
    {
        if (Over(BudgetBytes, EvictionReason.OverBudget) > 0)
        {
            ShrinkTo(BudgetBytes, null, EvictionReason.OverBudget, evicted);
        }
    }

    /// <summary>Bytes held beyond <paramref name="bytes"/>; the anchors count from where their floor ends, except when RAM
    /// is short.</summary>
    private long Over(long bytes, EvictionReason reason) => Over(Bytes, AnchorBytes, bytes, reason);

    private long Over(long held, long anchors, long bytes, EvictionReason reason) => held - bytes -
        (reason == EvictionReason.RamPressure ? 0 : Math.Min(anchors, Math.Max(0, AnchorFloorBytes - BudgetBytes)));

    /// <summary>Bytes of the entries and the anchors.</summary>
    public long Bytes => Interlocked.Read(ref _bytes);

    public int Count => Volatile.Read(ref _count);

    public IReadOnlyList<PrefixEntry> Entries => _entries;

    /// <summary>The anchors held in RAM, by chain hash.</summary>
    public IReadOnlyCollection<PrefixAnchor> Anchors => _anchors.Values;

    /// <summary>Bytes of the anchors.</summary>
    public long AnchorBytes { get; private set; }

    /// <summary>The clock of the use statistics (tests inject one).</summary>
    public TimeProvider Time { get; init; } = TimeProvider.System;

    /// <summary>The chain the store's names are hashed with (the disk folder's when a disk tier is on).</summary>
    public PrefixChain Chain { get; set; } = PrefixChain.Process;

    /// <summary>The measured rates (the score's <c>saved</c>).</summary>
    public Func<PrefixRates> Rates { get; set; } = () => PrefixRates.Default;

    /// <summary>Called with an entry that the budget or RAM pressure evicts, before its memory is released (the disk tier's
    /// trigger T4); not when a longer entry supersedes it.</summary>
    public Action<PrefixEntry, EvictionReason>? OnEviction { get; set; }

    /// <summary>Tokens compared to tell an evicted conversation's prompt (<see cref="WasEvicted"/>).</summary>
    public const int EvictedPrefix = PrefixChain.BlockTokens;

    /// <summary>Evicted conversations remembered for <see cref="WasEvicted"/>.</summary>
    private const int EvictedKept = 16;

    /// <summary>Conversations remembered for <see cref="ContinuesGone"/>: more than the sub-agents between two turns.</summary>
    private const int GoneKept = 64;

    /// <summary>Wanted positions remembered (<see cref="Want"/>).</summary>
    private const int WantedKept = 64;

    private DateTimeOffset Now => Time.GetUtcNow();

    // ------------------------------------------------------------------ memory of entries that left

    /// <summary>Frees the arrays nothing refers to any more, returns the free memory to the OS, and asks for the RAM there is
    /// (tests replace them).</summary>
    public Action Collect { get; set; } = FreeHostMemory;

    public Action Release { get; set; } = ReleaseHostMemory;

    public Func<SystemMemory.Info> Ram { get; set; } = SystemMemory.Query;

    /// <summary>Bytes of entries that left the store and that no collection has freed yet. One that a longer park replaced is
    /// as large as the conversation.</summary>
    public long DeadBytes => _dead.Sum(d => d.Bytes);

    private long _unreturned;

    /// <summary>Bytes of entries that left the store and whose commit may still be ours, collected or not: no
    /// <see cref="ReturnDead"/> has returned them yet.</summary>
    public long UnreturnedBytes => Interlocked.Read(ref _unreturned);

    /// <summary>Host bytes of entries that left and that the disk queue still holds.</summary>
    public Func<long> QueuedBytes { get; set; } = () => 0;

    /// <summary>What <see cref="ReturnDead"/> can return now: not what the disk queue holds.</summary>
    public long ReturnableBytes => Math.Max(0, UnreturnedBytes - QueuedBytes());

    /// <summary>Another collection released <paramref name="bytes"/> of them (from any thread).</summary>
    public void NoteReleased(long bytes) => Interlocked.Add(ref _unreturned, -Math.Min(bytes, UnreturnedBytes));

    /// <summary>Frees the entries that left the store, for the next park to use: a short blocking collection. What the disk
    /// writer still holds stays counted.</summary>
    public void CollectDead()
    {
        Collect();
        _dead.RemoveAll(d => !d.Layers.TryGetTarget(out _));
    }

    /// <summary>Returns the memory of the entries that left the store to the OS. The collection moves the live entries, so it
    /// takes longer the more there are: only for when RAM is short.</summary>
    public void ReturnDead()
    {
        Release();
        _dead.RemoveAll(d => !d.Layers.TryGetTarget(out _));
        Interlocked.Exchange(ref _unreturned, Math.Min(UnreturnedBytes, QueuedBytes()));
    }

    /// <summary>For the memory governor, whose checks repeat while RAM is short: <see cref="ReturnDead"/> when there is
    /// enough to return (<see cref="PrefixCacheOptions.ReleaseDeadBytes"/>), so the pause is not paid at every check.
    /// Returns the commit it gave back; <paramref name="ram"/> is then the state after it.</summary>
    public ulong ReturnDeadOnce(ref SystemMemory.Info ram)
    {
        if (ReturnableBytes < Options.ReleaseDeadBytes)
        {
            return 0;
        }
        ulong before = ram.CommitAvailable;
        ReturnDead();
        ram = Ram();
        return ram.CommitAvailable > before ? ram.CommitAvailable - before : 0;
    }

    /// <summary>Releases what entries that left still hold (<see cref="ReturnableBytes"/>), then evicts entries (the
    /// lowest score first, never <paramref name="keep"/>; each time the bytes of the least recently used one), until a park of
    /// <paramref name="bytes"/> leaves the commit headroom and the available RAM above
    /// <see cref="PrefixCacheOptions.CommitReserve"/>. Returns null when it fits, else why not. Throws when
    /// <paramref name="ct"/> ends the request: no more entries go for it.</summary>
    public string? MakeRoom(long bytes, PrefixEntry? keep, List<Eviction> evicted, CancellationToken ct)
    {
        ulong need = (ulong)bytes + Options.CommitReserve;
        SystemMemory.Info ram = Ram();
        if (ram.Total == 0)
        {
            return null; // unknown (not Windows): the budget is the only bound
        }
        // Commit headroom is the hard limit. Our mapped model pages count as available RAM: they are clean, and the OS
        // takes them back first (the cost is a few SSD reads of cold experts against a prefill).
        bool Fits(SystemMemory.Info m) => m.CommitAvailable >= need && m.Available + m.SharedWorkingSet >= need;
        // The collection is worth its pause from some size on, or when it gives what the park lacks.
        ulong there = Math.Min(ram.CommitAvailable, ram.Available + ram.SharedWorkingSet);
        if (!Fits(ram) && (ulong)ReturnableBytes >= Math.Min((ulong)Options.ReleaseDeadBytes, need - there))
        {
            ReturnDead();
            ct.ThrowIfCancellationRequested();
            ram = Ram();
        }
        while (!Fits(ram) && _entries.Any(e => e != keep))
        {
            PrefixEntry victim = _entries.Where(e => e != keep).MinBy(e => e.LastUsed)!;
            ShrinkTo(Bytes - victim.Snapshot.Bytes, keep, EvictionReason.RamPressure, evicted);
            ReturnDead();
            ct.ThrowIfCancellationRequested();
            ram = Ram();
        }
        return Fits(ram) ? null
            : $"{DiskPrefixStore.Gib((long)ram.CommitAvailable)} of commit headroom and {DiskPrefixStore.Gib((long)(ram.Available + ram.SharedWorkingSet))} of RAM available, " +
              $"{DiskPrefixStore.Gib(bytes)} needed above the {DiskPrefixStore.Gib((long)Options.CommitReserve)} reserve";
    }

    /// <summary>Frees the arrays nothing refers to any more; the heap keeps much of their commit for the next ones.
    /// Blocking, tens of milliseconds: it moves nothing.</summary>
    private static void FreeHostMemory() =>
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: false);

    /// <summary>Returns the memory of evicted entries to the OS now (their arrays are on the large object heap, which
    /// a normal collection frees but may keep committed). It moves live arrays too, about 0.2 s per GiB of them, and every
    /// thread waits.</summary>
    private static void ReleaseHostMemory() =>
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);

    /// <summary>Whether <paramref name="bytes"/> could be parked on its own (it fits the budget).</summary>
    public bool Fits(long bytes) => bytes <= BudgetBytes;

    /// <summary>Adds a parked state as the newest entry. First the entries it supersedes go (their tokens are a prefix
    /// of its tokens and it can resume where their conversation continues, <see cref="Supersedes"/>), then, while
    /// over the budget or the entry count, the lowest scores (<see cref="Trim"/>). The new entry is never evicted by its
    /// own add, nor is <paramref name="protect"/> (an entry about to be restored).</summary>
    public PrefixEntry Add(SessionSnapshot snapshot, Func<SessionSnapshot, bool>? coveredByLive, List<Eviction> evicted,
        PrefixEntry? protect = null)
    {
        snapshot.Identity ??= Identity;
        snapshot.Chain = Chain;
        var entry = new PrefixEntry(_nextId++, snapshot, Now) { LastUsed = ++_clock };
        RemoveWhere(e => e != protect && Supersedes(snapshot, e.Snapshot, Options.ContinuationSlack),
            EvictionReason.Superseded, evicted);
        _entries.Add(entry);
        Interlocked.Add(ref _bytes, snapshot.Bytes);
        _count = _entries.Count;
        foreach (PrefixAnchor a in snapshot.Anchors)
        {
            AddAnchor(a);
        }
        Trim(BudgetBytes, Options.MaxEntries, entry, protect, coveredByLive, EvictionReason.OverBudget, evicted);
        return entry;
    }

    /// <summary>Marks <paramref name="entry"/> restored (most recently used).</summary>
    public void Touch(PrefixEntry entry)
    {
        entry.LastUsed = ++_clock;
        entry.Restores++;
        entry.Uses = PrefixScore.Use(entry.Uses, Now, PrefixScore.RamHalfLife);
    }

    /// <summary>Records a use of <paramref name="entry"/> without a restore: a request reused the live state it
    /// covers.</summary>
    public void Use(PrefixEntry entry) => entry.Uses = PrefixScore.Use(entry.Uses, Now, PrefixScore.RamHalfLife);

    /// <summary>What every entry of this store can only be restored into (null in tests): parked states are stamped
    /// with it.</summary>
    public SnapshotIdentity? Identity { get; init; }

    private void Remove(PrefixEntry entry)
    {
        if (_entries.Remove(entry))
        {
            Interlocked.Add(ref _bytes, -entry.Snapshot.Bytes);
            _count = _entries.Count;
        }
    }

    // ------------------------------------------------------------------ anchors

    /// <summary>Holds <paramref name="anchor"/> in the anchor set (a second anchor of the same hash is not added: the
    /// held one is returned).</summary>
    public PrefixAnchor AddAnchor(PrefixAnchor anchor)
    {
        if (_anchors.TryGetValue(anchor.Hash, out PrefixAnchor? held))
        {
            if (held.IsAlive)
            {
                return held;
            }
            _anchors.Remove(held.Hash);
        }
        if (!anchor.IsAlive)
        {
            return anchor;
        }
        if (anchor.Uses == default)
        {
            anchor.Uses = UseCount.First(Now);
        }
        _anchors[anchor.Hash] = anchor;
        AnchorBytes += anchor.Bytes;
        Interlocked.Add(ref _bytes, anchor.Bytes);
        return anchor;
    }

    /// <summary>The live anchor held under <paramref name="hash"/>, or null.</summary>
    public PrefixAnchor? FindAnchor(UInt128 hash) =>
        _anchors.TryGetValue(hash, out PrefixAnchor? a) && a.IsAlive ? a : null;

    /// <summary>Records a resume at <paramref name="anchor"/>.</summary>
    public void UseAnchor(PrefixAnchor anchor) => anchor.Uses = PrefixScore.Use(anchor.Uses, Now, PrefixScore.RamHalfLife);

    /// <summary>Releases <paramref name="anchor"/> and drops it from the set.</summary>
    public void DropAnchor(PrefixAnchor anchor)
    {
        if (_anchors.TryGetValue(anchor.Hash, out PrefixAnchor? held) && ReferenceEquals(held, anchor))
        {
            _anchors.Remove(anchor.Hash);
            AnchorBytes -= anchor.Bytes;
            Interlocked.Add(ref _bytes, -anchor.Bytes);
        }
        anchor.Release();
    }

    private readonly Dictionary<PrefixAnchor, int> _live = new(ReferenceEqualityComparer.Instance);

    /// <summary>A live conversation holds <paramref name="anchor"/> (each session keeps its own list; the store only
    /// needs to know that it is in use).</summary>
    public void HoldLive(PrefixAnchor anchor) => _live[anchor] = _live.GetValueOrDefault(anchor) + 1;

    /// <summary>A live conversation no longer holds <paramref name="anchor"/>.</summary>
    public void ReleaseLive(PrefixAnchor anchor)
    {
        if (_live.TryGetValue(anchor, out int n))
        {
            if (n <= 1)
            {
                _live.Remove(anchor);
            }
            else
            {
                _live[anchor] = n - 1;
            }
        }
    }

    /// <summary>Remembers that a lookup found KV up to the prefix named <paramref name="hash"/> but no anchor near it:
    /// the next prefill that passes through it takes one (<see cref="AnchorKind.Wanted"/>).</summary>
    public void Want(UInt128 hash)
    {
        if (_wanted.Contains(hash))
        {
            return;
        }
        _wanted.AddLast(hash);
        while (_wanted.Count > WantedKept)
        {
            _wanted.RemoveFirst();
        }
    }

    /// <summary>Whether <paramref name="hash"/> is a wanted position.</summary>
    public bool IsWanted(UInt128 hash) => _wanted.Contains(hash);

    /// <summary>Forgets a wanted position (an anchor was taken there).</summary>
    public void Unwant(UInt128 hash) => _wanted.Remove(hash);

    // ------------------------------------------------------------------ eviction

    /// <summary>Evicts entries and anchors until they hold at most <paramref name="bytes"/>, the lowest score first,
    /// keeping <paramref name="keep"/> (null: none). Returns the bytes freed.</summary>
    public long ShrinkTo(long bytes, PrefixEntry? keep, EvictionReason reason, List<Eviction> evicted,
        Func<SessionSnapshot, bool>? coveredByLive = null)
    {
        long before = Bytes;
        Trim(bytes, Options.MaxEntries, keep, null, coveredByLive, reason, evicted);
        return before - Bytes;
    }

    /// <summary>Sets the budget to <paramref name="bytes"/> and evicts what is over it, the newest entry only when it
    /// alone is. Returns the bytes freed.</summary>
    public long Resize(long bytes, List<Eviction> evicted)
    {
        PrefixEntry? keep = Newest is { } newest && newest.Snapshot.Bytes <= bytes ? newest : null;
        BudgetBytes = bytes; // first: the anchors' floor (AnchorFloorBytes) depends on it
        return ShrinkTo(bytes, keep, EvictionReason.OverBudget, evicted);
    }

    /// <summary>The newest entry (the most recently parked or restored), or null.</summary>
    public PrefixEntry? Newest => _entries.Count == 0 ? null : _entries.MaxBy(e => e.LastUsed);

    /// <summary>Drops every entry and anchor.</summary>
    public void Clear(EvictionReason reason, List<Eviction> evicted)
    {
        RemoveWhere(_ => true, reason, evicted);
        foreach (PrefixAnchor a in _anchors.Values.ToList())
        {
            DropAnchor(a);
        }
    }

    /// <summary>Whether a conversation evicted from the store had the same first block as <paramref name="prompt"/>
    /// (named by the chain hash at <see cref="EvictedPrefix"/>), so the request lost a prefix it would have
    /// matched; its length, else 0.</summary>
    public int WasEvicted(IReadOnlyList<int> prompt, Func<int, ulong>? mediaKey = null)
    {
        if (prompt.Count < EvictedPrefix || _evicted.Count == 0)
        {
            return 0;
        }
        int[] head = prompt.Take(EvictedPrefix).ToArray();
        UInt128 hash = Chain.At(head, mediaKey, [EvictedPrefix])[0];
        foreach ((UInt128 h, int length) in _evicted)
        {
            if (h == hash)
            {
                return length;
            }
        }
        return 0;
    }

    /// <summary>Whether a prompt of <paramref name="length"/> tokens with the chain hashes <paramref name="hashAt"/> goes on
    /// with an evicted or dropped conversation from where its next turn resumes (<see cref="RememberGone"/>), past the
    /// <paramref name="kept"/> tokens that are still there.</summary>
    public bool ContinuesGone(int kept, int length, Func<int, UInt128> hashAt) =>
        _gone.Any(e => e.Resume > kept && e.Resume <= length && hashAt(e.Resume) == e.Hash);

    /// <summary>Remembers a conversation that is kept nowhere in memory any more by the hash at <paramref name="resume"/>, where
    /// its next turn resumes (<see cref="SessionSnapshot.ResumeLength"/>). Not when that is before the end of its prompt of
    /// <paramref name="prompt"/> tokens (0: unknown): the prefill was cancelled, and what there is of it may be a system prompt
    /// that every sub-agent shares.</summary>
    public void RememberGone(ReadOnlySpan<int> tokens, Func<int, ulong>? mediaKey, int resume, int prompt)
    {
        if (resume <= 0 || resume < (prompt > 0 ? prompt : tokens.Length) - 2 * Session.RecurrentCheckpointTail)
        {
            return;
        }
        _gone.Enqueue((Chain.At(tokens, mediaKey, [resume])[0], resume));
        while (_gone.Count > GoneKept)
        {
            _gone.Dequeue();
        }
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

    /// <summary>Seconds the RAM tier saves by holding <paramref name="e"/>: its prefill (or, when the disk holds it,
    /// the disk read) minus the upload; nearly 0 for an entry the live state covers.</summary>
    private static double Saved(PrefixEntry e, bool covered, PrefixRates r)
    {
        if (covered)
        {
            return 1e-9;
        }
        SessionSnapshot s = e.Snapshot;
        double without = e.OnDisk && r.DiskBytesPerSecond is { } disk
            ? PrefixScore.Transfer(s.Bytes, Math.Min(disk, r.UploadBytesPerSecond), r.DiskLatencySeconds)
            : PrefixScore.Prefill(s.SettledLength(s.Length), r.PrefillTokensPerSecond);
        // Never below a small positive figure, and above any covered entry's.
        return Math.Max(1e-6, without - PrefixScore.Transfer(s.Bytes, r.UploadBytesPerSecond));
    }

    /// <summary>Seconds the RAM tier saves by holding anchor <paramref name="a"/>: the prefill from the previous resume
    /// point (at most a grid step) or, when the disk holds it, the disk read; minus the upload.</summary>
    private static double Saved(PrefixAnchor a, PrefixRates r)
    {
        double without = a.OnDisk && r.DiskBytesPerSecond is { } disk
            ? PrefixScore.Transfer(a.Bytes, Math.Min(disk, r.UploadBytesPerSecond), r.DiskLatencySeconds)
            : PrefixScore.Prefill(Math.Min(a.Position, PrefixAnchor.GridTokens), r.PrefillTokensPerSecond);
        return Math.Max(1e-6, without - PrefixScore.Transfer(a.Bytes, r.UploadBytesPerSecond));
    }

    /// <summary>Whether some entry or live conversation can use <paramref name="a"/> (its KV rows are there), or the
    /// disk holds it.</summary>
    private bool Reachable(PrefixAnchor a) =>
        a.OnDisk || _live.ContainsKey(a) || _entries.Any(e => e.Snapshot.Anchors.Contains(a));

    private void Trim(long bytes, int maxEntries, PrefixEntry? keep, PrefixEntry? keep2,
        Func<SessionSnapshot, bool>? covered, EvictionReason reason, List<Eviction> evicted)
    {
        DropUnreachableAnchors();
        if (Over(bytes, reason) <= 0 && _entries.Count <= maxEntries)
        {
            return;
        }
        PrefixRates rates = Rates();
        DateTimeOffset now = Now;
        var entries = _entries.ToList();
        var anchors = _anchors.Values.ToList();
        var views = new List<ScoreView>(entries.Count + anchors.Count);
        foreach (PrefixEntry e in entries)
        {
            views.Add(new ScoreView(e.Uses, Saved(e, covered?.Invoke(e.Snapshot) == true, rates), e.Snapshot.Bytes,
                Pinned: e == keep || e == keep2));
        }
        foreach (PrefixAnchor a in anchors)
        {
            // The anchors of a pinned entry stay with it.
            bool pinned = (keep?.Snapshot.Anchors.Contains(a) ?? false) || (keep2?.Snapshot.Anchors.Contains(a) ?? false);
            views.Add(new ScoreView(a.Uses, Saved(a, rates), a.Bytes, Pinned: pinned));
        }
        // What goes, in the order of the scores; then the entries first, which go to disk with their anchors.
        var goneEntries = new List<PrefixEntry>();
        var goneAnchors = new List<PrefixAnchor>();
        (long held, long heldAnchors, int count) = (Bytes, AnchorBytes, _entries.Count);
        foreach (int i in PrefixScore.EvictionOrder(views, now, PrefixScore.RamHalfLife))
        {
            bool over = Over(held, heldAnchors, bytes, reason) > 0;
            if (!over && count <= maxEntries)
            {
                break;
            }
            if (i < entries.Count)
            {
                goneEntries.Add(entries[i]);
                held -= entries[i].Snapshot.Bytes;
                count--;
            }
            else if (over)
            {
                PrefixAnchor a = anchors[i - entries.Count];
                goneAnchors.Add(a);
                held -= a.Bytes;
                heldAnchors -= a.Bytes;
            }
        }
        foreach (PrefixEntry e in goneEntries)
        {
            Evict(e, reason, evicted);
        }
        foreach (PrefixAnchor a in goneAnchors)
        {
            DropAnchor(a);
        }
        DropUnreachableAnchors();
    }

    /// <summary>Drops the anchors nothing can use any more (no entry, live conversation or disk holds their KV).</summary>
    public void DropUnreachableAnchors()
    {
        foreach (PrefixAnchor a in _anchors.Values.Where(a => !Reachable(a)).ToList())
        {
            DropAnchor(a);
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
        if (reason != EvictionReason.Superseded)
        {
            OnEviction?.Invoke(e, reason);
        }
        Remove(e);
        _dead.Add((new WeakReference<KvLayerState[]>(e.Snapshot.Main.Layers), e.Snapshot.Bytes));
        Interlocked.Add(ref _unreturned, e.Snapshot.Bytes);
        evicted.Add(new Eviction(1, e.Snapshot.Length, e.Snapshot.Bytes, reason));
        if (reason != EvictionReason.Superseded && e.Snapshot.Length >= EvictedPrefix)
        {
            SessionSnapshot s = e.Snapshot;
            Func<int, ulong>? key = s.Main.Keys is null ? null : s.MediaKey;
            _evicted.Enqueue((Chain.At(s.Tokens[..EvictedPrefix], key, [EvictedPrefix])[0], s.Length));
            while (_evicted.Count > EvictedKept)
            {
                _evicted.Dequeue();
            }
            RememberGone(s.Tokens, key, s.ResumeLength, s.WholePromptLength);
        }
    }
}
