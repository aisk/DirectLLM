using System.Diagnostics;
using System.Runtime.InteropServices;
using DirectLLM.Model;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Runtime;

/// <summary>What the prefix cache did for one request (copied into its <see cref="GenerationStats"/>).</summary>
internal readonly record struct PrefixEvent
{
    public PrefixSource Source { get; init; }
    public int RestoredTokens { get; init; }
    public long RestoredBytes { get; init; }
    public int ParkedTokens { get; init; }
    public long ParkedBytes { get; init; }
    public int EvictedEntries { get; init; }
    public long EvictedTokens { get; init; }
    public int LostTokens { get; init; }
    public double SwapSeconds { get; init; }
    public int HeldTokens { get; init; }
    public long HeldBytes { get; init; }
    public int AnchorTokens { get; init; }
    public double DiskReadSeconds { get; init; }
    public long WrittenBytes { get; init; }
}

// Session: the prefix cache's decision at the start of a turn
// (docs/design-prefix-cache.md, "The park and restore rule") and its anchors ("Anchors" there).
public sealed partial class Session
{
    /// <summary>The prompt of the running <see cref="Sync"/> with its chain hashes (null without a prefix cache).</summary>
    private PromptChain? _prompt;

    /// <summary>Media of the prompt a state assembled from disk is restored for (its M-RoPE positions come from it).</summary>
    private PromptMedia? _restoreMedia;

    /// <summary>Anchors on the live cache's prefix (positions up to its length), ascending: resume points beside the
    /// recurrent checkpoints, held in the store's anchor set.</summary>
    private List<PrefixAnchor> _anchors = [];

    /// <summary>What a prompt finds: the live state, the candidates it could be restored from and the policy's choice.</summary>
    private readonly record struct Lookup(LiveView Live, List<EntryView> Entries, List<PrefixEntry> Covering,
        DiskCandidate? Disk, int BestCommon, bool CachePrompt, PrefixDecision Decision)
    {
        /// <summary>The most tokens of the prompt an entry keeps.</summary>
        public int BestEntryKeep => Entries.Count == 0 ? 0 : Entries.Max(e => e.Keep);

        /// <summary>The tokens the live state loses.</summary>
        public int Lost => Live.Length - (Decision.RestoreEntryId != 0 || !CachePrompt ? 0 : Live.Keep);
    }

    /// <summary>Host bytes a park of the live state would take (an estimate).</summary>
    private long ParkBytes() =>
        _kv.Length == 0 ? 0 : _kv.SaveBytes(_kv.Length) + (_spec?.Kv.SaveBytes(_spec.Kv.Length) ?? 0);

    /// <summary>Compares the prompt with the live state, the held conversation, the parked ones and the disk, and asks
    /// <see cref="PrefixCachePolicy.Decide"/>.</summary>
    private Lookup Look(PrefixStore store, ReadOnlySpan<int> prompt, PromptMedia? media, int lcp, bool cachePrompt)
    {
        PrefixCacheOptions o = store.Options;
        _divergence = 0;
        int n = prompt.Length;
        int common = Math.Min(lcp, n - 1);
        var entries = new List<EntryView>(store.Count + 2);
        int bestCommon = common;
        // Diverged: the prompt shares a prefix with a state and leaves it before that state's prompt ends (not a
        // continuation): two conversations met there (T2's second sighting).
        if (common < _livePromptLength - o.ContinuationSlack && common < _kv.Length)
        {
            _divergence = common;
        }
        if (_held is { } held)
        {
            int c = Math.Min(CommonPrefix(held.Kv, prompt, media), n - 1);
            bestCommon = Math.Max(bestCommon, c);
            if (c < held.PromptLength - o.ContinuationSlack && c < held.Kv.Length)
            {
                // Another conversation on the same prefix: going back would cut the held one down to it.
                _divergence = Math.Max(_divergence, c);
            }
            else
            {
                entries.Add(new EntryView(HeldEntryId, Math.Max(held.Kv.SettledLength(c), AnchorAt(held.Anchors, c)?.Position ?? 0)));
            }
        }
        foreach (PrefixEntry e in store.Entries)
        {
            int c = Math.Min(CommonPrefix(e.Snapshot, prompt, media), n - 1);
            bestCommon = Math.Max(bestCommon, c);
            if (c < Math.Min(e.Snapshot.Length, Math.Max(e.Snapshot.PromptLength, 1)) - o.ContinuationSlack)
            {
                _divergence = Math.Max(_divergence, c);
            }
            entries.Add(new EntryView(e.Id, e.Snapshot.SettledLength(c)));
        }
        List<PrefixEntry> covering = _kv.Length > 0
            ? store.Entries.Where(e => CoversLive(e.Snapshot, o.ContinuationSlack)).ToList()
            : [];
        int liveKeep = Math.Max(_kv.SettledLength(common), LiveAnchorAt(common)?.Position ?? 0);
        var live = new LiveView(_kv.Length, liveKeep, common, _livePromptLength, ParkBytes(), covering.Count > 0);
        DiskCandidate? disk = cachePrompt
            ? PlanDisk(store, Math.Max(liveKeep, entries.Count == 0 ? 0 : entries.Max(e => e.Keep)), n)
            : null;
        if (disk is { } dc)
        {
            entries.Add(new EntryView(DiskEntryId, dc.Position));
        }
        PrefixDecision d = PrefixCachePolicy.Decide(live, entries, cachePrompt, store.BudgetBytes, o);
        return new Lookup(live, entries, covering, disk, bestCommon, cachePrompt, d);
    }

    private static PrefixEntry? Target(PrefixStore store, in Lookup l)
    {
        long id = l.Decision.RestoreEntryId;
        return id <= 0 ? null : store.Entries.First(e => e.Id == id);
    }

    /// <summary>Under the gate, in <see cref="Sync"/> before the truncation: goes back to the held conversation when the
    /// prompt continues it, keeps the live state when the prompt would throw away a conversation worth keeping
    /// (<see cref="Displace"/>), and restores an entry that keeps more of the prompt than the live state
    /// (<see cref="PrefixCachePolicy.Decide"/>). Returns the common prefix of the prompt and the live cache afterwards
    /// (0 when <paramref name="cachePrompt"/> is false). <paramref name="maxTokens"/>: the request's reply limit;
    /// <paramref name="ct"/> also ends a write to disk that the request waits for.</summary>
    private int ConsultPrefixCache(PrefixStore store, IReadOnlyList<int> tokens, PromptMedia? media, int lcp,
        bool cachePrompt, int? maxTokens, CancellationToken ct)
    {
        _restoreMedia = null;
        _restoredFromDisk = false;
        int n = tokens.Count;
        ReadOnlySpan<int> prompt = AsSpan(tokens, out int[]? copy);
        var evicted = new List<Eviction>();
        var ev = new PrefixEvent();
        var sw = Stopwatch.StartNew();
        Lookup l = Look(store, prompt, media, lcp, cachePrompt);
        bool mayHold = true;
        if (_held is not null)
        {
            bool back = l.Decision.RestoreEntryId == HeldEntryId;
            string? tooLarge = back ? null : SideKvRefusal(store, SidePositions(n, maxTokens, RestoreLength(store, l)));
            mayHold = tooLarge is null;
            if (tooLarge is not null && cachePrompt && l.Decision.RestoreEntryId == 0 && l.Live.Keep >= store.Options.MinRestoreGain)
            {
                // The request goes on with the conversation in the temporary KV: that one stays where it is.
                GiveWay(n, tooLarge, evicted, ref ev, ct);
                l = Look(store, prompt, media, LiveCommonPrefix(tokens, media), cachePrompt);
            }
            else if (back || tooLarge is not null)
            {
                if (tooLarge is not null)
                {
                    _engine.Log($"prefix-cache: the request takes the held conversation's place ({tooLarge})");
                }
                if (_kv.Length >= store.Options.MinParkTokens)
                {
                    ParkCurrent(store, Target(store, l), evicted, ref ev, ct);
                }
                ReturnToHeld();
                l = Look(store, prompt, media, LiveCommonPrefix(tokens, media), cachePrompt);
            }
        }
        if (l.Decision.ParkLive || l.Decision.NotParked == NotParked.OverBudget)
        {
            int positions = SidePositions(n, maxTokens, RestoreLength(store, l));
            if (Displace(store, l, mayHold && _held is null ? positions : null, evicted, ref ev, ct))
            {
                l = Look(store, prompt, media, 0, cachePrompt); // against the empty temporary KV
            }
        }
        PrefixDecision d = l.Decision;
        PrefixEntry? target = Target(store, l);
        (List<EntryView> entries, int liveKeep, int bestCommon) = (l.Entries, l.Live.Keep, l.BestCommon);
        if (target is not null)
        {
            double t0 = sw.Elapsed.TotalSeconds;
            try
            {
                Resume(target.Snapshot);
                _displaced = true;
                store.Touch(target);
                ev = ev with { Source = PrefixSource.Restored, RestoredBytes = target.Snapshot.Bytes };
            }
            catch (Exception e) when (e is not Gpu.DeviceRemovedException)
            {
                // The live cache is empty (Resume cleared it): the whole prompt is prefilled; the entry stays.
                _engine.LogWarning($"prefix-cache: restoring {target.Snapshot.Length} tokens failed ({e.Message}); " +
                                   "reading the prompt again");
            }
            _restoreSeconds = sw.Elapsed.TotalSeconds - t0;
            _restoreLength = target.Snapshot.Length;
        }
        else if (d.RestoreEntryId == DiskEntryId)
        {
            ev = RestoreFromDisk(store, l.Disk!.Value, prompt, media, liveKeep, ev, ct);
        }
        else if (cachePrompt && liveKeep > 0)
        {
            // The request reuses the live state: a use of the entries that hold it.
            foreach (PrefixEntry e in l.Covering)
            {
                store.Use(e);
            }
        }
        if (cachePrompt && _kv.IsRecurrent)
        {
            int resumed = target is not null ? entries.First(e => e.Id == target.Id).Keep
                : _restoredFromDisk ? _kv.Length : 0;
            WantAnchor(store, bestCommon, Math.Max(liveKeep, resumed));
        }
        ev = ev with
        {
            HeldTokens = Held.Tokens,
            HeldBytes = Held.Bytes,
            SwapSeconds = sw.Elapsed.TotalSeconds,
            EvictedEntries = evicted.Count(x => x.Reason != EvictionReason.Superseded),
            EvictedTokens = evicted.Where(x => x.Reason != EvictionReason.Superseded).Sum(x => x.Tokens),
        };
        LogEvictions(evicted);
        int result = cachePrompt ? LiveCommonPrefix(tokens, media) : 0;
        NoteReturn(result, store.Options.ContinuationSlack);
        if (target is not null && _returned)
        {
            bool first = !target.Returned;
            target.Returned = true;
            QueueReturnedTo(target, first);
        }
        if (!_returned && cachePrompt && _prompt is { } whole && store.ContinuesGone(result, n, whole.HashAt))
        {
            _returned = true; // read again after it was evicted or dropped
        }
        if (result < PrefixStore.EvictedPrefix && cachePrompt)
        {
            ev = ev with { LostTokens = store.WasEvicted(tokens, media is null ? null : media.KeyAt) };
            if (ev.LostTokens > 0)
            {
                _engine.Log($"prefix-cache: lost {ev.LostTokens} tokens: this prompt continues a conversation that was parked and evicted");
            }
        }
        _lastPrefix = ev;
        GC.KeepAlive(copy);
        return result;
    }

    /// <summary>The live conversation left the live cache before (held, parked or written to disk).</summary>
    private bool _displaced;

    /// <summary>A request returned to it after that, so it is likely to be needed again (T6). Going on turn after turn while it
    /// stays live does not show that: a sub-agent's tool loop does the same, and ends.</summary>
    private bool _returned;

    /// <summary>The next prompt shares <paramref name="common"/> tokens with the live state: a return to it when it goes on past
    /// the last prompt's end, another conversation when it leaves it before.</summary>
    private void NoteReturn(int common, int slack)
    {
        bool continues = common > 0 && common >= _livePromptLength - slack;
        _displaced &= continues;
        _returned = continues && (_returned || _displaced);
    }

    /// <summary>When the KV rows of the prompt reach <paramref name="kvReach"/> but the state can only resume at
    /// <paramref name="resume"/>, far below: remembers the block boundary at or below the reach as wanted, so the
    /// prefill that follows (which passes through it) takes an anchor there and the next divergence there costs
    /// nothing (docs/design-prefix-cache.md, "Anchors", "Wanted").</summary>
    private void WantAnchor(PrefixStore store, int kvReach, int resume)
    {
        int q = kvReach / PrefixChain.BlockTokens * PrefixChain.BlockTokens;
        if (_prompt is null || q < PrefixAnchor.MinPosition || q - resume < store.Options.MinRestoreGain)
        {
            return;
        }
        store.Want(_prompt.HashAt(q));
    }

    /// <summary>Where the last <see cref="Sync"/>'s reused tokens came from (tests).</summary>
    internal PrefixSource LastPrefixSource => _lastPrefix.Source;

    /// <summary>Seconds of the last restore (for its log line, written once the kept length is known).</summary>
    private double _restoreSeconds;

    /// <summary>The length of the last restored entry (for its log line).</summary>
    private int _restoreLength;

    /// <summary>The length of the state the prompt would be restored from into an empty cache, 0 when none is worth it.</summary>
    private static int RestoreLength(PrefixStore store, in Lookup l)
    {
        EntryView best = l.Entries.Where(e => e.Id != HeldEntryId).OrderByDescending(e => e.Keep).FirstOrDefault();
        return best.Keep < store.Options.MinRestoreGain ? 0
            : best.Id == DiskEntryId ? best.Keep : store.Entries.First(e => e.Id == best.Id).Snapshot.Length;
    }

    /// <summary>The request makes the live state lose a conversation worth keeping: the steps that can keep it, in order,
    /// until one does: hold it in VRAM and run the request in a temporary KV of <paramref name="sidePositions"/>
    /// positions (null: not now), then those of <see cref="KeepOrDrop"/>. True when it was held: the current state is an
    /// empty cache then, and the lookup is stale. A state that an entry covers does not get here: its copy in RAM brings it
    /// back without a page of the expert cache.</summary>
    private bool Displace(PrefixStore store, in Lookup l, int? sidePositions, List<Eviction> evicted, ref PrefixEvent ev,
        CancellationToken ct)
    {
        var refused = new List<string>();
        if (sidePositions is { } positions && PrefersHold(store, l))
        {
            if (TryHold(store, positions) is not { } notHeld)
            {
                return true;
            }
            refused.Add($"not held in VRAM ({notHeld})");
        }
        KeepOrDrop(store, l.Live.Bytes, l.Lost, Target(store, l), refused, evicted, ref ev, ct);
        return false;
    }

    /// <summary>The steps that keep the current state outside VRAM, for every conversation that leaves it (displaced, or held
    /// and giving way): park it in RAM, write it to disk while the request waits (<see cref="SpillLive"/>, which
    /// <paramref name="ct"/> ends with an exception, the state still live). When none can, it is dropped,
    /// with one log line that gives the reasons in <paramref name="refused"/> and of every step here.
    /// <paramref name="lost"/>: the tokens that are lost then. Returns whether it was kept; without
    /// <paramref name="mayDrop"/> the caller keeps it where it is when it was not.</summary>
    private bool KeepOrDrop(PrefixStore store, long bytes, int lost, PrefixEntry? target, List<string> refused,
        List<Eviction> evicted, ref PrefixEvent ev, CancellationToken ct, bool spill = true, bool mayDrop = true)
    {
        string? notParked = bytes > store.BudgetBytes ? OverBudget(bytes, store) : ParkLive(store, bytes, target, evicted, ref ev, ct);
        if (notParked is null)
        {
            return true;
        }
        refused.Add($"not parked ({notParked})");
        if ((spill ? SpillLive(ref ev, ct) : "no time for it") is not { } notWritten)
        {
            return true;
        }
        refused.Add($"not written to disk ({notWritten})");
        if (mayDrop)
        {
            store.RememberGone(_kv.History(_kv.Length), _kv.HasMedia ? _kv.MediaKey : null, LiveResumeLength(), _livePromptLength);
        }
        _engine.Log($"prefix-cache: {(mayDrop ? "dropped" : "still holding")} {lost} tokens: {string.Join("; ", refused)}");
        return false;
    }

    private static string OverBudget(long bytes, PrefixStore store) => store.BudgetBytes == 0 ? "no RAM for it" : $"{Gib(bytes)} is over the {Gib(store.BudgetBytes)} budget";

    /// <summary>Parks the live state as the newest entry, after making room for it in RAM (<see cref="MakeRoom"/>);
    /// <paramref name="target"/> (the entry about to be restored) is not evicted. Returns null, or why it is not
    /// parked.</summary>
    private string? ParkLive(PrefixStore store, long bytes, PrefixEntry? target, List<Eviction> evicted, ref PrefixEvent ev,
        CancellationToken ct)
    {
        var sw = Stopwatch.StartNew();
        if (MakeRoom(store, bytes, target, evicted, ct) is { } refusal)
        {
            return refusal;
        }
        double room = sw.Elapsed.TotalSeconds;
        (int gen0, int gen1, int gen2) = (GC.CollectionCount(0), GC.CollectionCount(1), GC.CollectionCount(2));
        (TimeSpan paused, long allocated) = (GC.GetTotalPauseDuration(), GC.GetTotalAllocatedBytes());
        sw.Restart();
        SessionSnapshot snapshot;
        try
        {
            snapshot = Park();
        }
        catch (OutOfMemoryException e)
        {
            store.BudgetBytes /= 2;
            _engine.LogWarning($"prefix-cache: out of memory while parking; the budget is now {Gib(store.BudgetBytes)}");
            return e.Message;
        }
        double seconds = sw.Elapsed.TotalSeconds;
        string memory = $"{(GC.GetTotalAllocatedBytes() - allocated) >> 20} MiB allocated, collections " +
                        $"{GC.CollectionCount(0) - gen0}/{GC.CollectionCount(1) - gen1}/{GC.CollectionCount(2) - gen2} (gen 0/1/2), " +
                        $"{(GC.GetTotalPauseDuration() - paused).TotalMilliseconds:F0} ms paused";
        store.Add(snapshot, null, evicted, target);
        _engine.CollectDeadWhenIdle();
        _engine.Log($"prefix-cache: parked {snapshot.Length} tokens ({snapshot.Bytes >> 20} MiB, " +
                    $"{seconds:F2} s); {store.Count} {(store.Count == 1 ? "entry" : "entries")}, " +
                    $"{store.Bytes / (double)(1L << 30):F1} of {Gib(store.BudgetBytes)}");
        _engine.Log($"prefix-cache: memory of that park: {memory}; {room:F2} s to make room, " +
                    $"{store.DeadBytes >> 20} MiB of entries that left not collected yet");
        ev = ev with { ParkedTokens = snapshot.Length, ParkedBytes = snapshot.Bytes };
        return null;
    }

    /// <summary>Releases what entries that left still hold (<see cref="PrefixStore.ReturnableBytes"/>), then evicts entries (the
    /// lowest score first, never <paramref name="keep"/>; each time the bytes of the least recently used one), until a park of <paramref name="bytes"/> leaves the commit headroom and the
    /// available RAM above <see cref="PrefixCacheOptions.CommitReserve"/>. Returns null when it fits, else why not. Throws when <paramref name="ct"/> ends
    /// the request: no more entries go for it.</summary>
    internal static string? MakeRoom(PrefixStore store, long bytes, PrefixEntry? keep, List<Eviction> evicted, CancellationToken ct)
    {
        ulong need = (ulong)bytes + store.Options.CommitReserve;
        SystemMemory.Info ram = store.Ram();
        if (ram.Total == 0)
        {
            return null; // unknown (not Windows): the budget is the only bound
        }
        // Commit headroom is the hard limit. Our mapped model pages count as available RAM: they are clean, and the OS
        // takes them back first (the cost is a few SSD reads of cold experts against a prefill).
        bool Fits(SystemMemory.Info m) => m.CommitAvailable >= need && m.Available + m.SharedWorkingSet >= need;
        // The collection is worth its pause from some size on, or when it gives what the park lacks.
        ulong there = Math.Min(ram.CommitAvailable, ram.Available + ram.SharedWorkingSet);
        if (!Fits(ram) && (ulong)store.ReturnableBytes >= Math.Min((ulong)store.Options.ReleaseDeadBytes, need - there))
        {
            store.ReturnDead();
            ct.ThrowIfCancellationRequested();
            ram = store.Ram();
        }
        while (!Fits(ram) && store.Entries.Any(e => e != keep))
        {
            PrefixEntry victim = store.Entries.Where(e => e != keep).MinBy(e => e.LastUsed)!;
            store.ShrinkTo(store.Bytes - victim.Snapshot.Bytes, keep, EvictionReason.RamPressure, evicted);
            store.ReturnDead();
            ct.ThrowIfCancellationRequested();
            ram = store.Ram();
        }
        return Fits(ram) ? null
            : $"{Gib((long)ram.CommitAvailable)} of commit headroom and {Gib((long)(ram.Available + ram.SharedWorkingSet))} of RAM available, " +
              $"{Gib(bytes)} needed above the {Gib((long)store.Options.CommitReserve)} reserve";
    }

    /// <summary>Frees the arrays nothing refers to any more; the heap keeps much of their commit for the next ones.
    /// Blocking, tens of milliseconds: it moves nothing.</summary>
    internal static void FreeHostMemory() =>
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: false);

    /// <summary>Returns the memory of evicted entries to the OS now (their arrays are on the large object heap, which
    /// a normal collection frees but may keep committed). It moves live arrays too, about 0.2 s per GiB of them, and every
    /// thread waits.</summary>
    internal static void ReleaseHostMemory() =>
        GC.Collect(GC.MaxGeneration, GCCollectionMode.Aggressive, blocking: true, compacting: true);

    private void LogEvictions(List<Eviction> evicted)
    {
        foreach (IGrouping<EvictionReason, Eviction> g in evicted.GroupBy(e => e.Reason))
        {
            int count = g.Count();
            string reason = g.Key switch
            {
                EvictionReason.Superseded => "superseded",
                EvictionReason.RamPressure => "RAM pressure",
                _ => "over budget",
            };
            _engine.Log($"prefix-cache: evicted {count} {(count == 1 ? "entry" : "entries")} ({g.Sum(e => e.Tokens)} " +
                        $"tokens, {g.Sum(e => e.Bytes) >> 20} MiB): {reason}");
        }
    }

    /// <summary>Logs the restore once <see cref="Sync"/> knows how many tokens it kept.</summary>
    private void LogRestore(int kept)
    {
        if (_lastPrefix.Source == PrefixSource.Disk)
        {
            _lastPrefix = _lastPrefix with { RestoredTokens = kept };
            _engine.Log(DiskRestoreLine(kept));
        }
        else if (_lastPrefix.Source == PrefixSource.Restored)
        {
            _lastPrefix = _lastPrefix with { RestoredTokens = kept };
            _engine.Log($"prefix-cache: restored {kept} of {_restoreLength} tokens from RAM ({_lastPrefix.RestoredBytes >> 20} MiB, " +
                        $"{_restoreSeconds:F2} s)");
        }
    }

    /// <summary>Whether <paramref name="entry"/> holds the whole live state: its tokens start with the live log and it
    /// can resume where the live conversation continues (<see cref="PrefixStore.Supersedes"/>).</summary>
    private bool CoversLive(SessionSnapshot entry, int slack)
    {
        int length = _kv.Length;
        if (entry.Length < length || !entry.Tokens[..length].SequenceEqual(_kv.History(length)))
        {
            return false;
        }
        for (int i = 0; i < length; i++)
        {
            if (entry.MediaKey(i) != _kv.MediaKey(i))
            {
                return false;
            }
        }
        int need = Math.Min(length, _livePromptLength > 0 ? _livePromptLength : length) - slack;
        return entry.SettledLength(length) >= need;
    }

    /// <summary>The common prefix of a parked state and a prompt: token ids, and the media key of image placeholders.</summary>
    private static int CommonPrefix(SessionSnapshot s, ReadOnlySpan<int> prompt, PromptMedia? media)
    {
        int lcp = s.Tokens.CommonPrefixLength(prompt);
        if (media is null && s.Main.Keys is null)
        {
            return lcp;
        }
        for (int i = 0; i < lcp; i++)
        {
            if (s.MediaKey(i) != (media?.KeyAt(i) ?? 0))
            {
                return i;
            }
        }
        return lcp;
    }

    /// <summary>The common prefix of a cache in VRAM and a prompt, like that of a parked state.</summary>
    private static int CommonPrefix(KvCache kv, ReadOnlySpan<int> prompt, PromptMedia? media)
    {
        int lcp = kv.History(kv.Length).CommonPrefixLength(prompt);
        for (int i = 0; i < lcp; i++)
        {
            if (kv.MediaKey(i) != (media?.KeyAt(i) ?? 0))
            {
                return i;
            }
        }
        return lcp;
    }

    private static ReadOnlySpan<int> AsSpan(IReadOnlyList<int> tokens, out int[]? copy)
    {
        copy = null;
        switch (tokens)
        {
            case int[] a:
                return a;
            case Prompt p:
                return p.Span;
            case List<int> l:
                return CollectionsMarshal.AsSpan(l);
            default:
                copy = tokens.ToArray();
                return copy;
        }
    }

    private static string Gib(long bytes) => $"{bytes / (double)(1L << 30):F1} GiB";

    // ------------------------------------------------------------------ anchors

    /// <summary>A position where the prefill ends a batch to take an anchor.</summary>
    private readonly record struct Cut(int Position, AnchorKind Kind);

    /// <summary>The anchor positions in (<paramref name="from"/>, <paramref name="until"/>) of the running prompt
    /// (docs/design-prefix-cache.md, "Anchors"): its template marks and the grid snapped down to block boundaries, and
    /// the block boundaries the store wants; none below <see cref="PrefixAnchor.MinPosition"/>, none when neither RAM nor
    /// disk keeps prefixes or with anchors off.</summary>
    private List<Cut> AnchorCuts(int from, int until)
    {
        var cuts = new SortedDictionary<int, AnchorKind>();
        if (_prompt is not { } prompt || _engine.PrefixStore is not { AnchorLimitBytes: > 0 } store || !_engine.Options.Debug.PrefixAnchors)
        {
            return [];
        }
        bool Wanted(int q) => q > from && q < until && q >= PrefixAnchor.MinPosition;
        foreach (int mark in TemplateMarks.AnchorMarks(TemplateMarks.Find(prompt.Tokens, _engine.TurnEndTokens)))
        {
            int q = mark / PrefixChain.BlockTokens * PrefixChain.BlockTokens;
            if (Wanted(q))
            {
                cuts[q] = AnchorKind.Mark;
            }
        }
        for (int q = PrefixAnchor.GridTokens; q < until; q += PrefixAnchor.GridTokens)
        {
            if (Wanted(q))
            {
                cuts.TryAdd(q, AnchorKind.Grid);
            }
        }
        for (int q = PrefixChain.BlockTokens; q < until; q += PrefixChain.BlockTokens)
        {
            if (Wanted(q) && store.IsWanted(prompt.HashAt(q)))
            {
                cuts[q] = AnchorKind.Wanted;
            }
        }
        return cuts.Select(c => new Cut(c.Key, c.Value)).ToList();
    }

    /// <summary>After the prefill batch that ends at <paramref name="cut"/>: copies every recurrent state out as an
    /// anchor (one readback of 50 to 63 MiB on the hybrid models) unless the store holds one of that name, and adds it
    /// to the live anchors.</summary>
    private void CaptureAnchor(Cut cut)
    {
        if (_prompt is not { } prompt || _engine.PrefixStore is not { } store || _kv.Length != cut.Position)
        {
            return;
        }
        UInt128 hash = prompt.HashAt(cut.Position);
        PrefixAnchor? anchor = store.FindAnchor(hash);
        if (anchor is null)
        {
            _engine.Model.FlushDevices();
            anchor = store.AddAnchor(new PrefixAnchor(cut.Position, hash, _kv.SaveRecurrent(), cut.Kind)
            {
                Created = store.Time.GetUtcNow(),
            });
            _anchoredTokens.Add(cut.Position);
        }
        store.Unwant(hash);
        AddLiveAnchor(anchor);
        // Now, not after the prefill: a long prompt passes more positions than the store may hold anchors.
        KeepStoreBudget(store);
    }

    private void KeepStoreBudget(PrefixStore store)
    {
        var evicted = new List<Eviction>();
        store.KeepBudget(evicted);
        LogEvictions(evicted);
    }

    /// <summary>Positions anchored by the running prefill (for its log line).</summary>
    private readonly List<int> _anchoredTokens = new();

    /// <summary>The live anchor at the highest position not above <paramref name="length"/>, or null.</summary>
    private PrefixAnchor? LiveAnchorAt(int length) => AnchorAt(_anchors, length);

    private static PrefixAnchor? AnchorAt(List<PrefixAnchor> anchors, int length)
    {
        PrefixAnchor? best = null;
        foreach (PrefixAnchor a in anchors)
        {
            if (a.Position <= length && a.IsAlive && (best is null || a.Position > best.Position))
            {
                best = a;
            }
        }
        return best;
    }

    /// <summary>The live anchor a truncation to <paramref name="length"/> resumes at: one above the length the
    /// recurrent layers settle on by themselves, else null.</summary>
    private PrefixAnchor? AnchorFor(int length)
    {
        if (_anchors.Count == 0 || length > _kv.Length)
        {
            return null;
        }
        PrefixAnchor? a = LiveAnchorAt(length);
        return a is not null && a.Position > _kv.SettledLength(length) ? a : null;
    }

    /// <summary>The live anchors at or below <paramref name="length"/>.</summary>
    private PrefixAnchor[] LiveAnchorsUpTo(int length) => _anchors.Where(a => a.Position <= length && a.IsAlive).ToArray();

    /// <summary>Makes <paramref name="anchors"/> the live anchors (a restored state's, or none).</summary>
    private void SetLiveAnchors(IEnumerable<PrefixAnchor> anchors)
    {
        PrefixStore? store = _engine.PrefixStore;
        foreach (PrefixAnchor a in _anchors)
        {
            store?.ReleaseLive(a);
        }
        _anchors.Clear();
        foreach (PrefixAnchor a in anchors)
        {
            if (a.IsAlive && a.Position <= _kv.Length)
            {
                _anchors.Add(a);
                store?.HoldLive(a);
            }
        }
        _anchors.Sort((x, y) => x.Position.CompareTo(y.Position));
    }

    /// <summary>Forgets the live anchors past <paramref name="length"/> (their prefix is gone from the live cache).</summary>
    private void DropLiveAnchorsAbove(int length)
    {
        for (int i = _anchors.Count - 1; i >= 0; i--)
        {
            if (_anchors[i].Position > length || !_anchors[i].IsAlive)
            {
                _engine.PrefixStore?.ReleaseLive(_anchors[i]);
                _anchors.RemoveAt(i);
            }
        }
    }

    /// <summary>Adds <paramref name="anchor"/> to the live anchors; past <see cref="PrefixAnchor.MaxSessionAnchors"/>, or
    /// what the store has room for, one goes: a grid anchor before a wanted one before a mark, the one whose neighbours are closest together (the
    /// spacing stays even).</summary>
    private void AddLiveAnchor(PrefixAnchor anchor)
    {
        if (_anchors.Contains(anchor))
        {
            return;
        }
        _anchors.Add(anchor);
        _anchors.Sort((x, y) => x.Position.CompareTo(y.Position));
        _engine.PrefixStore?.HoldLive(anchor);
        long room = (_engine.PrefixStore?.AnchorLimitBytes ?? 0) / Math.Max(1, anchor.Bytes);
        int most = (int)Math.Clamp(room, 1, PrefixAnchor.MaxSessionAnchors);
        while (_anchors.Count > most)
        {
            int victim = -1;
            int bestRank = int.MaxValue, bestGap = int.MaxValue;
            for (int i = 0; i < _anchors.Count; i++)
            {
                if (ReferenceEquals(_anchors[i], anchor))
                {
                    continue;
                }
                int rank = _anchors[i].Kind switch { AnchorKind.Grid => 0, AnchorKind.Wanted => 1, AnchorKind.Tail => 2, _ => 3 };
                int before = i == 0 ? 0 : _anchors[i - 1].Position;
                int after = i == _anchors.Count - 1 ? _kv.Length : _anchors[i + 1].Position;
                int gap = after - before;
                if (rank < bestRank || (rank == bestRank && gap < bestGap))
                {
                    (victim, bestRank, bestGap) = (i, rank, gap);
                }
            }
            _engine.PrefixStore?.ReleaseLive(_anchors[victim]);
            _anchors.RemoveAt(victim);
        }
    }

    /// <summary>After a prefill: logs the anchors it took and keeps the store within its budget (anchors count against
    /// it).</summary>
    private void FinishAnchors()
    {
        if (_anchoredTokens.Count == 0 || _engine.PrefixStore is not { } store)
        {
            _anchoredTokens.Clear();
            return;
        }
        long bytes = _anchors.Where(a => _anchoredTokens.Contains(a.Position)).Sum(a => a.Bytes);
        _engine.Log($"prefix-cache: anchored {_kv.Length} tokens at {string.Join(", ", _anchoredTokens)} " +
                    $"({_anchoredTokens.Count} {(_anchoredTokens.Count == 1 ? "anchor" : "anchors")}, {bytes >> 20} MiB)");
        _lastPrefix = _lastPrefix with { AnchorTokens = _anchoredTokens.Count };
        _anchoredTokens.Clear();
        KeepStoreBudget(store);
    }

    /// <summary>A prompt with its chain hashes, computed on first use: the boundary hashes once, a position that is not
    /// a boundary one step more.</summary>
    private sealed class PromptChain(IReadOnlyList<int> tokens, PromptMedia? media, PrefixChain chain)
    {
        private UInt128[]? _boundaries;

        public int[] Tokens { get; } = tokens as int[] ?? tokens.ToArray();

        public PromptMedia? Media { get; } = media;

        public PrefixChain Chain { get; } = chain;

        public Func<int, ulong>? Key => Media is null ? null : Media.KeyAt;

        public UInt128[] Boundaries => _boundaries ??= Chain.Boundaries(Tokens, Key);

        public UInt128 HashAt(int position) => Chain.At(Boundaries, Tokens, Key, position);
    }
}
