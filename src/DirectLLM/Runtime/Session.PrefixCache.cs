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
}

// Session: the prefix cache's decision at the start of a turn (docs/design-prefix-cache.md 5.3).
public sealed partial class Session
{
    /// <summary>Under the gate, in <see cref="Sync"/> before the truncation: parks the live state when the prompt
    /// would throw away a conversation worth keeping, and restores an entry that keeps more of the prompt than the
    /// live state (<see cref="PrefixCachePolicy.Decide"/>). Returns the common prefix of the prompt and the live
    /// cache afterwards (0 when <paramref name="cachePrompt"/> is false).</summary>
    private int ConsultPrefixCache(PrefixStore store, IReadOnlyList<int> tokens, PromptMedia? media, int lcp,
        bool cachePrompt)
    {
        PrefixCacheOptions o = store.Options;
        int n = tokens.Count;
        ReadOnlySpan<int> prompt = AsSpan(tokens, out int[]? copy);
        int common = Math.Min(lcp, n - 1);
        var entries = new List<EntryView>(store.Count);
        foreach (PrefixEntry e in store.Entries)
        {
            int c = Math.Min(CommonPrefix(e.Snapshot, prompt, media), n - 1);
            entries.Add(new EntryView(e.Id, e.Snapshot.SettledLength(c)));
        }
        long bytes = _kv.Length == 0 ? 0 : _kv.SaveBytes(_kv.Length) + (_spec?.Kv.SaveBytes(_spec.Kv.Length) ?? 0);
        bool covered = _kv.Length > 0 && store.Entries.Any(e => CoversLive(e.Snapshot, o.ContinuationSlack));
        var live = new LiveView(_kv.Length, _kv.SettledLength(common), common, _livePromptLength, bytes, covered);
        PrefixDecision d = PrefixCachePolicy.Decide(live, entries, cachePrompt, store.BudgetBytes, o);
        PrefixEntry? target = d.RestoreEntryId == 0 ? null : store.Entries.First(e => e.Id == d.RestoreEntryId);
        var evicted = new List<Eviction>();
        var ev = new PrefixEvent();
        var sw = Stopwatch.StartNew();
        if (d.ParkLive)
        {
            ev = ParkLive(store, bytes, target, evicted, ev);
        }
        else if (d.NotParked == "over budget")
        {
            _engine.Log($"prefix-cache: not parked ({Gib(live.Bytes)} is over the {Gib(store.BudgetBytes)} budget)");
        }
        if (target is not null)
        {
            double t0 = sw.Elapsed.TotalSeconds;
            try
            {
                Resume(target.Snapshot);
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
        ev = ev with
        {
            SwapSeconds = sw.Elapsed.TotalSeconds,
            EvictedEntries = evicted.Count(x => x.Reason != EvictionReason.Superseded),
            EvictedTokens = evicted.Where(x => x.Reason != EvictionReason.Superseded).Sum(x => x.Tokens),
        };
        LogEvictions(evicted);
        int result = cachePrompt ? LiveCommonPrefix(tokens, media) : 0;
        if (result < PrefixStore.EvictedPrefix && cachePrompt)
        {
            ev = ev with { LostTokens = store.WasEvicted(tokens) };
            if (ev.LostTokens > 0)
            {
                _engine.Log($"prefix-cache: lost {ev.LostTokens} tokens: this prompt continues a conversation that was parked and evicted");
            }
        }
        _lastPrefix = ev;
        GC.KeepAlive(copy);
        return result;
    }

    /// <summary>Where the last <see cref="Sync"/>'s reused tokens came from (tests).</summary>
    internal PrefixSource LastPrefixSource => _lastPrefix.Source;

    /// <summary>Seconds of the last restore (for its log line, written once the kept length is known).</summary>
    private double _restoreSeconds;

    /// <summary>The length of the last restored entry (for its log line).</summary>
    private int _restoreLength;

    /// <summary>Parks the live state as the newest entry, after making room for it in RAM (<see cref="MakeRoom"/>);
    /// <paramref name="target"/> (the entry about to be restored) is not evicted.</summary>
    private PrefixEvent ParkLive(PrefixStore store, long bytes, PrefixEntry? target, List<Eviction> evicted,
        PrefixEvent ev)
    {
        if (MakeRoom(store, bytes, target, evicted) is { } refusal)
        {
            _engine.Log($"prefix-cache: not parked ({refusal})");
            return ev;
        }
        var sw = Stopwatch.StartNew();
        SessionSnapshot snapshot;
        try
        {
            snapshot = Park();
        }
        catch (OutOfMemoryException e)
        {
            store.BudgetBytes /= 2;
            _engine.LogWarning($"prefix-cache: parking {_kv.Length} tokens failed ({e.Message}); the budget is now " +
                               Gib(store.BudgetBytes));
            return ev;
        }
        store.Add(snapshot, null, evicted, target);
        _engine.Log($"prefix-cache: parked {snapshot.Length} tokens ({snapshot.Bytes >> 20} MiB, " +
                    $"{sw.Elapsed.TotalSeconds:F2} s); {store.Count} {(store.Count == 1 ? "entry" : "entries")}, " +
                    $"{store.Bytes / (double)(1L << 30):F1} of {Gib(store.BudgetBytes)}");
        return ev with { ParkedTokens = snapshot.Length, ParkedBytes = snapshot.Bytes };
    }

    /// <summary>Evicts entries (least recently used first, never <paramref name="keep"/>) until a park of
    /// <paramref name="bytes"/> leaves the commit headroom and the available RAM above
    /// <see cref="PrefixCacheOptions.CommitReserve"/>. Returns null when it fits, else why not.</summary>
    private static string? MakeRoom(PrefixStore store, long bytes, PrefixEntry? keep, List<Eviction> evicted)
    {
        ulong need = (ulong)bytes + store.Options.CommitReserve;
        SystemMemory.Info ram = SystemMemory.Query();
        if (ram.Total == 0)
        {
            return null; // unknown (not Windows): the budget is the only bound
        }
        // Commit headroom is the hard limit. Our mapped model pages count as available RAM: they are clean, and the OS
        // takes them back first (the cost is a few SSD reads of cold experts against a prefill).
        bool Fits(SystemMemory.Info m) => m.CommitAvailable >= need && m.Available + m.SharedWorkingSet >= need;
        int before = evicted.Count;
        while (!Fits(ram) && store.Entries.Any(e => e != keep))
        {
            PrefixEntry victim = store.Entries.Where(e => e != keep).MinBy(e => e.LastUsed)!;
            store.ShrinkTo(store.Bytes - victim.Snapshot.Bytes, keep, EvictionReason.RamPressure, evicted);
            ReleaseHostMemory();
            ram = SystemMemory.Query();
        }
        return Fits(ram) ? null
            : $"{Gib((long)ram.CommitAvailable)} of commit headroom and {Gib((long)(ram.Available + ram.SharedWorkingSet))} of RAM available, " +
              $"{Gib(bytes)} needed above the {Gib((long)store.Options.CommitReserve)} reserve";
    }

    /// <summary>Returns the memory of evicted entries to the OS now (their arrays are on the large object heap, which
    /// a normal collection frees but may keep committed).</summary>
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
        if (_lastPrefix.Source == PrefixSource.Restored)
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
}
