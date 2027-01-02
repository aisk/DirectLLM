using DirectLLM.Model;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Runtime;

// Session: the anchors of its live state, resume points beside the recurrent checkpoints
// (docs/design-prefix-cache.md, "Anchors").
public sealed partial class Session
{
    /// <summary>Anchors on the live cache's prefix (positions up to its length), ascending: resume points beside the
    /// recurrent checkpoints, held in the store's anchor set.</summary>
    private List<PrefixAnchor> _anchors = [];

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
}
