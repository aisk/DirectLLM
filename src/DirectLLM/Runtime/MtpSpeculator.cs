using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>A session's side of the MTP draft head (<see cref="IMtpHead"/>): the MTP layer's KV cache next to the
/// session's, and the trunk features the layer has not consumed yet.
///
/// The MTP row at position q reads the token at q and the trunk's feature of q - 1 (zeros where that feature is
/// unknown: before position 0, and once after a rewind dropped it). The speculator receives every trunk chunk's
/// final hidden state as the forward pass's <see cref="IHiddenSink"/> and keeps its features in the head's store (on
/// the head's device, so a GPU head never reads them back); a prompt chunk is consumed at once (the MTP layer runs
/// over its rows, so the draft head attends to the whole conversation), the few rows of a decode or verify step are
/// kept until the next <see cref="Draft"/>, which runs them in one batch with the new token's row. Invariant: the MTP
/// cache never runs ahead of the session's (<see cref="Truncate"/> follows every rewind) and holds only rows computed
/// from trunk features, so its rows are the ones a plain run would have.
///
/// Feature slots: kept row i (position _first + i) is slot i; the last slot holds the chained feature.</summary>
internal sealed class MtpSpeculator : IHiddenSink, IDisposable
{
    /// <summary>A chunk of more rows than this is a prompt chunk: its MTP rows run in the sink.</summary>
    private const int DeferredRows = MtpHeads.DeferredRows;

    private readonly IMtpHead _head;
    private readonly KvCache _kv;
    private readonly int _chainSlot;
    private int _first; // position of feature row 0
    private int _count; // feature rows kept: positions [_first, _first + _count)
    private int[] _slots = [];

    public MtpSpeculator(IMtpHead head, int capacity)
    {
        _head = head;
        _kv = head.CreateCache(capacity);
        _chainSlot = head.FeatureSlots - 1;
    }

    /// <summary>The session's KV cache (its token log gives the tokens of the rows to catch up).</summary>
    public required KvCache Main { get; set; }

    /// <summary>The MTP layer's KV cache.</summary>
    public KvCache Kv => _kv;

    /// <summary>Trunk feature rows kept for the next draft step.</summary>
    public int PendingRows => _count;

    public void Accept(HiddenState hidden, int pos0)
    {
        int n = hidden.NTokens;
        // MTP rows from pos0 on are stale, except the row a draft step left for the token it was given, when the
        // chunk (the verify step) starts with that token.
        if (_kv.Length > pos0 && !(_kv.Length == pos0 + 1 && _kv.History(pos0 + 1)[pos0] == Main.History(pos0 + n)[pos0]))
        {
            _kv.Truncate(pos0);
        }
        // Rows from pos0 on are re-evaluated: their old features go. A gap (or a chunk before the first kept row)
        // leaves the positions in between unknown.
        if (pos0 < _first || pos0 > _first + _count)
        {
            _first = pos0;
            _count = 0;
        }
        else
        {
            _count = pos0 - _first;
        }
        if (_count + n > _chainSlot)
        {
            throw new InvalidOperationException(
                $"MTP feature store: {_count} kept rows and a chunk of {n} exceed {_chainSlot} slots");
        }
        _head.StoreFeatures(hidden, _count);
        _count += n;
        if (n > DeferredRows || _count > 2 * DeferredRows)
        {
            CatchUp(pos0 + n, Main.History(pos0 + n));
        }
    }

    /// <summary>Drafts up to <paramref name="depth"/> tokens after <paramref name="token"/>, the token sampled for
    /// position Main.Length (not evaluated yet): one MTP batch over the rows not consumed yet and the new token's row
    /// gives the first draft, then the layer is chained on its own output feature for the rest. The chained rows
    /// leave the cache again (their features are the head's, not the trunk's), the new token's row stays.</summary>
    public int[] Draft(int token, int depth, CancellationToken ct)
    {
        int length = Main.Length;
        if (_kv.Length > length)
        {
            _kv.Truncate(length);
        }
        ReadOnlySpan<int> history = Main.History(length);
        // Leave at most a few rows for the batch with the new token.
        if (length - _kv.Length > DeferredRows)
        {
            CatchUp(length - DeferredRows, history);
        }
        int m = _kv.Length;
        int rows = length - m + 1;
        int[] tokens = new int[rows];
        history[m..].CopyTo(tokens);
        tokens[^1] = token;
        _head.Run(tokens, SlotsOf(m, rows), _kv, decode: true, ct);
        var drafts = new int[depth];
        int last = rows - 1;
        drafts[0] = _head.Draft(last);
        for (int i = 1; i < depth; i++)
        {
            _head.Feature(last, _chainSlot);
            _head.Run([drafts[i - 1]], [_chainSlot], _kv, decode: true, ct);
            last = 0;
            drafts[i] = _head.Draft(last);
        }
        _kv.Truncate(length + 1);
        // The next row (length + 1) reads the trunk's feature of the new token, which the verify step brings.
        _first = length;
        _count = 0;
        return drafts;
    }

    /// <summary>The session's cache was truncated to <paramref name="length"/>: the MTP cache and the features
    /// follow.</summary>
    public void Truncate(int length)
    {
        if (_kv.Length > length)
        {
            _kv.Truncate(length);
        }
        _count = Math.Clamp(length - _first, 0, _count);
    }

    public void Clear()
    {
        _kv.Clear();
        _first = 0;
        _count = 0;
    }

    /// <summary>Runs the MTP rows of positions [_kv.Length, <paramref name="upTo"/>) (tokens from
    /// <paramref name="history"/>), in chunks the head takes, and keeps only the feature of upTo - 1.</summary>
    private void CatchUp(int upTo, ReadOnlySpan<int> history)
    {
        int max = _head.MaxRows;
        while (_kv.Length < upTo)
        {
            int m = _kv.Length;
            int rows = Math.Min(max, upTo - m);
            _head.Run(history.Slice(m, rows), SlotsOf(m, rows), _kv, decode: false);
        }
        // Keep the feature of upTo - 1 (the next row's), if known.
        int keep = upTo - 1 - _first;
        if (keep >= 0 && keep < _count)
        {
            if (keep > 0)
            {
                _head.MoveFeature(keep, 0);
            }
            _first = upTo - 1;
            _count = 1;
        }
        else
        {
            _first = upTo;
            _count = 0;
        }
    }

    /// <summary>The feature slots of the MTP rows at positions [m, m + rows): each reads the trunk feature of the
    /// position before it, -1 (zeros) when unknown.</summary>
    private ReadOnlySpan<int> SlotsOf(int m, int rows)
    {
        if (_slots.Length < rows)
        {
            _slots = new int[Math.Max(rows, 2 * _slots.Length)];
        }
        for (int i = 0; i < rows; i++)
        {
            int position = m + i - 1;
            int slot = position - _first;
            _slots[i] = position < 0 || slot < 0 || slot >= _count ? -1 : slot;
        }
        return _slots.AsSpan(0, rows);
    }

    public void Dispose() => _kv.Dispose();
}
