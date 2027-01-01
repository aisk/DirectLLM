using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>A session's side of the MTP draft head (<see cref="IMtpHead"/>): the MTP layer's KV cache next to the
/// session's, and the trunk features the layer has not consumed yet.
///
/// The MTP row at position q reads the token at q and the trunk's feature of q - 1 (zeros where that feature is
/// unknown: before position 0, and once after a rewind dropped it). The speculator receives every trunk batch's
/// final hidden state as the forward pass's <see cref="IHiddenSink"/> and keeps its features in the head's store (on
/// the head's device, so a GPU head never reads them back); a prompt batch is consumed at once (the MTP layer runs
/// over its rows, so the draft head attends to the whole conversation), the few rows of a decode or verify step are
/// kept until the next <see cref="Draft"/>, which runs them in one batch with the new token's row. Invariant: the MTP
/// cache never runs ahead of the session's (<see cref="Truncate"/> follows every rewind) and holds only rows computed
/// from trunk features, so its rows are the ones a plain run would have.
///
/// Feature slots: kept row i (position _first + i) is slot i; the last slot holds the chained feature.</summary>
internal sealed class MtpSpeculator : IHiddenSink, IDisposable
{
    /// <summary>Kept rows of decode steps that make the sink catch up: plain decode steps (speculation off, or a
    /// generation that does not speculate) leave one row each, and the MTP layer runs them in batches of this many
    /// (at most the head's <see cref="IMtpHead.MaxRows"/>), so keeping its cache complete costs a plain step little
    /// (Qwen4-35B-A3B on the GPU: batches of 8 cost a plain step about 6%, batches of 64 about 1%). A speculative step leaves at most
    /// <see cref="DeferredRows"/>, which its next draft runs with the new token's row.</summary>
    public const int LazyRows = 64;

    /// <summary>A batch of more rows than this is a prompt batch: its MTP rows run in the sink.</summary>
    private const int DeferredRows = MtpHeads.DeferredRows;

    private readonly IMtpHead _head;
    private readonly KvCache _kv;
    private readonly int _chainSlot;
    private int _first; // position of feature row 0
    private int _count; // feature rows kept: positions [_first, _first + _count)
    private readonly int _lazyRows;
    private int[] _slots = [];

    /// <summary>For tests: the draft for a position in place of the head's (the head still runs).</summary>
    internal static readonly AsyncLocal<Func<int, int>?> DraftForTest = new();

    public MtpSpeculator(IMtpHead head, int capacity)
    {
        _head = head;
        _kv = head.CreateCache(capacity);
        _chainSlot = head.FeatureSlots - 1;
        _lazyRows = Math.Clamp(Math.Min(LazyRows, head.MaxRows), 2 * DeferredRows, Math.Max(2 * DeferredRows, _chainSlot - DeferredRows - 1));
    }

    /// <summary>The session's KV cache (its token log gives the tokens of the rows to catch up).</summary>
    public required KvCache Main { get; set; }

    /// <summary>Recent tokens looked at by the draft vocabulary fallback (<see cref="WholeVocabulary"/>).</summary>
    public const int VocabularyWindow = 32;

    /// <summary>Text tokens past the draft rows within <see cref="VocabularyWindow"/> that switch the drafts to the
    /// whole vocabulary.</summary>
    public const int VocabularyThreshold = 2;

    /// <summary>Whether the draft picks from the whole vocabulary instead of the projection's first rows when the
    /// recent text needs it (ds4's rule: <see cref="VocabularyThreshold"/> of the last
    /// <see cref="VocabularyWindow"/> tokens are past those rows; control tokens such as the chat delimiters do not
    /// count). Text in scripts whose tokens sit past the first rows (Chinese: about half of its tokens are past
    /// Qwen4's 98304) could otherwise never be drafted.</summary>
    public bool VocabularyFallback { get; init; } = true;

    /// <summary>Whether a token counts for the fallback (text, not a control token); null: every token.</summary>
    public Func<int, bool>? IsText { get; init; }

    /// <summary>The MTP layer's KV cache.</summary>
    public KvCache Kv => _kv;

    /// <summary>Trunk feature rows kept for the next draft step.</summary>
    public int PendingRows => _count;

    public void Reserve(int positions) => _kv.Reserve(positions);

    public void Accept(HiddenState hidden, int pos0)
    {
        int n = hidden.NTokens;
        // MTP rows from pos0 on are stale, except the row a draft step left for the token it was given, when the
        // batch (the verify step) starts with that token.
        if (_kv.Length > pos0 && !(_kv.Length == pos0 + 1 && _kv.History(pos0 + 1)[pos0] == Main.History(pos0 + n)[pos0]))
        {
            _kv.Truncate(pos0);
        }
        // Rows from pos0 on are re-evaluated: their old features go. A gap (or a batch before the first kept row)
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
            // Room for the batch: run the kept rows first (they keep the feature of pos0 - 1).
            CatchUp(pos0, Main.History(pos0));
            _count = pos0 - _first;
        }
        if (_count + n > _chainSlot)
        {
            throw new InvalidOperationException(
                $"MTP feature store: {_count} kept rows and a chunk of {n} exceed {_chainSlot} slots");
        }
        _head.StoreFeatures(hidden, _count);
        _count += n;
        if (n > DeferredRows || _count > _lazyRows)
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
        CatchUpPending();
        _head.Projection.WholeVocabulary = WholeVocabulary(history, token);
        int m = _kv.Length;
        int rows = length - m + 1;
        int[] tokens = new int[rows];
        history[m..].CopyTo(tokens);
        tokens[^1] = token;
        _head.Run(tokens, SlotsOf(m, rows), _kv, decode: true, ct);
        var drafts = new int[depth];
        int last = rows - 1;
        drafts[0] = Drafted(length + 1, _head.Draft(last));
        for (int i = 1; i < depth; i++)
        {
            _head.Feature(last, _chainSlot);
            _head.Run([drafts[i - 1]], [_chainSlot], _kv, decode: true, ct);
            last = 0;
            drafts[i] = Drafted(length + 1 + i, _head.Draft(last));
        }
        _kv.Truncate(length + 1);
        // The next row (length + 1) reads the trunk's feature of the new token, which the verify step brings.
        _first = length;
        _count = 0;
        return drafts;

        static int Drafted(int position, int token) => DraftForTest.Value?.Invoke(position) ?? token;
    }

    /// <summary>Runs the kept rows of plain decode steps but the last few, which the next <see cref="Draft"/> runs
    /// with the new token's row (a no-op after a speculative step).</summary>
    public void CatchUpPending()
    {
        int length = Main.Length;
        if (_kv.Length > length)
        {
            _kv.Truncate(length);
        }
        if (length - _kv.Length > DeferredRows)
        {
            CatchUp(length - DeferredRows, Main.History(length));
        }
    }

    /// <summary>Whether the next draft picks from the whole vocabulary: <see cref="VocabularyFallback"/> is on and at
    /// least <see cref="VocabularyThreshold"/> text tokens among the last <see cref="VocabularyWindow"/> (the
    /// history and <paramref name="token"/>) are past the projection's rows.</summary>
    private bool WholeVocabulary(ReadOnlySpan<int> history, int token)
    {
        int rows = _head.Projection.Rows;
        if (!VocabularyFallback)
        {
            return false;
        }
        int rare = token >= rows && (IsText?.Invoke(token) ?? true) ? 1 : 0;
        for (int i = history.Length - 1; i >= Math.Max(0, history.Length - (VocabularyWindow - 1)) && rare < VocabularyThreshold; i--)
        {
            int t = history[i];
            if (t >= rows && (IsText?.Invoke(t) ?? true))
            {
                rare++;
            }
        }
        return rare >= VocabularyThreshold;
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

    /// <summary>The session's cache was replaced by a saved state of <paramref name="length"/> positions: the MTP cache
    /// holds <paramref name="state"/> (its rows past <paramref name="length"/> dropped; null or a state of another
    /// shape: none) and no trunk feature is known, so the rows it lacks run on zero features (draft acceptance only).</summary>
    public void Restore(KvCacheState? state, int length)
    {
        if (state is not null && state.Layers.Length == _kv.LayerCount)
        {
            _kv.Restore(state);
            if (_kv.Length > length)
            {
                _kv.Truncate(length);
            }
        }
        else
        {
            _kv.Clear();
        }
        _first = length;
        _count = 0;
    }

    /// <summary>The session's cache was replaced by the positions of <paramref name="log"/>, whose MTP rows are loaded
    /// (<see cref="KvCache.LoadRows"/>); no trunk feature is known.</summary>
    public void Adopt(ReadOnlySpan<int> log)
    {
        _kv.Adopt(log, null);
        _first = log.Length;
        _count = 0;
    }

    private float[]? _aside;

    /// <summary>Another speculator of the same head runs next: takes this one's feature rows out of the head's store
    /// (<see cref="IMtpHead.SaveFeatures"/>) until <see cref="Resume"/>.</summary>
    public void SetAside() => _aside = _count > 0 ? _head.SaveFeatures(_count) : null;

    /// <summary>Runs again after <see cref="SetAside"/>, with the features it had.</summary>
    public void Resume()
    {
        if (_aside is { } features)
        {
            _aside = null;
            _head.LoadFeatures(features);
        }
    }

    public void Clear()
    {
        _kv.Clear();
        _first = 0;
        _count = 0;
        _aside = null;
    }

    /// <summary>Runs the MTP rows of positions [_kv.Length, <paramref name="upTo"/>) (tokens from
    /// <paramref name="history"/>), in batches the head takes, and keeps the features from upTo - 1 on: the next row
    /// reads the one of upTo - 1, and a draft that catches up only part of the rows (<see cref="Draft"/>) still runs
    /// the rows after upTo on theirs.</summary>
    private void CatchUp(int upTo, ReadOnlySpan<int> history)
    {
        int max = _head.MaxRows;
        while (_kv.Length < upTo)
        {
            int m = _kv.Length;
            int rows = Math.Min(max, upTo - m);
            _head.Fill(history.Slice(m, rows), SlotsOf(m, rows), _kv);
        }
        // Keep the features from upTo - 1 (the next row's) on, if known.
        int keep = upTo - 1 - _first;
        if (keep >= 0 && keep < _count)
        {
            int kept = _count - keep;
            if (keep > 0)
            {
                for (int i = 0; i < kept; i++)
                {
                    _head.MoveFeature(keep + i, i);
                }
            }
            _first = upTo - 1;
            _count = kept;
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
