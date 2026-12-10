namespace DirectLLM.Model;

/// <summary>The KV cache of one session: one <see cref="IKvLayer"/> per layer, each created by (and living on the device of)
/// that layer's attention block, and the token log. Slot i holds position i; <see cref="Length"/> counts valid
/// positions.
///
/// The token log is the one record of which token sits at each position: <see cref="Tokens"/> is the session's
/// history, and blocks that look back at earlier tokens (Qwen4's n-gram embedding) read <see cref="History"/>
/// instead of keeping ids of their own. It is truncated, cleared and advanced with <see cref="Length"/>, so it
/// follows every rewind without a copy per checkpoint.</summary>
public sealed class KvCache : IDisposable
{
    private readonly IKvLayer[] _layers;
    private readonly int[] _log;

    public int Capacity { get; }

    /// <summary>Number of valid positions [0, Length). Advanced by the forward pass; use <see cref="Truncate"/> or
    /// <see cref="Clear"/> to drop positions.</summary>
    public int Length { get; private set; }

    /// <summary>The token ids at positions [0, <see cref="Length"/>), a live view.</summary>
    public IReadOnlyList<int> Tokens { get; }

    /// <summary>The token ids before position <paramref name="pos"/>: valid positions, or staged ones of the running
    /// forward pass (<see cref="Stage"/>).</summary>
    public ReadOnlySpan<int> History(int pos) => _log.AsSpan(0, pos);

    /// <summary>Writes the ids of the next forward chunk at [Length, Length + n): staged, not yet valid; they join the
    /// log when <see cref="Advance"/> marks their positions valid. Returns the staged ids.</summary>
    internal ReadOnlyMemory<int> Stage(ReadOnlySpan<int> tokens)
    {
        if (Length + tokens.Length > Capacity)
        {
            throw new ArgumentOutOfRangeException(nameof(tokens), $"{Length} + {tokens.Length} exceeds the capacity {Capacity}");
        }
        tokens.CopyTo(_log.AsSpan(Length));
        return _log.AsMemory(Length, tokens.Length);
    }

    /// <summary>Marks <paramref name="n"/> more positions valid (after a forward chunk wrote them), with the ids
    /// <see cref="Stage"/> wrote for them.</summary>
    internal void Advance(int n)
    {
        if (n < 0 || Length + n > Capacity)
        {
            throw new ArgumentOutOfRangeException(nameof(n), $"{Length} + {n} exceeds the capacity {Capacity}");
        }
        Length += n;
    }

    /// <summary>Forgets every position without touching the layers: their device was lost, and the cache is replaced
    /// before the next forward pass.</summary>
    internal void Forget() => Length = 0;

    /// <param name="attention">One attention block per cache layer, for layers <paramref name="firstLayer"/> and on.</param>
    /// <param name="firstLayer">Layer number of the first block: 0 for the trunk, n_layer for a cache of the MTP
    /// layers after it, whose blocks index the cache by their own layer numbers.</param>
    public KvCache(IReadOnlyList<IAttentionBlock> attention, int capacity, int firstLayer = 0)
    {
        Capacity = capacity;
        FirstLayer = firstLayer;
        _log = new int[capacity];
        Tokens = new TokenView(this);
        _layers = new IKvLayer[attention.Count];
        try
        {
            for (int i = 0; i < attention.Count; i++)
            {
                _layers[i] = attention[i].CreateKvLayer(capacity);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The cache layer of block layer <paramref name="layer"/> (<see cref="FirstLayer"/> and on).</summary>
    public IKvLayer this[int layer] => _layers[layer - FirstLayer];

    /// <summary>Layer number of the first cache layer: 0 for the trunk, n_layer for a cache of the MTP layers.</summary>
    public int FirstLayer { get; }

    public int LayerCount => _layers.Length;

    public long Bytes => _layers.Sum(l => l?.Bytes ?? 0);

    /// <summary>True when some layer keeps a recurrent state (see <see cref="Truncate"/>).</summary>
    public bool IsRecurrent => _layers.Any(l => l?.IsRecurrent == true);

    /// <summary>False when some layer can no longer return to <see cref="Length"/> (a recurrent state whose update
    /// was discarded on the GPU): <see cref="Truncate"/> to <see cref="Length"/> settles on an earlier length.</summary>
    public bool HoldsLength => _layers.All(l => l.RestorableLength(Length) == Length);

    /// <summary>Drops positions from <paramref name="length"/> on. A recurrent layer (Qwen3.5's Gated DeltaNet) can
    /// only return to positions it holds a state for, so the cache may keep fewer: <see cref="Length"/> afterwards is
    /// the longest length not above <paramref name="length"/> that every layer can restore (callers re-evaluate the
    /// tokens from there). Truncating to the current length also rolls recurrent layers back to it after a forward
    /// pass that failed part-way (it may have advanced some of them past <see cref="Length"/>).</summary>
    public void Truncate(int length)
    {
        int target = Math.Clamp(length, 0, Length);
        while (true)
        {
            int settled = target;
            foreach (IKvLayer l in _layers)
            {
                settled = Math.Min(settled, Math.Clamp(l.RestorableLength(target), 0, target));
            }
            if (settled == target)
            {
                break;
            }
            target = settled; // 0 is always restorable, so this ends
        }
        Length = target;
        foreach (IKvLayer l in _layers)
        {
            l.Truncate(Length);
        }
    }

    /// <summary>True between <see cref="BeginSpeculation"/> and <see cref="EndSpeculation"/>.</summary>
    public bool Speculating { get; private set; }

    /// <summary>Starts speculative decoding at the current length: until <see cref="EndSpeculation"/>, every recurrent
    /// layer keeps its state after each of the newest <see cref="CheckpointRing{TBuffer}.SpeculationSlots"/> tokens
    /// (also after each row of a batch), so <see cref="Truncate"/> can drop up to that many rejected draft tokens
    /// without re-evaluating the accepted ones. KV layers need nothing: they truncate anywhere.</summary>
    public void BeginSpeculation()
    {
        if (Speculating)
        {
            throw new InvalidOperationException("The cache is already speculating");
        }
        Speculating = true;
        foreach (IKvLayer l in _layers)
        {
            l.BeginSpeculation(Length);
        }
    }

    /// <summary>Ends speculative decoding; the recurrent layers drop the states they kept for it.</summary>
    public void EndSpeculation()
    {
        if (!Speculating)
        {
            return;
        }
        Speculating = false;
        foreach (IKvLayer l in _layers)
        {
            l.EndSpeculation();
        }
    }

    public void Clear()
    {
        Length = 0;
        foreach (IKvLayer l in _layers)
        {
            l.Clear();
        }
    }

    public void Dispose()
    {
        foreach (IKvLayer l in _layers)
        {
            l?.Dispose();
        }
    }

    private sealed class TokenView(KvCache kv) : IReadOnlyList<int>
    {
        public int Count => kv.Length;

        public int this[int index] => (uint)index < (uint)kv.Length
            ? kv._log[index]
            : throw new ArgumentOutOfRangeException(nameof(index));

        public IEnumerator<int> GetEnumerator()
        {
            for (int i = 0; i < kv.Length; i++)
            {
                yield return kv._log[i];
            }
        }

        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
