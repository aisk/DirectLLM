namespace DirectLLM.Model;

/// <summary>The KV cache of one session: one <see cref="IKvLayer"/> per layer, each created by (and living on the device of)
/// that layer's attention block. Slot i holds position i; <see cref="Length"/> counts valid positions.</summary>
public sealed class KvCache : IDisposable
{
    private readonly IKvLayer[] _layers;

    public int Capacity { get; }

    /// <summary>Number of valid positions [0, Length). Advanced by the forward pass; use <see cref="Truncate"/> or
    /// <see cref="Clear"/> to drop positions.</summary>
    public int Length { get; private set; }

    /// <summary>Marks <paramref name="n"/> more positions valid (after a forward chunk wrote them).</summary>
    internal void Advance(int n)
    {
        if (n < 0 || Length + n > Capacity)
        {
            throw new ArgumentOutOfRangeException(nameof(n), $"{Length} + {n} exceeds the capacity {Capacity}");
        }
        Length += n;
    }

    public KvCache(IReadOnlyList<IAttentionBlock> attention, int capacity)
    {
        Capacity = capacity;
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

    public IKvLayer this[int layer] => _layers[layer];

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
}
