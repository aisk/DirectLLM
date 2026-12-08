using DirectLLM.Model;

namespace DirectLLM.Runtime;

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

    /// <summary>Drops positions from <paramref name="length"/> on.</summary>
    public void Truncate(int length)
    {
        Length = Math.Clamp(length, 0, Length);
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
