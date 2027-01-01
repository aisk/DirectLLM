using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>KV storage of a Qwen4 QSA layer: the K/V cache plus the indexer's raw keys (one per position) and
/// pooled keys (one per complete pool of <see cref="Qwen4Config.CompressRatio"/> positions), both rounded to fp16 like
/// llama.cpp's f16 indexer cache. Pools are fixed relative to position 0, so a truncation only leaves stale pools past
/// the new end, which are rebuilt when a later batch completes them again.</summary>
internal sealed unsafe class CpuQsaKvLayer : IKvLayer
{
    private readonly NativeBuffer _raw, _pooled;
    private readonly int _dim;
    private readonly bool _indexed;

    public CpuKvLayer Kv { get; }
    public int Capacity => Kv.Capacity;
    public string Device => "cpu";
    public long Bytes => Kv.Bytes + _raw.Bytes + _pooled.Bytes;

    /// <param name="indexed">Whether the layer has indexer weights: without them nothing writes its indexer keys.</param>
    public CpuQsaKvLayer(int capacity, KvFormats format, int heads, int headDim, Qwen4Config q, bool indexed)
    {
        _indexed = indexed;
        Kv = new CpuKvLayer(capacity, format, heads, headDim);
        int dim = Math.Max(1, q.IndexerDim);
        _dim = dim;
        _ratio = Math.Max(1, q.CompressRatio);
        _raw = new NativeBuffer((long)capacity * dim * sizeof(float));
        _pooled = new NativeBuffer((long)(capacity / _ratio + 1) * dim * sizeof(float));
    }

    private readonly int _ratio;

    public KvRowLayout Layout => Kv.Layout with { Kind = KvLayerKind.Qsa, IndexRowElements = _dim, PoolRatio = _ratio };

    public KvLayerState Save(int length) => SaveRows(0, length);

    public void Load(KvLayerState state)
    {
        KvLayerState.Check("first position", state.Start, 0);
        LoadRows(state);
    }

    public KvLayerState SaveRows(int first, int end, KvLayerState? reuse = null)
    {
        KvLayerState kv = Kv.SaveRows(first, end, reuse);
        return new KvLayerState
        {
            Length = end,
            Start = first,
            K = kv.K,
            V = kv.V,
            IndexRaw = ToHalf(Raw, first, end, reuse?.IndexRaw),
            IndexPooled = ToHalf(Pooled, first / _ratio, end / _ratio, reuse?.IndexPooled),
        };
    }

    public void LoadRows(KvLayerState rows)
    {
        (ushort[] raw, ushort[] pooled) = IndexOf(rows, _dim, _ratio);
        Kv.LoadRows(rows);
        FromHalf(raw, Raw + (long)rows.Start * _dim);
        FromHalf(pooled, Pooled + (long)(rows.Start / _ratio) * _dim);
    }

    /// <summary>The indexer keys of <paramref name="rows"/>, checked to be those of its range: pool p ends in
    /// [Start, Length) when Start / ratio &lt;= p &lt; Length / ratio.</summary>
    internal static (ushort[] Raw, ushort[] Pooled) IndexOf(KvLayerState rows, int dim, int ratio)
    {
        if (rows.IndexRaw is not { } raw || rows.IndexPooled is not { } pooled)
        {
            throw new InvalidOperationException("Not the state of a QSA layer");
        }
        KvLayerState.Check("indexer keys", raw.Length, (long)(rows.Length - rows.Start) * dim);
        KvLayerState.Check("pooled indexer keys", pooled.Length, (long)(rows.Length / ratio - rows.Start / ratio) * dim);
        return (raw, pooled);
    }

    /// <summary>Rows [<paramref name="first"/>, <paramref name="end"/>) of <paramref name="source"/>; zeros without an
    /// indexer, as nothing has written the (uninitialized) buffers then.</summary>
    private ushort[] ToHalf(float* source, int first, int end, ushort[]? reuse)
    {
        ushort[] result = KvLayerState.Room(reuse, (long)(end - first) * _dim);
        if (!_indexed)
        {
            Array.Clear(result);
            return result;
        }
        source += (long)first * _dim;
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = BitConverter.HalfToUInt16Bits((Half)source[i]);
        }
        return result;
    }

    // The keys are fp16 values kept as fp32, so both conversions are exact.
    private static void FromHalf(ushort[] source, float* destination)
    {
        for (long i = 0; i < source.LongLength; i++)
        {
            destination[i] = (float)BitConverter.UInt16BitsToHalf(source[i]);
        }
    }

    /// <summary>Raw indexer keys [capacity x dim].</summary>
    public float* Raw => _raw.Floats;

    /// <summary>Pooled indexer keys [pools x dim] (normed and rotated).</summary>
    public float* Pooled => _pooled.Floats;

    public void Dispose()
    {
        Kv.Dispose();
        _raw.Dispose();
        _pooled.Dispose();
    }
}
