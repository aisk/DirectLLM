using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>KV storage of a Qwen4 QSA layer: the K/V cache plus the indexer's raw keys (one per position) and
/// pooled keys (one per complete pool of <see cref="Qwen4Config.CompressRatio"/> positions), both rounded to fp16 like
/// llama.cpp's f16 indexer cache. Pools are fixed relative to position 0, so a truncation only leaves stale pools past
/// the new end, which are rebuilt when a later batch completes them again.</summary>
internal sealed unsafe class CpuQsaKvLayer : IKvLayer
{
    private readonly NativeBuffer _raw, _pooled;
    private readonly int _dim, _pools;
    private readonly bool _indexed;

    public CpuKvLayer Kv { get; }
    public int Capacity => Kv.Capacity;
    public string Device => "cpu";
    public long Bytes => Kv.Bytes + _raw.Bytes + _pooled.Bytes;

    /// <param name="indexed">Whether the layer has indexer weights: without them nothing writes its indexer keys.</param>
    public CpuQsaKvLayer(int capacity, int kRowBytes, int vRowBytes, Qwen4Config q, bool indexed)
    {
        _indexed = indexed;
        Kv = new CpuKvLayer(capacity, kRowBytes, vRowBytes);
        int dim = Math.Max(1, q.IndexerDim);
        _dim = dim;
        _ratio = Math.Max(1, q.CompressRatio);
        _pools = capacity / _ratio + 1;
        _raw = new NativeBuffer((long)capacity * dim * sizeof(float));
        _pooled = new NativeBuffer((long)_pools * dim * sizeof(float));
    }

    private readonly int _ratio;

    /// <summary>Pooled rows a state of <paramref name="length"/> positions keeps: every pool that has started (a
    /// partial one is rebuilt by the batch that completes it).</summary>
    internal static int PoolsOf(int length, int ratio, int pools) => Math.Min(pools, length / ratio + 1);

    public KvRowLayout Layout => Kv.Layout with { Kind = KvLayerKind.Qsa, IndexRowElements = _dim, PoolRatio = _ratio };

    public KvLayerState Save(int length)
    {
        KvLayerState kv = Kv.Save(length);
        // The buffers start uninitialized: only rows that batches have written are read, the others are saved as zeros.
        int stored = _indexed ? length : 0;
        return new KvLayerState
        {
            Length = length,
            K = kv.K,
            V = kv.V,
            IndexRaw = ToHalf(Raw, stored, length),
            IndexPooled = ToHalf(Pooled, stored / _ratio, PoolsOf(length, _ratio, _pools)),
        };
    }

    public void Load(KvLayerState state)
    {
        Kv.Load(state);
        if (state.IndexRaw is not { } raw || state.IndexPooled is not { } pooled)
        {
            throw new InvalidOperationException("Not the state of a QSA layer");
        }
        KvLayerState.Check("indexer keys", raw.Length, (long)state.Length * _dim);
        KvLayerState.Check("pooled indexer keys", pooled.Length, (long)PoolsOf(state.Length, _ratio, _pools) * _dim);
        FromHalf(raw, Raw);
        FromHalf(pooled, Pooled);
    }

    /// <summary>The first <paramref name="written"/> rows of <paramref name="source"/>, then zeros up to
    /// <paramref name="rows"/>.</summary>
    private ushort[] ToHalf(float* source, int written, int rows)
    {
        var result = new ushort[(long)rows * _dim];
        for (long i = 0; i < (long)written * _dim; i++)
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
