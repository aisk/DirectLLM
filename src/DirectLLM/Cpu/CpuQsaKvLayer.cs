using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>KV storage of a Qwen4 QSA layer: the fp16 K/V cache plus the indexer's raw keys (one per position) and
/// pooled keys (one per complete pool of <see cref="Qwen4Config.CompressRatio"/> positions), both rounded to fp16 like
/// llama.cpp's f16 indexer cache. Pools are fixed relative to position 0, so a truncation only leaves stale pools past
/// the new end, which are rebuilt when a later batch completes them again.</summary>
internal sealed unsafe class CpuQsaKvLayer : IKvLayer
{
    private readonly NativeBuffer _raw, _pooled;
    private readonly int _dim, _pools;

    public CpuKvLayer Kv { get; }
    public int Capacity => Kv.Capacity;
    public string Device => "cpu";
    public long Bytes => Kv.Bytes + _raw.Bytes + _pooled.Bytes;

    public CpuQsaKvLayer(int capacity, int kvDim, Qwen4Config q)
    {
        Kv = new CpuKvLayer(capacity, kvDim);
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

    public KvRowLayout Layout => new(KvLayerKind.Qsa, Kv.KvDim * 2, Kv.KvDim * 2, _dim, _ratio);

    public KvLayerState Save(int length)
    {
        KvLayerState kv = Kv.Save(length);
        int pools = PoolsOf(length, _ratio, _pools);
        return new KvLayerState
        {
            Length = length,
            K = kv.K,
            V = kv.V,
            IndexRaw = ToHalf(Raw, (long)length * _dim),
            IndexPooled = ToHalf(Pooled, (long)pools * _dim),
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

    // The keys are fp16 values kept as fp32, so both conversions are exact.
    private static ushort[] ToHalf(float* source, long count)
    {
        var result = new ushort[count];
        for (long i = 0; i < count; i++)
        {
            result[i] = BitConverter.HalfToUInt16Bits((Half)source[i]);
        }
        return result;
    }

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
