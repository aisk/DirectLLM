using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>KV storage of a Qwen4 QSA layer: the fp16 K/V cache plus the indexer's raw keys (one per position) and
/// pooled keys (one per complete pool of <see cref="Qwen4Config.CompressRatio"/> positions), both rounded to fp16 like
/// llama.cpp's f16 indexer cache. Pools are fixed relative to position 0, so a truncation only leaves stale pools past
/// the new end, which are rebuilt when a later batch completes them again.</summary>
public sealed unsafe class CpuQsaKvLayer : IKvLayer
{
    private readonly NativeBuffer _raw, _pooled;

    public CpuKvLayer Kv { get; }
    public int Capacity => Kv.Capacity;
    public string Device => "cpu";
    public long Bytes => Kv.Bytes + _raw.Bytes + _pooled.Bytes;

    public CpuQsaKvLayer(int capacity, int kvDim, Qwen4Config q)
    {
        Kv = new CpuKvLayer(capacity, kvDim);
        int dim = Math.Max(1, q.IndexerDim);
        _raw = new NativeBuffer((long)capacity * dim * sizeof(float));
        _pooled = new NativeBuffer((long)(capacity / Math.Max(1, q.CompressRatio) + 1) * dim * sizeof(float));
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
