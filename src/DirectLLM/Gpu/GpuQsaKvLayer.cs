using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>KV storage of a Qwen4 QSA layer in VRAM (see <see cref="CpuQsaKvLayer"/>): the fp16 K/V cache, the raw
/// indexer keys [capacity x dim] and the pooled keys [capacity / ratio + 1 x dim], both fp16. Pools are fixed relative
/// to position 0, so a truncation leaves stale pools past the new end, which the next batch that completes them
/// rebuilds.</summary>
public sealed class GpuQsaKvLayer : IKvLayer
{
    private readonly GpuDevice _device;
    private readonly int _dim, _ratio, _pools;

    public GpuQsaKvLayer(GpuDevice device, int layer, int capacity, ModelConfig c)
    {
        _device = device;
        Kv = new GpuKvLayer(device, layer, capacity, c.KvDim);
        try
        {
            Qwen4Config q = c.Qwen4!;
            int dim = Math.Max(1, q.IndexerDim);
            _dim = dim;
            _ratio = Math.Max(1, q.CompressRatio);
            _pools = capacity / _ratio + 1;
            Raw = device.CreateBuffer((ulong)capacity * (ulong)dim * 2, GpuBufferKind.Device, $"idx.{layer}.raw");
            Pooled = device.CreateBuffer(PooledBytes(c, capacity), GpuBufferKind.Device, $"idx.{layer}.pooled");
        }
        catch
        {
            Kv.Dispose();
            Raw?.Dispose();
            throw;
        }
    }

    public GpuKvLayer Kv { get; }
    public GpuBuffer Raw { get; }
    public GpuBuffer Pooled { get; }
    public int Capacity => Kv.Capacity;
    public string Device => "gpu";
    public long Bytes => Kv.Bytes + (long)Raw.Size + (long)Pooled.Size;

    private static ulong PooledBytes(ModelConfig c, int capacity)
    {
        Qwen4Config q = c.Qwen4!;
        return (ulong)(capacity / Math.Max(1, q.CompressRatio) + 1) * (ulong)Math.Max(1, q.IndexerDim) * 2;
    }

    /// <summary>VRAM of one layer at <paramref name="capacity"/> positions.</summary>
    public static ulong BytesFor(ModelConfig c, int capacity)
    {
        ulong kv = GpuKvLayer.BytesFor(capacity, c.KvDim);
        Qwen4Config q = c.Qwen4!;
        return q.IndexerHeads == 0 ? kv
            : kv + (ulong)capacity * (ulong)q.IndexerDim * 2 + PooledBytes(c, capacity);
    }

    public KvLayerState Save(int length)
    {
        KvLayerState kv = Kv.Save(length);
        int pools = CpuQsaKvLayer.PoolsOf(length, _ratio, _pools);
        return new KvLayerState
        {
            Length = length,
            K = kv.K,
            V = kv.V,
            IndexRaw = _device.Readback<ushort>(Raw, checked(length * _dim)),
            IndexPooled = _device.Readback<ushort>(Pooled, checked(pools * _dim)),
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
        KvLayerState.Check("pooled indexer keys", pooled.Length,
            (long)CpuQsaKvLayer.PoolsOf(state.Length, _ratio, _pools) * _dim);
        _device.Upload<ushort>(Raw, raw);
        _device.Upload<ushort>(Pooled, pooled);
    }

    public void Dispose()
    {
        Kv.Dispose();
        Raw.Dispose();
        Pooled.Dispose();
    }
}
