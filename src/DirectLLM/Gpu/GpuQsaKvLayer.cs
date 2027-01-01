using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>KV storage of a Qwen4 QSA layer in VRAM (see <see cref="CpuQsaKvLayer"/>): the fp16 K/V cache, the raw
/// indexer keys [capacity x dim] and the pooled keys [capacity / ratio + 1 x dim], both fp16. Pools are fixed relative
/// to position 0, so a truncation leaves stale pools past the new end, which the next batch that completes them
/// rebuilds.</summary>
internal sealed class GpuQsaKvLayer : IKvLayer
{
    private readonly GpuDevice _device;
    private readonly ModelConfig _c;
    private readonly int _dim, _ratio, _pools, _layer;
    private readonly GpuBackend? _owner;
    private readonly bool _indexed;

    /// <param name="indexed">See <see cref="CpuQsaKvLayer"/>.</param>
    /// <param name="owner">See <see cref="GpuKvLayer"/>: counts the layer's VRAM and refuses what does not fit.</param>
    public GpuQsaKvLayer(GpuDevice device, int layer, int capacity, ModelConfig c, bool indexed,
        GpuBackend? owner = null)
    {
        _indexed = indexed;
        _device = device;
        _c = c;
        _layer = layer;
        _owner = owner;
        Qwen4Config q = c.Qwen4!;
        _dim = Math.Max(1, q.IndexerDim);
        _ratio = Math.Max(1, q.CompressRatio);
        _pools = capacity / _ratio + 1;
        Kv = new GpuKvLayer(device, layer, capacity, c.KRowBytes, c.VRowBytes, owner);
        try
        {
            (Raw, Pooled) = CreateIndex(Kv.Allocated);
            _indexAllocated = Kv.Allocated;
        }
        catch
        {
            Kv.Dispose();
            throw;
        }
    }

    private ulong RawBytes(int positions) => (ulong)positions * (ulong)_dim * 2;

    private ulong IndexBytes(int positions) => RawBytes(positions) + PooledBytes(_c, positions);

    private (GpuBuffer Raw, GpuBuffer Pooled) CreateIndex(int positions)
    {
        ulong bytes = IndexBytes(positions);
        _owner?.TakeKv(bytes);
        GpuBuffer? raw = null;
        try
        {
            if (_device.TiledBuffers)
            {
                // Tiled like the K/V cache (GpuKvLayer): the capacity reserved, the positions mapped.
                raw = _device.CreateTiledBuffer(RawBytes(Capacity), RawBytes(positions), $"idx.{_layer}.raw");
                return (raw, _device.CreateTiledBuffer(PooledBytes(_c, Capacity), PooledBytes(_c, positions),
                    $"idx.{_layer}.pooled"));
            }
            raw = _device.CreateBuffer(RawBytes(positions), GpuBufferKind.Device, $"idx.{_layer}.raw");
            return (raw, _device.CreateBuffer(PooledBytes(_c, positions), GpuBufferKind.Device, $"idx.{_layer}.pooled"));
        }
        catch
        {
            raw?.Dispose();
            _owner?.GiveKv(bytes);
            throw;
        }
    }

    public GpuKvLayer Kv { get; }
    public GpuBuffer Raw { get; private set; }
    public GpuBuffer Pooled { get; private set; }
    public int Capacity => Kv.Capacity;
    public int Allocated => Kv.Allocated;
    public string Device => "gpu";
    public long Bytes => Kv.Bytes + (long)IndexBytes(_indexAllocated);

    public long BytesAt(int positions) => (long)BytesFor(_c, positions);

    /// <summary>Grows (or shrinks) K/V and the indexer keys together; the pools are fixed relative to position 0, so
    /// the first ones keep their rows.</summary>
    public void Resize(int positions, int length)
    {
        positions = Math.Clamp(positions, Math.Max(1, length), Capacity);
        if (positions == Allocated)
        {
            return;
        }
        if (Raw.Tiled)
        {
            ResizeTiles(positions, length);
            return;
        }
        (GpuBuffer raw, GpuBuffer pooled) = CreateIndex(positions);
        try
        {
            // Submitted before the layer takes any new buffer, K/V's last: a failure leaves it all as it was.
            _device.Copy(raw, 0, Raw, 0, RawBytes(length));
            ulong pools = (ulong)CpuQsaKvLayer.PoolsOf(length, _ratio, _pools) * (ulong)_dim * 2;
            _device.Copy(pooled, 0, Pooled, 0, Math.Min(pools, Math.Min(pooled.Size, Pooled.Size)));
            _device.Flush("kv index resize");
            Kv.Resize(positions, length);
        }
        catch
        {
            ReleaseIndex(raw, pooled, positions);
            throw;
        }
        ReleaseIndex(Raw, Pooled, _indexAllocated);
        (Raw, Pooled) = (raw, pooled);
        _indexAllocated = positions;
    }

    /// <summary>The positions the indexer keys hold (the K/V cache's <see cref="Allocated"/> moves first).</summary>
    private int _indexAllocated;

    /// <summary>Resize of tiled buffers (<see cref="GpuDevice.MapTiles"/>): the indexer keys and pools map or release
    /// tiles in place, and K/V do the same (<see cref="GpuKvLayer"/>).</summary>
    private void ResizeTiles(int positions, int length)
    {
        ulong before = IndexBytes(_indexAllocated), after = IndexBytes(positions);
        if (after > before)
        {
            _owner?.TakeKv(after - before);
            try
            {
                _device.MapTiles(Raw, RawBytes(positions));
                _device.MapTiles(Pooled, PooledBytes(_c, positions));
                Kv.Resize(positions, length);
            }
            catch
            {
                _device.MapTiles(Raw, RawBytes(_indexAllocated));
                _device.MapTiles(Pooled, PooledBytes(_c, _indexAllocated));
                _owner?.GiveKv(after - before);
                throw;
            }
        }
        else
        {
            Kv.Resize(positions, length);
            _device.MapTiles(Raw, RawBytes(positions));
            _device.MapTiles(Pooled, PooledBytes(_c, positions));
            _owner?.GiveKv(before - after);
        }
        _indexAllocated = positions;
    }

    private static ulong PooledBytes(ModelConfig c, int capacity)
    {
        Qwen4Config q = c.Qwen4!;
        return (ulong)(capacity / Math.Max(1, q.CompressRatio) + 1) * (ulong)Math.Max(1, q.IndexerDim) * 2;
    }

    /// <summary>VRAM of one layer at <paramref name="capacity"/> positions.</summary>
    public static ulong BytesFor(ModelConfig c, int capacity)
    {
        ulong kv = GpuKvLayer.BytesFor(capacity, c);
        Qwen4Config q = c.Qwen4!;
        return q.IndexerHeads == 0 ? kv
            : kv + (ulong)capacity * (ulong)q.IndexerDim * 2 + PooledBytes(c, capacity);
    }

    public KvRowLayout Layout => Kv.Layout with { Kind = KvLayerKind.Qsa, IndexRowElements = _dim, PoolRatio = _ratio };

    public KvLayerState Save(int length)
    {
        KvLayerState kv = Kv.Save(length);
        int stored = _indexed ? length : 0;
        return new KvLayerState
        {
            Length = length,
            K = kv.K,
            V = kv.V,
            IndexRaw = ReadRows(Raw, stored, length),
            IndexPooled = ReadRows(Pooled, stored / _ratio, CpuQsaKvLayer.PoolsOf(length, _ratio, _pools)),
        };
    }

    /// <summary>The first <paramref name="written"/> rows of <paramref name="source"/>, then zeros up to
    /// <paramref name="rows"/>: the others hold nothing a batch wrote for these positions.</summary>
    private ushort[] ReadRows(GpuBuffer source, int written, int rows)
    {
        var result = new ushort[checked(rows * _dim)];
        if (written > 0)
        {
            _device.Readback(source, result.AsSpan(0, written * _dim));
        }
        return result;
    }

    public void Load(KvLayerState state)
    {
        if (state.Length > Allocated)
        {
            Resize(state.Length, 0);
        }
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

    private void ReleaseIndex(GpuBuffer raw, GpuBuffer pooled, int positions)
    {
        _owner?.GiveKv(IndexBytes(positions));
        raw.Dispose();
        pooled.Dispose();
    }

    public void Dispose()
    {
        Kv.Dispose();
        ReleaseIndex(Raw, Pooled, _indexAllocated);
    }
}
