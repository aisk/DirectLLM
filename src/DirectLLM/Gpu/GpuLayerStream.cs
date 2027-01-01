using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Gpu;

/// <summary>Runs prefill batches of the CPU layers of a partial offload on the GPU by streaming their weights through
/// one small VRAM buffer, the way llama.cpp offloads large batches of host-resident layers. A CPU layer of Qwen3-8B
/// costs about 1 ms per token on the CPU, while copying its ~120 MB of weights over PCIe and running the GEMMs costs
/// about 20 ms per batch, so batches of <see cref="MinTokens"/> or more tokens are several times faster.
///
/// The stream builds the layer's own GPU blocks (<see cref="GpuPreNormAttention.Dense"/>,
/// <see cref="GpuPreNormBlock.DenseFfn"/>), so it runs what a resident layer runs: the family's prologue, gate, window and
/// post norms. Only their weights differ (<see cref="StreamedWeights"/>): a matrix is copied into one small VRAM buffer
/// when a kernel is about to read it, in the parts <see cref="StreamedLayer"/> packs. The copies and the kernels serialize
/// on the GPU anyway, so the buffer only needs the largest part. The CPU copies each part from the mmap into a ring of
/// write-combined staging buffers (in parallel) while the GPU works on the previous one. The rows of the layer's KV the
/// batch reads are copied from its host KV cache into a VRAM KV layer, which the attention block runs on
/// (<see cref="BlockContext.LayerKv"/>), and the new K/V rows are copied into a readback buffer, which
/// <see cref="CompleteBatch"/> writes into the host KV cache, where decode (on the CPU) reads them. Decode and the
/// batches the cost model (<see cref="Cost"/>) gives to the CPU run on the CPU blocks.
///
/// The readback buffer holds the new rows of at most <see cref="MaxKvOutBytes"/>: when a batch streams more layers
/// than fit, the rows of the layers so far are written into the host caches mid-batch (one wait) and the buffer is
/// reused. Rows past the committed KV length are not read before they are rewritten, so an abort after such a flush
/// leaves the cache consistent.</summary>
internal sealed unsafe class GpuLayerStream : IForwardParticipant, IReservation, IDisposable
{
    /// <summary>Smallest batch streamed without a cost model (<see cref="Cost"/> null, tests): a Qwen3-8B layer
    /// costs ~20 ms on the GPU with its weight copy and ~1 ms per token on the CPU.</summary>
    public const int DefaultMinTokens = 32;

    /// <summary>Cap of the K/V readback buffer (host memory, one buffer).</summary>
    public const ulong MaxKvOutBytes = 256UL << 20;

    private const ulong ChunkBytes = StreamedLayer.PartBytes;
    private const long CopyPiece = 256 << 10;

    private readonly GpuBackend _b;
    private readonly CpuThreadPool _pool;
    private readonly StreamedLayer?[] _plans;
    private readonly (GpuPreNormAttention Attention, GpuPreNormBlock Ffn)[] _blocks;
    private readonly GpuArena _vectors;
    // Null while released (IReservation: shrink level 3 of the memory governor); batches then run on the CPU.
    private GpuBuffer? _weights;
    private GpuKvLayer? _kv;
    private GpuBuffer[] _ring = [];
    private GpuBuffer? _kvOut;
    private readonly ulong _maxPartBytes;
    private readonly int _kvOutSlots;
    private readonly int _firstLayer;
    private readonly ulong _kRowBytes, _vRowBytes;
    private readonly ulong _kvOutStride;
    private readonly List<(CpuKvLayer Kv, int Pos0, int N, ulong Offset)> _pending = new();
    private readonly List<Piece> _pieces = new();
    private int _next;
    private ulong _fill;

    /// <summary>Bytes queued for the current staging buffer at <paramref name="At"/>: rows of <paramref name="RowBytes"/>
    /// that start every <paramref name="Stride"/> bytes of host memory, packed, from byte <paramref name="Skip"/> of them
    /// on.</summary>
    private readonly record struct Piece(nint Src, long RowBytes, long Stride, long Skip, long Bytes, GpuBufferRange Dst, ulong At);

    /// <summary>A matrix tile in the mapped file.</summary>
    private readonly record struct Source(nint Src, long RowBytes, long Stride, long Rows, ulong Offset);

    // The tiles of each part of each layer.
    private readonly Source[][]?[] _parts;
    private (int Layer, int Part) _loaded = (-1, -1);

    /// <summary>Without a <see cref="Cost"/>: batches of at least this many tokens are streamed.</summary>
    public int MinTokens { get; init; } = DefaultMinTokens;

    /// <summary>Per-batch decision (stream or CPU); null = <see cref="MinTokens"/>.</summary>
    public StreamCostModel? Cost { get; init; }

    /// <summary>With <see cref="Cpu.CpuProfiler"/> enabled: one line per prefill batch with the decision.</summary>
    public Action<string>? Log { get; init; }

    /// <summary>Host bytes of the staging ring and the K/V readback buffer.</summary>
    public ulong HostBytes { get; }

    /// <summary>Layers whose rows the K/V readback buffer holds before a mid-batch flush.</summary>
    public int KvOutLayers => _kvOutSlots;

    /// <summary>KV slots of the VRAM KV buffer (batches that would end past it run on the CPU).</summary>
    public int Capacity { get; }

    /// <summary>Layers streamed so far (statistics, tests).</summary>
    public long LayersStreamed { get; private set; }

    /// <summary>Weight bytes copied to the GPU so far.</summary>
    public long BytesStreamed { get; private set; }

    /// <summary><paramref name="layers"/>: the CPU layers to stream (each is checked: a layer whose weight types have
    /// no GPU kernel keeps running on the CPU). <paramref name="capacity"/>: KV slots of the VRAM KV buffer (the
    /// context size). <paramref name="maxKvOutBytes"/>: cap of the K/V readback buffer (tests use a small one to
    /// flush mid-batch).</summary>
    public GpuLayerStream(GpuBackend backend, CpuThreadPool pool, GgufFile file, IEnumerable<int> layers, int capacity,
        ulong maxKvOutBytes = MaxKvOutBytes)
    {
        _b = backend;
        _pool = pool;
        ModelConfig c = backend.Config;
        if (c.IsMoe)
        {
            throw new NotSupportedException("streaming MoE layers is not supported");
        }
        Capacity = capacity;
        _plans = new StreamedLayer?[c.LayerCount];
        _parts = new Source[][]?[c.LayerCount];
        _blocks = new (GpuPreNormAttention, GpuPreNormBlock)[c.LayerCount];
        foreach (int layer in layers)
        {
            if (StreamedLayer.TryCreate(file, c, layer) is { } plan)
            {
                _plans[layer] = plan;
                _parts[layer] = Sources(file, plan);
            }
        }
        StreamedLayer[] plans = _plans.OfType<StreamedLayer>().ToArray();
        if (plans.Length == 0)
        {
            throw new NotSupportedException("no layer can be streamed (no GPU kernels for its weight types)");
        }
        _firstLayer = plans[0].Layer;
        (_kRowBytes, _vRowBytes) = ((ulong)c.KRowBytes, (ulong)c.VRowBytes);
        _kvOutStride = KvOutStride(c, backend.MaxBatch);
        _kvOutSlots = KvOutSlots(c, backend.MaxBatch, plans.Length, maxKvOutBytes);
        _maxPartBytes = plans.Max(p => p.MaxPartBytes);
        HostBytes = (ulong)RingChunks(_maxPartBytes) * ChunkBytes + (ulong)_kvOutSlots * _kvOutStride;
        _vectors = new GpuArena(backend.Device, "stream-vectors");
        try
        {
            _vectors.Reserve(plans.SelectMany(p => p.Vectors).ToArray());
            foreach (StreamedLayer plan in plans)
            {
                backend.Streamed = new StreamedWeights(this, plan, _vectors);
                _blocks[plan.Layer] = (GpuPreNormAttention.Dense(backend, file, plan.Layer),
                    GpuPreNormBlock.DenseFfn(backend, file, plan.Layer));
            }
            Allocate();
        }
        catch
        {
            _vectors.Dispose();
            throw;
        }
        finally
        {
            backend.Streamed = null;
        }
        backend.PendingWorkDiscarded += OnWorkDiscarded;
    }

    /// <summary>Where the tiles of each of <paramref name="plan"/>'s parts are in the file and in the part.</summary>
    private static Source[][] Sources(GgufFile file, StreamedLayer plan) => plan.Places.GroupBy(x => x.Value.Part)
        .OrderBy(g => g.Key).Select(g => g.Select(x =>
        {
            (MatrixTile tile, StreamedLayer.Place place) = (x.Key, x.Value);
            GgufTensor t = file.GetTensor(tile.Name);
            long stride = GgmlTypeInfo.RowSize(t.Type, t.Ne(0)), row = GgmlTypeInfo.RowSize(t.Type, tile.Cols);
            nint src = (nint)file.TensorData(t) + (nint)(tile.Row * stride + GgmlTypeInfo.RowSize(t.Type, tile.Col));
            return new Source(src, row, stride, tile.Rows, place.Offset);
        }).ToArray()).ToArray();

    /// <summary>Creates the VRAM buffers (the part buffer and the KV pair) and the host ones (the staging ring and the
    /// K/V readback buffer); on failure releases what it made and throws.</summary>
    private void Allocate()
    {
        GpuDevice d = _b.Device;
        var created = new List<GpuBuffer>();
        GpuBuffer Track(GpuBuffer x)
        {
            created.Add(x);
            return x;
        }
        try
        {
            GpuBuffer weights = Track(d.CreateBuffer(_maxPartBytes, GpuBufferKind.Device, "stream-weights"));
            // Room for about two parts: the CPU fills the next part while the GPU copies and computes this one.
            var ring = new GpuBuffer[RingChunks(_maxPartBytes)];
            for (int i = 0; i < ring.Length; i++)
            {
                ring[i] = Track(d.CreateBuffer(ChunkBytes, GpuBufferKind.HostVisible, $"stream-staging-{i}"));
            }
            GpuBuffer kvOut = Track(d.CreateBuffer((ulong)_kvOutSlots * _kvOutStride, GpuBufferKind.Readback,
                "stream-kv-out"));
            GpuKvLayer kv = new(d, _firstLayer, Capacity, _b.Config.KRowBytes, _b.Config.VRowBytes);
            try
            {
                kv.Resize(Capacity, 0);
            }
            catch
            {
                kv.Dispose();
                throw;
            }
            (_weights, _kv, _ring, _kvOut) = (weights, kv, ring, kvOut);
            _next = 0;
        }
        catch
        {
            foreach (GpuBuffer x in created)
            {
                x.Dispose();
            }
            throw;
        }
    }

    private GpuBuffer Weights => _weights ?? throw ReleasedError();
    private GpuKvLayer Kv => _kv ?? throw ReleasedError();
    private GpuBuffer KvOut => _kvOut ?? throw ReleasedError();

    private static InvalidOperationException ReleasedError() =>
        new("the prefill stream's buffers are released; batches run on the CPU");

    /// <summary>VRAM <see cref="Release"/> gives back: the part buffer and the KV layer (0 while released); the norms stay.</summary>
    public ulong ReservedBytes => (_weights?.Size ?? 0) + (ulong)(_kv?.Bytes ?? 0);

    /// <summary>Whether the governor released the buffers (<see cref="Release"/>): every batch runs on the CPU.</summary>
    public bool Released => _weights is null;

    /// <summary>Releases every buffer (the governor's shrink level 3, between steps: no batch is open); batches run on
    /// the CPU until <see cref="Restore"/>. GPU work still in flight keeps them until its fence. Returns the VRAM
    /// released.</summary>
    public ulong Release()
    {
        ulong bytes = ReservedBytes;
        if (Released)
        {
            return 0;
        }
        DisposeBuffers();
        _loaded = (-1, -1);
        return bytes;
    }

    /// <summary>Creates the buffers again; null on success, else why not.</summary>
    public string? Restore()
    {
        if (!Released)
        {
            return null;
        }
        try
        {
            Allocate();
            return null;
        }
        catch (OutOfVideoMemoryException e)
        {
            return $"out of video memory ({e.Message})";
        }
    }

    /// <summary>VRAM this stream allocates: the largest part (<see cref="StreamedLayer.MaxPartBytes"/>), the KV layer and
    /// the streamed layers' norms.</summary>
    public static ulong VramBytes(ulong maxPartBytes, ulong vectorBytes, ModelConfig c, int capacity) =>
        maxPartBytes + GpuKvLayer.BytesFor(capacity, c) + vectorBytes;

    /// <summary>Staging buffers of the ring for a largest part of <paramref name="maxPartBytes"/>: room for about two
    /// parts (the CPU fills the next part while the GPU copies and computes this one).</summary>
    private static int RingChunks(ulong maxPartBytes) => (int)Math.Clamp(2 * maxPartBytes / ChunkBytes + 1, 4, 16);

    private static ulong KvOutStride(ModelConfig c, int maxBatch) => (ulong)maxBatch * (ulong)c.KvRowBytes;

    private static int KvOutSlots(ModelConfig c, int maxBatch, int layers, ulong maxBytes = MaxKvOutBytes) =>
        (int)Math.Clamp(maxBytes / KvOutStride(c, maxBatch), 1, (ulong)Math.Max(1, layers));

    /// <summary>Host memory the stream allocates for <paramref name="layers"/> streamed layers: the staging ring
    /// (write-combined upload heap) and the K/V readback buffer (capped at <see cref="MaxKvOutBytes"/>, or one
    /// layer's rows).</summary>
    public static ulong HostBytesFor(ModelConfig c, ulong maxPartBytes, int layers, int maxBatch) =>
        layers == 0 ? 0 : (ulong)RingChunks(maxPartBytes) * ChunkBytes + (ulong)KvOutSlots(c, maxBatch, layers) * KvOutStride(c, maxBatch);

    /// <summary>Whether <paramref name="layer"/> runs a batch of <paramref name="n"/> tokens at
    /// <paramref name="pos0"/> on the GPU.</summary>
    public bool Streams(int layer, int n, int pos0)
    {
        if (Released || _plans[layer] is null || n > _b.MaxBatch || pos0 + n > Capacity)
        {
            return false;
        }
        bool streams = Cost?.Streams(n, pos0) ?? n >= MinTokens;
        if (layer == _firstLayer && n > 1 && Log is not null && CpuProfiler.Enabled)
        {
            Log(Cost is { } m
                ? $"prefill stream: batch {n} at {pos0}: {(streams ? "GPU" : "CPU")} (est. {m.StreamSeconds(n, pos0) * 1e3:F1} ms " +
                  $"streamed vs {m.CpuSeconds(n, pos0) * 1e3:F1} ms on the CPU per layer)"
                : $"prefill stream: batch {n} at {pos0}: {(streams ? "GPU" : "CPU")} (min {MinTokens} tokens)");
        }
        return streams;
    }

    /// <summary>Attention of a streamed layer: loads the KV rows the batch reads, runs the block on them and records the copy
    /// of the new K/V rows.</summary>
    public void RunAttention(int layer, HiddenState hidden, in BlockContext ctx)
    {
        var kv = (CpuKvLayer)ctx.Kv[layer];
        int n = hidden.NTokens, pos0 = ctx.Pos0;
        kv.Slot(pos0, n); // throws unless the host cache holds what the batch reads and has room for its rows
        LoadKv(kv, layer, pos0);
        _blocks[layer].Attention.Run(hidden, ctx with { LayerKv = Kv });
        ulong kBytes = (ulong)n * _kRowBytes, vBytes = (ulong)n * _vRowBytes;
        if (_pending.Count == _kvOutSlots)
        {
            // The readback buffer is full: write the rows so far into the host caches and reuse it.
            CompleteBatch();
        }
        ulong off = (ulong)_pending.Count * _kvOutStride;
        _b.Device.Copy(KvOut.Slice(off, kBytes), Kv.K.Slice((ulong)pos0 * _kRowBytes, kBytes));
        _b.Device.Copy(KvOut.Slice(off + kBytes, vBytes), Kv.V.Slice((ulong)pos0 * _vRowBytes, vBytes));
        _pending.Add((kv, pos0, n, off));
    }

    /// <summary>FFN of a streamed layer.</summary>
    public void RunFfn(int layer, HiddenState hidden, in BlockContext ctx)
    {
        _blocks[layer].Ffn.Run(hidden, ctx);
        LayersStreamed++;
    }

    /// <summary>The stream's buffer with part <paramref name="part"/> of <paramref name="layer"/>'s matrices: records their
    /// copies (ordered after the work that reads the part before) unless they are there already.</summary>
    public GpuBufferRange Load(int layer, int part)
    {
        if (_loaded != (layer, part))
        {
            long t0 = CpuProfiler.Start();
            foreach (Source s in _parts[layer]![part])
            {
                long bytes = s.RowBytes * s.Rows;
                Stage(s.Src, s.RowBytes, s.Stride, bytes, Weights.Slice(s.Offset, (ulong)bytes));
                BytesStreamed += bytes;
            }
            FlushChunk();
            _loaded = (layer, part);
            CpuProfiler.Stop("stream.load", t0);
        }
        return Weights;
    }

    /// <summary>Records the copy of the rows of <paramref name="kv"/> before <paramref name="pos0"/> that
    /// <paramref name="layer"/> reads (all, or its window's) into the VRAM KV layer.</summary>
    private void LoadKv(CpuKvLayer kv, int layer, int pos0)
    {
        int from = KvWindow.FirstKey(pos0, _b.Config.WindowOf(layer));
        from -= from % KvRowStep;
        if (pos0 == from)
        {
            return;
        }
        // The host cache may start at a later position (KvWindow); the VRAM one holds every position.
        StageRows((nint)kv.K, Kv.K, _kRowBytes);
        StageRows((nint)kv.V, Kv.V, _vRowBytes);
        FlushChunk();

        void StageRows(nint host, GpuBuffer rows, ulong rowBytes)
        {
            ulong bytes = (ulong)(pos0 - from) * rowBytes;
            Stage(host + (nint)(from - kv.Origin) * (nint)rowBytes, (long)bytes, (long)bytes, (long)bytes,
                rows.Slice((ulong)from * rowBytes, bytes));
        }
    }

    /// <summary>DirectML's cache range starts at a multiple of this many rows.</summary>
    private const int KvRowStep = KvWindow.Step;

    /// <summary>Queues <paramref name="bytes"/> of host memory, in rows of <paramref name="rowBytes"/> every
    /// <paramref name="stride"/> bytes, for <paramref name="destination"/>, where they are packed, filling the current
    /// staging buffer and flushing it when full.</summary>
    private void Stage(nint src, long rowBytes, long stride, long bytes, GpuBufferRange destination)
    {
        long done = 0;
        while (done < bytes)
        {
            if (_fill == ChunkBytes)
            {
                FlushChunk();
            }
            long n = Math.Min(bytes - done, (long)(ChunkBytes - _fill));
            _pieces.Add(new Piece(src, rowBytes, stride, done, n, destination.Slice((ulong)done, (ulong)n), _fill));
            _fill += (ulong)n;
            done += n;
        }
    }

    /// <summary>Copies the queued pieces into the next staging buffer (waiting until the GPU has copied out of it the
    /// last time), records their copies into VRAM and submits, so the GPU copies while the CPU fills the next one.</summary>
    private void FlushChunk()
    {
        if (_pieces.Count == 0)
        {
            _fill = 0;
            return;
        }
        GpuBuffer staging = _ring[_next];
        _next = (_next + 1) % _ring.Length;
        GpuDevice device = _b.Device;
        if (staging.Epoch == device.OpenEpoch)
        {
            _b.Submit("stream staging");
        }
        if (!device.IsComplete(staging.LastUseFence))
        {
            long tw = CpuProfiler.Start();
            device.Wait(staging.LastUseFence);
            CpuProfiler.Stop("stream.staging-wait", tw);
        }
        byte* dst = staging.MappedPointer;
        List<Piece> pieces = _pieces;
        long total = (long)_fill;
        int parts = (int)((total + CopyPiece - 1) / CopyPiece);
        long tc = CpuProfiler.Start();
        _pool.For(parts, (s, e) =>
        {
            // Bytes [s, e) x CopyPiece of the staging buffer, gathered from the pieces that overlap them.
            long o0 = s * CopyPiece, o1 = Math.Min(total, e * CopyPiece);
            foreach (Piece p in pieces)
            {
                long p0 = Math.Max(o0, (long)p.At), p1 = Math.Min(o1, (long)p.At + p.Bytes);
                while (p0 < p1)
                {
                    (long row, long col) = Math.DivRem(p.Skip + p0 - (long)p.At, p.RowBytes);
                    long n = p.Stride == p.RowBytes ? p1 - p0 : Math.Min(p1 - p0, p.RowBytes - col);
                    Buffer.MemoryCopy((byte*)p.Src + row * p.Stride + col, dst + p0, n, n);
                    p0 += n;
                }
            }
        });
        CpuProfiler.Stop("stream.memcpy", tc);
        foreach (Piece p in pieces)
        {
            device.Copy(p.Dst, staging.Slice(p.At, (ulong)p.Bytes));
        }
        _pieces.Clear();
        _fill = 0;
        _b.Submit("stream copy");
    }

    /// <summary>Writes the K/V rows the streamed layers computed into their host KV caches (before the batch's KV is
    /// committed).</summary>
    public void CompleteBatch()
    {
        if (_pending.Count == 0)
        {
            return;
        }
        GpuDevice device = _b.Device;
        if (KvOut.Epoch == device.OpenEpoch)
        {
            _b.Submit("stream kv");
        }
        long t0 = CpuProfiler.Start();
        _b.WaitSpin(KvOut.LastUseFence);
        CpuProfiler.Stop("stream.kv-wait", t0);
        byte* src = KvOut.MappedPointer;
        foreach ((CpuKvLayer kv, int pos0, int n, ulong off) in _pending)
        {
            ulong kBytes = (ulong)n * _kRowBytes, vBytes = (ulong)n * _vRowBytes, slot = (ulong)kv.Slot(pos0, n);
            Buffer.MemoryCopy(src + off, (byte*)kv.K + slot * _kRowBytes, (long)kBytes, (long)kBytes);
            Buffer.MemoryCopy(src + off + kBytes, (byte*)kv.V + slot * _vRowBytes, (long)vBytes, (long)vBytes);
        }
        _pending.Clear();
    }

    public void AbortForward()
    {
        _pending.Clear();
        _pieces.Clear();
        _fill = 0;
        // The recorded copies may be discarded.
        _loaded = (-1, -1);
    }

    private void OnWorkDiscarded() => _loaded = (-1, -1);

    public void Dispose()
    {
        _b.PendingWorkDiscarded -= OnWorkDiscarded;
        DisposeBuffers();
        _vectors.Dispose();
    }

    private void DisposeBuffers()
    {
        _weights?.Dispose();
        _kv?.Dispose();
        foreach (GpuBuffer r in _ring)
        {
            r.Dispose();
        }
        _kvOut?.Dispose();
        (_weights, _kv, _ring, _kvOut) = (null, null, [], null);
    }
}

/// <summary>A CPU attention block whose prefill batches run on the GPU through a <see cref="GpuLayerStream"/>. The KV
/// cache stays in host memory (decode reads it on the CPU).</summary>
internal sealed class StreamedAttnBlock : IAttentionBlock
{
    private readonly IAttentionBlock _cpu;
    private readonly GpuLayerStream _stream;

    public StreamedAttnBlock(IAttentionBlock cpu, GpuLayerStream stream)
    {
        _cpu = cpu;
        _stream = stream;
    }

    public int Layer => _cpu.Layer;
    public BlockKind Kind => _cpu.Kind;
    public string Device => _cpu.Device;

    public IKvLayer CreateKvLayer(int capacity) => _cpu.CreateKvLayer(capacity);

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        if (_stream.Streams(Layer, hidden.NTokens, ctx.Pos0) && ctx.Kv[Layer] is CpuKvLayer)
        {
            _stream.RunAttention(Layer, hidden, ctx);
        }
        else
        {
            _cpu.Run(hidden, ctx);
        }
    }

    public void Dispose() => _cpu.Dispose();
}

/// <summary>A CPU FFN block whose prefill batches run on the GPU through a <see cref="GpuLayerStream"/>.</summary>
internal sealed class StreamedFfnBlock : IBlockExecutor
{
    private readonly IBlockExecutor _cpu;
    private readonly GpuLayerStream _stream;

    public StreamedFfnBlock(IBlockExecutor cpu, GpuLayerStream stream)
    {
        _cpu = cpu;
        _stream = stream;
    }

    public int Layer => _cpu.Layer;
    public BlockKind Kind => _cpu.Kind;
    public string Device => _cpu.Device;

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        if (_stream.Streams(Layer, hidden.NTokens, ctx.Pos0) && ctx.Kv[Layer] is CpuKvLayer)
        {
            _stream.RunFfn(Layer, hidden, ctx);
        }
        else
        {
            _cpu.Run(hidden, ctx);
        }
    }

    public void Dispose() => _cpu.Dispose();
}
