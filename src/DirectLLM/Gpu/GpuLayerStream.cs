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
/// A layer is streamed in four parts (attention; ffn_norm + gate; up; down), each copied into the same VRAM buffer
/// right before the kernels that read it: the copies and the kernels serialize on the GPU anyway, so the buffer only
/// needs the largest part (41 MB for Qwen3-8B Q4_K_M instead of 120 MB for a whole layer). The CPU copies each part
/// from the mmap into a ring of write-combined staging buffers (in parallel) while the GPU works on the previous one.
/// The layer's KV prefix [0, pos0) is copied from its host KV cache into a VRAM KV buffer, the attention and FFN
/// kernels of the GPU blocks run on them, and the new K/V rows are copied into a readback buffer, which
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

    private const ulong ChunkBytes = 16UL << 20;
    private const long CopyPiece = 256 << 10;

    private readonly GpuBackend _b;
    private readonly CpuThreadPool _pool;
    private readonly LayerLayout?[] _layouts;
    // Null while released (IReservation: shrink level 3 of the memory governor); batches then run on the CPU.
    private GpuBuffer? _weights;
    private GpuBuffer? _k, _v;
    private GpuBuffer[] _ring = [];
    private GpuBuffer? _kvOut;
    private readonly ulong _maxPartBytes;
    private readonly int _kvOutSlots;
    private readonly int _firstLayer;
    private readonly ulong _kvRowBytes;
    private readonly ulong _kvOutStride;
    private readonly List<(CpuKvLayer Kv, int Pos0, int N, ulong Offset)> _pending = new();
    private readonly List<(nint Src, long Bytes, GpuBufferRange Dst, ulong StagingOffset)> _pieces = new();
    private int _next;
    private ulong _fill;
    private (int Layer, int Part) _loaded = (-1, -1);
    private (CpuKvLayer? Kv, int Pos0) _kvLoaded;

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
        _layouts = new LayerLayout?[c.LayerCount];
        _firstLayer = -1;
        ulong maxBytes = 0;
        int streamed = 0;
        foreach (int layer in layers)
        {
            LayerLayout? l = LayerLayout.TryCreate(file, c, layer);
            if (l is null)
            {
                continue;
            }
            _layouts[layer] = l;
            foreach ((string name, _, _, _, _, _) in l.Matrices)
            {
                backend.Lora?.Parts(name); // the adapters' pairs of streamed layers go to VRAM now, not mid-forward
            }
            if (_firstLayer < 0 || layer < _firstLayer)
            {
                _firstLayer = layer;
            }
            streamed++;
            maxBytes = Math.Max(maxBytes, l.MaxPartBytes);
        }
        if (streamed == 0)
        {
            throw new NotSupportedException("no layer can be streamed (no GPU kernels for its weight types)");
        }
        _kvRowBytes = (ulong)c.KvDim * 2;
        _kvOutStride = KvOutStride(c, backend.MaxBatch);
        _kvOutSlots = KvOutSlots(c, backend.MaxBatch, streamed, maxKvOutBytes);
        _maxPartBytes = maxBytes;
        HostBytes = (ulong)RingChunks(maxBytes) * ChunkBytes + (ulong)_kvOutSlots * _kvOutStride;
        Allocate();
        backend.PendingWorkDiscarded += OnWorkDiscarded;
    }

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
            GpuBuffer k = Track(d.CreateBuffer((ulong)Capacity * _kvRowBytes, GpuBufferKind.Device, "stream-k"));
            GpuBuffer v = Track(d.CreateBuffer((ulong)Capacity * _kvRowBytes, GpuBufferKind.Device, "stream-v"));
            // Room for about two parts: the CPU fills the next part while the GPU copies and computes this one.
            var ring = new GpuBuffer[RingChunks(_maxPartBytes)];
            for (int i = 0; i < ring.Length; i++)
            {
                ring[i] = Track(d.CreateBuffer(ChunkBytes, GpuBufferKind.HostVisible, $"stream-staging-{i}"));
            }
            GpuBuffer kvOut = Track(d.CreateBuffer((ulong)_kvOutSlots * _kvOutStride, GpuBufferKind.Readback,
                "stream-kv-out"));
            (_weights, _k, _v, _ring, _kvOut) = (weights, k, v, ring, kvOut);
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
    private GpuBuffer KBuffer => _k ?? throw ReleasedError();
    private GpuBuffer VBuffer => _v ?? throw ReleasedError();
    private GpuBuffer KvOut => _kvOut ?? throw ReleasedError();

    private static InvalidOperationException ReleasedError() =>
        new("the prefill stream's buffers are released; batches run on the CPU");

    /// <summary>VRAM the stream holds now: the part buffer and the KV pair (0 while released).</summary>
    public ulong ReservedBytes => (_weights?.Size ?? 0) + (_k?.Size ?? 0) + (_v?.Size ?? 0);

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
        _kvLoaded = default;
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

    /// <summary>VRAM this stream allocates: the largest part (<see cref="LayerBytes"/>) plus the KV buffers.</summary>
    public static ulong VramBytes(ulong maxPartBytes, ModelConfig c, int capacity) =>
        maxPartBytes + 2UL * (ulong)capacity * (ulong)c.KvDim * 2;

    /// <summary>Staging buffers of the ring for a largest part of <paramref name="maxPartBytes"/>: room for about two
    /// parts (the CPU fills the next part while the GPU copies and computes this one).</summary>
    private static int RingChunks(ulong maxPartBytes) => (int)Math.Clamp(2 * maxPartBytes / ChunkBytes + 1, 4, 16);

    private static ulong KvOutStride(ModelConfig c, int maxBatch) => 2 * (ulong)maxBatch * (ulong)c.KvDim * 2;

    private static int KvOutSlots(ModelConfig c, int maxBatch, int layers, ulong maxBytes = MaxKvOutBytes) =>
        (int)Math.Clamp(maxBytes / KvOutStride(c, maxBatch), 1, (ulong)Math.Max(1, layers));

    /// <summary>Host memory the stream allocates for <paramref name="layers"/> streamed layers: the staging ring
    /// (write-combined upload heap) and the K/V readback buffer (capped at <see cref="MaxKvOutBytes"/>, or one
    /// layer's rows).</summary>
    public static ulong HostBytesFor(ModelConfig c, ulong maxPartBytes, int layers, int maxBatch) =>
        layers == 0 ? 0 : (ulong)RingChunks(maxPartBytes) * ChunkBytes + (ulong)KvOutSlots(c, maxBatch, layers) * KvOutStride(c, maxBatch);

    /// <summary>Bytes of the stream buffer a layer needs (its largest part), or 0 when it cannot be streamed.</summary>
    public static ulong LayerBytes(GgufFile file, ModelConfig c, int layer) =>
        LayerLayout.TryCreate(file, c, layer)?.MaxPartBytes ?? 0;

    /// <summary>Whether <paramref name="layer"/> runs a batch of <paramref name="n"/> tokens at
    /// <paramref name="pos0"/> on the GPU.</summary>
    public bool Streams(int layer, int n, int pos0)
    {
        if (Released || _layouts[layer] is null || n > _b.MaxBatch || pos0 + n > Capacity)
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

    /// <summary>Attention of a streamed layer: loads its attention weights (unless the previous layer staged them) and
    /// its KV prefix, records the attention and the copy of the new K/V rows.</summary>
    public void RunAttention(int layer, HiddenState hidden, in BlockContext ctx)
    {
        LayerLayout l = _layouts[layer]!;
        var kv = (CpuKvLayer)ctx.Kv[layer];
        int n = hidden.NTokens, pos0 = ctx.Pos0;
        _b.EnsureOnGpu(hidden);
        Load(layer, 0);
        LoadKv(kv, pos0);
        GpuAttnBlock.Record(_b, l.Range(Weights, l.AttnNorm), l.Range(Weights, l.QkNorm), l.Weight(Weights, 0, _b.Lora),
            l.Weight(Weights, 1, _b.Lora), l.Weight(Weights, 2, _b.Lora), l.Weight(Weights, 3, _b.Lora), KBuffer, VBuffer, Capacity, n, pos0);
        ulong rows = (ulong)n * _kvRowBytes, from = (ulong)pos0 * _kvRowBytes;
        if (_pending.Count == _kvOutSlots)
        {
            // The readback buffer is full: write the rows so far into the host caches and reuse it.
            CompleteBatch();
        }
        ulong off = (ulong)_pending.Count * _kvOutStride;
        _b.Device.Copy(KvOut.Slice(off, rows), KBuffer.Slice(from, rows));
        _b.Device.Copy(KvOut.Slice(off + rows, rows), VBuffer.Slice(from, rows));
        _pending.Add((kv, pos0, n, off));
        _kvLoaded = default; // the VRAM KV now holds this layer's rows
        hidden.MarkOnDevice(_b);
        Load(layer, 1); // staged while the GPU computes the attention
    }

    /// <summary>FFN of a streamed layer (the parts gate, up and down in turn); then stages the next layer's attention
    /// weights and KV prefix while the GPU computes this one.</summary>
    public void RunFfn(int layer, HiddenState hidden, in BlockContext ctx)
    {
        LayerLayout l = _layouts[layer]!;
        ModelConfig c = _b.Config;
        GpuKernels k = _b.Kernels;
        int n = hidden.NTokens;
        _b.EnsureOnGpu(hidden);
        Load(layer, 1);
        k.RmsNorm(_b.Hidden, l.Range(Weights, l.FfnNorm), _b.Norm, n, c.EmbeddingLength, c.RmsEps);
        l.Weight(Weights, 4, _b.Lora).MatMul(k, _b.Norm, n, _b.Gate);
        Load(layer, 2);
        l.Weight(Weights, 5, _b.Lora).MatMul(k, _b.Norm, n, _b.Up);
        k.SiluMul(_b.Gate, _b.Up, n * c.FeedForwardLength);
        Load(layer, 3);
        l.Weight(Weights, 6, _b.Lora).MatMul(k, _b.Gate, n, _b.Hidden, accumulate: true);
        hidden.MarkOnDevice(_b);
        _b.Submit("streamed layer");
        LayersStreamed++;
        int next = layer + 1;
        if (next < _layouts.Length && _layouts[next] is not null && ctx.Kv[next] is CpuKvLayer nextKv)
        {
            Load(next, 0);
            LoadKv(nextKv, ctx.Pos0);
        }
    }

    /// <summary>Records the copies of part <paramref name="part"/> of <paramref name="layer"/>'s weights into the
    /// buffer (ordered after the work that reads the previous part), unless it is there already.</summary>
    private void Load(int layer, int part)
    {
        if (_loaded == (layer, part))
        {
            return;
        }
        long t0 = CpuProfiler.Start();
        LayerLayout.Part p = _layouts[layer]!.Parts[part];
        foreach ((nint src, long bytes, ulong offset) in p.Segments)
        {
            Stage(src, bytes, Weights.Slice(offset, (ulong)bytes));
        }
        FlushChunk();
        _loaded = (layer, part);
        BytesStreamed += (long)p.Bytes;
        CpuProfiler.Stop("stream.load", t0);
    }

    /// <summary>Records the copy of the KV prefix [0, pos0) of <paramref name="kv"/> into the VRAM KV buffer.</summary>
    private void LoadKv(CpuKvLayer kv, int pos0)
    {
        if (pos0 == 0 || _kvLoaded == (kv, pos0))
        {
            return;
        }
        ulong bytes = (ulong)pos0 * _kvRowBytes;
        Stage((nint)kv.K, (long)bytes, KBuffer.Slice(0, bytes));
        Stage((nint)kv.V, (long)bytes, VBuffer.Slice(0, bytes));
        FlushChunk();
        _kvLoaded = (kv, pos0);
    }

    /// <summary>Queues <paramref name="bytes"/> from host memory for <paramref name="destination"/>, filling the
    /// current staging buffer and flushing it when full.</summary>
    private void Stage(nint src, long bytes, GpuBufferRange destination)
    {
        long done = 0;
        while (done < bytes)
        {
            if (_fill == ChunkBytes)
            {
                FlushChunk();
            }
            long n = Math.Min(bytes - done, (long)(ChunkBytes - _fill));
            _pieces.Add((src + (nint)done, n, destination.Slice((ulong)done, (ulong)n), _fill));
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
        List<(nint Src, long Bytes, GpuBufferRange Dst, ulong StagingOffset)> pieces = _pieces;
        long total = (long)_fill;
        int parts = (int)((total + CopyPiece - 1) / CopyPiece);
        long tc = CpuProfiler.Start();
        _pool.For(parts, (s, e) =>
        {
            // Bytes [s, e) x CopyPiece of the staging buffer, gathered from the pieces that overlap them.
            long o0 = s * CopyPiece, o1 = Math.Min(total, e * CopyPiece);
            foreach ((nint src, long bytes, _, ulong at) in pieces)
            {
                long p0 = Math.Max(o0, (long)at), p1 = Math.Min(o1, (long)at + bytes);
                if (p0 < p1)
                {
                    Buffer.MemoryCopy((byte*)src + (p0 - (long)at), dst + p0, p1 - p0, p1 - p0);
                }
            }
        });
        CpuProfiler.Stop("stream.memcpy", tc);
        foreach ((_, long bytes, GpuBufferRange target, ulong at) in pieces)
        {
            device.Copy(target, staging.Slice(at, (ulong)bytes));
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
            ulong rows = (ulong)n * _kvRowBytes, at = (ulong)pos0 * _kvRowBytes;
            Buffer.MemoryCopy(src + off, (byte*)kv.K + at, (long)rows, (long)rows);
            Buffer.MemoryCopy(src + off + rows, (byte*)kv.V + at, (long)rows, (long)rows);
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
        _kvLoaded = default;
    }

    private void OnWorkDiscarded()
    {
        _loaded = (-1, -1);
        _kvLoaded = default;
    }

    public void Dispose()
    {
        _b.PendingWorkDiscarded -= OnWorkDiscarded;
        DisposeBuffers();
    }

    private void DisposeBuffers()
    {
        _weights?.Dispose();
        _k?.Dispose();
        _v?.Dispose();
        foreach (GpuBuffer r in _ring)
        {
            r.Dispose();
        }
        _kvOut?.Dispose();
        (_weights, _k, _v, _ring, _kvOut) = (null, null, null, [], null);
    }

    /// <summary>Where a dense layer's tensors go in the stream buffer, in four parts that each start at offset 0:
    /// attention (attn_norm, q_norm + k_norm adjacent as qk_norm_rope reads them, q, k, v, output), ffn_norm + gate,
    /// up, and down; each tensor 256-byte aligned with the weight arena's tail padding.</summary>
    private sealed class LayerLayout
    {
        public sealed record Part((nint Src, long Bytes, ulong Offset)[] Segments, ulong Bytes);

        public required Part[] Parts { get; init; }
        public required (ulong Offset, ulong Bytes) AttnNorm { get; init; }
        public required (ulong Offset, ulong Bytes) QkNorm { get; init; }
        public required (ulong Offset, ulong Bytes) FfnNorm { get; init; }

        /// <summary>q, k, v, output (part 0), gate (part 1), up (part 2), down (part 3).</summary>
        public required (string Name, GgmlType Type, int Cols, int Rows, ulong Offset, ulong Bytes)[] Matrices { get; init; }

        public ulong MaxPartBytes => Parts.Max(p => p.Bytes);

        public GpuBufferRange Range(GpuBuffer b, (ulong Offset, ulong Bytes) r) => b.Slice(r.Offset, r.Bytes);

        /// <summary>Matrix <paramref name="i"/> in the stream buffer, with the adapters' pairs of its tensor
        /// (<paramref name="lora"/>: they live in VRAM like a GPU layer's).</summary>
        public GpuWeight Weight(GpuBuffer b, int i, GpuLoraSet? lora)
        {
            (string name, GgmlType type, int cols, int rows, ulong offset, ulong bytes) = Matrices[i];
            return new GpuWeight(name, type, cols, rows, b.Slice(offset, bytes)) { Lora = lora?.Parts(name) };
        }

        public static LayerLayout? TryCreate(GgufFile f, ModelConfig c, int layer)
        {
            if (!c.Attention.IsQwen3)
            {
                // The stream records Qwen3's prologue only (no biases, QK norm, NEOX RoPE).
                return null;
            }
            string p = $"blk.{layer}.";
            bool Vector(GgufTensor t, int length) => t.Type == GgmlType.F32 && t.ElementCount == length;

            GgufTensor attnNorm = f.GetTensor(p + "attn_norm.weight"), qNorm = f.GetTensor(p + "attn_q_norm.weight"),
                kNorm = f.GetTensor(p + "attn_k_norm.weight"), ffnNorm = f.GetTensor(p + "ffn_norm.weight");
            if (!Vector(attnNorm, c.EmbeddingLength) || !Vector(qNorm, c.HeadDim) || !Vector(kNorm, c.HeadDim) ||
                !Vector(ffnNorm, c.EmbeddingLength) || c.RopeDims != c.HeadDim || c.HeadDim is not (64 or 128 or 256))
            {
                return null;
            }
            (string Name, int Cols, int Rows)[] shapes =
            [
                ("attn_q", c.EmbeddingLength, c.QDim), ("attn_k", c.EmbeddingLength, c.KvDim),
                ("attn_v", c.EmbeddingLength, c.KvDim), ("attn_output", c.QDim, c.EmbeddingLength),
                ("ffn_gate", c.EmbeddingLength, c.FeedForwardLength), ("ffn_up", c.EmbeddingLength, c.FeedForwardLength),
                ("ffn_down", c.FeedForwardLength, c.EmbeddingLength),
            ];
            var tensors = new GgufTensor[shapes.Length];
            for (int i = 0; i < shapes.Length; i++)
            {
                GgufTensor t = f.GetTensor(p + shapes[i].Name + ".weight");
                if (t.Dims.Length > 2 || t.Ne(0) != shapes[i].Cols || t.Ne(1) != shapes[i].Rows ||
                    !GpuKernels.SupportsMatMul(t.Type) || shapes[i].Cols % GpuKernels.RowGranularity(t.Type) != 0)
                {
                    return null;
                }
                tensors[i] = t;
            }

            var parts = new List<Part>();
            var segments = new List<(nint, long, ulong)>();
            ulong at = 0;

            (ulong, ulong) Place(params ReadOnlySpan<GgufTensor> group)
            {
                at = (at + GpuArena.Alignment - 1) & ~(GpuArena.Alignment - 1);
                ulong start = at, bytes = 0;
                foreach (GgufTensor t in group)
                {
                    // A header-only file (planning a model not on disk) sizes the layout; it is never uploaded.
                    segments.Add((f.HasData ? (nint)f.TensorData(t) : 0, t.ByteSize, start + bytes));
                    bytes += (ulong)t.ByteSize;
                }
                ulong padded = (bytes + GpuArena.TailPadding + 15) & ~15UL;
                at = start + padded;
                return (start, padded);
            }

            void EndPart()
            {
                parts.Add(new Part(segments.ToArray(), (at + GpuArena.Alignment - 1) & ~(GpuArena.Alignment - 1)));
                segments.Clear();
                at = 0;
            }

            var matrices = new (string, GgmlType, int, int, ulong, ulong)[shapes.Length];

            void Matrix(int i)
            {
                (ulong o, ulong b) = Place(tensors[i]);
                matrices[i] = (tensors[i].Name, tensors[i].Type, shapes[i].Cols, shapes[i].Rows, o, b);
            }

            var an = Place(attnNorm);
            var qk = Place(qNorm, kNorm);
            for (int i = 0; i < 4; i++)
            {
                Matrix(i);
            }
            EndPart();
            var fn = Place(ffnNorm);
            Matrix(4);
            EndPart();
            Matrix(5);
            EndPart();
            Matrix(6);
            EndPart();
            return new LayerLayout
            {
                Parts = parts.ToArray(),
                AttnNorm = an,
                QkNorm = qk,
                FfnNorm = fn,
                Matrices = matrices,
            };
        }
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
