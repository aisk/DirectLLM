using System.Diagnostics;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Gpu;

/// <summary>Where the routed experts of GPU layers run.</summary>
public enum ExpertMode
{
    /// <summary>On the CPU from the mmap (attention, norms and router of the layer stay on the GPU).</summary>
    Cpu,

    /// <summary>Every expert resident in VRAM; routed ids never leave the GPU in decode.</summary>
    Resident,

    /// <summary>A VRAM slot cache over the experts (LRU); ids are read back per layer to find misses.</summary>
    Cache,
}

/// <summary>What the slot cache does with a miss.</summary>
public enum ExpertMissPolicy
{
    /// <summary>Upload the expert into a slot (evicting the LRU one) and compute it on the GPU.</summary>
    Upload,

    /// <summary>Compute the miss on the CPU from the mmap while the GPU computes the hits; upload at most
    /// <see cref="GpuMoeOptions.CpuPolicyUploadsPerLayer"/> misses per layer so the cache still warms up.</summary>
    Cpu,
}

public sealed record GpuMoeOptions
{
    public ExpertMode Mode { get; init; } = ExpertMode.Cache;

    /// <summary>Slots of the expert cache (Cache mode).</summary>
    public int CacheSlots { get; init; }

    public ExpertMissPolicy DecodeMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

    public ExpertMissPolicy PrefillMissPolicy { get; init; } = ExpertMissPolicy.Upload;

    public int CpuPolicyUploadsPerLayer { get; init; } = 1;

    /// <summary>Batches of at least this many tokens use the grouped expert GEMM; smaller ones one matvec per pair.</summary>
    public int GemmMinTokens { get; init; } = 8;

    /// <summary>Batches of at least this many tokens evict the most recently used unpinned slot on a full cache
    /// (see <see cref="ExpertSlotLru.Allocate"/>): prefill sweeps every expert in layer order.</summary>
    public int ScanMinTokens { get; init; } = 32;

    /// <summary>Per-layer LRU partitions instead of one global LRU (null = per layer when the cache holds fewer than
    /// two tokens' worth of experts: a global LRU smaller than one token's working set evicts each layer's experts
    /// just before the next token needs them).</summary>
    public bool? PerLayerCache { get; init; } = Environment.GetEnvironmentVariable("DLLM_EXPERT_PER_LAYER") switch
    {
        "1" => true,
        "0" => false,
        _ => null,
    };

    /// <summary>Expert uploads between submissions, so the GPU copies while the CPU fills the next staging buffer.</summary>
    public int UploadsPerSubmit { get; init; } = 2;

    /// <summary>Largest slot page (each page is one buffer, below 4 GiB).</summary>
    public ulong MaxPageBytes { get; init; } = (4UL << 30) - (64UL << 20);
}

/// <summary>Byte layout of one expert in a VRAM slot: [gate | up | down] in GGUF layout. When gate and up have the
/// same type they form one [2 nff x n_embd] matrix (one kernel); otherwise they run as two.</summary>
public readonly record struct ExpertSlotLayout(GgmlType GateType, GgmlType UpType, GgmlType DownType, ulong GateBytes,
    ulong UpBytes, ulong DownBytes)
{
    /// <summary>Gate and up share a type: one fused matrix.</summary>
    public bool FusedGateUp => GateType == UpType;

    public ulong UpOffset => GateBytes;
    public ulong DownOffset => GateBytes + UpBytes;

    /// <summary>Bytes the expert occupies (without padding).</summary>
    public ulong Bytes => GateBytes + UpBytes + DownBytes;

    /// <summary>Slot stride: room for the kernels' tail reads, 256-byte aligned.</summary>
    public ulong SlotBytes => (Bytes + GpuKernels.WeightTailPadding + 255) & ~255UL;

    public static ExpertSlotLayout Of(GgufFile f, int layer, ModelConfig c)
    {
        string p = $"blk.{layer}.";
        GgufTensor gate = f.GetTensor(p + "ffn_gate_exps.weight");
        GgufTensor up = f.GetTensor(p + "ffn_up_exps.weight");
        GgufTensor down = f.GetTensor(p + "ffn_down_exps.weight");
        MmapExpertWeights.CheckExperts(gate, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
        MmapExpertWeights.CheckExperts(up, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
        MmapExpertWeights.CheckExperts(down, c.ExpertFeedForwardLength, c.EmbeddingLength, c.ExpertCount);
        return new ExpertSlotLayout(gate.Type, up.Type, down.Type,
            GpuKernels.WeightBytes(gate.Type, c.EmbeddingLength, c.ExpertFeedForwardLength),
            GpuKernels.WeightBytes(up.Type, c.EmbeddingLength, c.ExpertFeedForwardLength),
            GpuKernels.WeightBytes(down.Type, c.ExpertFeedForwardLength, c.EmbeddingLength));
    }

    /// <summary>Whether the GPU expert kernels support this layer.</summary>
    public bool GpuSupported(ModelConfig c) =>
        GpuKernels.SupportsExperts(GateType) && GpuKernels.SupportsExperts(UpType) &&
        GpuKernels.SupportsExperts(DownType) &&
        c.EmbeddingLength % GpuKernels.RowGranularity(GateType) == 0 &&
        c.EmbeddingLength % GpuKernels.RowGranularity(UpType) == 0 && UpOffset % 4 == 0 && DownOffset % 4 == 0 &&
        c.ExpertFeedForwardLength % GpuKernels.RowGranularity(DownType) == 0 &&
        c.ExpertFeedForwardLength % 4 == 0 && c.ExpertCount <= 256 && c.ExpertUsedCount <= 32;
}

/// <summary>Copies experts from the mmap into VRAM through a ring of write-combined staging buffers: the CPU fills
/// one (in parallel, which also overlaps page faults on a cold page cache) while the GPU copies the previous ones;
/// copies are recorded into the open command list, and every few experts the list is submitted.</summary>
public sealed unsafe class ExpertUploader : IDisposable
{
    private readonly GpuBackend _b;
    private readonly CpuThreadPool _pool;
    private readonly GpuBuffer[] _ring;
    private readonly int _uploadsPerSubmit;
    private int _next;
    private int _sinceSubmit;

    // Background uploads (decode cache warming): a memcpy into a staging buffer on a worker thread; the caller
    // records the GPU copy once it is done (TryTakeCompleted).
    private readonly GpuBuffer[] _async;
    private readonly Task?[] _asyncCopy;
    private readonly (int Layer, int Expert, ulong Bytes)[] _asyncWhat;

    public ExpertUploader(GpuBackend backend, CpuThreadPool pool, ulong slotBytes, int ringSize, int uploadsPerSubmit)
    {
        _b = backend;
        _pool = pool;
        _uploadsPerSubmit = Math.Max(1, uploadsPerSubmit);
        _ring = new GpuBuffer[Math.Max(2, ringSize)];
        _async = new GpuBuffer[AsyncSlots];
        _asyncCopy = new Task?[AsyncSlots];
        _asyncWhat = new (int, int, ulong)[AsyncSlots];
        try
        {
            for (int i = 0; i < _ring.Length; i++)
            {
                _ring[i] = backend.Device.CreateBuffer(slotBytes, GpuBufferKind.HostVisible, $"expert-staging-{i}");
            }
            for (int i = 0; i < _async.Length; i++)
            {
                _async[i] = backend.Device.CreateBuffer(slotBytes, GpuBufferKind.HostVisible, $"expert-async-{i}");
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Background uploads in flight at most.</summary>
    public const int AsyncSlots = 2;

    public ulong HostBytes => (ulong)(_ring.Length + _async.Length) * _ring[0].Size;

    /// <summary>Whether a background staging buffer is free (<see cref="TryBeginAsync"/> would start).</summary>
    public bool CanBeginAsync
    {
        get
        {
            GpuDevice device = _b.Device;
            for (int i = 0; i < _async.Length; i++)
            {
                if (_asyncCopy[i] is null && _async[i].Epoch != device.OpenEpoch &&
                    device.IsComplete(_async[i].LastUseFence))
                {
                    return true;
                }
            }
            return false;
        }
    }

    /// <summary>Starts copying an expert into a free background staging buffer on a worker thread. Returns false
    /// (and does nothing) when none is free: never blocks. <paramref name="hold"/> (the expert's pin in the host
    /// arena) is disposed once the copy is done; on false the caller keeps it.</summary>
    public bool TryBeginAsync(int layer, int expert, in ExpertWeights w, IDisposable? hold = null)
    {
        GpuDevice device = _b.Device;
        for (int i = 0; i < _async.Length; i++)
        {
            GpuBuffer staging = _async[i];
            if (_asyncCopy[i] is not null || staging.Epoch == device.OpenEpoch || !device.IsComplete(staging.LastUseFence))
            {
                continue;
            }
            nint dst = (nint)staging.MappedPointer;
            (nint Src, long Bytes) g = ((nint)w.Gate.Data, w.Gate.ByteSize);
            (nint Src, long Bytes) u = ((nint)w.Up.Data, w.Up.ByteSize);
            (nint Src, long Bytes) d = ((nint)w.Down.Data, w.Down.ByteSize);
            _asyncWhat[i] = (layer, expert, (ulong)w.Bytes);
            _asyncCopy[i] = Task.Run(() =>
            {
                try
                {
                    Buffer.MemoryCopy((void*)g.Src, (void*)dst, g.Bytes, g.Bytes);
                    Buffer.MemoryCopy((void*)u.Src, (void*)(dst + (nint)g.Bytes), u.Bytes, u.Bytes);
                    Buffer.MemoryCopy((void*)d.Src, (void*)(dst + (nint)(g.Bytes + u.Bytes)), d.Bytes, d.Bytes);
                }
                finally
                {
                    hold?.Dispose();
                }
            });
            return true;
        }
        return false;
    }

    /// <summary>Whether a background upload of (layer, expert) is in flight.</summary>
    public bool AsyncPending(int layer, int expert)
    {
        for (int i = 0; i < _async.Length; i++)
        {
            if (_asyncCopy[i] is not null && _asyncWhat[i].Layer == layer && _asyncWhat[i].Expert == expert)
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>Takes one finished background upload (waiting for one if <paramref name="wait"/> and any is in
    /// flight): the caller records the copy from <paramref name="staging"/> into its slot. Rethrows a failed copy.</summary>
    public bool TryTakeCompleted(bool wait, out int layer, out int expert, out GpuBufferRange staging)
    {
        for (int i = 0; i < _async.Length; i++)
        {
            Task? t = _asyncCopy[i];
            if (t is null || (!wait && !t.IsCompleted))
            {
                continue;
            }
            _asyncCopy[i] = null;
            t.GetAwaiter().GetResult();
            (layer, expert, ulong bytes) = _asyncWhat[i];
            staging = _async[i].Slice(0, bytes);
            return true;
        }
        (layer, expert, staging) = (-1, -1, default);
        return false;
    }

    /// <summary>Records the copy of one expert (its matrices back to back) into <paramref name="destination"/>.</summary>
    public void Upload(GpuBufferRange destination, in ExpertWeights w)
    {
        ulong bytes = (ulong)w.Bytes;
        GpuBuffer staging = _ring[_next];
        _next = (_next + 1) % _ring.Length;
        GpuDevice device = _b.Device;
        if (staging.Epoch == device.OpenEpoch)
        {
            _b.Submit("expert upload");
            _sinceSubmit = 0;
        }
        if (!device.IsComplete(staging.LastUseFence))
        {
            long tw = CpuProfiler.Start();
            device.Wait(staging.LastUseFence);
            CpuProfiler.Stop("moe.upload-wait", tw);
        }
        long tc = CpuProfiler.Start();
        byte* dst = staging.MappedPointer;
        long g = w.Gate.ByteSize, u = w.Up.ByteSize, d = w.Down.ByteSize;
        byte* gs = w.Gate.Data, us = w.Up.Data, ds = w.Down.Data;
        const long piece = 256 << 10;
        long total = g + u + d;
        int pieces = (int)((total + piece - 1) / piece);
        _pool.For(pieces, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                long o0 = i * piece, o1 = Math.Min(total, o0 + piece);
                while (o0 < o1)
                {
                    byte* src;
                    long off, len;
                    if (o0 < g)
                    {
                        src = gs; off = o0; len = g;
                    }
                    else if (o0 < g + u)
                    {
                        src = us; off = o0 - g; len = u;
                    }
                    else
                    {
                        src = ds; off = o0 - g - u; len = d;
                    }
                    long n = Math.Min(o1 - o0, len - off);
                    Buffer.MemoryCopy(src + off, dst + o0, n, n);
                    o0 += n;
                }
            }
        });
        CpuProfiler.Stop("moe.upload-memcpy", tc);
        device.Copy(destination.Slice(0, bytes), staging.Slice(0, bytes));
        if (++_sinceSubmit >= _uploadsPerSubmit)
        {
            long ts = CpuProfiler.Start();
            _b.Submit("expert upload");
            CpuProfiler.Stop("moe.upload-submit", ts);
            _sinceSubmit = 0;
        }
    }

    public void Dispose()
    {
        foreach (Task? t in _asyncCopy ?? [])
        {
            try
            {
                t?.Wait();
            }
            catch (Exception)
            {
                // The upload is dropped anyway.
            }
        }
        foreach (GpuBuffer? b in _ring)
        {
            b?.Dispose();
        }
        foreach (GpuBuffer? b in _async ?? [])
        {
            b?.Dispose();
        }
    }
}

/// <summary>The VRAM expert slot cache: up to <see cref="ExpertPages.MaxPages"/> page buffers of fixed-size slots
/// shared by all MoE layers, with LRU bookkeeping (<see cref="ExpertSlotLru"/>).</summary>
public sealed class GpuExpertCache : IDisposable
{
    private readonly GpuBuffer[] _pages;

    public GpuExpertCache(GpuDevice device, int slots, ulong slotBytes, int layers, int nExp, ulong maxPageBytes,
        int partitions = 0)
    {
        if (slots <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(slots));
        }
        SlotBytes = slotBytes;
        SlotsPerPage = (int)Math.Min(slots, (long)(maxPageBytes / slotBytes));
        int pages = (slots + SlotsPerPage - 1) / SlotsPerPage;
        if (SlotsPerPage <= 0 || pages > ExpertPages.MaxPages)
        {
            throw new ArgumentException($"{slots} slots of {slotBytes} bytes need more than {ExpertPages.MaxPages} pages");
        }
        _pages = new GpuBuffer[pages];
        try
        {
            for (int i = 0; i < pages; i++)
            {
                int n = Math.Min(SlotsPerPage, slots - i * SlotsPerPage);
                _pages[i] = device.CreateBuffer((ulong)n * slotBytes, GpuBufferKind.Device, $"expert-cache-{i}");
            }
        }
        catch
        {
            Dispose();
            throw;
        }
        if (partitions > slots)
        {
            throw new ArgumentException($"{slots} slots cannot be split into {partitions} per-layer partitions",
                nameof(partitions));
        }
        if (partitions > 0)
        {
            // One LRU per layer over its share of the slots: no layer can evict another's experts.
            _lru = new ExpertSlotLru[partitions];
            _slotBase = new int[partitions + 1];
            for (int i = 0; i < partitions; i++)
            {
                int n = slots / partitions + (i < slots % partitions ? 1 : 0);
                _slotBase[i + 1] = _slotBase[i] + n;
                _lru[i] = new ExpertSlotLru(n, nExp);
            }
            _nExp = 0;
        }
        else
        {
            _lru = [new ExpertSlotLru(slots, layers * nExp)];
            _slotBase = [0, slots];
            _nExp = nExp;
        }
        Slots = slots;
        Pages = new ExpertPages(_pages[0], _pages[Math.Min(1, pages - 1)], _pages[Math.Min(2, pages - 1)],
            _pages[Math.Min(3, pages - 1)], slotBytes, SlotsPerPage);
    }

    private readonly ExpertSlotLru[] _lru;
    private readonly int[] _slotBase;
    private readonly int _nExp;

    /// <summary>Whether each layer has its own LRU over a fixed share of the slots.</summary>
    public bool PerLayer => _nExp == 0;

    /// <summary>The LRU that manages <paramref name="layer"/>'s experts: its keys are keyBase + expert, its slots
    /// local indices (add slotBase for <see cref="SlotRange"/>).</summary>
    public ExpertSlotLru LruFor(int layer, out int slotBase, out int keyBase)
    {
        if (PerLayer)
        {
            slotBase = _slotBase[layer];
            keyBase = 0;
            return _lru[layer];
        }
        slotBase = 0;
        keyBase = layer * _nExp;
        return _lru[0];
    }

    /// <summary>The (layer, expert) of an LRU key of <paramref name="layer"/>'s LRU (see <see cref="LruFor"/>).</summary>
    public (int Layer, int Expert) KeyOwner(int layer, int key) => PerLayer ? (layer, key) : (key / _nExp, key % _nExp);

    public ExpertPages Pages { get; }
    public ulong SlotBytes { get; }
    public int SlotsPerPage { get; }
    public int Slots { get; }
    public ulong Bytes => (ulong)_pages.Sum(p => (long)p.Size);

    /// <summary>Forgets every cached expert (e.g. after recorded uploads were discarded): all slots become free.</summary>
    public void Reset()
    {
        foreach (ExpertSlotLru lru in _lru)
        {
            for (int key = 0; key < lru.KeyCount; key++)
            {
                lru.Invalidate(key);
            }
        }
    }

    public GpuBufferRange SlotRange(int slot) =>
        _pages[slot / SlotsPerPage].Slice((ulong)(slot % SlotsPerPage) * SlotBytes, SlotBytes);

    public void Dispose()
    {
        foreach (GpuBuffer? p in _pages)
        {
            p?.Dispose();
        }
    }
}

/// <summary>State shared by the GPU MoE blocks of one model: scratch sized for the largest batch, the host-visible
/// tables the CPU writes for the kernels, the readback of routed ids, the uploader, the cache (Cache mode), the CPU
/// fallback for misses, and the statistics.</summary>
public sealed unsafe class GpuMoeShared : IDisposable
{
    /// <summary><paramref name="store"/>: the host expert arena the CPU misses and uploads read from (null = the
    /// mmap); its statistics become <see cref="Stats"/>.</summary>
    public GpuMoeShared(GpuBackend gpu, CpuBackend cpu, GgufFile file, GpuMoeOptions options, int gpuLayers,
        ExpertStore? store = null)
    {
        Gpu = gpu;
        Cpu = cpu;
        Options = options;
        Store = store;
        Stats = store?.Stats ?? new ExpertStats();
        ModelConfig c = gpu.Config;
        int b = gpu.MaxBatch, k = c.ExpertUsedCount, nExp = c.ExpertCount;
        int pairs = b * k;
        MaxPairs = pairs;
        MaxTiles = pairs / 16 + nExp + 1;
        TilesOffset = (ulong)pairs * 4;
        OrderOffset = TilesOffset + (ulong)MaxTiles * 12;
        ulong maxSlot = 0;
        for (int i = 0; i < gpuLayers; i++)
        {
            maxSlot = Math.Max(maxSlot, ExpertSlotLayout.Of(file, i, c).SlotBytes);
        }
        MaxSlotBytes = maxSlot;
        Compute = new CpuExpertCompute(cpu);
        GpuDevice d = gpu.Device;
        var created = new List<IDisposable>();
        T Track<T>(T x) where T : IDisposable
        {
            created.Add(x);
            return x;
        }
        try
        {
            Logits = Track(d.CreateBuffer((ulong)b * (ulong)nExp * 4, GpuBufferKind.Device, "moe-logits"));
            Ids = Track(d.CreateBuffer((ulong)pairs * 4, GpuBufferKind.Device, "moe-ids"));
            Weights = Track(d.CreateBuffer((ulong)pairs * 4, GpuBufferKind.Device, "moe-weights"));
            GateUp = Track(d.CreateBuffer((ulong)pairs * (ulong)c.ExpertFeedForwardLength * 8, GpuBufferKind.Device, "moe-gateup"));
            Act = Track(d.CreateBuffer((ulong)pairs * (ulong)c.ExpertFeedForwardLength * 4, GpuBufferKind.Device, "moe-act"));
            Down = Track(d.CreateBuffer((ulong)pairs * (ulong)c.EmbeddingLength * 4, GpuBufferKind.Device, "moe-down"));
            Table = Track(d.CreateBuffer(OrderOffset + (ulong)pairs * 4, GpuBufferKind.HostVisible, "moe-table"));
            Extra = Track(d.CreateBuffer((ulong)b * (ulong)c.EmbeddingLength * 4, GpuBufferKind.HostVisible, "moe-extra"));
            TableReadbackOffset = (ulong)pairs * 8 + (ulong)b * (ulong)c.EmbeddingLength * 4;
            StatusReadbackOffset = TableReadbackOffset + (ulong)pairs * 4;
            HiddenReadbackOffset = (StatusReadbackOffset + (ulong)c.LayerCount * 4 + 15) & ~15UL;
            Readback = Track(d.CreateBuffer(HiddenReadbackOffset + (ulong)c.EmbeddingLength * 4,
                GpuBufferKind.Readback, "moe-readback"));
            // Top-k status words (one per layer, nonzero = non-finite router logits) and their zero source.
            Status = Track(d.CreateBuffer((ulong)c.LayerCount * 4, GpuBufferKind.Device, "moe-status"));
            d.Upload(Status, new uint[c.LayerCount].AsSpan());
            StatusZero = Track(d.CreateBuffer((ulong)c.LayerCount * 4, GpuBufferKind.HostVisible, "moe-status-zero"));
            new Span<uint>(StatusZero.MappedPointer, c.LayerCount).Clear();
            if (options.Mode == ExpertMode.Cache)
            {
                bool perLayer = UsesPerLayerPartitions(options.CacheSlots, gpuLayers, k, options.PerLayerCache);
                Cache = Track(new GpuExpertCache(d, options.CacheSlots, maxSlot, c.LayerCount, nExp, options.MaxPageBytes,
                    perLayer ? gpuLayers : 0));
                // Slot map for decode: every (layer, expert) starts uncached.
                SlotMap = Track(d.CreateBuffer((ulong)c.LayerCount * (ulong)nExp * 4, GpuBufferKind.Device, "moe-slot-map"));
                var skip = new uint[c.LayerCount * nExp];
                Array.Fill(skip, ExpertPages.Skip);
                d.Upload(SlotMap, skip.AsSpan());
                // Source of the all-Skip map for Reset (copied in stream order, so it never races the GPU).
                SkipMap = Track(d.CreateBuffer(SlotMap.Size, GpuBufferKind.HostVisible, "moe-slot-map-skip"));
                skip.AsSpan().CopyTo(new Span<uint>(SkipMap.MappedPointer, skip.Length));
                MapStaging = Track(d.CreateBuffer(MapStagingEntries * 4, GpuBufferKind.HostVisible, "moe-map-staging"));
                GpuTable = Track(d.CreateBuffer((ulong)pairs * 4, GpuBufferKind.Device, "moe-gpu-table"));
            }
            if (options.Mode != ExpertMode.Cpu)
            {
                Uploader = Track(new ExpertUploader(gpu, cpu.Pool, maxSlot, 8, options.UploadsPerSubmit));
            }
        }
        catch
        {
            foreach (IDisposable x in created)
            {
                x.Dispose();
            }
            throw;
        }
        GpuLayers = gpuLayers;
        InVram = (layer, expert) =>
        {
            if (Cache is null || layer >= GpuLayers)
            {
                return Options.Mode == ExpertMode.Resident && layer < GpuLayers;
            }
            ExpertSlotLru lru = Cache.LruFor(layer, out _, out int keyBase);
            return lru.Find(keyBase + expert) >= 0;
        };
        gpu.PendingWorkDiscarded += OnPendingWorkDiscarded;
        gpu.ChunkCompleting += OnChunkCompleting;
    }

    /// <summary>MoE layers on the GPU (layers 0 .. GpuLayers-1).</summary>
    public int GpuLayers { get; }

    /// <summary>The host expert arena, or null when the experts are read from the mmap.</summary>
    public ExpertStore? Store { get; }

    /// <summary>Whether (layer, expert) is in VRAM (prefetch skips those).</summary>
    public Func<int, int, bool> InVram { get; }

    /// <summary>Byte offset of the decode residual copy (lookahead prefetch input) in <see cref="Readback"/>.</summary>
    public ulong HiddenReadbackOffset { get; }

    /// <summary>Device word per layer set by moe_topk when the router produced a NaN or infinite logit.</summary>
    public GpuBuffer Status { get; } = null!;

    private GpuBuffer StatusZero { get; } = null!;

    /// <summary>Byte offset of the status words in <see cref="Readback"/>.</summary>
    public ulong StatusReadbackOffset { get; }

    // Resident decode reads nothing back per layer: the last GPU MoE layer copies every status word, checked
    // when the chunk completes (before its KV is committed).
    private bool _statusCopyPending;

    /// <summary>Records the copy of the status words [first, first + count) into the readback buffer.</summary>
    public void CopyStatus(int first, int count)
    {
        ulong off = (ulong)first * 4, bytes = (ulong)count * 4;
        Gpu.Device.Copy(Readback.Slice(StatusReadbackOffset + off, bytes), Status.Slice(off, bytes));
    }

    /// <summary>After the readback of <see cref="CopyStatus"/> landed: throws
    /// <see cref="NonFiniteRouterLogitsException"/> for the first flagged layer in [first, first + count), after
    /// recording a reset of the status words (the failed forward's abort path submits it).</summary>
    public void CheckStatus(int first, int count)
    {
        uint* words = (uint*)(Readback.MappedPointer + StatusReadbackOffset);
        for (int l = first; l < first + count; l++)
        {
            if (words[l] != 0)
            {
                ulong bytes = (ulong)Gpu.Config.LayerCount * 4;
                Gpu.Device.Copy(Status.Slice(0, bytes), StatusZero.Slice(0, bytes));
                new Span<uint>(words, Gpu.Config.LayerCount).Clear();
                _statusCopyPending = false;
                throw new NonFiniteRouterLogitsException(l, -1, float.NaN);
            }
        }
    }

    /// <summary>Marks that the resident decode path recorded a status copy to check at the end of the chunk.</summary>
    public void StatusCopyRecorded() => _statusCopyPending = true;

    private void OnChunkCompleting()
    {
        if (!_statusCopyPending)
        {
            return;
        }
        GpuDevice device = Gpu.Device;
        if (Readback.Epoch == device.OpenEpoch)
        {
            Gpu.Submit("moe status");
        }
        Gpu.WaitSpin(Readback.LastUseFence);
        _statusCopyPending = false;
        CheckStatus(0, GpuLayers);
    }

    /// <summary>Recorded work never ran (any failed or discarded submission): expert uploads and slot map updates
    /// may be lost, so no cached slot can be trusted. The LRU is cleared now; the GPU slot map is reset (all Skip)
    /// before its next use (<see cref="EnsureMapValid"/>), because the handler runs inside the device's failure
    /// path and must not record work there.</summary>
    private void OnPendingWorkDiscarded()
    {
        if (Cache is null)
        {
            return;
        }
        Cache.Reset();
        _mapResetPending = true;
        Resets++;
    }

    /// <summary>Forgets every cached expert (LRU and GPU slot map).</summary>
    public void ResetCache() => OnPendingWorkDiscarded();

    /// <summary>Times the cache was reset (discarded work, or <see cref="ResetCache"/>).</summary>
    public int Resets { get; private set; }

    private bool _mapResetPending;

    /// <summary>Applies a pending slot map reset: records the all-Skip copy into the open list and restarts the
    /// map staging ring (after the submitted copies that read it). Called before anything records map updates or
    /// reads the map.</summary>
    public void EnsureMapValid()
    {
        if (!_mapResetPending)
        {
            return;
        }
        GpuDevice device = Gpu.Device;
        GpuBuffer staging = MapStaging!;
        if (staging.Epoch == device.OpenEpoch)
        {
            Gpu.Submit("moe map");
        }
        if (!device.IsComplete(staging.LastUseFence))
        {
            device.Wait(staging.LastUseFence);
        }
        _mapNext = 0;
        device.Copy(SlotMap!.Slice(0, SlotMap.Size), SkipMap!.Slice(0, SlotMap.Size));
        _mapResetPending = false;
    }

    /// <summary>Whether a cache of <paramref name="slots"/> slots is split into per-layer LRU partitions: by default
    /// when it holds fewer than two tokens' worth of experts (<see cref="GpuMoeOptions.PerLayerCache"/>), and only
    /// when every layer gets a slot (with fewer, the global LRU still works).</summary>
    public static bool UsesPerLayerPartitions(int slots, int gpuLayers, int k, bool? option) =>
        (option ?? slots < 2 * gpuLayers * k) && slots >= gpuLayers;

    /// <summary>VRAM scratch bytes of the MoE blocks for a batch size (planning).</summary>
    public static ulong ScratchBytes(ModelConfig c, int maxBatch)
    {
        ulong pairs = (ulong)Math.Max(1, maxBatch) * (ulong)c.ExpertUsedCount;
        return (ulong)maxBatch * (ulong)c.ExpertCount * 4 + pairs * 8 +
               pairs * (ulong)c.ExpertFeedForwardLength * 12 + pairs * (ulong)c.EmbeddingLength * 4;
    }

    public GpuBackend Gpu { get; }
    public CpuBackend Cpu { get; }
    public GpuMoeOptions Options { get; }
    public CpuExpertCompute Compute { get; }
    public ExpertStats Stats { get; }
    public int MaxPairs { get; }
    public int MaxTiles { get; }
    public ulong TilesOffset { get; }
    public ulong OrderOffset { get; }
    public ulong MaxSlotBytes { get; }

    public GpuBuffer Logits { get; } = null!;
    public GpuBuffer Ids { get; } = null!;
    public GpuBuffer Weights { get; } = null!;
    public GpuBuffer GateUp { get; } = null!;
    public GpuBuffer Act { get; } = null!;
    public GpuBuffer Down { get; } = null!;
    public GpuBuffer Table { get; } = null!;
    public GpuBuffer Extra { get; } = null!;
    public GpuBuffer Readback { get; } = null!;
    public GpuExpertCache? Cache { get; }
    public ExpertUploader? Uploader { get; }

    /// <summary>Cache mode: the slot of every (layer, expert) on the GPU (<see cref="ExpertPages.Skip"/> = not
    /// cached), kept in step with the LRU by <see cref="AllocateSlot"/> / <see cref="InvalidateSlot"/>; decode maps
    /// routed ids to slots with it (moe_map) without a host round trip.</summary>
    public GpuBuffer? SlotMap { get; }

    /// <summary>Decode slot table written by moe_map (device memory, so no host write can race the GPU).</summary>
    public GpuBuffer? GpuTable { get; }

    /// <summary>Byte offset of the copy of <see cref="GpuTable"/> in <see cref="Readback"/>.</summary>
    public ulong TableReadbackOffset { get; }

    private const int MapStagingEntries = 16384;
    private GpuBuffer? MapStaging { get; }
    private GpuBuffer? SkipMap { get; }
    private int _mapNext;

    /// <summary>Records map[layer][expert] = slot (ordered with the GPU work around it).</summary>
    private void MapSet(int layer, int expert, uint slot)
    {
        EnsureMapValid();
        GpuBuffer staging = MapStaging!;
        GpuDevice device = Gpu.Device;
        if (_mapNext == MapStagingEntries)
        {
            // The ring wrapped: earlier entries may still be pending copies.
            if (staging.Epoch == device.OpenEpoch)
            {
                Gpu.Submit("moe map");
            }
            device.Wait(staging.LastUseFence);
            _mapNext = 0;
        }
        ((uint*)staging.MappedPointer)[_mapNext] = slot;
        int nExp = Gpu.Config.ExpertCount;
        device.Copy(SlotMap!.Slice((ulong)(layer * nExp + expert) * 4, 4), staging.Slice((ulong)_mapNext * 4, 4));
        _mapNext++;
    }

    /// <summary>Takes a cache slot for (layer, expert) (see <see cref="ExpertSlotLru.Allocate"/>) and updates the
    /// slot map for it and for the evicted expert. Returns the global slot, or -1.</summary>
    public int AllocateSlot(int layer, int expert, bool scan = false)
    {
        GpuExpertCache cache = Cache!;
        ExpertSlotLru lru = cache.LruFor(layer, out int slotBase, out int keyBase);
        int slot = lru.Allocate(keyBase + expert, out int evicted, scan);
        if (slot < 0)
        {
            return -1;
        }
        if (evicted >= 0)
        {
            (int el, int ee) = cache.KeyOwner(layer, evicted);
            MapSet(el, ee, ExpertPages.Skip);
        }
        MapSet(layer, expert, (uint)(slotBase + slot));
        return slotBase + slot;
    }

    /// <summary>Forgets (layer, expert) in the cache (e.g. its upload failed).</summary>
    public void InvalidateSlot(int layer, int expert)
    {
        ExpertSlotLru lru = Cache!.LruFor(layer, out _, out int keyBase);
        if (lru.Find(keyBase + expert) < 0)
        {
            return; // not cached (e.g. after a cache reset): the map says Skip already, or soon will
        }
        lru.Invalidate(keyBase + expert);
        MapSet(layer, expert, ExpertPages.Skip);
    }

    /// <summary>Records the GPU copies of finished background uploads and enters them into the cache (a later
    /// layer or token may hit them). <paramref name="wait"/> also waits for the ones in flight.</summary>
    public void CommitUploads(bool wait)
    {
        if (Cache is null || Uploader is null)
        {
            return;
        }
        while (Uploader.TryTakeCompleted(wait, out int layer, out int expert, out GpuBufferRange staging))
        {
            ExpertSlotLru lru = Cache.LruFor(layer, out _, out int keyBase);
            if (lru.Find(keyBase + expert) >= 0)
            {
                continue; // uploaded meanwhile by a synchronous miss
            }
            // Called between layer batches: the pins of the last batch protected work that is recorded already
            // (the copy is ordered after it), so they no longer matter. Without this, a per-layer partition with
            // fewer slots than k (all pinned by the layer's last token) dropped every background upload.
            lru.BeginBatch();
            int slot = AllocateSlot(layer, expert);
            if (slot < 0)
            {
                continue; // cannot happen after BeginBatch
            }
            try
            {
                Gpu.Device.Copy(Cache.SlotRange(slot).Slice(0, staging.Length), staging);
            }
            catch
            {
                InvalidateSlot(layer, expert);
                throw;
            }
            Stats.UploadedBytes += (long)staging.Length;
        }
    }

    public void Dispose()
    {
        Gpu.PendingWorkDiscarded -= OnPendingWorkDiscarded;
        Gpu.ChunkCompleting -= OnChunkCompleting;
        Uploader?.Dispose();
        Cache?.Dispose();
        foreach (GpuBuffer? x in new[] { Logits, Ids, Weights, GateUp, Act, Down, Table, Extra, Readback, SlotMap,
                     MapStaging, SkipMap, GpuTable, Status, StatusZero })
        {
            x?.Dispose();
        }
    }
}

/// <summary>Qwen3 MoE FFN with norm, router and top-k on the GPU and the routed experts resident in VRAM, in the slot
/// cache, or (Cpu mode) on the CPU. Ends a GPU layer (<see cref="GpuBackend.EndLayer"/> may submit).
///
/// Resident decode never leaves the GPU: the expert kernels read the routed ids. Every other case reads the ids back
/// once per layer (a submit and wait): the CPU plans the batch (<see cref="MoePlan"/>), resolves slots, uploads misses
/// (or computes them on the CPU, see <see cref="ExpertMissPolicy"/>) and writes the slot / tile tables.</summary>
public sealed unsafe class GpuMoeBlock : IBlockExecutor
{
    private readonly GpuBackend _b;
    private readonly GpuMoeShared _m;
    private readonly GpuBufferRange _norm;
    private readonly GpuWeight _router;
    private readonly IExpertWeightProvider _experts;
    private readonly MmapExpertWeights _mmap;
    private bool[] _held = [];
    private readonly ExpertSlotLayout _layout;
    private readonly GpuBuffer? _resident;
    private readonly MoePlan _plan = new();
    private readonly MoePlan _cpuPlan = new();
    private int[] _ids = [];
    private float[] _weights = [];
    private int[] _slotOf = [];
    private bool[] _onCpu = [];
    private int[] _passOf = [];
    private int _pass, _tilesUsed, _bm = 16;
    private readonly Func<int, bool> _isOnCpu;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Moe;
    public string Device => "gpu";

    public ExpertMode Mode => _m.Options.Mode;

    public GpuMoeBlock(GpuBackend backend, GpuMoeShared shared, GgufFile f, int layer)
    {
        _b = backend;
        _m = shared;
        Layer = layer;
        _isOnCpu = e => _onCpu[e];
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        _norm = backend.UploadVectors(f, p + "ffn_norm", c.EmbeddingLength, p + "ffn_norm.weight");
        _router = GpuWeight.Upload(backend, f, p + "ffn_gate_inp.weight", c.EmbeddingLength, c.ExpertCount);
        _mmap = new MmapExpertWeights(f, layer, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
        _experts = shared.Store is { } store ? store.ForLayer(layer) : _mmap;
        _layout = ExpertSlotLayout.Of(f, layer, c);
        if (shared.Options.Mode != ExpertMode.Cpu && !_layout.GpuSupported(c))
        {
            throw new NotSupportedException(
                $"{p}: no GPU expert kernels for {_layout.GateType}/{_layout.UpType}/{_layout.DownType}");
        }
        if (shared.Options.Mode == ExpertMode.Resident)
        {
            ulong stride = _layout.SlotBytes;
            _resident = backend.Device.CreateBuffer(stride * (ulong)c.ExpertCount, GpuBufferKind.Device, $"experts.{layer}");
            for (int e = 0; e < c.ExpertCount; e++)
            {
                shared.Uploader!.Upload(_resident.Slice((ulong)e * stride, stride), _mmap.Get(e));
            }
            backend.Submit("expert load");
        }
    }

    /// <summary>VRAM bytes this block keeps besides experts (norm, router).</summary>
    public static ulong SharedWeightBytes(GgufFile f, int layer)
    {
        string p = $"blk.{layer}.";
        return GpuArena.Footprint((ulong)f.GetTensor(p + "ffn_norm.weight").ByteSize) +
               GpuArena.Footprint((ulong)f.GetTensor(p + "ffn_gate_inp.weight").ByteSize);
    }

    /// <summary>Weight-arena requests of this block in upload order (raw bytes); resident experts have their own
    /// buffers.</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer) =>
        [(ulong)c.EmbeddingLength * 4, (ulong)f.GetTensor($"blk.{layer}.ffn_gate_inp.weight").ByteSize];

    public IExpertWeightProvider Experts => _experts;

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens;
        int k = c.ExpertUsedCount, nExp = c.ExpertCount, nEmbd = c.EmbeddingLength, nff = c.ExpertFeedForwardLength;
        int pairs = n * k;
        GpuKernels kr = _b.Kernels;
        GpuDevice device = _b.Device;
        _b.EnsureOnGpu(hidden);
        if (Mode == ExpertMode.Cache)
        {
            _m.EnsureMapValid();
            _m.CommitUploads(wait: n > 1);
        }
        kr.RmsNorm(_b.Hidden, _norm, _b.Norm, n, nEmbd, c.RmsEps);
        _router.MatMul(kr, _b.Norm, n, _m.Logits);
        kr.MoeTopK(_m.Logits, _m.Ids, _m.Weights, n, nExp, k, _m.Status, Layer);
        if (Layer == 0)
        {
            _m.Stats.Tokens += n;
            _m.Store?.BeginStep(n);
        }
        bool gemm = n >= _m.Options.GemmMinTokens;

        if (Mode == ExpertMode.Resident && !gemm)
        {
            // Ids stay on the GPU: the expert kernels read them as slot indices of the layer's expert buffer.
            ExpertPages pages = ExpertPages.Single(_resident!, _layout.SlotBytes);
            RecordExperts(pages, _m.Ids, n, gemm: false, tiles: 0, bm: 0);
            kr.MoeCombine(_m.Down, _m.Weights, _m.Ids, null, _b.Hidden, n, nEmbd, k);
            if (Layer == _m.GpuLayers - 1)
            {
                _m.CopyStatus(0, _m.GpuLayers);
                _m.StatusCopyRecorded();
            }
            hidden.MarkOnDevice(_b);
            _b.EndLayer(n);
            return;
        }

        if (_slotOf.Length < nExp)
        {
            _slotOf = new int[nExp];
            _onCpu = new bool[nExp];
            _passOf = new int[nExp];
            _held = new bool[nExp];
        }
        if (Mode == ExpertMode.Cache && !gemm && n == 1 && _m.Options.DecodeMissPolicy == ExpertMissPolicy.Cpu)
        {
            try
            {
                RunDecodeMapped(hidden);
            }
            finally
            {
                ReleaseExperts();
            }
            return;
        }
        try
        {
            RunReadBack(hidden, n, gemm);
        }
        finally
        {
            ReleaseExperts();
        }
    }

    /// <summary>Releases the experts acquired from the host arena in this step (no-op for the mmap).</summary>
    private void ReleaseExperts()
    {
        if (_experts.NeedsAcquire)
        {
            _experts.Release();
            Array.Clear(_held);
        }
    }

    /// <summary>Acquires <paramref name="experts"/> from the host arena (reads the missing ones from the SSD) and
    /// remembers them as held.</summary>
    private void AcquireExperts(ReadOnlySpan<int> experts, bool scan)
    {
        if (!_experts.NeedsAcquire)
        {
            return;
        }
        _experts.Acquire(experts, scan);
        foreach (int e in experts)
        {
            _held[e] = true;
        }
    }

    /// <summary>The routing is read back, the batch planned on the CPU (every mode except mapped decode).</summary>
    private void RunReadBack(HiddenState hidden, int n, bool gemm)
    {
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount, nExp = c.ExpertCount, nEmbd = c.EmbeddingLength;
        int pairs = n * k;
        GpuKernels kr = _b.Kernels;
        GpuDevice device = _b.Device;

        // Read back the routing (and the normalized input when misses may run on the CPU).
        ExpertMissPolicy policy = n == 1 ? _m.Options.DecodeMissPolicy : _m.Options.PrefillMissPolicy;
        bool needNorm = Mode == ExpertMode.Cpu || (Mode == ExpertMode.Cache && policy == ExpertMissPolicy.Cpu);
        ulong idBytes = (ulong)pairs * 4, normBytes = (ulong)n * (ulong)nEmbd * 4;
        ulong wOff = (ulong)_m.MaxPairs * 4, nOff = (ulong)_m.MaxPairs * 8;
        device.Copy(_m.Readback.Slice(0, idBytes), _m.Ids.Slice(0, idBytes));
        device.Copy(_m.Readback.Slice(wOff, idBytes), _m.Weights.Slice(0, idBytes));
        if (needNorm)
        {
            device.Copy(_m.Readback.Slice(nOff, normBytes), _b.Norm.Slice(0, normBytes));
        }
        _m.CopyStatus(Layer, 1);
        long ts = CpuProfiler.Start();
        ulong routeFence = _b.Submit("moe route");
        CpuProfiler.Stop("moe.submit-route", ts);
        long t0 = CpuProfiler.Start();
        _b.WaitSpin(routeFence);
        CpuProfiler.Stop("gpu.wait-route", t0);
        long tp = CpuProfiler.Start();
        _m.Stats.Syncs++;
        _m.CheckStatus(Layer, 1);
        if (_ids.Length < pairs)
        {
            _ids = new int[pairs];
            _weights = new float[pairs];
        }
        new ReadOnlySpan<int>(_m.Readback.MappedPointer, pairs).CopyTo(_ids);
        new ReadOnlySpan<float>(_m.Readback.MappedPointer + wOff, pairs).CopyTo(_weights);
        _plan.Build(_ids, n, k, nExp);

        // Resolve every distinct expert to a slot, or to the CPU.
        int cpuExperts = 0;
        ReadOnlySpan<int> distinct = _plan.Experts;
        if (Mode == ExpertMode.Cpu)
        {
            foreach (int e in distinct)
            {
                _onCpu[e] = true;
            }
            cpuExperts = distinct.Length;
        }
        else if (Mode == ExpertMode.Resident)
        {
            foreach (int e in distinct)
            {
                _slotOf[e] = e;
                _onCpu[e] = false;
            }
            _m.Stats.Hits += distinct.Length;
        }
        ExpertPages pagesUsed = Mode == ExpertMode.Resident
            ? ExpertPages.Single(_resident!, _layout.SlotBytes)
            : _m.Cache?.Pages ?? default;
        _tilesUsed = 0;
        _pass = 0;
        if (gemm)
        {
            // Tile rows from the average pairs per expert; the order list covers every planned pair.
            _bm = GpuKernels.ExpertGemmTile((double)_plan.PlannedPairs / Math.Max(1, distinct.Length));
            uint* order = (uint*)(_m.Table.MappedPointer + _m.OrderOffset);
            ReadOnlySpan<int> ord = _plan.Order;
            for (int i = 0; i < ord.Length; i++)
            {
                order[i] = (uint)ord[i];
            }
        }
        if (Mode == ExpertMode.Cache)
        {
            cpuExperts = ResolveCache(distinct, policy, pagesUsed, gemm && policy == ExpertMissPolicy.Upload);
        }
        // Slot table per pair (Skip for CPU pairs): the matvec path reads it, the combine skips CPU pairs.
        uint* table = (uint*)_m.Table.MappedPointer;
        for (int p = 0; p < pairs; p++)
        {
            int e = _ids[p];
            table[p] = _onCpu[e] ? ExpertPages.Skip : (uint)_slotOf[e];
        }
        bool anyGpu = cpuExperts < distinct.Length;
        if (anyGpu)
        {
            if (gemm)
            {
                RecordPass(pagesUsed);
            }
            else
            {
                RecordExperts(pagesUsed, _m.Table, n, gemm: false, tiles: 0, bm: 0);
            }
        }

        CpuProfiler.Stop("moe.resolve", tp);
        GpuBufferRange? extra = null;
        if (cpuExperts > 0)
        {
            // The GPU works on the hits while the CPU computes the rest.
            if (anyGpu)
            {
                _b.Submit("moe experts");
            }
            _cpuPlan.Build(_ids, n, k, nExp, _isOnCpu);
            AcquireExperts(_cpuPlan.Experts, scan: n >= _m.Options.ScanMinTokens);
            float* x = (float*)(_m.Readback.MappedPointer + nOff);
            float* o = _m.Cpu.Scratch("moe_extra", (long)n * nEmbd);
            long t1 = CpuProfiler.Start();
            _m.Compute.Run(x, _cpuPlan, _weights, _experts, o);
            CpuProfiler.Stop("moe.cpu-experts", t1);
            Buffer.MemoryCopy(o, _m.Extra.MappedPointer, (long)_m.Extra.Size, (long)normBytes);
            extra = _m.Extra.Slice(0, normBytes);
            _m.Stats.CpuExperts += cpuExperts;
        }
        kr.MoeCombine(_m.Down, _m.Weights, _m.Table, extra, _b.Hidden, n, nEmbd, k);
        hidden.MarkOnDevice(_b);
        _b.EndLayer(n);
    }

    /// <summary>Decode with the slot cache and CPU misses: the GPU maps the routed ids to slots itself (moe_map over
    /// the slot map) and computes the cached experts while the host reads the routing back, so the per-layer host
    /// round trip overlaps the expert kernels instead of stalling the GPU. The host then computes the experts the GPU
    /// skipped (not cached), adds them through the combine, and queues background uploads for some of them.</summary>
    private void RunDecodeMapped(HiddenState hidden)
    {
        ModelConfig c = _b.Config;
        const int n = 1;
        int k = c.ExpertUsedCount, nExp = c.ExpertCount, nEmbd = c.EmbeddingLength;
        int pairs = n * k;
        GpuKernels kr = _b.Kernels;
        GpuDevice device = _b.Device;
        GpuBuffer table = _m.GpuTable!;
        kr.MoeMap(_m.Ids, _m.SlotMap!, Layer * nExp, nExp, table, pairs);
        ulong idBytes = (ulong)pairs * 4, normBytes = (ulong)n * (ulong)nEmbd * 4;
        ulong wOff = (ulong)_m.MaxPairs * 4, nOff = (ulong)_m.MaxPairs * 8, tOff = _m.TableReadbackOffset;
        device.Copy(_m.Readback.Slice(0, idBytes), _m.Ids.Slice(0, idBytes));
        device.Copy(_m.Readback.Slice(wOff, idBytes), _m.Weights.Slice(0, idBytes));
        device.Copy(_m.Readback.Slice(nOff, normBytes), _b.Norm.Slice(0, normBytes));
        device.Copy(_m.Readback.Slice(tOff, idBytes), table.Slice(0, idBytes));
        ExpertStore? store = _m.Store;
        bool lookahead = store is not null && store.PrefetchActive && Layer + 1 < c.LayerCount;
        if (lookahead)
        {
            device.Copy(_m.Readback.Slice(_m.HiddenReadbackOffset, normBytes), _b.Hidden.Slice(0, normBytes));
        }
        _m.CopyStatus(Layer, 1);
        long ts = CpuProfiler.Start();
        ulong routeFence = _b.Submit("moe route");
        CpuProfiler.Stop("moe.submit-route", ts);
        ts = CpuProfiler.Start();
        RecordExperts(_m.Cache!.Pages, table, n, gemm: false, tiles: 0, bm: 0);
        CpuProfiler.Stop("moe.record-experts", ts);
        ts = CpuProfiler.Start();
        _b.Submit("moe experts");
        CpuProfiler.Stop("moe.submit-experts", ts);
        long t0 = CpuProfiler.Start();
        _b.WaitSpin(routeFence);
        CpuProfiler.Stop("gpu.wait-route", t0);
        _m.Stats.Syncs++;
        _m.CheckStatus(Layer, 1);
        if (_ids.Length < pairs)
        {
            _ids = new int[pairs];
            _weights = new float[pairs];
        }
        new ReadOnlySpan<int>(_m.Readback.MappedPointer, pairs).CopyTo(_ids);
        new ReadOnlySpan<float>(_m.Readback.MappedPointer + wOff, pairs).CopyTo(_weights);
        uint* gpuTable = (uint*)(_m.Readback.MappedPointer + tOff);
        _plan.Build(_ids, n, k, nExp);

        // The GPU's table decides what it computed; the LRU only learns the uses (recency).
        ExpertSlotLru lru = _m.Cache.LruFor(Layer, out int slotBase, out int keyBase);
        lru.BeginBatch();
        ReadOnlySpan<int> distinct = _plan.Experts;
        foreach (int e in distinct)
        {
            _slotOf[e] = -1;
            _onCpu[e] = true;
        }
        for (int p = 0; p < pairs; p++)
        {
            if (gpuTable[p] != ExpertPages.Skip)
            {
                _slotOf[_ids[p]] = (int)gpuTable[p];
                _onCpu[_ids[p]] = false;
            }
        }
        int misses = 0;
        foreach (int e in distinct)
        {
            if (_onCpu[e])
            {
                misses++;
            }
            else if (!lru.TryHit(keyBase + e, out int slot) || slotBase + slot != _slotOf[e])
            {
                // The GPU computed this expert from a slot the LRU does not give it: the map and the LRU diverged
                // (a bug). The output is wrong, so fail the forward and reset the cache.
                _m.ResetCache();
                throw new InvalidOperationException(
                    $"blk.{Layer}: expert {e} was computed from slot {_slotOf[e]} but the cache has it in " +
                    $"{(slot < 0 ? "no slot" : (slotBase + slot).ToString())}; the expert cache was reset");
            }
        }
        _m.Stats.Hits += distinct.Length - misses;
        _m.Stats.Misses += misses;
        if (lookahead)
        {
            // The next layer's likely experts that are in neither VRAM nor RAM start loading now, behind this
            // layer's own misses.
            store!.Lookahead(Layer, (float*)(_m.Readback.MappedPointer + _m.HiddenReadbackOffset), _m.InVram);
        }

        GpuBufferRange? extra = null;
        if (misses > 0)
        {
            _cpuPlan.Build(_ids, n, k, nExp, _isOnCpu);
            AcquireExperts(_cpuPlan.Experts, scan: false);
            RequestBackgroundUploads();
            float* x = (float*)(_m.Readback.MappedPointer + nOff);
            float* o = _m.Cpu.Scratch("moe_extra", (long)n * nEmbd);
            long t1 = CpuProfiler.Start();
            _m.Compute.Run(x, _cpuPlan, _weights, _experts, o);
            CpuProfiler.Stop("moe.cpu-experts", t1);
            // The previous layer's combine, the last reader of Extra, ran before the route fence.
            Buffer.MemoryCopy(o, _m.Extra.MappedPointer, (long)_m.Extra.Size, (long)normBytes);
            extra = _m.Extra.Slice(0, normBytes);
            _m.Stats.CpuExperts += misses;
        }
        store?.IssuePrefetch();
        kr.MoeCombine(_m.Down, _m.Weights, table, extra, _b.Hidden, n, nEmbd, k);
        hidden.MarkOnDevice(_b);
        _b.EndLayer(n);
    }

    /// <summary>Hits, then misses: upload (policy and free slots permitting) or CPU. Returns the CPU expert count.
    /// With <paramref name="passes"/> (prefill, Upload policy), a cache too small for the layer's experts runs the
    /// layer in passes: when every slot is pinned, the experts resolved so far are recorded, the batch restarts
    /// (unpinning them) and the next misses reuse their slots (the copies are ordered after the GEMMs that read them).</summary>
    private int ResolveCache(ReadOnlySpan<int> distinct, ExpertMissPolicy policy, ExpertPages pages, bool passes)
    {
        GpuExpertCache cache = _m.Cache!;
        ExpertSlotLru lru = cache.LruFor(Layer, out int slotBase, out int keyBase);
        lru.BeginBatch();
        int misses = 0;
        foreach (int e in distinct)
        {
            _passOf[e] = 0;
            if (lru.TryHit(keyBase + e, out int slot))
            {
                _slotOf[e] = slotBase + slot;
                _onCpu[e] = false;
            }
            else
            {
                _slotOf[e] = -1;
                misses++;
            }
        }
        _m.Stats.Hits += distinct.Length - misses;
        _m.Stats.Misses += misses;
        // Cpu policy: every miss runs on the CPU now; up to CpuPolicyUploadsPerLayer of them (the highest routing
        // weight first) are copied into the cache in the background for later tokens (CommitUploads), so the
        // memcpy never blocks the layer.
        int uploads = policy == ExpertMissPolicy.Upload ? int.MaxValue : 0;
        bool scan = _plan.Tokens >= _m.Options.ScanMinTokens;
        if (policy == ExpertMissPolicy.Cpu && misses > 0)
        {
            // Every miss runs on the CPU: read them all (in parallel) before the background uploads copy some.
            AcquireMisses(distinct, 0, int.MaxValue, scan);
            RequestBackgroundUploads();
        }
        int cpu = 0;
        int inPass = distinct.Length - misses;
        for (int di = 0; di < distinct.Length; di++)
        {
            int e = distinct[di];
            if (_slotOf[e] >= 0)
            {
                continue;
            }
            int slot = uploads > 0 ? _m.AllocateSlot(Layer, e, scan) : -1;
            if (slot < 0 && uploads > 0 && passes && inPass > 0)
            {
                RecordPass(pages);
                _pass++;
                inPass = 0;
                lru.BeginBatch();
                slot = _m.AllocateSlot(Layer, e, scan);
            }
            if (slot < 0)
            {
                _onCpu[e] = true;
                cpu++;
                continue;
            }
            uploads--;
            if (_experts.NeedsAcquire && !_held[e])
            {
                // Uploads read from the arena in windows: the next misses are read together (merged, in flight).
                ReleaseExperts();
                AcquireMisses(distinct, di, UploadWindow, scan);
            }
            ExpertWeights w = _experts.Get(e);
            try
            {
                _m.Uploader!.Upload(cache.SlotRange(slot), w);
            }
            catch
            {
                _m.InvalidateSlot(Layer, e); // the slot holds no valid copy of the expert
                throw;
            }
            _m.Stats.UploadedBytes += w.Bytes;
            _slotOf[e] = slot;
            _onCpu[e] = false;
            _passOf[e] = _pass;
            inPass++;
        }
        if (policy == ExpertMissPolicy.Upload)
        {
            ReleaseExperts(); // the uploads copied them into staging already
        }
        if (cpu > 0 && policy == ExpertMissPolicy.Upload)
        {
            // Out of unpinned slots (a tiny cache): these misses need the normalized input on the CPU.
            ModelConfig c = _b.Config;
            ulong normBytes = (ulong)_plan.Tokens * (ulong)c.EmbeddingLength * 4;
            ulong nOff = (ulong)_m.MaxPairs * 8;
            _b.Device.Copy(_m.Readback.Slice(nOff, normBytes), _b.Norm.Slice(0, normBytes));
            _b.Device.Wait(_b.Submit("moe norm"));
        }
        return cpu;
    }

    /// <summary>Misses read from the arena at once while uploading (3 MB each for Qwen3-30B-A3B).</summary>
    private const int UploadWindow = 32;

    /// <summary>Acquires up to <paramref name="max"/> misses (slot -1) of <paramref name="distinct"/> from index
    /// <paramref name="from"/> on.</summary>
    private void AcquireMisses(ReadOnlySpan<int> distinct, int from, int max, bool scan)
    {
        if (!_experts.NeedsAcquire)
        {
            return;
        }
        Span<int> list = stackalloc int[Math.Min(distinct.Length - from, Math.Min(max, 256))];
        int count = 0;
        for (int i = from; i < distinct.Length && count < list.Length; i++)
        {
            if (_slotOf[distinct[i]] < 0 && !_held[distinct[i]])
            {
                list[count++] = distinct[i];
            }
        }
        AcquireExperts(list[..count], scan);
    }

    /// <summary>Starts background uploads for the misses of this layer (slot -1 in <see cref="_slotOf"/>) with the
    /// largest routing weight, at most <see cref="GpuMoeOptions.CpuPolicyUploadsPerLayer"/>. With the arena the
    /// misses are acquired already; each upload holds its expert until the copy is done.</summary>
    private void RequestBackgroundUploads()
    {
        ExpertUploader uploader = _m.Uploader!;
        int k = _b.Config.ExpertUsedCount;
        int pairs = _plan.Tokens * k;
        for (int u = 0; u < _m.Options.CpuPolicyUploadsPerLayer; u++)
        {
            int best = -1;
            float bestW = -1;
            for (int p = 0; p < pairs; p++)
            {
                int e = _ids[p];
                if (_slotOf[e] < 0 && _weights[p] > bestW && !uploader.AsyncPending(Layer, e))
                {
                    best = e;
                    bestW = _weights[p];
                }
            }
            if (best < 0 || !uploader.CanBeginAsync)
            {
                return;
            }
            IDisposable? hold = _experts.Hold(best);
            if (!uploader.TryBeginAsync(Layer, best, _experts.Get(best), hold))
            {
                hold?.Dispose();
                return;
            }
        }
    }

    /// <summary>Appends the tiles of the GPU experts of the current pass and records the grouped GEMMs for them.</summary>
    private void RecordPass(ExpertPages pages)
    {
        ReadOnlySpan<int> distinct = _plan.Experts;
        uint* tileTab = (uint*)(_m.Table.MappedPointer + _m.TilesOffset);
        int tile0 = _tilesUsed;
        for (int i = 0; i < distinct.Length; i++)
        {
            int e = distinct[i];
            if (_onCpu[e] || _slotOf[e] < 0 || _passOf[e] != _pass)
            {
                continue;
            }
            (int start, int count) = _plan.PairsOf(i);
            for (int s = 0; s < count; s += _bm)
            {
                tileTab[_tilesUsed * 3] = (uint)_slotOf[e];
                tileTab[_tilesUsed * 3 + 1] = (uint)(start + s);
                tileTab[_tilesUsed * 3 + 2] = (uint)Math.Min(_bm, count - s);
                _tilesUsed++;
            }
        }
        if (_tilesUsed > tile0)
        {
            RecordExperts(pages, _m.Table, _plan.Tokens, gemm: true, _tilesUsed - tile0, _bm, tile0);
        }
    }

    private void RecordExperts(ExpertPages pages, GpuBufferRange table, int n, bool gemm, int tiles, int bm,
        int tile0 = 0)
    {
        ModelConfig c = _b.Config;
        GpuKernels kr = _b.Kernels;
        int k = c.ExpertUsedCount, nEmbd = c.EmbeddingLength, nff = c.ExpertFeedForwardLength;
        int pairs = n * k;
        // Fused: GateUp = [pairs][gate | up]. Split (gate and up of different types): GateUp = [pairs][gate] then
        // [pairs][up].
        bool fused = _layout.FusedGateUp;
        ulong half = (ulong)pairs * (ulong)nff * 4;
        GpuBufferRange gateOut = fused ? _m.GateUp : _m.GateUp.Slice(0, half);
        GpuBufferRange upOut = _m.GateUp.Slice(half, half);
        if (!gemm)
        {
            kr.MatVecExpert(_layout.GateType, pages, 0, nEmbd, fused ? 2 * nff : nff, _b.Norm, k, table, pairs, gateOut);
            if (!fused)
            {
                kr.MatVecExpert(_layout.UpType, pages, _layout.UpOffset, nEmbd, nff, _b.Norm, k, table, pairs, upOut);
            }
            kr.MoeSwiglu(_m.GateUp, _m.Act, pairs, nff, split: !fused);
            kr.MatVecExpert(_layout.DownType, pages, _layout.DownOffset, nff, nEmbd, _m.Act, 1, table, pairs, _m.Down);
        }
        else if (tiles > 0)
        {
            GpuBufferRange tileTable = table.Slice(_m.TilesOffset, table.Length - _m.TilesOffset);
            ulong orderOffset = _m.OrderOffset - _m.TilesOffset;
            kr.GemmExpert(_layout.GateType, pages, 0, nEmbd, fused ? 2 * nff : nff, _b.Norm, n, k, tileTable,
                orderOffset, _plan.PlannedPairs, tiles, bm, pairs, gateOut, tile0);
            if (!fused)
            {
                kr.GemmExpert(_layout.UpType, pages, _layout.UpOffset, nEmbd, nff, _b.Norm, n, k, tileTable,
                    orderOffset, _plan.PlannedPairs, tiles, bm, pairs, upOut, tile0);
            }
            kr.MoeSwiglu(_m.GateUp, _m.Act, pairs, nff, split: !fused);
            kr.GemmExpert(_layout.DownType, pages, _layout.DownOffset, nff, nEmbd, _m.Act, pairs, 1, tileTable,
                orderOffset, _plan.PlannedPairs, tiles, bm, pairs, _m.Down, tile0);
        }
    }

    public void Dispose()
    {
        _resident?.Dispose();
    }
}
