using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Gpu;

/// <summary>State shared by the GPU MoE blocks of one model: scratch sized for the largest batch, the host-visible
/// tables the CPU writes for the kernels, the readback of routed ids, the uploader, the cache (Cache mode), the CPU
/// fallback for misses, and the statistics.</summary>
internal sealed unsafe class GpuMoeShared : IDisposable
{
    /// <summary><paramref name="store"/>: the host expert arena the CPU misses and uploads read from (null = the
    /// mmap); its statistics become <see cref="Stats"/>. <paramref name="routerInput"/>: the family's router-input
    /// predictor, which the decode lookahead (the store's, or the <see cref="Warmer"/>) runs on the residual the MoE
    /// body reads back (null: no lookahead).</summary>
    public GpuMoeShared(GpuBackend gpu, CpuBackend cpu, GgufFile file, GpuMoeOptions options, int gpuLayers,
        ExpertStore? store = null, IRouterInput? routerInput = null)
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
        // The MTP layers' experts (resident, uploaded through the same staging) count too: a file may store them
        // wider than the trunk's (Q8_0 against Q4_K-Q6_K).
        for (int i = 0; i < c.BlockCount; i++)
        {
            if (i < gpuLayers || (i >= c.LayerCount && file.FindTensor($"blk.{i}.ffn_gate_exps.weight") is not null))
            {
                maxSlot = Math.Max(maxSlot, ExpertSlotLayout.Of(file, i, c).SlotBytes);
            }
        }
        MaxSlotBytes = maxSlot;
        Compute = new CpuExpertCompute(cpu);
        if (store?.RouterInput is { } storeInput && storeInput != routerInput)
        {
            throw new ArgumentException("The store's lookahead must predict from the same residual", nameof(routerInput));
        }
        RouterInput = routerInput;
        if (store is null && routerInput is not null && (options.Mode == ExpertMode.Cpu ||
                (options.Mode == ExpertMode.Cache && options.DecodeMissPolicy == ExpertMissPolicy.Cpu)))
        {
            Warmer = new ExpertWarmer(cpu, file, gpuLayers, routerInput, Stats);
        }
        GpuDevice d = gpu.Device;
        int cacheSlotsBuilt;
        var created = new List<IDisposable>();
        T Track<T>(T x) where T : IDisposable
        {
            created.Add(x);
            return x;
        }
        try
        {
            // The routed experts' scratch is the backend's (GpuMoeBody.Scratch), planned with the rest.
            Logits = gpu.Scratch[GpuMoeBody.LogitsScratch];
            Ids = gpu.Scratch[GpuMoeBody.IdsScratch];
            Weights = gpu.Scratch[GpuMoeBody.WeightsScratch];
            GateUp = gpu.Scratch[GpuMoeBody.GateUpScratch];
            Act = gpu.Scratch[GpuMoeBody.ActScratch];
            Down = gpu.Scratch[GpuMoeBody.DownScratch];
            Table = Track(d.CreateBuffer(OrderOffset + (ulong)pairs * 4, GpuBufferKind.HostVisible, "moe-table"));
            Extra = Track(d.CreateBuffer((ulong)b * (ulong)c.EmbeddingLength * 4, GpuBufferKind.HostVisible, "moe-extra"));
            ReadbackLayout = MoeReadbackLayout.For(pairs, b, c.EmbeddingLength, c.BlockCount,
                routerInput?.Width ?? c.EmbeddingLength);
            Readback = Track(d.CreateBuffer(ReadbackLayout.Size, GpuBufferKind.Readback, "moe-readback"));
            Copied = new MoeReadback(Readback, ReadbackLayout);
            // Top-k status words (one per layer, nonzero = non-finite router logits) and their zero source.
            Status = Track(d.CreateBuffer((ulong)c.BlockCount * 4, GpuBufferKind.Device, "moe-status"));
            d.Upload(Status, new uint[c.BlockCount].AsSpan());
            StatusZero = Track(d.CreateBuffer((ulong)c.BlockCount * 4, GpuBufferKind.HostVisible, "moe-status-zero"));
            new Span<uint>(StatusZero.MappedPointer, c.BlockCount).Clear();
            cacheSlotsBuilt = options.Mode switch
            {
                ExpertMode.Cache => options.CacheSlots,
                ExpertMode.Cpu => options.PrefillCacheSlots,
                _ => 0,
            };
            int cacheSlots = cacheSlotsBuilt;
            if (cacheSlots > 0)
            {
                // A prefill-only cache (Cpu mode) is one global LRU: each layer's batch may use every slot.
                bool perLayer = options.Mode == ExpertMode.Cache &&
                                UsesPerLayerPartitions(options.CacheSlots, gpuLayers, k, options.PerLayerCache);
                Cache = Track(new GpuExpertCache(d, cacheSlots, maxSlot, c.LayerCount, nExp, options.MaxPageBytes,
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
            if (gpu.Kernels.Paths.DecodeReadback == DecodeReadbackPath.Direct && options.MapsDecode)
            {
                _direct = MoeReadback.TryCreateDirect(gpu.Kernels, Math.Min(GpuKernels.MatVecMaxRows, b), k,
                    c.EmbeddingLength, c.BlockCount, routerInput?.Width ?? c.EmbeddingLength, out DirectRefusal? refused);
                DirectRefused = refused;
                if (_direct is not null)
                {
                    Track(_direct.Buffer);
                }
            }
            if (options.Mode != ExpertMode.Cpu || Cache is not null)
            {
                Uploader = Track(new ExpertUploader(gpu, cpu.Pool, maxSlot, StagingBuffers, options.UploadsPerSubmit));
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
            if (Options.Mode == ExpertMode.Cpu)
            {
                return false; // a prefill-only cache does not serve decode
            }
            if (Cache is null || layer >= GpuLayers)
            {
                return Options.Mode == ExpertMode.Resident && layer < GpuLayers;
            }
            ExpertSlotLru lru = Cache.LruFor(layer, out _, out int keyBase);
            return lru.Find(keyBase + expert) >= 0;
        };
        Preload = KeepsHotExperts ? new HotExpertPreload(this, file) : null;
        Admission = options.Mode == ExpertMode.Cache && Cache is not null && Uploader is not null &&
                    options.AdmitHalfLife > 0
            ? new ExpertAdmission(c.LayerCount, c.ExpertCount, options.AdmitHalfLife,
                options.AdmitPromptWeight)
            : null;
        if (Cache is not null)
        {
            _slotCopyFence = new ulong[Cache.Slots];
            _layerCopyFence = new ulong[c.LayerCount];
        }
        Trace = cpu.RouteTrace;
        Trace?.Cache((byte)options.Mode, cacheSlotsBuilt, Cache is { PerLayer: true } ? gpuLayers : 0, gpuLayers,
            (byte)options.DecodeMissPolicy, (byte)options.PrefillMissPolicy, (byte)options.VerifyMissPolicy,
            options.ScanMinTokens, options.GemmMinTokens, options.CpuPolicyUploadsPerLayer, options.DecodeUploadsStop,
            (byte)options.DecodeBound, Admission?.HalfLife ?? 0, Admission?.PromptWeight ?? 0);
        gpu.PendingWorkDiscarded += OnPendingWorkDiscarded;
        gpu.BatchCompleting += OnBatchCompleting;
    }

    /// <summary>Admission of decode's background uploads (Cache mode; null: off), counting the uses of every cache
    /// batch.</summary>
    public ExpertAdmission? Admission { get; }

    /// <summary>The routing trace (debug key route-trace), or null.</summary>
    public RouteTraceWriter? Trace { get; }

    /// <summary>Decode steps since the last prompt batch (counted at layer 0): <see cref="GpuMoeOptions.DecodeUploadsStop"/>.</summary>
    public int DecodeSteps { get; set; }

    /// <summary>MoE layers on the GPU (layers 0 .. GpuLayers-1).</summary>
    /// <summary>Staging buffers of the expert uploader. With the prefill GEMMs interleaved with the uploads the GPU
    /// copies fall behind the memcpy at times; 8 buffers made the CPU wait for them (Qwen4-35B-A3B at 32K: 441 tok/s,
    /// 32 buffers: 462). About 3 MiB each.</summary>
    public const int StagingBuffers = 32;

    public int GpuLayers { get; }

    /// <summary>The host expert arena, or null when the experts are read from the mmap.</summary>
    public ExpertStore? Store { get; }

    /// <summary>Whether (layer, expert) is in VRAM (prefetch skips those).</summary>
    public Func<int, int, bool> InVram { get; }

    /// <summary>Device word per layer set by moe_topk when the router produced a NaN or infinite logit.</summary>
    public GpuBuffer Status { get; } = null!;

    private GpuBuffer StatusZero { get; } = null!;

    // Resident decode reads nothing back per layer: the last GPU MoE layer copies every status word, checked
    // when the batch completes (before its KV is committed).
    private bool _statusCopyPending;

    /// <summary>Records the copy of the status words [first, first + count) into the readback buffer.</summary>
    public void CopyStatus(int first, int count)
    {
        ulong off = (ulong)first * 4, bytes = (ulong)count * 4;
        Gpu.Device.Copy(Readback.Slice(ReadbackLayout.Status + off, bytes), Status.Slice(off, bytes));
    }

    /// <summary>After the status words landed in <paramref name="from"/> (<see cref="CopyStatus"/>, or a layer's
    /// readback): throws <see cref="NonFiniteRouterLogitsException"/> for the first flagged layer in
    /// [first, first + count), after recording a reset of the status words (the failed forward's abort path submits
    /// it). The CPU's words need none: every batch writes the ones it checks.</summary>
    public void CheckStatus(int first, int count, MoeReadback from)
    {
        uint* words = from.Status;
        for (int l = first; l < first + count; l++)
        {
            if (words[l] != 0)
            {
                ulong bytes = (ulong)Gpu.Config.BlockCount * 4;
                Gpu.Device.Copy(Status.Slice(0, bytes), StatusZero.Slice(0, bytes));
                _statusCopyPending = false;
                throw new NonFiniteRouterLogitsException(l, -1, float.NaN);
            }
        }
    }

    /// <summary>Marks that the resident decode path recorded a status copy to check at the end of the batch.</summary>
    public void StatusCopyRecorded() => _statusCopyPending = true;

    private void OnBatchCompleting()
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
        CheckStatus(0, GpuLayers, Copied);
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
        Trace?.Reset();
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


    public GpuBackend Gpu { get; }
    public CpuBackend Cpu { get; }
    public GpuMoeOptions Options { get; }
    public CpuExpertCompute Compute { get; }

    /// <summary>Predicts a layer's router input from the residual of the layer before (null: no decode lookahead).
    /// Its <see cref="IRouterInput.Width"/> is how much of <see cref="GpuBackend.Hidden"/> the MoE body reads
    /// back.</summary>
    public IRouterInput? RouterInput { get; }

    /// <summary>Prefetches the next layer's predicted CPU experts while the CPU waits for the GPU (decode with CPU
    /// experts from the mmap), or null.</summary>
    public ExpertWarmer? Warmer { get; }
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

    /// <summary>Where the routing, the status words and the decode copies go in <see cref="Readback"/>.</summary>
    public MoeReadbackLayout ReadbackLayout { get; }

    /// <summary><see cref="Readback"/> and its layout: every batch reads its routing back through it, except a mapped
    /// decode layer while there is a <see cref="Direct"/> one.</summary>
    public MoeReadback Copied { get; } = null!;

    /// <summary>What mapped decode's shader writes its routing into (<see cref="DecodeReadbackPath.Direct"/>), for
    /// batches of up to <see cref="GpuKernels.MatVecMaxRows"/> rows, all that mapped decode takes; null: decode copies
    /// into <see cref="Copied"/>. One buffer for every layer, as each waits for its readback before the next one
    /// records its own.</summary>
    public MoeReadback? Direct => _directStopped ? null : _direct;

    private readonly MoeReadback? _direct;
    private bool _directStopped;

    /// <summary>A batch's direct readback did not reach the CPU by its fence (<see cref="MoeReadback.Arrived"/>): the
    /// session copies from here on, and <see cref="DirectStopped"/> says why.</summary>
    public void StopDirect(int layer)
    {
        if (!_directStopped)
        {
            _directStopped = true;
            DirectStopped?.Invoke($"blk.{layer}: what the shader wrote had not reached the CPU by its fence");
        }
    }

    /// <summary>Told once, with the reason, when <see cref="StopDirect"/> gives the direct readback up.</summary>
    public Action<string>? DirectStopped { get; set; }

    /// <summary>Why the load's kernel paths ask for the direct readback but mapped decode copies (the driver refused the
    /// buffer, the check failed, or the model's sizes); null otherwise.</summary>
    public DirectRefusal? DirectRefused { get; }

    public GpuExpertCache? Cache { get; }
    public ExpertUploader? Uploader { get; }

    /// <summary>Cache mode: the slot of every (layer, expert) on the GPU (<see cref="ExpertPages.Skip"/> = not
    /// cached), kept in step with the LRU by <see cref="AllocateSlot"/> / <see cref="InvalidateSlot"/>; decode maps
    /// routed ids to slots with it (moe_map) without a host round trip.</summary>
    public GpuBuffer? SlotMap { get; }

    /// <summary>Decode slot table written by moe_map (device memory, so no host write can race the GPU).</summary>
    public GpuBuffer? GpuTable { get; }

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

    // Per global slot: the copy-queue fence of the last detached copy into it (CommitUploads; 0: none). Per layer:
    // the newest such fence of the layer's experts.
    private readonly ulong[]? _slotCopyFence;
    private readonly ulong[]? _layerCopyFence;

    /// <summary>Takes a cache slot for (layer, expert) (see <see cref="ExpertSlotLru.Allocate"/>) and updates the
    /// slot map for it and for the evicted expert. Returns the global slot, or -1. Unless <paramref name="detached"/>
    /// (the caller copies into the slot on the copy queue, after an earlier detached copy into it), the next
    /// compute submission waits for a detached copy into the slot still running, so the caller's copy into it
    /// lands after it, also when the detached one is not submitted yet (the device orders only submitted ones by
    /// itself).</summary>
    public int AllocateSlot(int layer, int expert, bool scan = false, bool detached = false)
    {
        GpuExpertCache cache = Cache!;
        ExpertSlotLru lru = cache.LruFor(layer, out int slotBase, out int keyBase);
        int slot = lru.Allocate(keyBase + expert, out int evicted, scan);
        if (slot < 0)
        {
            return -1;
        }
        if (!detached)
        {
            AfterDetachedCopy(slotBase + slot);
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
        Trace?.Invalidate(layer, expert);
    }

    /// <summary>Releases expert-cache page <paramref name="page"/> (<see cref="GpuExpertCache.DropPage"/>): the
    /// experts it held become uncached in the LRU and, in stream order, in the GPU slot map, so the next step computes
    /// them on the CPU or uploads them elsewhere. Call between steps. Returns the bytes released.</summary>
    public ulong DropCachePage(int page)
    {
        ulong bytes = Cache?.DropPage(page, (layer, expert) => MapSet(layer, expert, ExpertPages.Skip)) ?? 0;
        if (bytes > 0)
        {
            Trace?.Page(add: false, page * Cache!.SlotsPerPage, Cache.PageSlots(page));
        }
        return bytes;
    }

    /// <summary>Allocates dropped expert-cache page <paramref name="page"/> again (<see cref="GpuExpertCache.AddPage"/>).
    /// Returns the bytes added.</summary>
    public ulong AddCachePage(int page)
    {
        ulong bytes = Cache!.AddPage(page);
        if (bytes > 0)
        {
            Trace?.Page(add: true, page * Cache.SlotsPerPage, Cache.PageSlots(page));
        }
        return bytes;
    }

    /// <summary>Records the GPU copies of finished background uploads and enters them into the cache (a later
    /// layer or token may hit them). <paramref name="wait"/> also waits for the ones in flight, except the hot-expert
    /// preload's (<see cref="HotExpertPreload.WaitFor"/>: its memcpy may still read the SSD, and a forward pass never
    /// waits for it), whose copies go into free slots at the LRU end. Returns the copies recorded.</summary>
    public int CommitUploads(bool wait)
    {
        if (Cache is null || Uploader is null)
        {
            return 0;
        }
        int recorded = 0;
        Func<int, int, bool>? waitFor = Preload?.WaitFor;
        while (TryTakeUpload(wait, waitFor, out int layer, out int expert, out GpuBufferRange staging))
        {
            bool preload = Preload?.Take(layer, expert) == true;
            ExpertSlotLru lru = Cache.LruFor(layer, out _, out int keyBase);
            if (lru.Find(keyBase + expert) >= 0)
            {
                continue; // uploaded meanwhile by a synchronous miss
            }
            int slot;
            // A forward pass's upload goes to the copy queue, detached: it runs after the work recorded so far (the
            // readers of the evicted expert) and beside the work that follows, and the layer's next batch waits for
            // it (OrderAfterCopies). The preload's copies run while the engine is idle: in line.
            bool detached = !preload && Options.CopyQueue && Options.DecodeCopyQueue;
            if (preload)
            {
                // Into a free slot at the LRU end, never evicting what a forward pass used.
                slot = AllocateColdSlot(layer, expert);
            }
            else
            {
                // Called between layer batches: the pins of the last batch protected work that is recorded already
                // (the copy is ordered after it), so they no longer matter. Without this, a per-layer partition
                // with fewer slots than k (all pinned by the layer's last token) dropped every background upload.
                lru.BeginBatch();
                slot = AllocateSlot(layer, expert, detached: detached);
            }
            if (slot < 0)
            {
                continue; // a preload with no free slot left (an ordinary upload cannot fail after BeginBatch)
            }
            Trace?.Commit(layer, expert, preload);
            try
            {
                GpuBufferRange destination = Cache.SlotRange(slot).Slice(0, staging.Length);
                if (detached)
                {
                    ulong fence = Gpu.Device.QueueCopy(destination, staging, detached: true);
                    _slotCopyFence![slot] = fence;
                    _layerCopyFence![layer] = fence;
                }
                else
                {
                    Gpu.Device.Copy(destination, staging);
                }
            }
            catch
            {
                InvalidateSlot(layer, expert);
                throw;
            }
            recorded++;
            if (preload)
            {
                Preload!.Committed(staging.Length);
            }
            else
            {
                Stats.UploadedBytes += (long)staging.Length;
            }
        }
        return recorded;
    }

    /// <summary>Before a batch of <paramref name="layer"/> records work that reads its cache slots: the next compute
    /// submission waits for the detached copies into them that may still run (<see cref="CommitUploads"/>). Usually
    /// they finished long ago (an upload is committed a layer after it started and read a step later).</summary>
    public void OrderAfterCopies(int layer)
    {
        if (_layerCopyFence is { } fences && fences[layer] != 0)
        {
            if (Gpu.Device.CopyComplete(fences[layer]))
            {
                fences[layer] = 0;
            }
            else
            {
                Gpu.Device.RequestCopyWait(fences[layer]);
            }
        }
    }

    /// <summary>A compute-queue copy into global slot <paramref name="slot"/> is about to be recorded: the next compute
    /// submission waits for a detached copy into it that may still run, so the two never race.</summary>
    private void AfterDetachedCopy(int slot)
    {
        if (_slotCopyFence is { } fences && fences[slot] != 0)
        {
            if (!Gpu.Device.CopyComplete(fences[slot]))
            {
                Gpu.Device.RequestCopyWait(fences[slot]);
            }
            fences[slot] = 0;
        }
    }

    /// <summary><see cref="ExpertUploader.TryTakeCompleted"/>; when it rethrows a failed copy, the preload's marks
    /// of uploads no longer in flight are cleared first, so the preload does not wait for them.</summary>
    private bool TryTakeUpload(bool wait, Func<int, int, bool>? waitFor, out int layer, out int expert,
        out GpuBufferRange staging)
    {
        try
        {
            return Uploader!.TryTakeCompleted(wait, out layer, out expert, out staging, waitFor);
        }
        catch when (Preload is { InFlight: true })
        {
            Preload.Resync();
            throw;
        }
    }

    /// <summary>Takes a free slot for (layer, expert) at the LRU end (<see cref="ExpertSlotLru.AllocateCold"/>) and
    /// maps it: a hot-expert preload's upload, which never evicts. Returns the global slot, or -1 when the layer's LRU
    /// has no free slot.</summary>
    private int AllocateColdSlot(int layer, int expert)
    {
        ExpertSlotLru lru = Cache!.LruFor(layer, out int slotBase, out int keyBase);
        int slot = lru.AllocateCold(keyBase + expert);
        if (slot < 0)
        {
            return -1;
        }
        AfterDetachedCopy(slotBase + slot);
        MapSet(layer, expert, (uint)(slotBase + slot));
        return slotBase + slot;
    }

    /// <summary>Whether the cache serves decode (Cache mode), so the experts it holds are worth keeping across loads
    /// (<see cref="Preload"/>). Not with the host expert arena: the preload reads the mmap, which would fill the page
    /// cache past the RAM the arena was sized for.</summary>
    public bool KeepsHotExperts => Options.Mode == ExpertMode.Cache && Cache is not null && Uploader is not null &&
                                   Store is null;

    /// <summary>The hot-expert list and preload of this model (<see cref="KeepsHotExperts"/>), else null.</summary>
    public HotExpertPreload? Preload { get; }

    private GpuBuffer? _aheadInput;
    private bool _aheadUnavailable;

    /// <summary>Whether route-ahead's input buffer (<see cref="AheadInput"/>) exists, creating it on the first call,
    /// before a block records anything that depends on it. The planner counts it with the sub-batches' hidden states
    /// (<see cref="Runtime.PlacementSolver.SuperBatchBytes"/>); when the allocation still fails (VRAM taken by
    /// another program since the plan), route-ahead stays off for this model instead of failing the forward.</summary>
    public bool ReserveAheadInput()
    {
        if (_aheadInput is not null)
        {
            return true;
        }
        if (_aheadUnavailable)
        {
            return false;
        }
        try
        {
            _aheadInput = Gpu.Device.CreateBuffer((ulong)Gpu.MaxBatch * (ulong)Gpu.Config.EmbeddingLength * 4,
                GpuBufferKind.Device, "moe-ahead-input");
            return true;
        }
        catch (Exception exception) when (exception is not DeviceRemovedException)
        {
            _aheadUnavailable = true;
            return false;
        }
    }

    /// <summary>The input of a route-ahead MoE block (<see cref="GpuMoeBody.RoutesAhead"/>): <paramref name="input"/>'s
    /// <paramref name="n"/> rows copied into a buffer of their own (<see cref="ReserveAheadInput"/>), so the token
    /// mixers recorded while the routing is read back can reuse the norm scratch. A range of that buffer is returned
    /// as it is.</summary>
    public GpuBufferRange AheadInput(GpuBufferRange input, int n)
    {
        ulong bytes = (ulong)n * (ulong)Gpu.Config.EmbeddingLength * 4;
        if (!ReserveAheadInput())
        {
            throw new InvalidOperationException("route-ahead without its input buffer");
        }
        if (ReferenceEquals(input.Buffer, _aheadInput))
        {
            return input;
        }
        GpuBufferRange copy = _aheadInput!.Slice(0, bytes);
        Gpu.Device.Copy(copy, input.Slice(0, bytes));
        return copy;
    }

    public void Dispose()
    {
        Trace?.Stats(Stats);
        Gpu.PendingWorkDiscarded -= OnPendingWorkDiscarded;
        _aheadInput?.Dispose();
        Gpu.BatchCompleting -= OnBatchCompleting;
        Warmer?.Dispose();
        Uploader?.Dispose();
        Cache?.Dispose();
        foreach (GpuBuffer? x in new[] { Table, Extra, Readback, SlotMap, MapStaging, SkipMap, GpuTable, Status,
                     StatusZero, _direct?.Buffer })
        {
            x?.Dispose();
        }
    }
}
