using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Gpu;

/// <summary>The routed-expert MoE body on the GPU: router and top-k on the GPU, the routed experts resident in VRAM, in
/// the slot cache, or (Cpu mode) on the CPU, and their weighted combine added into the output
/// (<see cref="GpuBodyOutput.AddExperts"/>). Every family's MoE FFN runs it: under the FFN norm
/// (<see cref="GpuPreNormBlock"/>), under Qwen4's mixer (<see cref="GpuHyperConnectionBlock"/>), and with Qwen3.5 and
/// Qwen4's shared expert (<see cref="GpuSharedExpertBody"/>).
///
/// Resident decode never leaves the GPU: the expert kernels read the routed ids. Every other case reads the ids back
/// once per layer (a submit and wait): the CPU plans the batch (<see cref="MoePlan"/>), resolves slots, uploads misses
/// (or computes them on the CPU from the input it reads back, see <see cref="ExpertMissPolicy"/>) and writes the slot
/// / tile tables.
///
/// Besides its input, the body reads back one decode token of <see cref="GpuBackend.Hidden"/> (the residual, as wide
/// as <see cref="GpuMoeShared.RouterInput"/> reads it) for the expert lookahead and warmer, which predict the next
/// layer's experts from it with the family's router-input predictor (<see cref="IRouterInput"/>).</summary>
internal sealed unsafe class GpuMoeBody : IGpuBody
{
    private readonly GpuBackend _b;
    private readonly GpuMoeShared _m;
    private readonly GpuWeight _router;
    private readonly IExpertWeightProvider _experts;
    private readonly MmapExpertWeights _mmap;
    private bool[] _held = [];
    private readonly ExpertSlotLayout _layout;
    private readonly GpuBuffer? _resident;
    private readonly ExpertPages _residentPages;
    private readonly MoePlan _plan = new();
    private readonly MoePlan _cpuPlan = new();
    private int[] _ids = [];
    private float[] _weights = [];
    private int[] _slotOf = [];
    private bool[] _onCpu = [];
    private int[] _passOf = [];
    private bool[] _hitNow = [];

    // The routing trace (debug key route-trace): this batch's phase, the background uploads it started and the
    // warmer's prediction for it.
    private RoutePhase _phase;
    private int _subBatch;
    private int[] _begun = [];
    private int _begunCount;
    private int[] _predicted = [];
    private int _predictedCount;
    private RouteDecision[] _decisions = [];
    private int _pass, _tilesUsed;

    // The grouped GEMMs of the batch: the rows of the uniform path's tiles, a pass's tile runs, the quantized copy of
    // the input (one for every pass; null until a pass made it) and the place of the activations'.
    private int _uniformRows = 16;
    private readonly ExpertTileRun[] _runs = new ExpertTileRun[4];
    private bool _inputQuantized;
    private GpuBufferRange[] _upDst = [];
    private ExpertWeights[] _upW = [];
    private int[] _upE = [];
    private readonly Func<int, bool> _isOnCpu;

    // Cpu mode with a prefill-only cache (GpuMoeOptions.PrefillCacheSlots): grouped-GEMM batches run as Cache mode.
    private readonly bool _prefillCache;

    // The batch being recorded: its input [n x n_embd] and where the combine adds the experts.
    private GpuBufferRange _input;
    private GpuBodyOutput? _output;

    // A later sub-batch of a super-batch (BlockContext.SubBatch > 0): the experts the earlier sub-batches of this layer
    // pinned stay pinned (ResolveCache), so this one hits them instead of finding them evicted by its own misses.
    private bool _keepPins;

    // The LoRA adapters' pairs of the experts (null: none): on the GPU for the pairs it computes, on the host for the
    // CPU's. The gate and up terms of a batch go to _loraTerms (in GateUp's layout) for the SwiGLU to add.
    private readonly GpuLoraExperts? _lora;
    private readonly Adapters.LoraExperts? _hostLora;
    private readonly GpuBuffer? _loraTerms;
    private bool _termsReady;

    /// <summary>The batch's gate and up terms when it has them (<see cref="RecordLoraTerms"/>).</summary>
    private GpuBufferRange? LoraTerms
    {
        get
        {
            if (!_termsReady || _loraTerms is null)
            {
                return null;
            }
            return _loraTerms;
        }
    }

    public int Layer { get; }

    /// <summary>The layer's expert mode: the shared one, except on the MTP layer, whose experts are always resident
    /// (a draft step then never reads the routing back).</summary>
    public ExpertMode Mode { get; }

    /// <summary>Whether this is the MTP layer after the trunk (<see cref="ModelConfig.NextnLayers"/>): its experts are
    /// resident and read from the mmap (the host expert arena covers the trunk), and it stays out of the
    /// statistics.</summary>
    private readonly bool _mtp;

    public GpuMoeBody(GpuBackend backend, GpuMoeShared shared, GgufFile f, int layer)
    {
        _b = backend;
        _m = shared;
        Layer = layer;
        _isOnCpu = e => _onCpu[e];
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        _mtp = layer >= c.LayerCount;
        Mode = _mtp ? ExpertMode.Resident : shared.Options.Mode;
        _router = GpuWeight.Upload(backend, f, p + "ffn_gate_inp.weight", c.EmbeddingLength, c.ExpertCount);
        _mmap = new MmapExpertWeights(f, layer, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
        _experts = !_mtp && shared.Store is { } store ? store.ForLayer(layer) : _mmap;
        _layout = ExpertSlotLayout.Of(f, layer, c);
        _hostLora = Adapters.LoraExperts.For(backend.Lora?.Host, layer);
        if (_hostLora is not null)
        {
            _lora = backend.Lora!.Experts(layer);
            if (_lora!.GateUp)
            {
                _loraTerms = backend.Lora.ExpertTerms(
                    (ulong)backend.MaxBatch * (ulong)c.ExpertUsedCount * (ulong)c.ExpertFeedForwardLength * 8);
            }
        }
        if (Mode != ExpertMode.Cpu && !_layout.GpuSupported(c))
        {
            throw new NotSupportedException(
                $"{p}: no GPU expert kernels for {_layout.GateType}/{_layout.UpType}/{_layout.DownType}");
        }
        _prefillCache = !_mtp && Mode == ExpertMode.Cpu && shared.Cache is not null &&
                        shared.Options.PrefillMissPolicy == ExpertMissPolicy.Upload && _layout.GpuSupported(c);
        if (Mode == ExpertMode.Resident)
        {
            ulong stride = _layout.SlotBytes;
            _resident = backend.CreateWeightBuffer(stride * (ulong)c.ExpertCount, $"experts.{layer}");
            try
            {
                if (backend.WeightReader is { } reader && backend.DirectWeights)
                {
                    ReadResident(backend.Device, reader, f, layer, _resident, stride, c.ExpertCount);
                }
                else if (shared.Uploader is { } uploader)
                {
                    for (int e = 0; e < c.ExpertCount; e++)
                    {
                        uploader.Upload(_resident.Slice((ulong)e * stride, stride), _mmap.Get(e));
                    }
                }
                else
                {
                    UploadResident(backend.Device, _resident, stride, c.ExpertCount);
                }
                _residentPages = ExpertPages.Single(_resident, stride);
                backend.Submit("expert load");
            }
            catch
            {
                _resident.Dispose();
                throw;
            }
        }
    }

    /// <summary>Reads every expert of <paramref name="layer"/> from the file into its slot of the direct weight buffer
    /// <paramref name="buffer"/> (unbuffered, through the reader's aligned bounce buffers, so the page cache keeps no
    /// copy): one extent per matrix, which the reader merges across consecutive experts, in batches of 64 MiB.</summary>
    private void ReadResident(GpuDevice device, Storage.ExpertFileReader reader, GgufFile f, int layer, GpuBuffer buffer,
        ulong stride, int experts)
    {
        string p = $"blk.{layer}.";
        GgufTensor gate = f.GetTensor(p + "ffn_gate_exps.weight"), up = f.GetTensor(p + "ffn_up_exps.weight"),
            down = f.GetTensor(p + "ffn_down_exps.weight");
        long gateBytes = gate.ByteSize / experts, upBytes = up.ByteSize / experts, downBytes = down.ByteSize / experts;
        var extents = new Storage.FileExtent[3 * experts];
        nint b = (nint)buffer.MappedPointer;
        for (int e = 0; e < experts; e++)
        {
            nint slot = b + (nint)((ulong)e * stride);
            extents[3 * e] = new(gate.FileOffset + e * gateBytes, gateBytes, slot, gate.Shard);
            extents[3 * e + 1] = new(up.FileOffset + e * upBytes, upBytes, slot + (nint)_layout.UpOffset, up.Shard);
            extents[3 * e + 2] = new(down.FileOffset + e * downBytes, downBytes, slot + (nint)_layout.DownOffset, down.Shard);
        }
        device.UploadCancellation.ThrowIfCancellationRequested();
        device.WaitForWrite(buffer, "expert read");
        reader.ReadInBatches(extents, device.UploadCancellation, $"layer {layer} expert");
    }

    /// <summary>Uploads every expert into its slot of <paramref name="buffer"/> without the expert uploader (a plan
    /// whose trunk experts run on the CPU has none): slots are assembled on the host in groups of about 32 MiB, or
    /// copied in place into a direct weight buffer.</summary>
    private void UploadResident(GpuDevice device, GpuBuffer buffer, ulong stride, int experts)
    {
        if (WeightBuffers.CpuVisible(buffer.Kind))
        {
            device.WaitForWrite(buffer, "expert upload");
            for (int e = 0; e < experts; e++)
            {
                device.UploadCancellation.ThrowIfCancellationRequested();
                ExpertWeights w = _mmap.Get(e);
                byte* slot = buffer.MappedPointer + (long)stride * e;
                Buffer.MemoryCopy(w.Gate.Data, slot, w.Gate.ByteSize, w.Gate.ByteSize);
                Buffer.MemoryCopy(w.Up.Data, slot + (long)_layout.UpOffset, w.Up.ByteSize, w.Up.ByteSize);
                Buffer.MemoryCopy(w.Down.Data, slot + (long)_layout.DownOffset, w.Down.ByteSize, w.Down.ByteSize);
            }
            return;
        }
        int group = Math.Max(1, (int)((32UL << 20) / stride));
        var host = new byte[(long)stride * group];
        fixed (byte* h = host)
        {
            for (int e0 = 0; e0 < experts; e0 += group)
            {
                int count = Math.Min(group, experts - e0);
                for (int i = 0; i < count; i++)
                {
                    ExpertWeights w = _mmap.Get(e0 + i);
                    byte* slot = h + (long)stride * i;
                    Buffer.MemoryCopy(w.Gate.Data, slot, w.Gate.ByteSize, w.Gate.ByteSize);
                    Buffer.MemoryCopy(w.Up.Data, slot + (long)_layout.UpOffset, w.Up.ByteSize, w.Up.ByteSize);
                    Buffer.MemoryCopy(w.Down.Data, slot + (long)_layout.DownOffset, w.Down.ByteSize, w.Down.ByteSize);
                }
                device.Upload(buffer.Slice((ulong)e0 * stride, (ulong)count * stride), h, (ulong)count * stride);
            }
        }
    }

    /// <summary>The body's manifest: the router (the arena) and the expert stacks (VRAM slots, resident buffers or
    /// the CPU). Its kernels depend on the expert mode (<see cref="DecodeKernels"/>).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        return BlockManifest.Of(0,
        [
            WeightSpec.Matrix(f, p + "ffn_gate_inp.weight"),
            WeightSpec.Experts(p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", p + "ffn_down_exps.weight"),
        ]);
    }

    /// <summary>Dependent kernels per decoded token by expert mode: router and top-k, then resident: gate/up, swiglu,
    /// down, combine; cache: the slot map first; cpu: only the combine of what the CPU computed.</summary>
    public static int DecodeKernels(ExpertMode mode) => mode switch
    {
        ExpertMode.Resident => 6,
        ExpertMode.Cache => 7,
        _ => 3,
    };

    internal const string LogitsScratch = "moe-logits", IdsScratch = "moe-ids", WeightsScratch = "moe-weights",
        GateUpScratch = "moe-gateup", ActScratch = "moe-act", DownScratch = "moe-down";

    /// <summary>Scratch of the routed experts (<see cref="GpuMoeShared"/> holds it): router logits [n x experts],
    /// the routed ids and weights [n x k], and per (token, expert) pair the gate|up, activation and down rows.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c)
    {
        int k = c.ExpertUsedCount, nff = c.ExpertFeedForwardLength;
        return
        [
            ScratchBuffer.PerToken(LogitsScratch, c.ExpertCount),
            ScratchBuffer.PerToken(IdsScratch, k),
            ScratchBuffer.PerToken(WeightsScratch, k),
            ScratchBuffer.PerToken(GateUpScratch, (long)k * nff * 2),
            ScratchBuffer.PerToken(ActScratch, (long)k * nff),
            ScratchBuffer.PerToken(DownScratch, (long)k * c.EmbeddingLength),
        ];
    }

    public IExpertWeightProvider Experts => _experts;

    /// <summary>The MoE state the layers share.</summary>
    public GpuMoeShared Shared => _m;

    /// <summary>Records the routed experts of the <paramref name="n"/> tokens of <paramref name="input"/>. The expert
    /// combine adds into the output, so a written output is zeroed first. With route-ahead
    /// (<see cref="RoutesAhead"/>) the context's other token mixers are recorded while the routing is read back.</summary>
    public void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate)
    {
        Action? ahead = ctx.Ahead;
        Record(input, n, ctx, output, accumulate, RoutesAhead(n, ctx) ? () => _b.RunAside(ahead!) : null);
    }

    /// <summary>Whether a <see cref="Record(GpuBufferRange, int, in BlockContext, GpuBodyOutput, bool, Action?)"/> of
    /// <paramref name="n"/> tokens reads its routing back with work to record meanwhile (<see cref="BlockContext.Ahead"/>):
    /// a prefill batch whose experts are uploaded into the slot cache, the one that waits for its routing and then
    /// spends CPU time on uploads.</summary>
    public bool RoutesAhead(int n, in BlockContext ctx) =>
        ctx.Ahead is not null && !ctx.Decode && n >= _m.Options.GemmMinTokens &&
        (Mode == ExpertMode.Cache || _prefillCache) && _m.Options.PrefillMissPolicy == ExpertMissPolicy.Upload &&
        _m.ReserveAheadInput();

    /// <summary>Records the routed experts; <paramref name="afterRoute"/> (only when <see cref="RoutesAhead"/>) is
    /// called once the routing readback is submitted, before the wait for it: what it records runs on the GPU while
    /// the CPU resolves and uploads the experts, which then read their input from a copy
    /// (<see cref="GpuMoeShared.AheadInput"/>) that the work cannot overwrite.</summary>
    public void Record(GpuBufferRange input, int n, in BlockContext ctx, GpuBodyOutput output, bool accumulate,
        Action? afterRoute)
    {
        ModelConfig c = _b.Config;
        if (afterRoute is not null)
        {
            input = _m.AheadInput(input, n);
        }
        int k = c.ExpertUsedCount, nExp = c.ExpertCount, nEmbd = c.EmbeddingLength;
        GpuKernels kr = _b.Kernels;
        if (!accumulate)
        {
            GpuBufferRange written = output.Range.Slice(0, (ulong)n * (ulong)nEmbd * 4);
            if (afterRoute is { } ahead)
            {
                // The token mixers recorded after the routing may write the output's buffer (the hyper-connection
                // block's FFN output is their scratch too): zero it after them.
                afterRoute = () =>
                {
                    ahead();
                    kr.Zero(written);
                };
            }
            else
            {
                kr.Zero(written);
            }
        }
        _input = input;
        _output = output;
        _keepPins = ctx.SubBatch > 0 && !ctx.Decode;
        bool gemm = n >= _m.Options.GemmMinTokens;
        ExpertMode mode = _prefillCache && gemm ? ExpertMode.Cache : Mode;
        if (mode == ExpertMode.Cache)
        {
            _m.EnsureMapValid();
            if (!_keepPins)
            {
                // Committing a background upload starts a new LRU batch: not between the sub-batches of a layer.
                _m.CommitUploads(wait: n > 1);
            }
            _m.OrderAfterCopies(Layer);
        }
        _router.MatMul(kr, input, n, _m.Logits);
        kr.MoeTopK(_m.Logits, _m.Ids, _m.Weights, n, nExp, k, _m.Status, Layer);
        RecordLoraTerms(n);
        _phase = !ctx.Decode ? RoutePhase.Prefill : n == 1 ? RoutePhase.Decode : RoutePhase.Verify;
        _subBatch = ctx.SubBatch;
        _begunCount = 0;
        _predictedCount = 0;
        if (Layer == 0)
        {
            _m.Stats.Tokens += n;
            if (ctx.SubBatch == 0)
            {
                // One step per super-batch (about its tokens), so the store's demand per token is not read from a
                // short last sub-batch.
                _m.Store?.BeginStep(n * ctx.SubBatches);
                _m.DecodeSteps = ctx.Decode ? _m.DecodeSteps + 1 : 0;
                _m.Trace?.Step(_phase, n * ctx.SubBatches);
            }
        }

        if (mode == ExpertMode.Cache && !gemm && ctx.Decode && _m.Options.DecodeBound != DecodeBound.Off
            && _m.Cache is { } bound)
        {
            RecordDecodeBound(bound, n, output);
            return;
        }
        if (mode == ExpertMode.Resident && !gemm)
        {
            // Ids stay on the GPU: the expert kernels read them as slot indices of the layer's expert buffer.
            RecordMatVecs(_residentPages, _m.Ids, n);
            AddDownLora(n, null);
            output.AddExperts(kr, _m.Down, _m.Weights, _m.Ids, null, n, nEmbd, k);
            if (Layer == _m.GpuLayers - 1)
            {
                _m.CopyStatus(0, _m.GpuLayers);
                _m.StatusCopyRecorded();
            }
            return;
        }

        if (_slotOf.Length < nExp)
        {
            _slotOf = new int[nExp];
            _onCpu = new bool[nExp];
            _passOf = new int[nExp];
            _held = new bool[nExp];
            _hitNow = new bool[nExp];
        }
        if (mode == ExpertMode.Cache && !gemm && (n == 1 || ctx.Decode && n <= GpuKernels.MatVecMaxRows)
            && _m.Options.DecodeMissPolicy == ExpertMissPolicy.Cpu
            && (n == 1 || _m.Options.VerifyMissPolicy == ExpertMissPolicy.Cpu))
        {
            try
            {
                RunDecodeMapped(n, ctx.Decode ? _m.Warmer : null);
            }
            finally
            {
                ReleaseExperts();
            }
            return;
        }
        try
        {
            RunReadBack(n, gemm, mode, ctx.Decode ? _m.Warmer : null, ctx.Decode, afterRoute);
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

    /// <summary>Records the copies of this layer's routing into the readback buffer (see <see cref="MoeReadbackLayout"/>):
    /// the routed ids and weights, optionally the normalized input (CPU experts), the GPU slot table and the residual
    /// (lookahead prefetch), then the layer's status word; and submits them. Returns the route fence.</summary>
    private ulong SubmitRouteReadback(int n, bool norm, GpuBuffer? table, bool hidden)
    {
        ModelConfig c = _b.Config;
        GpuDevice device = _b.Device;
        MoeReadbackLayout rb = _m.ReadbackLayout;
        int pairs = n * c.ExpertUsedCount;
        ulong idBytes = (ulong)pairs * 4, normBytes = (ulong)n * (ulong)c.EmbeddingLength * 4;
        device.Copy(_m.Readback.Slice(rb.Ids, idBytes), _m.Ids.Slice(0, idBytes));
        device.Copy(_m.Readback.Slice(rb.Weights, idBytes), _m.Weights.Slice(0, idBytes));
        if (norm)
        {
            device.Copy(_m.Readback.Slice(rb.Norm, normBytes), _input.Slice(0, normBytes));
        }
        if (table is not null)
        {
            device.Copy(_m.Readback.Slice(rb.Table, idBytes), table.Slice(0, idBytes));
        }
        if (hidden)
        {
            // One decode token's residual, as wide as the router-input predictor reads it (the hc streams on Qwen4).
            ulong residualBytes = (ulong)_m.RouterInput!.Width * 4;
            device.Copy(_m.Readback.Slice(rb.Hidden, residualBytes), _b.Hidden.Slice(0, residualBytes));
        }
        _m.CopyStatus(Layer, 1);
        long ts = CpuProfiler.Start();
        ulong routeFence = _b.Submit("moe route");
        CpuProfiler.Stop("moe.submit-route", ts);
        return routeFence;
    }

    /// <summary>Waits for <paramref name="routeFence"/> (see <see cref="SubmitRouteReadback"/>), checks the layer's
    /// status word, copies the routed ids and weights into <c>_ids</c> / <c>_weights</c> and plans the batch.
    /// Returns the profiler timestamp taken right after the wait.</summary>
    private long ReadRoute(ulong routeFence, int n)
    {
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount, nExp = c.ExpertCount;
        int pairs = n * k;
        MoeReadbackLayout rb = _m.ReadbackLayout;
        long t0 = CpuProfiler.Start();
        _b.WaitSpin(routeFence);
        CpuProfiler.Stop("gpu.wait-route", t0);
        long waited = CpuProfiler.Start();
        _m.Stats.Syncs++;
        _m.CheckStatus(Layer, 1);
        if (_ids.Length < pairs)
        {
            _ids = new int[pairs];
            _weights = new float[pairs];
        }
        new ReadOnlySpan<int>(_m.Readback.MappedPointer + rb.Ids, pairs).CopyTo(_ids);
        new ReadOnlySpan<float>(_m.Readback.MappedPointer + rb.Weights, pairs).CopyTo(_weights);
        _plan.Build(_ids, n, k, nExp);
        return waited;
    }

    /// <summary>The routing is read back, the batch planned on the CPU (every mode except mapped decode).
    /// <paramref name="mode"/>: the layer's mode, or Cache for a prefill batch over a prefill-only cache.
    /// <paramref name="warmer"/>: the CPU expert warmer in a decode step, else null. <paramref name="decode"/>: a decode
    /// step (one token, or the few rows of a speculative verify), whose misses follow the decode policy.</summary>
    private void RunReadBack(int n, bool gemm, ExpertMode mode, ExpertWarmer? warmer, bool decode,
        Action? afterRoute = null)
    {
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount, nExp = c.ExpertCount, nEmbd = c.EmbeddingLength;
        int pairs = n * k;
        GpuKernels kr = _b.Kernels;

        // Read back the routing (and the normalized input when misses may run on the CPU).
        // A decode step, also a speculative verify batch of a few tokens, takes the decode policy.
        // A speculative verify (a decode batch of a few rows) takes the verify policy over the CPU one.
        ExpertMissPolicy policy = n == 1 || decode ? _m.Options.DecodeMissPolicy : _m.Options.PrefillMissPolicy;
        if (n > 1 && decode && _m.Options.VerifyMissPolicy == ExpertMissPolicy.Upload)
        {
            policy = ExpertMissPolicy.Upload;
        }
        bool needNorm = mode == ExpertMode.Cpu || (mode == ExpertMode.Cache && policy == ExpertMissPolicy.Cpu);
        ulong normBytes = (ulong)n * (ulong)nEmbd * 4;
        // Decode with CPU experts: the idle workers warm the caches with this layer's predicted experts while the
        // GPU runs, and this layer leaves the next one its input for the same.
        if (n != 1 || mode != ExpertMode.Cpu)
        {
            warmer = null;
        }
        bool remember = warmer is not null && Layer + 1 < _m.GpuLayers;
        ulong routeFence = SubmitRouteReadback(n, needNorm, table: null, hidden: remember);
        if (afterRoute is not null)
        {
            long ta = CpuProfiler.Start();
            afterRoute();
            _b.Submit("moe route-ahead");
            _m.Stats.RouteAheads++;
            CpuProfiler.Stop("moe.route-ahead", ta);
        }
        warmer?.Start(Layer, _experts);
        long tp = ReadRoute(routeFence, n);
        if (_m.Trace is not null && warmer is not null)
        {
            KeepPrediction(warmer.PredictedFor(Layer));
        }
        warmer?.Score(Layer, _plan.Experts);

        // Resolve every distinct expert to a slot, or to the CPU.
        int cpuExperts = 0;
        ReadOnlySpan<int> distinct = _plan.Experts;
        if (mode == ExpertMode.Cpu)
        {
            foreach (int e in distinct)
            {
                _onCpu[e] = true;
            }
            cpuExperts = distinct.Length;
        }
        else if (mode == ExpertMode.Resident)
        {
            foreach (int e in distinct)
            {
                _slotOf[e] = e;
                _onCpu[e] = false;
            }
            if (!_mtp)
            {
                _m.Stats.Hits += distinct.Length;
            }
        }
        ExpertPages pagesUsed = mode == ExpertMode.Resident
            ? _residentPages
            : _m.Cache?.Pages ?? default;
        _tilesUsed = 0;
        _pass = 0;
        if (gemm)
        {
            // The order list covers every planned pair.
            _uniformRows = ExpertTiles.UniformRows((double)_plan.PlannedPairs / Math.Max(1, distinct.Length));
            _inputQuantized = false;
            uint* order = (uint*)(_m.Table.MappedPointer + _m.OrderOffset);
            ReadOnlySpan<int> ord = _plan.Order;
            for (int i = 0; i < ord.Length; i++)
            {
                order[i] = (uint)ord[i];
            }
        }
        if (mode == ExpertMode.Cache)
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
                RecordMatVecs(pagesUsed, _m.Table, n);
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
            extra = RunCpuExperts(n, k, nExp, nEmbd, normBytes, cpuExperts, scan: n >= _m.Options.ScanMinTokens,
                requestUploads: false, warmer, out float* o);
            if (remember)
            {
                // Every routed expert ran on the CPU: in a pre-norm residual, residual + o is the next layer's input
                // (without a shared expert, exactly).
                warmer!.Remember(Layer, (float*)(_m.Readback.MappedPointer + _m.ReadbackLayout.Hidden), o);
            }
        }
        if (anyGpu)
        {
            AddDownLora(n, _m.Table);
        }
        _output!.AddExperts(kr, _m.Down, _m.Weights, _m.Table, extra, n, nEmbd, k);
        if (_m.Trace is { } trace && !_mtp)
        {
            Span<RouteDecision> decisions = Decisions(pairs);
            for (int p = 0; p < pairs; p++)
            {
                int e = _ids[p];
                decisions[p] = mode switch
                {
                    ExpertMode.Cpu => RouteDecision.CpuLayer,
                    ExpertMode.Resident => RouteDecision.Resident,
                    _ => _onCpu[e] ? RouteDecision.Cpu : _hitNow[e] ? RouteDecision.Hit : RouteDecision.Upload,
                };
            }
            RouteBatchFlags flags = mode != ExpertMode.Cache ? RouteBatchFlags.None
                : RouteBatchFlags.Cache | (_keepPins ? RouteBatchFlags.KeepPins : 0)
                  | (policy == ExpertMissPolicy.Upload ? RouteBatchFlags.UploadPolicy : 0)
                  | (gemm ? RouteBatchFlags.Gemm : 0);
            WriteTrace(trace, n, flags, decisions);
        }
    }

    /// <summary>The per-pair decision buffer of the trace.</summary>
    private Span<RouteDecision> Decisions(int pairs)
    {
        if (_decisions.Length < pairs)
        {
            _decisions = new RouteDecision[pairs];
        }
        return _decisions.AsSpan(0, pairs);
    }

    /// <summary>Copies the warmer's prediction for this layer (it is cleared when scored).</summary>
    private void KeepPrediction(ReadOnlySpan<int> predicted)
    {
        if (_predicted.Length < predicted.Length)
        {
            _predicted = new int[predicted.Length];
        }
        predicted.CopyTo(_predicted);
        _predictedCount = predicted.Length;
    }

    /// <summary>Writes this batch to the routing trace (the ids and weights read back, the decisions, the uploads it
    /// started and the warmer's prediction).</summary>
    private void WriteTrace(RouteTraceWriter trace, int n, RouteBatchFlags flags, ReadOnlySpan<RouteDecision> decisions)
    {
        int pairs = n * _b.Config.ExpertUsedCount;
        trace.Batch(_phase, Layer, n, _subBatch, flags, _ids.AsSpan(0, pairs), _weights.AsSpan(0, pairs),
            decisions, _begun.AsSpan(0, _begunCount), _predicted.AsSpan(0, _predictedCount));
    }

    /// <summary>The adapters' gate and up terms of every (token, expert) pair of the batch, into _loraTerms in GateUp's
    /// layout: computed once after the routing, added by each SwiGLU (also those of later passes).</summary>
    private void RecordLoraTerms(int n)
    {
        _termsReady = false;
        if (_lora is not { GateUp: true } lora)
        {
            return;
        }
        ModelConfig c = _b.Config;
        GpuKernels kr = _b.Kernels;
        int k = c.ExpertUsedCount, nff = c.ExpertFeedForwardLength, pairs = n * k;
        ulong half = (ulong)pairs * (ulong)nff * 4;
        GpuBufferRange terms = _loraTerms!.Slice(0, 2 * half);
        kr.Zero(terms);
        bool fused = _layout.FusedGateUp;
        foreach (GpuLoraPair p in lora.Gate)
        {
            kr.LoraExperts(p, _input, k, _m.Ids, null, pairs, fused ? terms : terms.Slice(0, half),
                fused ? 2 * nff : nff, 0);
        }
        foreach (GpuLoraPair p in lora.Up)
        {
            kr.LoraExperts(p, _input, k, _m.Ids, null, pairs, fused ? terms : terms.Slice(half, half),
                fused ? 2 * nff : nff, fused ? nff : 0);
        }
        _termsReady = true;
    }

    /// <summary>The adapters' down terms of the pairs the GPU computed (all, or those whose slot in
    /// <paramref name="table"/> is not <see cref="ExpertPages.Skip"/>), added to their expert outputs before the
    /// weighted combine.</summary>
    private void AddDownLora(int n, GpuBufferRange? table)
    {
        if (_lora is not { Down.Length: > 0 } lora)
        {
            return;
        }
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount, nEmbd = c.EmbeddingLength;
        foreach (GpuLoraPair p in lora.Down)
        {
            _b.Kernels.LoraExperts(p, _m.Act, 1, _m.Ids, table, n * k, _m.Down, nEmbd, 0);
        }
    }

    /// <summary>Decode (one token, or the few rows of a speculative verify) with the slot cache and CPU misses: the GPU maps the routed ids to slots itself (moe_map over
    /// the slot map) and computes the cached experts while the host reads the routing back, so the per-layer host
    /// round trip overlaps the expert kernels instead of stalling the GPU. The host then computes the experts the GPU
    /// skipped (not cached), adds them through the combine, and queues background uploads for some of them.</summary>
    /// <summary>A decode measurement (<see cref="GpuMoeOptions.DecodeBound"/>): the routed ids read as slots of one
    /// cache page per layer, as if every expert were cached there (wrong experts, the same reads per token). With
    /// <see cref="DecodeBound.Hit"/> the routing is still read back and waited for, without the status check (the
    /// activations of wrong experts diverge).</summary>
    private void RecordDecodeBound(GpuExpertCache cache, int n, GpuBodyOutput output)
    {
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount;
        bool wait = _m.Options.DecodeBound == DecodeBound.Hit;
        bool readback = wait || _m.Options.DecodeBound == DecodeBound.HitNoWait;
        ulong routeFence = readback ? SubmitRouteReadback(n, norm: false, table: null, hidden: false) : 0;
        ExpertPages all = cache.Pages;
        RecordMatVecs(ExpertPages.Single(all.Page(Layer % all.Count), all.SlotStride), _m.Ids, n);
        if (readback)
        {
            _b.Submit("moe experts");
        }
        if (wait)
        {
            _b.WaitSpin(routeFence);
            _m.Stats.Syncs++;
        }
        output.AddExperts(_b.Kernels, _m.Down, _m.Weights, _m.Ids, null, n, c.EmbeddingLength, k);
    }

    private void RunDecodeMapped(int n, ExpertWarmer? warmer)
    {
        ModelConfig c = _b.Config;
        int k = c.ExpertUsedCount, nExp = c.ExpertCount, nEmbd = c.EmbeddingLength;
        int pairs = n * k;
        GpuKernels kr = _b.Kernels;
        GpuBuffer table = _m.GpuTable!;
        kr.MoeMap(_m.Ids, _m.SlotMap!, Layer * nExp, nExp, table, pairs);
        ulong normBytes = (ulong)n * (ulong)nEmbd * 4;
        MoeReadbackLayout rb = _m.ReadbackLayout;
        ExpertStore? store = _m.Store;
        bool lookahead = store?.RouterInput is not null && store.PrefetchActive && Layer + 1 < c.LayerCount;
        bool remember = warmer is not null && Layer + 1 < _m.GpuLayers;
        ulong routeFence = SubmitRouteReadback(n, norm: true, table, hidden: lookahead || remember);
        long ts = CpuProfiler.Start();
        RecordMatVecs(_m.Cache!.Pages, table, n);
        CpuProfiler.Stop("moe.record-experts", ts);
        ts = CpuProfiler.Start();
        _b.Submit("moe experts");
        CpuProfiler.Stop("moe.submit-experts", ts);
        warmer?.Start(Layer, _experts, _m.InVram);
        ReadRoute(routeFence, n);
        if (_m.Trace is not null && warmer is not null)
        {
            KeepPrediction(warmer.PredictedFor(Layer));
        }
        warmer?.Score(Layer, _plan.Experts);
        if (remember)
        {
            // Only the misses run on the CPU, so the residual alone predicts the next layer.
            warmer!.Remember(Layer, (float*)(_m.Readback.MappedPointer + rb.Hidden), null);
        }
        uint* gpuTable = (uint*)(_m.Readback.MappedPointer + rb.Table);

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
        ExpertAdmission? admission = _m.Admission;
        if (admission is not null)
        {
            foreach (int e in distinct)
            {
                admission.Use(Layer, e, SlotUse.Decode);
            }
        }
        if (lookahead)
        {
            // The next layer's likely experts that are in neither VRAM nor RAM start loading now, behind this
            // layer's own misses.
            store!.Lookahead(Layer, (float*)(_m.Readback.MappedPointer + rb.Hidden), _m.InVram);
        }

        GpuBufferRange? extra = null;
        if (misses > 0)
        {
            // The previous layer's combine, the last reader of Extra, ran before the route fence.
            extra = RunCpuExperts(n, k, nExp, nEmbd, normBytes, misses, scan: false, requestUploads: true, warmer, out _);
        }
        admission?.Advance(Layer, n, SlotUse.Decode);
        if (_m.Trace is { } trace)
        {
            Span<RouteDecision> decisions = Decisions(pairs);
            for (int p = 0; p < pairs; p++)
            {
                decisions[p] = gpuTable[p] != ExpertPages.Skip ? RouteDecision.Hit : RouteDecision.Cpu;
            }
            WriteTrace(trace, n, RouteBatchFlags.Cache | RouteBatchFlags.Mapped, decisions);
        }
        store?.IssuePrefetch();
        AddDownLora(n, table);
        _output!.AddExperts(kr, _m.Down, _m.Weights, table, extra, n, nEmbd, k);
    }

    /// <summary>Computes the routed experts that run on the CPU (<paramref name="count"/> distinct ones, marked in
    /// <c>_isOnCpu</c>) from the read-back norm: builds their plan, acquires them, runs them (then, with
    /// <paramref name="requestUploads"/>, queues the background uploads), stops the <paramref name="warmer"/> and
    /// copies the result <paramref name="o"/> into Extra, whose slice it returns.</summary>
    private GpuBufferRange RunCpuExperts(int n, int k, int nExp, int nEmbd, ulong normBytes, int count, bool scan,
        bool requestUploads, ExpertWarmer? warmer, out float* o)
    {
        _cpuPlan.Build(_ids, n, k, nExp, _isOnCpu);
        AcquireExperts(_cpuPlan.Experts, scan);
        float* x = (float*)(_m.Readback.MappedPointer + _m.ReadbackLayout.Norm);
        o = _m.Cpu.Scratch("moe_extra", (long)n * nEmbd);
        long t1 = CpuProfiler.Start();
        _m.Compute.Run(x, _cpuPlan, _weights, _experts, o, lora: _hostLora);
        CpuProfiler.Stop("moe.cpu-experts", t1);
        if (requestUploads)
        {
            // After the compute, not beside it: the upload's memcpy reads an expert the compute just read (from the
            // CPU caches, not DRAM again) and does not take memory bandwidth from the layer's critical path.
            RequestBackgroundUploads();
        }
        warmer?.Stop();
        Buffer.MemoryCopy(o, _m.Extra.MappedPointer, (long)_m.Extra.Size, (long)normBytes);
        _m.Stats.CpuExperts += count;
        _m.Stats.CpuLayers++;
        return _m.Extra.Slice(0, normBytes);
    }

    /// <summary>Hits, then misses: upload (policy and free slots permitting) or CPU. Returns the CPU expert count.
    /// With <paramref name="passes"/> (prefill, Upload policy), a cache too small for the layer's experts runs the
    /// layer in passes: when every slot is pinned, the experts resolved so far are recorded, the batch restarts
    /// (unpinning them) and the next misses reuse their slots (the copies are ordered after the GEMMs that read them).
    ///
    /// A later sub-batch of a super-batch keeps the pins of the earlier ones of the layer (their GEMMs are recorded,
    /// the experts stay valid for this one) while the unpinned slots can take every expert of this sub-batch, so the
    /// layer uploads each expert about once per super-batch; otherwise it starts a new batch as a batch of its own
    /// does.</summary>
    private int ResolveCache(ReadOnlySpan<int> distinct, ExpertMissPolicy policy, ExpertPages pages, bool passes)
    {
        GpuExpertCache cache = _m.Cache!;
        ExpertSlotLru lru = cache.LruFor(Layer, out int slotBase, out int keyBase);
        if (!_keepPins || lru.Capacity - lru.Retired - lru.Pinned < distinct.Length)
        {
            lru.BeginBatch();
        }
        int misses = 0;
        bool scan = _plan.Tokens >= _m.Options.ScanMinTokens;
        ExpertAdmission? admission = _m.Admission;
        SlotUse use = _phase != RoutePhase.Prefill ? SlotUse.Decode : scan ? SlotUse.Scan : SlotUse.Prefill;
        foreach (int e in distinct)
        {
            admission?.Use(Layer, e, use);
            _passOf[e] = 0;
            if (lru.TryHit(keyBase + e, out int slot))
            {
                _slotOf[e] = slotBase + slot;
                _onCpu[e] = false;
                _hitNow[e] = true;
            }
            else
            {
                _slotOf[e] = -1;
                _hitNow[e] = false;
                misses++;
            }
        }
        _m.Stats.Hits += distinct.Length - misses;
        _m.Stats.Misses += misses;
        // Cpu policy: every miss runs on the CPU now; up to CpuPolicyUploadsPerLayer of them (the highest routing
        // weight first) are copied into the cache in the background for later tokens (CommitUploads), so the
        // memcpy never blocks the layer.
        int uploads = policy == ExpertMissPolicy.Upload ? int.MaxValue : 0;
        if (policy == ExpertMissPolicy.Cpu && misses > 0)
        {
            // Every miss runs on the CPU: read them all (in parallel) before the background uploads copy some.
            AcquireMisses(distinct, 0, int.MaxValue, scan);
            RequestBackgroundUploads();
        }
        admission?.Advance(Layer, _plan.Tokens, use);
        int cpu = 0;
        int queued = 0;
        // The copy queue takes a pipelined layer's uploads. Every earlier reader of a slot this layer evicts ran
        // before the routing the CPU waited for; only a pass restart below makes slots this layer's own GEMMs read
        // evictable, and it submits them and orders the next copies after them.
        bool copyQueue = passes && _m.Options.CopyQueue;
        if (_upE.Length == 0 && _m.Uploader is { } up)
        {
            _upDst = new GpuBufferRange[up.MaxBatch];
            _upW = new ExpertWeights[up.MaxBatch];
            _upE = new int[up.MaxBatch];
        }
        // The misses queued for upload are copied a few at a time (one parallel memcpy fills several staging
        // buffers), always before a pass that reads them is recorded and before their arena pins are released. Only
        // a GEMM batch queues: a speculative verify's few misses go one by one, so the GPU copies the first while the
        // CPU fills the next (batching them cost Qwen4-35B-A3B 3% of its speculative decode).
        void FlushUploads()
        {
            if (queued == 0)
            {
                return;
            }
            try
            {
                _m.Uploader!.Upload(_upDst, _upW, queued, copyQueue);
            }
            catch
            {
                for (int i = 0; i < queued; i++)
                {
                    _m.InvalidateSlot(Layer, _upE[i]); // the slot holds no valid copy of the expert
                }
                queued = 0;
                throw;
            }
            queued = 0;
        }
        // inPass: experts pinned since the last BeginBatch; pending: those of the current pass not recorded yet.
        int inPass = distinct.Length - misses, pending = inPass;
        int group = _m.Options.PrefillPassExperts;
        if (passes && group > 0 && misses > 0 && pending > 0)
        {
            // The hits' GEMMs run while the CPU fills the staging buffers with the misses.
            FlushPass(pages);
            pending = 0;
        }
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
                FlushUploads();
                RecordPass(pages);
                _pass++;
                inPass = 0;
                pending = 0;
                if (copyQueue)
                {
                    _b.Device.CopyAfter(_b.Submit("moe experts"));
                }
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
                FlushUploads();
                ReleaseExperts();
                AcquireMisses(distinct, di, UploadWindow, scan);
            }
            ExpertWeights w = _experts.Get(e);
            _upDst[queued] = cache.SlotRange(slot);
            _upW[queued] = w;
            _upE[queued++] = e;
            _m.Stats.UploadedBytes += w.Bytes;
            _slotOf[e] = slot;
            _onCpu[e] = false;
            _passOf[e] = _pass;
            inPass++;
            if (queued == (passes ? _upE.Length : 1))
            {
                FlushUploads();
            }
            if (passes && group > 0 && ++pending >= group)
            {
                // The GEMMs of the experts uploaded so far run while the CPU copies the next ones.
                FlushUploads();
                FlushPass(pages);
                pending = 0;
            }
        }
        FlushUploads();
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
            _b.Device.Copy(_m.Readback.Slice(nOff, normBytes), _input.Slice(0, normBytes));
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
    /// largest routing weight, at most <see cref="GpuMoeOptions.CpuPolicyUploadsPerLayer"/>, each only if the
    /// admission (<see cref="GpuMoeShared.Admission"/>) lets it evict its victim; a refused miss costs no upload and
    /// the next one is tried. With the arena the misses are acquired already; each upload holds its expert until the
    /// copy is done.</summary>
    private void RequestBackgroundUploads()
    {
        ExpertUploader uploader = _m.Uploader!;
        int k = _b.Config.ExpertUsedCount;
        int pairs = _plan.Tokens * k;
        if (_m.Options.DecodeUploadsStop > 0 && _m.DecodeSteps > _m.Options.DecodeUploadsStop)
        {
            return; // a measurement: the cache stops changing in decode
        }
        ExpertAdmission? admission = _m.Admission;
        Span<int> refused = stackalloc int[Math.Min(pairs, 256)];
        int refusedCount = 0;
        // Per token: a speculative verify step stands for several decode steps.
        for (int u = 0; u < _m.Options.CpuPolicyUploadsPerLayer * _plan.Tokens; u++)
        {
            int best = -1;
            float bestW = -1;
            for (int p = 0; p < pairs; p++)
            {
                int e = _ids[p];
                if (_slotOf[e] < 0 && _weights[p] > bestW && !uploader.AsyncPending(Layer, e) &&
                    !refused[..refusedCount].Contains(e))
                {
                    best = e;
                    bestW = _weights[p];
                }
            }
            if (best < 0 || !uploader.CanBeginAsync)
            {
                return;
            }
            if (admission is not null && !Admits(admission, best))
            {
                if (refusedCount == refused.Length)
                {
                    return;
                }
                refused[refusedCount++] = best;
                u--; // a refused miss stays on the CPU and uses none of the budget
                continue;
            }
            IDisposable? hold = _experts.Hold(best);
            if (!uploader.TryBeginAsync(Layer, best, _experts.Get(best), hold))
            {
                hold?.Dispose();
                return;
            }
            if (_m.Trace is not null)
            {
                if (_begun.Length == _begunCount)
                {
                    Array.Resize(ref _begun, Math.Max(4, 2 * _begunCount));
                }
                _begun[_begunCount++] = best;
            }
        }
    }

    /// <summary>Whether <paramref name="admission"/> lets the uncached <paramref name="expert"/> of this layer evict the
    /// expert its slot would take now (the LRU victim).</summary>
    private bool Admits(ExpertAdmission admission, int expert)
    {
        GpuExpertCache cache = _m.Cache!;
        int victim = cache.LruFor(Layer, out _, out _).Victim();
        if (victim < 0)
        {
            return admission.Admits(Layer, expert, victim, 0);
        }
        (int layer, int e) = cache.KeyOwner(Layer, victim);
        return admission.Admits(Layer, expert, layer, e);
    }

    /// <summary>Records the current pass's GEMMs, submits them and starts the next pass, keeping the experts pinned:
    /// the GPU computes the experts resolved so far while the CPU uploads the next ones. Each pair's rows are
    /// computed by the same kernels as in one pass, so the result is the same.</summary>
    private void FlushPass(ExpertPages pages)
    {
        RecordPass(pages);
        _pass++;
        _b.Submit("moe experts");
    }

    /// <summary>Appends the tiles of the GPU experts of the current pass, grouped by height, and records the grouped
    /// GEMMs for them.</summary>
    private void RecordPass(ExpertPages pages)
    {
        bool mixed = _b.Kernels.Paths.ExpertTiles != ExpertTilePath.Uniform;
        int runs = 0;
        foreach (int bm in mixed ? ExpertTiles.Heights : [_uniformRows])
        {
            int tile0 = _tilesUsed;
            AppendTiles(bm, mixed);
            if (_tilesUsed > tile0)
            {
                _runs[runs++] = new ExpertTileRun(bm, 0, 0, tile0, _tilesUsed - tile0);
            }
        }
        if (runs > 0)
        {
            RecordGemms(pages, _runs.AsSpan(0, runs));
        }
    }

    /// <summary>Appends the pass's tiles of <paramref name="bm"/> rows to the tile table: every tile of the uniform path,
    /// or on the mixed ones (<paramref name="mixed"/>) those of this height (the full tiles are the tallest, an
    /// expert's rest takes the smallest that holds it).</summary>
    private void AppendTiles(int bm, bool mixed)
    {
        ReadOnlySpan<int> distinct = _plan.Experts;
        uint* tileTab = (uint*)(_m.Table.MappedPointer + _m.TilesOffset);
        int step = mixed ? ExpertTiles.MaxRows : bm;
        for (int i = 0; i < distinct.Length; i++)
        {
            int e = distinct[i];
            if (_onCpu[e] || _slotOf[e] < 0 || _passOf[e] != _pass)
            {
                continue;
            }
            (int start, int count) = _plan.PairsOf(i);
            for (int s = 0; s < count; s += step)
            {
                int rows = Math.Min(step, count - s);
                if (mixed && ExpertTiles.Heights[ExpertTiles.HeightIndex(rows)] != bm)
                {
                    continue;
                }
                tileTab[_tilesUsed * 3] = (uint)_slotOf[e];
                tileTab[_tilesUsed * 3 + 1] = (uint)(start + s);
                tileTab[_tilesUsed * 3 + 2] = (uint)rows;
                _tilesUsed++;
            }
        }
    }

    /// <summary>Records one matvec per pair and matrix, slots from <paramref name="table"/> (decode and batches below
    /// <see cref="GpuMoeOptions.GemmMinTokens"/>).</summary>
    private void RecordMatVecs(ExpertPages pages, GpuBufferRange table, int n)
    {
        ModelConfig c = _b.Config;
        GpuKernels kr = _b.Kernels;
        int k = c.ExpertUsedCount, nEmbd = c.EmbeddingLength, nff = c.ExpertFeedForwardLength;
        int pairs = n * k;
        (GpuBufferRange gateOut, GpuBufferRange upOut) = GateUpRanges(pairs);
        bool fused = _layout.FusedGateUp;
        kr.MatVecExpert(_layout.GateType, pages, 0, nEmbd, fused ? 2 * nff : nff, _input, k, table, pairs, gateOut);
        if (!fused)
        {
            kr.MatVecExpert(_layout.UpType, pages, _layout.UpOffset, nEmbd, nff, _input, k, table, pairs, upOut);
        }
        kr.MoeSwiglu(_m.GateUp, _m.Act, pairs, nff, split: !fused, lora: LoraTerms);
        kr.MatVecExpert(_layout.DownType, pages, _layout.DownOffset, nff, nEmbd, _m.Act, 1, table, pairs, _m.Down);
    }

    /// <summary>Where the gate and up rows go. Fused: GateUp = [pairs][gate | up]. Split (gate and up of different
    /// types): GateUp = [pairs][gate] then [pairs][up].</summary>
    private (GpuBufferRange Gate, GpuBufferRange Up) GateUpRanges(int pairs)
    {
        ulong half = (ulong)pairs * (ulong)_b.Config.ExpertFeedForwardLength * 4;
        return (_layout.FusedGateUp ? _m.GateUp : _m.GateUp.Slice(0, half), _m.GateUp.Slice(half, half));
    }

    /// <summary>Records the grouped GEMMs of a pass's tile <paramref name="runs"/> (their columns and stages are set
    /// here, per weight type): gate and up, SwiGLU of the pass's pairs, down. On the int8 path the batch's input is
    /// quantized once for all its passes, and the SwiGLU writes the down projection's int8 input itself.</summary>
    private void RecordGemms(ExpertPages pages, Span<ExpertTileRun> runs)
    {
        ModelConfig c = _b.Config;
        GpuKernels kr = _b.Kernels;
        int n = _plan.Tokens, k = c.ExpertUsedCount, nEmbd = c.EmbeddingLength, nff = c.ExpertFeedForwardLength;
        int pairs = n * k;
        GgmlType gate = _layout.GateType, up = _layout.UpType, down = _layout.DownType;
        bool fused = _layout.FusedGateUp;
        (GpuBufferRange gateOut, GpuBufferRange upOut) = GateUpRanges(pairs);
        GpuBufferRange tiles = _m.Table.Slice(_m.TilesOffset, _m.Table.Size - _m.TilesOffset);
        ulong order = _m.OrderOffset - _m.TilesOffset;
        ExpertTilePath path = kr.Paths.ExpertTiles;
        ReadOnlySpan<ExpertTileRun> Shaped(Span<ExpertTileRun> r, GgmlType type)
        {
            foreach (ref ExpertTileRun run in r)
            {
                (int bn, int nb) = ExpertTiles.Shape(path, type, run.Bm);
                run = run with { Bn = bn, Nb = nb };
            }
            return r;
        }

        // The input's copy sits at the start of the quantization scratch, the activations' behind it.
        GpuKernels.QuantizedRows? input = null, act = null;
        if (kr.Int8Experts(gate, nEmbd) && (fused || kr.Int8Experts(up, nEmbd) &&
                GpuKernels.ActivationBlock(up) == GpuKernels.ActivationBlock(gate)))
        {
            input = kr.QuantizedPlace(n, nEmbd, gate, 0);
        }
        // An adapter on the down projection reads the fp32 activations.
        if (kr.Int8Experts(down, nff) && GpuKernels.SwigluTilesCover(nff, down) && _lora is not { Down.Length: > 0 })
        {
            act = kr.QuantizedPlace(pairs, nff, down, input?.Xq.Length ?? 0);
        }
        if (act is null)
        {
            input = null; // the down GEMM quantizes the activations itself, over the input's copy
        }
        if (input is { } q && !_inputQuantized)
        {
            kr.Quantize(_input, n, nEmbd, q);
            _inputQuantized = true;
        }
        kr.GemmExpert(gate, pages, 0, nEmbd, fused ? 2 * nff : nff, _input, n, k, tiles, order, _plan.PlannedPairs,
            Shaped(runs, gate), pairs, gateOut, input);
        if (!fused)
        {
            kr.GemmExpert(up, pages, _layout.UpOffset, nEmbd, nff, _input, n, k, tiles, order, _plan.PlannedPairs,
                Shaped(runs, up), pairs, upOut, input);
        }
        if (act is not null || GpuKernels.SwigluTilesCover(nff, null))
        {
            kr.MoeSwigluTiles(_m.GateUp, _m.Act, act, pairs, nff, tiles, order, runs, split: !fused, lora: LoraTerms);
        }
        else
        {
            kr.MoeSwiglu(_m.GateUp, _m.Act, pairs, nff, split: !fused, lora: LoraTerms);
        }
        kr.GemmExpert(down, pages, _layout.DownOffset, nff, nEmbd, _m.Act, pairs, 1, tiles, order, _plan.PlannedPairs,
            Shaped(runs, down), pairs, _m.Down, act);
    }

    public void Dispose()
    {
        _resident?.Dispose();
    }
}
