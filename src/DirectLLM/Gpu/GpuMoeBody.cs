using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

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
internal sealed unsafe partial class GpuMoeBody : IGpuBody
{
    private readonly GpuBackend _b;
    private readonly GpuMoeShared _m;
    private readonly GpuWeight _router;
    private IExpertWeightProvider _experts;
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
    private readonly ExpertTileRun[] _runs = new ExpertTileRun[ExpertTiles.MaxRuns];
    private ExpertPairs[] _passPairs = [];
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

    // Where the batch's routing was read back to (SubmitRoute).
    private MoeReadback _readback;

    // What a direct readback took, still on the device until the combine: read again through copies if it does not arrive.
    private MoeRouteSources _directSources;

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
        _readback = shared.Copied;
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

    public IExpertWeightProvider Experts
    {
        get => _experts;
        internal set => _experts = value; // tests: a source that fails
    }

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
            _passPairs = new ExpertPairs[nExp];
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

    /// <summary>Misses read from the arena at once while uploading (3 MB each for Qwen3-30B-A3B).</summary>
    internal const int UploadWindow = 32;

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

    public void Dispose()
    {
        _resident?.Dispose();
    }
}
