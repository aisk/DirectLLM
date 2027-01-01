using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Gpu;

/// <summary>State shared by the GPU blocks of one model: the device, the kernels,
/// the weight arena, the RoPE table, activation scratch sized for the largest
/// batch, and the hidden-state transfers. The device copy of the hidden state
/// (<see cref="Hidden"/>) stays authoritative across consecutive GPU blocks;
/// it is downloaded only when a CPU block or the host asks for it
/// (<see cref="IHiddenStateDevice"/>).
///
/// Submission policy: blocks only record; <see cref="EndLayer"/> submits after
/// every layer for batches (prefill: one layer is a few to ~30 ms on an 8B
/// model) and every <see cref="DecodeLayersPerSubmit"/> layers for small
/// batches, so no single submission runs long (TDR, desktop smoothness) and
/// the CPU waits only for logits or at a GPU->CPU boundary.</summary>
internal sealed unsafe class GpuBackend : IHiddenStateDevice, ISuperBatchDevice, IForwardParticipant, IDisposable
{
    private readonly IDisposable? _hog;
    private readonly Action<IReadOnlyList<GpuTiming>>? _timingsHandler;
    private readonly bool _ownsDevice;
    private readonly GpuBuffer[] _staging = new GpuBuffer[2];
    private int _stagingIndex;
    private readonly GpuBuffer _download;
    private int _ropeSlots;
    private readonly ScratchSlot? _rope;
    private int _layersSinceSubmit;

    public GpuDevice Device { get; }
    public GpuKernels Kernels { get; }
    public ModelConfig Config { get; }
    public GpuArena Weights { get; }

    /// <summary>The LoRA adapters' pairs in VRAM (null: no adapters): the weights of GPU layers pick theirs up on
    /// upload (<see cref="GpuWeight.Lora"/>). The backend owns it.</summary>
    public GpuLoraSet? Lora { get; set; }
    public int MaxBatch { get; }

    /// <summary>(token, head, chunk) slots of the attention partial buffer.</summary>
    public int AttentionSlots { get; }

    public string Name => "gpu";

    string IHiddenStateDevice.Device => Name;

    /// <summary>The activation scratch, allocated from the union of the declarations of the parts the model is built
    /// from (<see cref="ScratchBuffer"/>), so the plan's scratch figure and the allocation come from the same list.
    /// The buffers below are the ones every family's parts share; the others are looked up by name by the parts
    /// that declare them.</summary>
    public GpuScratchPool Scratch { get; }

    // Activations [MaxBatch x dim], fp32.
    /// <summary>The hidden state the blocks read and update: the device copy of the <see cref="HiddenState"/> the
    /// last <see cref="EnsureOnGpu"/> was given (the trunk's, or one of a super-batch's other sub-batches,
    /// <see cref="HiddenState.Slot"/>), or another one while a <see cref="UseHidden"/> scope is open (the MTP
    /// layer's).</summary>
    public GpuBuffer Hidden => _hidden;
    public GpuBuffer Norm { get; }

    private readonly GpuBuffer _trunkHidden;
    private GpuBuffer _hidden;

    // The device copies of slots 1 and up (a super-batch's other sub-batches, ReserveHiddenSlots); slot 0 is the
    // trunk's scratch buffer.
    private GpuBuffer[] _slotHidden = [];

    // The hidden state before the open UseHidden scope, or null when none is open.
    private GpuBuffer? _scopeSaved;

    /// <summary>Makes <paramref name="hidden"/> the hidden state the blocks run on until the returned scope is
    /// disposed, leaving the trunk's untouched (the MTP draft layer runs between the trunk's last layer and its head).
    /// A pending hyper-connection combine of the trunk is applied first; the caller applies its own
    /// (<see cref="FlushPendingResidual"/>) before the scope ends, which drops one left behind by a failure. The other
    /// scratch is shared, so nothing else may be live across the switch. Inside the scope <see cref="EnsureOnGpu"/>
    /// selects no slot.</summary>
    public HiddenScope UseHidden(GpuBuffer hidden)
    {
        if (_scopeSaved is not null)
        {
            throw new InvalidOperationException("a hidden-state switch is open already");
        }
        FlushPendingResidual();
        _scopeSaved = _hidden;
        _hidden = hidden;
        return new HiddenScope(this);
    }

    /// <summary>Restores the hidden state from before <see cref="UseHidden"/>.</summary>
    public readonly struct HiddenScope(GpuBackend backend) : IDisposable
    {
        public void Dispose()
        {
            backend.PendingResidual = null;
            backend._hidden = backend._scopeSaved ?? backend._trunkHidden;
            backend._scopeSaved = null;
        }
    }

    /// <summary>The device copy of slot <paramref name="slot"/> (<see cref="HiddenState.Slot"/>).</summary>
    private GpuBuffer SlotBuffer(int slot)
    {
        if (slot == 0)
        {
            return _trunkHidden;
        }
        if ((uint)(slot - 1) >= (uint)_slotHidden.Length)
        {
            throw new InvalidOperationException(
                $"hidden-state slot {slot} of {_slotHidden.Length + 1} (ReserveHiddenSlots makes room for more)");
        }
        return _slotHidden[slot - 1];
    }

    /// <summary>Bytes of one slot: a batch of the widest hidden state.</summary>
    private ulong SlotBytes => (ulong)MaxBatch * (ulong)Config.HiddenWidth * 4;

    public ulong HiddenSlotBytes(int slots) => (ulong)Math.Max(0, slots - 1 - _slotHidden.Length) * SlotBytes;

    /// <summary>Allocates the device copies of slots up to <paramref name="slots"/> - 1 (a super-batch of that many
    /// sub-batches), once: they stay for later super-batches. On failure none of this call's buffers is kept.</summary>
    public void ReserveHiddenSlots(int slots)
    {
        int extra = slots - 1;
        if (extra <= _slotHidden.Length)
        {
            return;
        }
        var grown = new GpuBuffer[extra];
        _slotHidden.CopyTo(grown, 0);
        int i = _slotHidden.Length;
        try
        {
            for (; i < extra; i++)
            {
                grown[i] = Device.CreateBuffer(SlotBytes, GpuBufferKind.Device, $"hidden-{i + 1}");
            }
        }
        catch
        {
            for (int j = _slotHidden.Length; j < i; j++)
            {
                grown[j].Dispose();
            }
            throw;
        }
        _slotHidden = grown;
    }

    /// <summary>Runs <paramref name="work"/>, which may record on other sub-batches' hidden states (route-ahead,
    /// <see cref="BlockContext.Ahead"/>), then makes <see cref="Hidden"/> the current copy again. A pending update is
    /// applied before (the work's blocks reuse the scratch it reads) and after (the work's belongs to its own
    /// slot).</summary>
    public void RunAside(Action work)
    {
        FlushPendingResidual();
        GpuBuffer saved = _hidden;
        try
        {
            work();
            FlushPendingResidual();
        }
        finally
        {
            PendingResidual = null;
            _hidden = saved;
        }
    }

    /// <summary>Makes <see cref="Hidden"/> the device copy of <paramref name="hidden"/>'s slot (outside a
    /// <see cref="UseHidden"/> scope). A pending residual update belongs to the copy it was left in, so it is applied
    /// before the switch.</summary>
    private void SelectSlot(HiddenState hidden)
    {
        if (_scopeSaved is not null)
        {
            return;
        }
        GpuBuffer target = SlotBuffer(hidden.Slot);
        if (!ReferenceEquals(_hidden, target))
        {
            FlushPendingResidual();
            _hidden = target;
        }
    }

    /// <summary>Attention partial results; also the grouped GEMM's split-K scratch.</summary>
    public GpuBuffer Partials { get; }

    public GpuBuffer Q => _q ?? throw Undeclared(ScratchNames.Q);
    public GpuBuffer K => _k ?? throw Undeclared(ScratchNames.K);
    public GpuBuffer V => _v ?? throw Undeclared(ScratchNames.V);
    public GpuBuffer Att => _att ?? throw Undeclared(ScratchNames.Att);
    public GpuBuffer Gate => _gate ?? throw Undeclared(ScratchNames.Gate);
    public GpuBuffer Up => _up ?? throw Undeclared(ScratchNames.Up);

    private readonly GpuBuffer? _q, _k, _v, _att, _gate, _up;

    private static InvalidOperationException Undeclared(string name) =>
        new($"no part of this model declared the scratch buffer '{name}'");

    /// <summary>Layers recorded per submission when a batch has fewer than <see cref="LayerSubmitMinTokens"/>
    /// tokens.</summary>
    public int DecodeLayersPerSubmit { get; init; } = AdapterDefaults.Fallback.LayersPerSubmit;

    /// <summary>Batches of at least this many tokens submit after every layer (prefill: one layer is a few to ~30 ms
    /// on an 8B model); smaller ones every <see cref="DecodeLayersPerSubmit"/> layers.</summary>
    public const int LayerSubmitMinTokens = 16;

    /// <summary>Fewest (token, head, chunk) slots of the attention partial buffer.</summary>
    public const int MinAttentionSlots = 65536;

    /// <summary>The attention switches this engine's CPU backend shares (<see cref="CpuBackend.Attention"/>).</summary>
    public AttentionTuning Attention { get; init; } = AttentionTuning.Default;

    /// <param name="scratch">The scratch the model's parts declare (the architecture's <c>GpuScratch</c>); the
    /// backend adds its own (<see cref="CoreScratch"/>).</param>
    /// <param name="paths">The load's kernel paths (<see cref="GpuKernels.Paths"/>; they also say where the weights go,
    /// <see cref="WeightKind"/>); null: <see cref="KernelPaths.Defaults"/> for the device.</param>
    /// <param name="gpuExperts">Whether routed experts run on the GPU in prefill
    /// (<see cref="Runtime.PlacementPlan.ExpertsOnGpu"/>): <see cref="CoreScratch"/> then holds their activations.</param>
    public GpuBackend(GpuDevice device, ModelConfig config, int maxBatch, IEnumerable<ScratchBuffer> scratch,
        IDisposable? hog = null, bool ownsDevice = true, KernelPaths? paths = null, bool gpuExperts = true)
    {
        Device = device;
        Config = config;
        MaxBatch = Math.Max(1, maxBatch);
        _hog = hog;
        _ownsDevice = ownsDevice;
        Kernels = new GpuKernels(device, (paths ?? KernelPaths.Defaults(device.Caps)).WithKv(config.Kv));
        Kernels.Submitter = Submit;
        // Read once, here: CpuProfiler.Enabled must be set before the load.
        if (CpuProfiler.Enabled)
        {
            _timingsHandler = timings =>
            {
                foreach (GpuTiming t in timings)
                {
                    CpuProfiler.Add("gpu." + t.Name, t.Milliseconds);
                }
            };
            device.TimingsCompleted += _timingsHandler;
        }
        WeightKind = Kernels.Paths.WeightKind;
        Weights = new GpuArena(device, "weights", kind: WeightKind);
        try
        {
            Scratch = new GpuScratchPool(device, CoreScratch(config, gpuExperts).Concat(scratch), MaxBatch);
            _trunkHidden = _hidden = Scratch[ScratchNames.Hidden];
            Norm = Scratch[ScratchNames.Norm];
            GpuBuffer? Find(string name) => Scratch.Contains(name) ? Scratch[name] : null;
            _q = Find(ScratchNames.Q);
            _k = Find(ScratchNames.K);
            _v = Find(ScratchNames.V);
            _att = Find(ScratchNames.Att);
            _gate = Find(ScratchNames.Gate);
            _up = Find(ScratchNames.Up);
            Partials = Scratch[ScratchNames.Partials];
            AttentionSlots = AttentionSlotsFor(MaxBatch, config);
            Kernels.GemmScratch = Partials;
            Kernels.QuantScratch = Scratch[ScratchNames.GemmQ8];
            Kernels.KvPackScratch = Find(ScratchNames.KvPack) is { } pack ? pack : default(GpuBufferRange?);
            _rope = Scratch.Contains(ScratchNames.Rope) ? Scratch.Slot(ScratchNames.Rope) : null;
            ulong b = (ulong)MaxBatch * 4;
            int width = config.HiddenWidth;
            for (int i = 0; i < _staging.Length; i++)
            {
                _staging[i] = device.CreateBuffer(b * (ulong)width, GpuBufferKind.HostVisible, $"hidden-in-{i}");
            }
            _download = device.CreateBuffer(b * (ulong)width, GpuBufferKind.Readback, "hidden-out");
            if (device.QueueProfiler is { } queue)
            {
                queue.ProbeBeginStamps();
                CpuProfiler.Attach(queue);
            }
        }
        catch
        {
            DisposeBuffers();
            throw;
        }
    }

    /// <summary>The scratch of the backend itself: the hidden state (<see cref="ModelConfig.HiddenWidth"/> per token),
    /// the normalized input every wrapper hands its body, and the attention partials / GEMM split-K scratch.
    /// <paramref name="gpuExperts"/>: see <see cref="GemmInputWidth"/>.</summary>
    public static IEnumerable<ScratchBuffer> CoreScratch(ModelConfig c, bool gpuExperts = true) =>
    [
        ScratchBuffer.PerToken(ScratchNames.Hidden, c.HiddenWidth),
        ScratchBuffer.PerToken(ScratchNames.Norm, c.EmbeddingLength),
        ScratchBuffer.OfBatch(ScratchNames.Partials,
            b => GpuKernels.AttentionPartialBytes(AttentionSlotsFor(b, c), c.HeadDim)),
        ScratchBuffer.OfBatch(ScratchNames.GemmQ8,
            b => GpuKernels.QuantizedActivationBytes(b, GemmInputWidth(c, gpuExperts))),
    ];

    /// <summary>Widest GEMM input per token of the model's GPU parts (the int8 GEMMs' quantized activations): the
    /// hidden state, the FFN, attention and DeltaNet outputs, the MTP layer's concatenated input and, with
    /// <paramref name="gpuExperts"/> (experts=on CPU without prefill slots or a GPU MTP layer runs no expert GEMM), the
    /// routed experts' quantized input beside the activations of all top-k pairs of a token (GpuMoeBody). A GEMM over a
    /// wider input runs the fp32 GEMM.</summary>
    public static int GemmInputWidth(ModelConfig c, bool gpuExperts = true) => new[]
    {
        c.HiddenWidth, 2 * c.EmbeddingLength, c.FeedForwardLength, c.QDim, c.SharedExpertFeedForwardLength,
        c.Linear?.ValueDim ?? 0, c.Qwen4?.PleEmbedDim ?? 0,
        gpuExperts && c.ExpertUsedCount > 0 ? c.EmbeddingLength + c.ExpertUsedCount * c.ExpertFeedForwardLength : 0,
    }.Max();

    /// <summary>(token, head, chunk) slots of the attention partial buffer for a batch of <paramref name="maxBatch"/>.</summary>
    public static int AttentionSlotsFor(int maxBatch, ModelConfig c) =>
        Math.Max(MinAttentionSlots, Math.Max(1, maxBatch) * c.HeadCount);

    // ------------------------------------------------------------------ weights

    /// <summary>The kind of the weight buffers (the arena and resident experts), the <c>weight-buffers</c> selector's
    /// choice: device memory filled through staging copies (<see cref="GpuBufferKind.Device"/>), or on a UMA adapter
    /// CPU-visible system memory filled in place (<see cref="WeightBuffers.DirectKind"/>), which the kernels read
    /// directly.</summary>
    public GpuBufferKind WeightKind { get; }

    /// <summary>Whether the weights are filled in place (<see cref="WeightKind"/> is CPU-visible).</summary>
    public bool DirectWeights => WeightBuffers.CpuVisible(WeightKind);

    /// <summary>Q4_0 matrices are stored planar for DirectML (<see cref="GpuWeight.Planar"/>) instead of widened to
    /// Q8_0: when the <c>dml-gemm-q4</c> kernel path chose DirectML and the device runs it
    /// (<see cref="KernelPaths.Q4Planar"/>); the plan sizes the weights the same way
    /// (<see cref="GpuWeight.UploadBytes(Gguf.GgufTensor, bool, bool)"/>).</summary>
    public bool Q4Planar => Kernels.Paths.Q4Planar;

    /// <summary>With <see cref="Q4Planar"/>, also the output projections (<see cref="GpuWeight.PlanarEligible"/>;
    /// <see cref="KernelPaths.DmlGemmOutputs"/>).</summary>
    public bool Q4PlanarOutputs => Kernels.Paths.DmlGemmOutputs;

    /// <summary>A weight buffer of <see cref="WeightKind"/> (resident experts).</summary>
    public GpuBuffer CreateWeightBuffer(ulong size, string name) => Device.CreateWeightBuffer(size, WeightKind, name);

    /// <summary>The model file read unbuffered (bypassing the OS page cache) into direct weight buffers while the
    /// load uploads them; null: they are copied from the memory map. Set by the load when the weights are direct,
    /// closed once they are uploaded (<see cref="CloseWeightReader"/>); the backend owns it.</summary>
    public Storage.ExpertFileReader? WeightReader { get; set; }

    /// <summary>Tensors smaller than this are copied from the memory map even with a <see cref="WeightReader"/>: a
    /// read of a few KiB costs a disk round trip for nothing.</summary>
    public const long MinReaderBytes = 1 << 20;

    /// <summary>Disposes the <see cref="WeightReader"/>: later uploads (a layer rebuilt at run time) copy from the
    /// memory map.</summary>
    public void CloseWeightReader()
    {
        WeightReader?.Dispose();
        WeightReader = null;
    }

    /// <summary>Set while the prefill stream builds a layer's blocks: their weights then come from it instead of the weight
    /// arena.</summary>
    public StreamedWeights? Streamed { get; set; }

    /// <summary>Upload a tensor (GGUF bytes, unchanged) into the weight arena.</summary>
    public GpuBufferRange UploadTensor(GgufFile file, GgufTensor tensor)
    {
        GpuBufferRange range = Weights.Allocate((ulong)tensor.ByteSize, tensor.Name);
        UploadFileBytes(range, file, tensor);
        return range;
    }

    /// <summary>Copies <paramref name="tensor"/>'s bytes into the start of <paramref name="destination"/>: from the
    /// file into a direct weight buffer when there is a <see cref="WeightReader"/> (unbuffered reads through the
    /// reader's aligned 8 MiB bounce buffers, so the page cache keeps no copy; no staging buffer, no GPU copy), else from the memory map (in place for a direct buffer, through staging for device memory).</summary>
    public void UploadFileBytes(GpuBufferRange destination, GgufFile file, GgufTensor tensor)
    {
        ulong bytes = (ulong)tensor.ByteSize;
        if (WeightReader is { } reader && tensor.ByteSize >= MinReaderBytes &&
            WeightBuffers.CpuVisible(destination.Buffer.Kind) && destination.Buffer.OrderedWrites)
        {
            if (bytes > destination.Length)
            {
                throw new ArgumentOutOfRangeException(nameof(tensor), $"{tensor.Name}: {bytes} bytes do not fit {destination}");
            }
            Device.UploadCancellation.ThrowIfCancellationRequested();
            Device.WaitForWrite(destination.Buffer, "weight read");
            reader.ReadInBatches([new Storage.FileExtent(tensor.FileOffset, tensor.ByteSize,
                (nint)(destination.Buffer.MappedPointer + destination.Offset), tensor.Shard)],
                Device.UploadCancellation, $"weight {tensor.Name}");
            return;
        }
        Device.Upload(destination, file.TensorData(tensor), bytes);
    }

    /// <summary>Upload a tensor of any CPU-supported type dequantized to F32 (the n-gram conv taps).</summary>
    public GpuBufferRange UploadAsF32(GgufFile file, GgufTensor tensor)
    {
        long count = tensor.ElementCount;
        var data = new float[count];
        int row = checked((int)tensor.Ne(0));
        long rows = count / row;
        long rowBytes = tensor.ByteSize / rows;
        byte* src = file.TensorData(tensor);
        GpuBufferRange range = Weights.Allocate((ulong)count * 4, tensor.Name);
        fixed (float* dst = data)
        {
            for (long r = 0; r < rows; r++)
            {
                Quant.Dequant.Row(tensor.Type, src + r * rowBytes, dst + r * row, row);
            }
            Device.Upload(range, (byte*)dst, (ulong)count * 4);
        }
        return range;
    }

    /// <summary>Upload several float vectors as F32 back to back into one arena range (F16 / BF16 ones widened:
    /// <see cref="GgufFile.F32Data"/>).</summary>
    public GpuBufferRange UploadVectors(GgufFile file, string name, int length, params string[] tensors)
    {
        GpuBufferRange range = (Streamed?.Vectors ?? Weights).Allocate((ulong)(length * tensors.Length * 4), name);
        for (int i = 0; i < tensors.Length; i++)
        {
            GgufTensor t = file.GetTensor(tensors[i]);
            if (!GgufFile.IsFloatType(t.Type) || t.ElementCount != length)
            {
                throw new InvalidDataException($"{t.Name}: expected F32[{length}], got {t}");
            }
            Device.Upload(range.Slice((ulong)(i * length * 4), (ulong)length * 4), (byte*)file.F32Data(t),
                (ulong)length * 4);
        }
        return range;
    }

    /// <summary>The [slot][rope_dims] RoPE cos/sin table (the <see cref="ScratchNames.Rope"/> scratch the attention
    /// parts declare), computed on the CPU with <see cref="CpuOps.RopeCache"/> (bit-identical to the CPU path) and
    /// grown on demand.</summary>
    public GpuBufferRange RopeTable(int slots)
    {
        if (slots <= _ropeSlots)
        {
            return _rope!.Buffer!;
        }
        GpuBuffer rope = Scratch.Grow(ScratchNames.Rope, slots, out _);
        int dims = Config.RopeDims;
        var table = new float[(long)slots * dims];
        fixed (float* t = table)
        {
            for (int p = 0; p < slots; p++)
            {
                CpuOps.RopeCache(p, dims, Config.RopeFreqBase, t + (long)p * dims, Config.RopeFreqFactors);
            }
        }
        Device.Upload(rope, table.AsSpan());
        _ropeSlots = slots;
        return rope;
    }

    private GpuBuffer? _mrope;
    private int _mropeSlots;
    private readonly List<GpuBuffer> _mropeOld = [];
    private (KvCache? Kv, int Pos0, int[] Positions) _mropeKey = (null, -1, []);

    /// <summary>The RoPE table of a batch, indexed by slot like <see cref="RopeTable(int)"/> (the kernels read row
    /// pos0 + t). With M-RoPE positions (<see cref="BlockContext.Positions"/>, the cache holds an image) it is a
    /// host-visible table whose rows [pos0, pos0 + n) get the batch's angles, and the rows back to pos0 rounded down
    /// to the family's alignment (<see cref="IModelArchitecture.MRopeAlignment"/>: Qwen4's QSA pool pos0 falls in, as
    /// a pool sits at its first member's position) those of the cached slots. Earlier rows are not read by this batch;
    /// later batches rewrite theirs, and the GPU is idle between forward passes (the logits are read back), so a
    /// session never sees another's rows.</summary>
    public GpuBufferRange RopeTable(in BlockContext ctx, int n, int capacity)
    {
        ReadOnlySpan<int> positions = ctx.Positions.Span;
        if (positions.IsEmpty)
        {
            return RopeTable(capacity);
        }
        int dims = Config.RopeDims;
        int[] sections = Config.RopeSections
            ?? throw new NotSupportedException($"{Config.Architecture} has no M-RoPE sections for image positions");
        if (_mrope is null || _mropeSlots < capacity)
        {
            if (_mrope is not null)
            {
                _mropeOld.Add(_mrope); // recorded work may still read it; freed with the backend
            }
            _mrope = Device.CreateBuffer((ulong)capacity * (ulong)dims * 4, GpuBufferKind.HostVisible, "rope-mrope");
            _mropeSlots = capacity;
            _mropeKey = (null, -1, []);
        }
        int pos0 = ctx.Pos0;
        if (_mropeKey.Kv != ctx.Kv || _mropeKey.Pos0 != pos0 || !positions.Slice(0, n * 3).SequenceEqual(_mropeKey.Positions))
        {
            int ratio = ModelArchitectures.Of(Config).MRopeAlignment(Config);
            int start = ratio > 0 ? pos0 - pos0 % ratio : pos0;
            var rows = new float[(long)(pos0 + n - start) * dims];
            fixed (float* r = rows)
            {
                for (int s = start; s < pos0 + n; s++)
                {
                    (int t, int h, int w) = s >= pos0
                        ? (positions[(s - pos0) * 3], positions[(s - pos0) * 3 + 1], positions[(s - pos0) * 3 + 2])
                        : ctx.Kv.RopePosition(s);
                    CpuOps.MRopeCache(t, h, w, dims, Config.RopeFreqBase, sections, r + (long)(s - start) * dims);
                }
            }
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(rows.AsSpan())
                .CopyTo(_mrope.AsSpan((ulong)start * (ulong)dims * 4, rows.Length * 4));
            _mropeKey = (ctx.Kv, pos0, positions.Slice(0, n * 3).ToArray());
        }
        return _mrope;
    }

    // ------------------------------------------------------------ hidden state

    /// <summary>Make <see cref="Hidden"/> hold the current hidden state: upload
    /// the host copy unless this backend already owns it.</summary>
    public void EnsureOnGpu(HiddenState hidden)
    {
        if (hidden.NTokens > MaxBatch)
        {
            throw new InvalidOperationException($"batch of {hidden.NTokens} tokens exceeds the GPU batch {MaxBatch}");
        }
        SelectSlot(hidden);
        if (ReferenceEquals(hidden.DeviceOwner, this))
        {
            return;
        }
        hidden.SyncToHost(); // another device's copy, if any
        PendingResidual = null; // the upload replaces the residual it belonged to
        ulong bytes = (ulong)hidden.NTokens * (ulong)hidden.NEmbd * 4;
        GpuBuffer staging = _staging[_stagingIndex];
        _stagingIndex = (_stagingIndex + 1) % _staging.Length;
        if (staging.Epoch == Device.OpenEpoch)
        {
            Submit("hidden upload");
        }
        if (!Device.IsComplete(staging.LastUseFence))
        {
            Device.Wait(staging.LastUseFence);
        }
        fixed (float* src = hidden.RawData)
        {
            Buffer.MemoryCopy(src, staging.MappedPointer, (long)staging.Size, (long)bytes);
        }
        Device.Copy(Hidden.Slice(0, bytes), staging.Slice(0, bytes));
        hidden.MarkOnDevice(this);
    }

    /// <summary>Whether Qwen4's mixers run their fused kernels in decode-sized batches
    /// (<see cref="GpuHcMixer.CanFuse"/>); off runs the unfused dispatches (tests, A/B).</summary>
    public bool FuseHyperConnections { get; set; } = true;

    /// <summary>An update of the residual a block deferred so that the next block can fuse it into its own work
    /// (Qwen4: the attention block's hyper-connection combine, which the FFN mixer of the same layer applies on its
    /// way, <see cref="HcPendingCombine"/>). Until then <see cref="Hidden"/> lacks it: anything else that reads the
    /// residual applies it first (<see cref="FlushPendingResidual"/>; <see cref="Download"/> does).</summary>
    public IPendingResidual? PendingResidual { get; set; }

    /// <summary>Records the pending residual update (<see cref="PendingResidual"/>) on its own, if there is
    /// one.</summary>
    public void FlushPendingResidual()
    {
        if (PendingResidual is { } p)
        {
            PendingResidual = null;
            p.Apply(this);
        }
    }

    /// <summary>Download the device copy (records a copy, submits, waits).</summary>
    public void Download(HiddenState hidden, Span<float> destination)
    {
        GpuBuffer source = _scopeSaved is not null ? _hidden : SlotBuffer(hidden.Slot);
        if (ReferenceEquals(source, _hidden))
        {
            FlushPendingResidual(); // a pending update belongs to the current copy only
        }
        ulong bytes = (ulong)destination.Length * 4;
        Device.Copy(_download.Slice(0, bytes), source.Slice(0, bytes));
        long t0 = CpuProfiler.Start();
        Device.Wait(Device.Submit("hidden download"));
        CpuProfiler.Stop("gpu.wait-hidden", t0);
        _layersSinceSubmit = 0;
        new ReadOnlySpan<float>(_download.MappedPointer, destination.Length).CopyTo(destination);
    }

    /// <summary>Called after each GPU layer: submits per the policy in the class summary.</summary>
    public void EndLayer(int nTokens)
    {
        if (++_layersSinceSubmit >= (nTokens >= LayerSubmitMinTokens ? 1 : DecodeLayersPerSubmit))
        {
            Device.Submit("layers");
            _layersSinceSubmit = 0;
        }
    }

    /// <summary><see cref="GpuDevice.WaitSpin"/>, for the per-layer syncs of the MoE expert cache.</summary>
    public void WaitSpin(ulong fence, int spinMicroseconds = 3000) => Device.WaitSpin(fence, spinMicroseconds);

    /// <summary>Raised after recorded work was discarded instead of submitted (any failed submission, or a failed
    /// forward whose work could not be submitted): state that assumed the work would run (e.g. expert cache slots
    /// whose uploads were recorded) must be reset. Forwards <see cref="GpuDevice.WorkDiscarded"/>.</summary>
    public event Action? PendingWorkDiscarded
    {
        add => Device.WorkDiscarded += value;
        remove => Device.WorkDiscarded -= value;
    }

    /// <summary>Raised by <see cref="CompleteBatch"/>: deferred checks of a batch (they may throw to fail the
    /// forward).</summary>
    public event Action? BatchCompleting;

    public void CompleteBatch() => BatchCompleting?.Invoke();

    /// <summary>Ends a forward pass that threw (or was cancelled) part-way: the recorded work is submitted so that
    /// copies other state depends on (expert uploads) still happen and the next forward starts with an empty list;
    /// if submitting fails it is discarded. Never throws: the original exception is what the caller sees.</summary>
    public void AbortForward()
    {
        _layersSinceSubmit = 0;
        PendingResidual = null;
        if (Device.IsLost || !Device.HasPendingWork)
        {
            return;
        }
        try
        {
            Device.Submit("aborted forward");
            return;
        }
        catch (DeviceRemovedException)
        {
            return;
        }
        catch (Exception)
        {
        }
        try
        {
            Device.DiscardPendingWork(); // raises PendingWorkDiscarded
        }
        catch (Exception)
        {
        }
    }

    private long _kvHeld;

    /// <summary>Positions behind the window that a sliding-window layer keeps (<see cref="KvWindow"/>).</summary>
    public int WindowReserve { get; init; } = KvWindow.DefaultReserve;

    /// <summary>When the expert cache lends the KV its VRAM: the VRAM the growable KV layers and the cache share (the
    /// plan's KV at the start, its spare and the cache); 0 = no share, only the DXGI budget. A KV layer that would
    /// cross it first takes pages from the cache (<see cref="Model.KvCache.Reserve"/>), and the cache grows back only
    /// within it.</summary>
    public ulong KvShareBytes { get; set; }

    /// <summary>The bytes the other side of <see cref="KvShareBytes"/> (the expert cache) holds now.</summary>
    public Func<ulong>? KvShareOthers { get; set; }

    /// <summary>Bytes the sessions' caches hold, KV rows and recurrent states (<see cref="TakeKv"/> less
    /// <see cref="GiveKv"/>).</summary>
    public ulong KvHeldBytes => (ulong)Interlocked.Read(ref _kvHeld);

    /// <summary>Whether <paramref name="bytes"/> more fit in <see cref="KvShareBytes"/>.</summary>
    public bool KvShareFits(ulong bytes) =>
        KvShareBytes == 0 || KvHeldBytes + (KvShareOthers?.Invoke() ?? 0) + bytes <= KvShareBytes;

    /// <summary>VRAM that must be freed before <paramref name="bytes"/> more fit in <see cref="KvShareBytes"/> and the
    /// budget (0: they fit now).</summary>
    public ulong KvShortfall(ulong bytes)
    {
        ulong held = KvHeldBytes + (KvShareOthers?.Invoke() ?? 0) + bytes;
        ulong share = KvShareBytes > 0 && held > KvShareBytes ? held - KvShareBytes : 0;
        (ulong usage, ulong budget, _) = Device.VideoMemory();
        return Math.Max(share, budget > 0 && usage + bytes > budget ? usage + bytes - budget : 0);
    }

    /// <summary>The most VRAM a temporary KV beside a held conversation may take: a quarter of the expert cache that
    /// lends to the KV, and a quarter of what is free after <paramref name="owed"/>, which the plan keeps for the held
    /// conversation's growth.</summary>
    public ulong SideKvRoom(ulong owed)
    {
        ulong cache = KvShareOthers?.Invoke() ?? 0;
        (ulong usage, ulong budget, _) = Device.VideoMemory();
        ulong free = budget > usage ? budget - usage : 0;
        if (KvShareBytes > 0)
        {
            ulong held = KvHeldBytes + cache;
            free = Math.Min(free, KvShareBytes > held ? KvShareBytes - held : 0);
        }
        return cache / 4 + (free > owed ? free - owed : 0) / 4;
    }

    /// <summary>A cache layer allocates <paramref name="bytes"/>: checks <see cref="KvShareBytes"/> and the
    /// budget (<see cref="CheckKvBudget"/>), then counts them.</summary>
    public void TakeKv(ulong bytes)
    {
        if (!KvShareFits(bytes))
        {
            throw new OutOfVideoMemoryException(
                $"the KV cache needs {bytes >> 20} MiB more than the plan leaves it next to the expert cache " +
                $"({KvHeldBytes >> 20} MiB of KV, {(KvShareOthers?.Invoke() ?? 0) >> 20} MiB of cache, " +
                $"{KvShareBytes >> 20} MiB together)");
        }
        CheckKvBudget(bytes);
        Interlocked.Add(ref _kvHeld, (long)bytes);
    }

    /// <summary>A cache layer released <paramref name="bytes"/> it took.</summary>
    public void GiveKv(ulong bytes) => Interlocked.Add(ref _kvHeld, -(long)bytes);

    /// <summary>Throws <see cref="OutOfVideoMemoryException"/> when <paramref name="bytes"/> more (one layer of a
    /// new session's KV cache) would push video memory usage over the budget: the plan reserves KV for
    /// <c>Sessions</c> sessions, and Windows would silently move resources to system
    /// memory beyond the budget.</summary>
    public void CheckKvBudget(ulong bytes)
    {
        (ulong usage, ulong budget, _) = Device.VideoMemory();
        if (budget > 0 && usage + bytes > budget)
        {
            throw new OutOfVideoMemoryException(
                $"no video memory for another KV cache: {bytes >> 20} MiB more would exceed the budget " +
                $"({usage >> 20}/{budget >> 20} MiB used). Dispose unused sessions, or load the engine with a " +
                "smaller context, fewer GPU layers or more planned sessions (EngineOptions.Sessions)");
        }
    }

    /// <summary>Submit and wait (e.g. before reading results).</summary>
    public ulong Submit(string what)
    {
        _layersSinceSubmit = 0;
        return Device.Submit(what);
    }

    private void DisposeBuffers()
    {
        _mrope?.Dispose();
        foreach (GpuBuffer b in _mropeOld)
        {
            b.Dispose();
        }
        Scratch?.Dispose();
        foreach (GpuBuffer b in _slotHidden)
        {
            b.Dispose();
        }
        Kernels.DmlAttention?.Dispose();
        Kernels.DmlGemm?.Dispose();
        foreach (GpuBuffer? s in _staging)
        {
            s?.Dispose();
        }
        _download?.Dispose();
        CloseWeightReader();
        Weights.Dispose();
        Lora?.Dispose();
    }

    public void Dispose()
    {
        if (_timingsHandler is not null)
        {
            Device.TimingsCompleted -= _timingsHandler;
        }
        if (Device.QueueProfiler is { } queue)
        {
            CpuProfiler.Detach(queue);
        }
        if (!Device.IsLost)
        {
            try
            {
                Device.Flush();
            }
            catch (Exception)
            {
            }
        }
        DisposeBuffers();
        _hog?.Dispose();
        if (_ownsDevice)
        {
            Device.Dispose();
        }
    }
}
