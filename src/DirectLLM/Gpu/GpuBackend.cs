using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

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
public sealed unsafe class GpuBackend : IHiddenStateDevice, IForwardParticipant, IDisposable
{
    private readonly IDisposable? _hog;
    private readonly Action<IReadOnlyList<GpuTiming>>? _timingsHandler;
    private readonly bool _ownsDevice;
    private readonly GpuBuffer[] _staging = new GpuBuffer[2];
    private int _stagingIndex;
    private readonly GpuBuffer _download;
    private GpuBuffer? _rope;
    private int _ropeSlots;
    private int _layersSinceSubmit;

    public GpuDevice Device { get; }
    public GpuKernels Kernels { get; }
    public ModelConfig Config { get; }
    public GpuArena Weights { get; }
    public int MaxBatch { get; }

    /// <summary>(token, head, chunk) slots of the attention partial buffer.</summary>
    public int AttentionSlots { get; }

    public string Name => "gpu";

    string IHiddenStateDevice.Device => Name;

    // Activations [MaxBatch x dim], fp32.
    public GpuBuffer Hidden { get; }
    public GpuBuffer Norm { get; }
    public GpuBuffer Q { get; }
    public GpuBuffer K { get; }
    public GpuBuffer V { get; }
    public GpuBuffer Att { get; }
    public GpuBuffer Gate { get; }
    public GpuBuffer Up { get; }
    public GpuBuffer Partials { get; }

    /// <summary>Scratch of the Qwen3.5 (hybrid) blocks, null otherwise: <see cref="Qkvz"/> holds a Gated DeltaNet
    /// layer's q|k|v|z projection (or a gated attention layer's [q | gate] projection), <see cref="Conv"/> the conv
    /// output, <see cref="Ba"/> the beta/alpha projection, <see cref="Gb"/> the gates and <see cref="Core"/> the
    /// delta rule's output.</summary>
    public GpuBuffer? Qkvz { get; }
    public GpuBuffer? Conv { get; }
    public GpuBuffer? Ba { get; }
    public GpuBuffer? Gb { get; }
    public GpuBuffer? Core { get; }

    /// <summary>Scratch of the Qwen4 blocks, null otherwise (see <see cref="Qwen4Scratch"/>): the per-stream normalized
    /// residual <see cref="HcXn"/> and the mixer gate <see cref="HcGate"/> [hc x n_embd], the down / inject
    /// projection <see cref="HcDown"/>, the low-rank activation <see cref="HcLo"/>, and the block output
    /// <see cref="Y"/> [n_embd] that the combine adds into every stream. The QSA scratch grows with the context
    /// (<see cref="EnsureQsaScratch"/>).</summary>
    public GpuBuffer? HcXn { get; }
    public GpuBuffer? HcGate { get; }
    public GpuBuffer? HcDown { get; }
    public GpuBuffer? HcLo { get; }
    public GpuBuffer? Y { get; }

    /// <summary>QSA indexer scratch: queries [n x heads x dim], raw keys [n x dim], pool scores [n x pools],
    /// selections [n x <see cref="QsaSelStride"/>] and their counts [n].</summary>
    public GpuBuffer? IdxQ { get; private set; }
    public GpuBuffer? IdxK { get; private set; }
    public GpuBuffer? IdxScores { get; private set; }
    public GpuBuffer? IdxSel { get; private set; }
    public GpuBuffer? IdxCount { get; private set; }

    /// <summary>Floats per row of <see cref="IdxScores"/> (pools of the largest context seen).</summary>
    public int QsaScoreStride { get; private set; }

    /// <summary>Cells per row of <see cref="IdxSel"/>.</summary>
    public int QsaSelStride { get; private set; }

    /// <summary>Layers recorded per submission when a batch has fewer than 16 tokens.</summary>
    public static int DecodeLayersPerSubmit { get; set; } = EnvKnobs.GpuDecodeLayersPerSubmit;

    /// <summary>Round rotated queries to fp16 for batches under 64 tokens, like
    /// the CPU path (<see cref="CpuAttention.RoundQueryToF16"/>) and llama.cpp's
    /// CPU flash attention, so GPU and CPU layers produce the same numbers.</summary>
    public static bool RoundQueryLikeCpu => CpuAttention.RoundQueryToF16;

    public GpuBackend(GpuDevice device, ModelConfig config, int maxBatch, IDisposable? hog = null,
        bool ownsDevice = true)
    {
        Device = device;
        Config = config;
        MaxBatch = Math.Max(1, maxBatch);
        _hog = hog;
        _ownsDevice = ownsDevice;
        // DLLM_PROFILE_GPU=0 keeps the CPU sections of DLLM_PROFILE=1 but drops the per-kernel GPU regions (their
        // global barriers serialize the GPU and distort end-to-end timing).
        Kernels = new GpuKernels(device)
        {
            Profile = CpuProfiler.Enabled && EnvKnobs.ProfileGpu,
        };
        Kernels.Submitter = Submit;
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
        Weights = new GpuArena(device, "weights");
        try
        {
            int nEmbd = config.EmbeddingLength;
            int nFf = DenseFfnScratch(config);
            ulong b = (ulong)MaxBatch * 4;
            int width = config.HiddenWidth;
            Hidden = device.CreateBuffer(b * (ulong)width, GpuBufferKind.Device, "hidden");
            Norm = device.CreateBuffer(b * (ulong)nEmbd, GpuBufferKind.Device, "norm");
            Q = device.CreateBuffer(b * (ulong)config.QDim, GpuBufferKind.Device, "q");
            K = device.CreateBuffer(b * (ulong)config.KvDim, GpuBufferKind.Device, "k");
            V = device.CreateBuffer(b * (ulong)config.KvDim, GpuBufferKind.Device, "v");
            Att = device.CreateBuffer(b * (ulong)config.QDim, GpuBufferKind.Device, "att");
            Gate = device.CreateBuffer(b * (ulong)Math.Max(nFf, 4), GpuBufferKind.Device, "gate");
            Up = device.CreateBuffer(b * (ulong)Math.Max(nFf, 4), GpuBufferKind.Device, "up");
            AttentionSlots = Math.Max(65536, MaxBatch * config.HeadCount);
            Partials = device.CreateBuffer(GpuKernels.AttentionPartialBytes(AttentionSlots, config.HeadDim),
                GpuBufferKind.Device, "attn-partials");
            Kernels.GemmScratch = Partials;
            if (config.IsHybrid)
            {
                (int qkvz, int conv, int ba, int core) = HybridScratch(config);
                Qkvz = device.CreateBuffer(b * (ulong)qkvz, GpuBufferKind.Device, "qkvz");
                Conv = device.CreateBuffer(b * (ulong)conv, GpuBufferKind.Device, "gdn-conv");
                Ba = device.CreateBuffer(b * (ulong)ba, GpuBufferKind.Device, "gdn-ba");
                Gb = device.CreateBuffer(b * (ulong)ba, GpuBufferKind.Device, "gdn-gb");
                Core = device.CreateBuffer(b * (ulong)core, GpuBufferKind.Device, "gdn-core");
            }
            if (config.Qwen4 is { } q4)
            {
                (int xn, int down, int lo) = Qwen4Scratch(config);
                HcXn = device.CreateBuffer(b * (ulong)xn, GpuBufferKind.Device, "hc-xn");
                HcGate = device.CreateBuffer(b * (ulong)xn, GpuBufferKind.Device, "hc-gate");
                HcDown = device.CreateBuffer(b * (ulong)down, GpuBufferKind.Device, "hc-down");
                HcLo = device.CreateBuffer(b * (ulong)lo, GpuBufferKind.Device, "hc-lo");
                Y = device.CreateBuffer(b * (ulong)nEmbd, GpuBufferKind.Device, "hc-y");
                if (q4.IndexerHeads > 0)
                {
                    IdxQ = device.CreateBuffer(b * (ulong)(q4.IndexerHeads * q4.IndexerDim), GpuBufferKind.Device, "idx-q");
                    IdxK = device.CreateBuffer(b * (ulong)q4.IndexerDim, GpuBufferKind.Device, "idx-k");
                }
            }
            for (int i = 0; i < _staging.Length; i++)
            {
                _staging[i] = device.CreateBuffer(b * (ulong)width, GpuBufferKind.HostVisible, $"hidden-in-{i}");
            }
            _download = device.CreateBuffer(b * (ulong)width, GpuBufferKind.Readback, "hidden-out");
        }
        catch
        {
            DisposeBuffers();
            throw;
        }
    }

    /// <summary>Columns of the dense FFN gate/up scratch: the dense FFN or a MoE's shared expert (routed experts keep
    /// their own, see <see cref="GpuMoeShared"/>).</summary>
    private static int DenseFfnScratch(ModelConfig config) =>
        config.IsMoe ? Math.Max(4, config.SharedExpertFeedForwardLength) : config.FeedForwardLength;

    /// <summary>Scratch bytes this backend allocates besides weights and KV, for sessions of up to
    /// <paramref name="contextSize"/> tokens (the QSA scores grow with it).</summary>
    public static ulong ScratchBytes(ModelConfig config, int maxBatch, int contextSize = 0)
    {
        ulong b = (ulong)Math.Max(1, maxBatch) * 4;
        int nFf = DenseFfnScratch(config);
        int slots = Math.Max(65536, maxBatch * config.HeadCount);
        (int qkvz, int conv, int ba, int core) = config.IsHybrid ? HybridScratch(config) : default;
        ulong sum = b * (ulong)(config.HiddenWidth + config.EmbeddingLength + 2 * config.QDim + 2 * config.KvDim +
                                2 * nFf) +
                    GpuKernels.AttentionPartialBytes(slots, config.HeadDim) +
                    b * (ulong)(qkvz + conv + 2 * ba + core);
        if (config.Qwen4 is { } q4)
        {
            (int xn, int down, int lo) = Qwen4Scratch(config);
            sum += b * (ulong)(2 * xn + down + lo + config.EmbeddingLength);
            if (q4.IndexerHeads > 0)
            {
                sum += b * (ulong)((q4.IndexerHeads + 1) * q4.IndexerDim) + QsaScratchBytes(config, maxBatch, contextSize);
            }
            if (q4.HasPle)
            {
                sum += GpuPle.ScratchBytes(config, maxBatch);
            }
        }
        return sum;
    }

    /// <summary>Floats per token of the Qwen4 mixer scratch (see <see cref="HcXn"/>).</summary>
    private static (int Xn, int Down, int Lo) Qwen4Scratch(ModelConfig config)
    {
        Qwen4Config q = config.Qwen4!;
        return (config.HiddenWidth, q.HcLowRank + q.HcCount, q.HcLowRank);
    }

    /// <summary>Bytes of the QSA scores, selections and counts for a context of <paramref name="contextSize"/>.</summary>
    public static ulong QsaScratchBytes(ModelConfig config, int maxBatch, int contextSize)
    {
        Qwen4Config q = config.Qwen4!;
        if (q.CompressRatio == 0)
        {
            return 0;
        }
        ulong b = (ulong)Math.Max(1, maxBatch) * 4;
        int pools = Math.Max(1, contextSize / q.CompressRatio);
        return b * (ulong)(pools + GpuKernels.QsaSelectionStride(q.TopPools, q.CompressRatio) + 1);
    }

    /// <summary>Grows the QSA score / selection scratch for sessions of <paramref name="capacity"/> tokens.</summary>
    public void EnsureQsaScratch(int capacity)
    {
        Qwen4Config q = Config.Qwen4!;
        int pools = Math.Max(1, capacity / q.CompressRatio);
        if (IdxScores is not null && pools <= QsaScoreStride)
        {
            return;
        }
        ulong b = (ulong)MaxBatch * 4;
        IdxScores?.Dispose();
        IdxScores = Device.CreateBuffer(b * (ulong)pools, GpuBufferKind.Device, "idx-scores");
        QsaScoreStride = pools;
        if (IdxSel is null)
        {
            QsaSelStride = GpuKernels.QsaSelectionStride(q.TopPools, q.CompressRatio);
            IdxSel = Device.CreateBuffer(b * (ulong)QsaSelStride, GpuBufferKind.Device, "idx-sel");
            IdxCount = Device.CreateBuffer(b, GpuBufferKind.Device, "idx-count");
        }
    }

    /// <summary>Floats per token of the hybrid scratch buffers (see <see cref="Qkvz"/>).</summary>
    private static (int Qkvz, int Conv, int Ba, int Core) HybridScratch(ModelConfig config)
    {
        LinearAttentionConfig lc = config.Linear!;
        return (Math.Max(lc.ConvChannels + lc.ValueDim, 2 * config.QDim), lc.ConvChannels, 2 * lc.ValueHeads,
            lc.ValueDim);
    }

    // ------------------------------------------------------------------ weights

    /// <summary>Upload a tensor (GGUF bytes, unchanged) into the weight arena.</summary>
    public GpuBufferRange UploadTensor(GgufFile file, GgufTensor tensor)
    {
        GpuBufferRange range = Weights.Allocate((ulong)tensor.ByteSize, tensor.Name);
        Device.Upload(range, file.TensorData(tensor), (ulong)tensor.ByteSize);
        return range;
    }

    /// <summary>Upload a tensor of any CPU-supported type dequantized to F32 (BF16 matrices, F16 conv taps).</summary>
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

    /// <summary>Upload several F32 vectors back to back into one arena range.</summary>
    public GpuBufferRange UploadVectors(GgufFile file, string name, int length, params string[] tensors)
    {
        GpuBufferRange range = Weights.Allocate((ulong)(length * tensors.Length * 4), name);
        for (int i = 0; i < tensors.Length; i++)
        {
            GgufTensor t = file.GetTensor(tensors[i]);
            if (t.Type != GgmlType.F32 || t.ElementCount != length)
            {
                throw new InvalidDataException($"{t.Name}: expected F32[{length}], got {t}");
            }
            Device.Upload(range.Slice((ulong)(i * length * 4), (ulong)length * 4), file.TensorData(t),
                (ulong)length * 4);
        }
        return range;
    }

    /// <summary>The [slot][head_dim] RoPE cos/sin table, computed on the CPU with
    /// <see cref="CpuOps.RopeCache"/> (bit-identical to the CPU path) and grown on demand.</summary>
    public GpuBufferRange RopeTable(int slots)
    {
        if (_rope is null || slots > _ropeSlots)
        {
            int dims = Config.RopeDims;
            if (dims != Config.HeadDim && !Config.IsHybrid)
            {
                // qk_norm_rope rotates whole heads with a [slot][head_dim] table; only the gated attention of the
                // hybrid models (gated_qk_norm_rope.hlsl, a [slot][rope_dims] table) rotates part of a head.
                throw new NotSupportedException($"GPU RoPE needs rope dims == head_dim ({dims} vs {Config.HeadDim})");
            }
            var table = new float[(long)slots * dims];
            fixed (float* t = table)
            {
                for (int p = 0; p < slots; p++)
                {
                    CpuOps.RopeCache(p, dims, Config.RopeFreqBase, t + (long)p * dims);
                }
            }
            _rope?.Dispose();
            _rope = Device.CreateBuffer((ulong)table.Length * 4, GpuBufferKind.Device, "rope");
            Device.Upload(_rope, table.AsSpan());
            _ropeSlots = slots;
        }
        return _rope;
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
        if (ReferenceEquals(hidden.DeviceOwner, this))
        {
            return;
        }
        hidden.SyncToHost(); // another device's copy, if any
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

    /// <summary>Download the device copy (records a copy, submits, waits).</summary>
    public void Download(HiddenState hidden, Span<float> destination)
    {
        ulong bytes = (ulong)destination.Length * 4;
        Device.Copy(_download.Slice(0, bytes), Hidden.Slice(0, bytes));
        long t0 = CpuProfiler.Start();
        Device.Wait(Device.Submit("hidden download"));
        CpuProfiler.Stop("gpu.wait-hidden", t0);
        _layersSinceSubmit = 0;
        new ReadOnlySpan<float>(_download.MappedPointer, destination.Length).CopyTo(destination);
    }

    /// <summary>Called after each GPU layer: submits per the policy in the class summary.</summary>
    public void EndLayer(int nTokens)
    {
        if (++_layersSinceSubmit >= (nTokens >= 16 ? 1 : DecodeLayersPerSubmit))
        {
            Device.Submit("layers");
            _layersSinceSubmit = 0;
        }
    }

    /// <summary>Waits for <paramref name="fence"/>, polling the fence for up to <paramref name="spinMicroseconds"/>
    /// before blocking: a blocking wait wakes up tens to hundreds of microseconds late on Windows, which adds up
    /// over the per-layer syncs of the MoE expert cache.</summary>
    public void WaitSpin(ulong fence, int spinMicroseconds = 3000)
    {
        long end = System.Diagnostics.Stopwatch.GetTimestamp() +
                   spinMicroseconds * System.Diagnostics.Stopwatch.Frequency / 1_000_000;
        while (!Device.IsComplete(fence) && System.Diagnostics.Stopwatch.GetTimestamp() < end)
        {
            Thread.SpinWait(20);
        }
        Device.Wait(fence);
    }

    /// <summary>Raised after recorded work was discarded instead of submitted (any failed submission, or a failed
    /// forward whose work could not be submitted): state that assumed the work would run (e.g. expert cache slots
    /// whose uploads were recorded) must be reset. Forwards <see cref="GpuDevice.WorkDiscarded"/>.</summary>
    public event Action? PendingWorkDiscarded
    {
        add => Device.WorkDiscarded += value;
        remove => Device.WorkDiscarded -= value;
    }

    /// <summary>Raised by <see cref="CompleteChunk"/>: deferred checks of a chunk (they may throw to fail the
    /// forward).</summary>
    public event Action? ChunkCompleting;

    public void CompleteChunk() => ChunkCompleting?.Invoke();

    /// <summary>Ends a forward pass that threw (or was cancelled) part-way: the recorded work is submitted so that
    /// copies other state depends on (expert uploads) still happen and the next forward starts with an empty list;
    /// if submitting fails it is discarded. Never throws: the original exception is what the caller sees.</summary>
    public void AbortForward()
    {
        _layersSinceSubmit = 0;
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

    /// <summary>Throws <see cref="OutOfVideoMemoryException"/> when <paramref name="bytes"/> more (one layer of a
    /// new session's KV cache) would push video memory usage over the budget: the plan reserves KV for
    /// <see cref="GpuModel.Options.Sessions"/> sessions, and Windows would silently move resources to system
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
        Hidden?.Dispose();
        Norm?.Dispose();
        Q?.Dispose();
        K?.Dispose();
        V?.Dispose();
        Att?.Dispose();
        Gate?.Dispose();
        Up?.Dispose();
        Partials?.Dispose();
        Qkvz?.Dispose();
        Conv?.Dispose();
        Ba?.Dispose();
        Gb?.Dispose();
        Core?.Dispose();
        HcXn?.Dispose();
        HcGate?.Dispose();
        HcDown?.Dispose();
        HcLo?.Dispose();
        Y?.Dispose();
        IdxQ?.Dispose();
        IdxK?.Dispose();
        IdxScores?.Dispose();
        IdxSel?.Dispose();
        IdxCount?.Dispose();
        Kernels.DmlAttention?.Dispose();
        foreach (GpuBuffer? s in _staging)
        {
            s?.Dispose();
        }
        _download?.Dispose();
        _rope?.Dispose();
        Weights.Dispose();
    }

    public void Dispose()
    {
        if (_timingsHandler is not null)
        {
            Device.TimingsCompleted -= _timingsHandler;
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
