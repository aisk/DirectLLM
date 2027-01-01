using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;

namespace DirectLLM.Gpu;

/// <summary>The multi-token-prediction draft head on the GPU (<see cref="IMtpHead"/>; the math is
/// <see cref="CpuMtpHead"/>'s): the MTP layer's GPU blocks at layer n_layer (the family's wrappers and bodies; its
/// routed experts resident, <see cref="GpuMoeBody"/>), its input projection and head norm, and the trunk head's
/// matrix through <see cref="GpuDraftProjection"/>.
///
/// The trunk's features stay in VRAM: <see cref="StoreFeatures"/> copies the trunk's final hidden state (Qwen3.5: its
/// output_norm) into a feature store on the GPU while the forward pass runs, so nothing is read back. A step uploads
/// only its token embeddings (dequantized on the CPU from the mmap, one row per hc stream) and reads back only the
/// draft's logits.
///
/// The layer runs on its own hidden state (<see cref="GpuBackend.UseHidden"/>), so it can run between the trunk's
/// last layer and its head (a prompt batch's MTP rows). The input projection eh_proj · [e; h_s] is split into its
/// two column halves: W_h · hnorm(h) over the n x hc stream rows, plus W_e · enorm(e) over the embedding repeated per
/// stream.</summary>
internal sealed unsafe class GpuMtpHead : IMtpHead
{
    /// <summary>Most rows per <see cref="Run"/>: a draft step needs at most <see cref="MtpHeads.DeferredRows"/> + 1;
    /// a prompt batch's rows run in groups of this many. Each group reads its routes back (the GPU drains), so groups
    /// of 64 cost Qwen4-35B-A3B's 16K prefill about 2% against 256; the head's buffers grow with it (32 KiB a row per
    /// buffer), and at 1024 they made the batch rule halve the trunk's batch.</summary>
    public const int MaxRowsCap = 256;

    private readonly GpuBackend _b;
    private readonly ModelConfig _c;
    private readonly IAttentionBlock _attn;
    private readonly IBlockExecutor _ffn;
    private readonly WeightRef _embd;
    private readonly GpuBufferRange _enorm, _hnorm;
    private readonly GpuWeight _ehE, _ehH;
    private readonly IGpuHeadNorm _headNorm;
    private readonly IGpuHeadNorm? _trunkNorm;
    private readonly bool _normedFeature;
    private readonly HiddenState _hidden;
    private readonly GpuDraftProjection _projection;
    private readonly List<GpuBuffer> _buffers = [];
    private readonly GpuBuffer _hiddenDev, _store, _zero, _eStage, _eDev, _hNorm, _normed;
    private readonly float[] _eRow;

    /// <param name="attention">The MTP layer's attention block, on the GPU at layer n_layer.</param>
    /// <param name="ffn">Its FFN block, on the GPU.</param>
    /// <param name="maxBatch">The forward pass's batch size: the most trunk rows a feature store takes at once.</param>
    public GpuMtpHead(GpuBackend backend, GgufFile f, IAttentionBlock attention, IBlockExecutor ffn,
        GpuDraftProjection projection, int maxBatch)
    {
        _b = backend;
        _c = backend.Config;
        if (_c.NextnLayers < 1)
        {
            throw new InvalidOperationException($"{_c.Name} has no MTP layer");
        }
        int layer = _c.LayerCount, nEmbd = _c.EmbeddingLength, w = _c.HiddenWidth;
        if (attention.Layer != layer || ffn.Layer != layer || attention.Device != "gpu" || ffn.Device != "gpu")
        {
            throw new ArgumentException($"the MTP blocks must be GPU blocks at layer {layer}");
        }
        _attn = attention;
        _ffn = ffn;
        _projection = projection;
        _eRow = new float[nEmbd];
        try
        {
            string p = $"blk.{layer}.nextn.";
            _embd = WeightRef.From(f, f.GetTensor(EmbeddingTensor(f, c: _c)));
            if (!Dequant.IsSupported(_embd.Type) || _embd.Cols != nEmbd)
            {
                throw new NotSupportedException($"{_embd}: not a supported embedding");
            }
            _enorm = backend.UploadVectors(f, p + "enorm", nEmbd, p + "enorm.weight");
            _hnorm = backend.UploadVectors(f, p + "hnorm", w, p + "hnorm.weight");
            _ehE = GpuWeight.UploadColumns(backend, f, p + "eh_proj.weight", 0, nEmbd, nEmbd);
            _ehH = GpuWeight.UploadColumns(backend, f, p + "eh_proj.weight", nEmbd, nEmbd, nEmbd);
            IModelArchitecture arch = ModelArchitectures.Of(_c);
            _headNorm = arch.CreateMtpHeadNorm(backend, f);
            if (arch.MtpFeatureNormed)
            {
                _trunkNorm = new GpuRmsHeadNorm(backend, f);
                _normedFeature = true;
            }
            // The backend's scratch holds maxBatch rows; a draft step runs up to DeferredRows + 1 at once.
            MaxRows = Math.Min(maxBatch, MaxRowsCap);
            if (MaxRows < MtpHeads.DeferredRows + 1)
            {
                throw new NotSupportedException(
                    $"batch size {maxBatch}: the GPU draft head needs {MtpHeads.DeferredRows + 1} rows");
            }
            FeatureSlots = MtpHeads.FeatureSlotsFor(maxBatch);
            _hidden = new HiddenState(MaxRows, w);
            ulong rows = (ulong)MaxRows * (ulong)w * 4;
            GpuDevice d = backend.Device;
            GpuBuffer Create(ulong bytes, GpuBufferKind kind, string name)
            {
                GpuBuffer buffer = d.CreateBuffer(bytes, kind, name);
                _buffers.Add(buffer);
                return buffer;
            }
            _hiddenDev = Create(rows, GpuBufferKind.Device, "mtp-hidden");
            _store = Create((ulong)FeatureSlots * (ulong)w * 4, GpuBufferKind.Device, "mtp-features");
            _zero = Create((ulong)w * 4, GpuBufferKind.Device, "mtp-zero");
            d.Upload(_zero, new float[w].AsSpan());
            _eStage = Create(rows, GpuBufferKind.HostVisible, "mtp-embedding-stage");
            _eDev = Create(rows, GpuBufferKind.Device, "mtp-embedding");
            // hnorm(h), then enorm(e) once eh_proj's first half has read it.
            _hNorm = Create(rows, GpuBufferKind.Device, "mtp-input-norm");
            _normed = Create((ulong)nEmbd * 4, GpuBufferKind.Device, "mtp-normed");
        }
        catch
        {
            DisposeBuffers();
            throw;
        }
    }

    /// <summary>The token embedding the MTP layer reads: its own nextn.embed_tokens, else the trunk's.</summary>
    private static string EmbeddingTensor(GgufFile f, ModelConfig c)
    {
        string own = $"blk.{c.LayerCount}.nextn.embed_tokens.weight";
        return f.FindTensor(own) is not null ? own : "token_embd.weight";
    }

    /// <summary>The head's own weights in upload order (after the layer's blocks): enorm, hnorm, the two halves of
    /// eh_proj, then the head norm and the trunk norm the architecture describes
    /// (<see cref="IModelArchitecture.DescribeMtpHeadNorm"/>). Session state and the layer's blocks are the
    /// architecture's <see cref="IModelArchitecture.DescribeLayer"/> at layer n_layer.</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c)
    {
        int layer = c.LayerCount, nEmbd = c.EmbeddingLength;
        string p = $"blk.{layer}.nextn.";
        GgufTensor eh = f.GetTensor(p + "eh_proj.weight");
        if (eh.Ne(0) != 2 * nEmbd || eh.Ne(1) != nEmbd)
        {
            throw new InvalidDataException($"{eh.Name}: expected {2 * nEmbd}x{nEmbd}, got {eh}");
        }
        f.GetTensor(EmbeddingTensor(f, c));
        // Each half of eh_proj is an n_embd x n_embd matrix of eh_proj's stored type.
        ulong half = (ulong)GgmlTypeInfo.RowSize(GpuWeight.StoredType(eh.Type), nEmbd) * (ulong)nEmbd;
        WeightSpec Half() => WeightSpec.Matrix(f, eh.Name) with { ArenaBytes = half };
        BlockManifest input = BlockManifest.Of(6,
        [
            WeightSpec.Vectors(nEmbd, p + "enorm.weight"),
            WeightSpec.Vectors(c.HiddenWidth, p + "hnorm.weight"),
            Half(),
            Half(),
        ], () =>
        {
            int block = GgmlTypeInfo.BlockSize(eh.Type);
            if (block == 0 || nEmbd % block != 0)
            {
                throw new NotSupportedException($"{eh.Name}: {eh.Type} blocks do not split at column {nEmbd}");
            }
        });
        return input.Then(ModelArchitectures.Of(c).DescribeMtpHeadNorm(f, c)).As(WeightRole.Attention);
    }

    /// <summary>VRAM of the head's own buffers (hidden state, embeddings, normed inputs, feature store) besides its
    /// weights, for trunk batches of <paramref name="maxBatch"/> rows. The embeddings' staging buffer is host
    /// memory.</summary>
    public static ulong BufferBytes(ModelConfig c, int maxBatch)
    {
        ulong row = (ulong)c.HiddenWidth * 4;
        ulong maxRows = (ulong)Math.Clamp(maxBatch, 1, MaxRowsCap);
        return (3 * maxRows + (ulong)MtpHeads.FeatureSlotsFor(maxBatch) + 1) * row + (ulong)c.EmbeddingLength * 4;
    }

    public IDraftProjection Projection => _projection;

    public int Layer => _c.LayerCount;

    public string Device => "gpu";

    public int FeatureWidth => _c.HiddenWidth;

    public int MaxRows { get; }

    public int FeatureSlots { get; }

    public KvCache CreateCache(int capacity) => new([_attn], capacity, firstLayer: Layer);

    private ulong Row => (ulong)FeatureWidth * 4;

    private void CheckSlots(int slot, int count)
    {
        if (slot < 0 || count < 0 || slot + count > FeatureSlots)
        {
            throw new ArgumentOutOfRangeException(nameof(slot), $"slots [{slot}, {slot + count}) of {FeatureSlots}");
        }
    }

    public void StoreFeatures(HiddenState hidden, int slot)
    {
        int n = hidden.NTokens;
        CheckSlots(slot, n);
        _b.EnsureOnGpu(hidden);
        _b.FlushPendingResidual();
        if (_trunkNorm is not null)
        {
            _trunkNorm.Rows(_b.Hidden, 0, n, slot, _store);
            return;
        }
        _b.Device.Copy(_store.Slice((ulong)slot * Row, (ulong)n * Row), _b.Hidden.Slice(0, (ulong)n * Row));
    }

    public void MoveFeature(int from, int to)
    {
        CheckSlots(from, 1);
        CheckSlots(to, 1);
        // Copies within one buffer are not supported: through the embedding buffer, which the next Run overwrites.
        GpuDevice d = _b.Device;
        d.Copy(_eDev.Slice(0, Row), _store.Slice((ulong)from * Row, Row));
        d.Copy(_store.Slice((ulong)to * Row, Row), _eDev.Slice(0, Row));
    }

    public float[] SaveFeatures(int count)
    {
        CheckSlots(0, count);
        return _b.Device.Readback<float>(_store, count * FeatureWidth);
    }

    public void LoadFeatures(ReadOnlySpan<float> features)
    {
        CheckSlots(0, features.Length / FeatureWidth);
        _b.Device.Upload(_store, features);
    }

    public void Fill(ReadOnlySpan<int> tokens, ReadOnlySpan<int> slots, KvCache kv, CancellationToken ct = default) =>
        Run(tokens, slots, kv, decode: false, ct);

    public void Run(ReadOnlySpan<int> tokens, ReadOnlySpan<int> slots, KvCache kv, bool decode,
        CancellationToken ct = default)
    {
        int n = tokens.Length;
        if (n == 0 || n > MaxRows || slots.Length != n)
        {
            throw new ArgumentOutOfRangeException(nameof(tokens), $"{n} rows (1 to {MaxRows}), {slots.Length} slots");
        }
        int nEmbd = _c.EmbeddingLength, hc = FeatureWidth / nEmbd;
        float eps = _c.RmsEps;
        GpuDevice d = _b.Device;
        GpuKernels k = _b.Kernels;
        long t0 = CpuProfiler.Start();
        try
        {
            // The embeddings, once per stream, through the staging buffer (after the GPU read its last contents).
            if (_eStage.Epoch == d.OpenEpoch)
            {
                _b.Submit("mtp embedding");
            }
            if (!d.IsComplete(_eStage.LastUseFence))
            {
                d.Wait(_eStage.LastUseFence);
            }
            // The stage is write-combined upload memory, which the CPU reads at a few hundred MB/s: each row is
            // dequantized into host memory and only written to the stage (copying a stream from the stage's first
            // one cost a 16K prompt 1.8 s).
            float* e = (float*)_eStage.MappedPointer;
            long rowBytes = (long)nEmbd * 4;
            fixed (float* row = _eRow)
            {
                for (int t = 0; t < n; t++)
                {
                    int id = tokens[t];
                    if ((uint)id >= (uint)_embd.Rows)
                    {
                        throw new ArgumentOutOfRangeException(nameof(tokens), $"Token id {id} out of range [0, {_embd.Rows})");
                    }
                    Dequant.Row(_embd.Type, _embd.Row(id), row, nEmbd);
                    float* dst = e + (long)t * hc * nEmbd;
                    for (int s = 0; s < hc; s++)
                    {
                        Buffer.MemoryCopy(row, dst + (long)s * nEmbd, rowBytes, rowBytes);
                    }
                }
            }
            ulong bytes = (ulong)n * Row;
            d.Copy(_eDev.Slice(0, bytes), _eStage.Slice(0, bytes));
            // The trunk features of the rows, normed straight from the store (one dispatch per run of consecutive
            // slots; unknown ones are zeros).
            for (int i = 0; i < n;)
            {
                int run = 1;
                if (slots[i] >= 0)
                {
                    CheckSlots(slots[i], 1);
                    while (i + run < n && slots[i + run] == slots[i] + run)
                    {
                        run++;
                    }
                }
                k.RmsNorm(slots[i] < 0 ? _zero : _store, _hnorm, _hNorm.Slice((ulong)i * Row, (ulong)run * Row), run,
                    FeatureWidth, eps, row0: Math.Max(0, slots[i]));
                i += run;
            }
            var ctx = new BlockContext(kv.Length, kv, ct, decode) { Tokens = kv.Stage(tokens) };
            using (_b.UseHidden(_hiddenDev))
            {
                // x[t, s] = W_h · hnorm(h)[t, s] + W_e · enorm(e[t]): [n x hc] rows of n_embd.
                _ehH.MatMul(k, _hNorm, n * hc, _hiddenDev);
                k.RmsNorm(_eDev, _enorm, _hNorm, n * hc, nEmbd, eps);
                _ehE.MatMul(k, _hNorm, n * hc, _hiddenDev, accumulate: true);
                _hidden.Resize(n);
                _hidden.MarkOnDevice(_b);
                CpuProfiler.Stop("mtp.input", t0);
                t0 = CpuProfiler.Start();
                _attn.Run(_hidden, ctx);
                CpuProfiler.Stop("mtp.attention", t0);
                t0 = CpuProfiler.Start();
                _ffn.Run(_hidden, ctx);
                _b.FlushPendingResidual();
                CpuProfiler.Stop("mtp.ffn", t0);
            }
            kv.Advance(n);
        }
        catch
        {
            _b.AbortForward();
            throw;
        }
    }

    public void Feature(int row, int slot)
    {
        CheckSlots(slot, 1);
        if ((uint)row >= (uint)_hidden.NTokens)
        {
            throw new ArgumentOutOfRangeException(nameof(row));
        }
        if (_normedFeature)
        {
            _headNorm.Rows(_hiddenDev, row, 1, slot, _store);
            _headNorm.Finish(1, _store);
            return;
        }
        _b.Device.Copy(_store.Slice((ulong)slot * Row, Row), _hiddenDev.Slice((ulong)row * Row, Row));
    }

    public int Draft(int row)
    {
        if ((uint)row >= (uint)_hidden.NTokens)
        {
            throw new ArgumentOutOfRangeException(nameof(row));
        }
        long t0 = CpuProfiler.Start();
        try
        {
            _headNorm.Rows(_hiddenDev, row, 1, 0, _normed);
            _headNorm.Finish(1, _normed);
            int token = _projection.Argmax(_normed.Slice(0, (ulong)_c.EmbeddingLength * 4));
            CpuProfiler.Stop("mtp.draft", t0);
            return token;
        }
        catch
        {
            _b.AbortForward();
            throw;
        }
    }

    private void DisposeBuffers()
    {
        foreach (GpuBuffer buffer in _buffers)
        {
            buffer.Dispose();
        }
        _buffers.Clear();
    }

    public void Dispose()
    {
        _attn.Dispose();
        _ffn.Dispose();
        _projection.Dispose();
        DisposeBuffers();
    }
}
