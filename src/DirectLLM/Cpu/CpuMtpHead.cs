using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>The multi-token-prediction (nextn) draft head on the CPU (<see cref="IMtpHead"/>): the MTP layer stored
/// after the trunk (blk.{n_layer}) with its input projection and its own head norm, over the trunk's shared output
/// matrix.
/// <list type="bullet">
/// <item>Qwen4: h is the hc-stream residual before the head mixer, hnorm one RMSNorm over all hc x n_embd values, and
/// eh_proj maps [e; h_s] per stream s into the layer's hc streams; the head norm is the nextn.hc_head_ mixer, the
/// chained feature the layer's residual.</item>
/// <item>Qwen3.5: h is the trunk's output after output_norm; the head norm is nextn.shared_head_norm (else
/// output_norm), whose output is both the chained feature and the projection's input.</item>
/// </list>
/// Every part reads the mmap (the MTP layer's experts too), so the head costs no VRAM; only the projection runs where
/// the trunk's head does (<see cref="IDraftProjection"/>). The feature store is host memory.</summary>
public sealed unsafe class CpuMtpHead : IMtpHead
{
    private readonly CpuBackend _b;
    private readonly ModelConfig _c;
    private readonly IAttentionBlock _attn;
    private readonly IBlockExecutor _ffn;
    private readonly WeightRef _embd, _ehProj;
    private readonly float* _enorm, _hnorm;
    private readonly float* _trunkNorm;
    private readonly ICpuHeadNorm _headNorm;
    private readonly bool _normedFeature;
    private readonly HiddenState _hidden;
    private readonly float[] _store;
    private readonly float[] _batch;

    /// <param name="attention">The MTP layer's attention block (on the CPU, at layer n_layer).</param>
    /// <param name="ffn">Its FFN block (on the CPU, experts from the mmap).</param>
    /// <param name="maxRows">Most rows per <see cref="Run"/> and per trunk chunk (the forward pass's chunk
    /// size).</param>
    public CpuMtpHead(CpuBackend backend, GgufFile f, IAttentionBlock attention, IBlockExecutor ffn,
        IDraftProjection projection, int maxRows)
    {
        _b = backend;
        _c = backend.Config;
        if (_c.NextnLayers < 1)
        {
            throw new InvalidOperationException($"{_c.Name} has no MTP layer");
        }
        int layer = _c.LayerCount, nEmbd = _c.EmbeddingLength;
        if (attention.Layer != layer || ffn.Layer != layer)
        {
            throw new ArgumentException($"the MTP blocks must be built at layer {layer}");
        }
        string p = $"blk.{layer}.nextn.";
        _embd = CpuBlockUtil.Weight(f, f.FindTensor(p + "embed_tokens.weight") is not null
            ? p + "embed_tokens.weight" : "token_embd.weight");
        if (!Dequant.IsSupported(_embd.Type) || _embd.Cols != nEmbd)
        {
            throw new NotSupportedException($"{_embd}: not a supported embedding");
        }
        _enorm = CpuBlockUtil.F32Vector(f, p + "enorm.weight", nEmbd);
        _hnorm = CpuBlockUtil.F32Vector(f, p + "hnorm.weight", _c.HiddenWidth);
        _ehProj = CpuBlockUtil.Weight(f, p + "eh_proj.weight");
        CpuBlockUtil.Check(_ehProj, 2 * nEmbd, nEmbd);
        if (_c.Qwen4 is not null)
        {
            _headNorm = new CpuHcHeadNorm(backend, f, p + "hc_head_");
        }
        else
        {
            _trunkNorm = CpuBlockUtil.F32Vector(f, "output_norm.weight", nEmbd);
            _headNorm = new CpuRmsHeadNorm(backend, f, f.FindTensor(p + "shared_head_norm.weight") is not null
                ? p + "shared_head_norm.weight" : "output_norm.weight");
            _normedFeature = true;
        }
        _attn = attention;
        _ffn = ffn;
        Projection = projection;
        _hidden = new HiddenState(maxRows, _c.HiddenWidth);
        FeatureSlots = MtpHeads.FeatureSlotsFor(maxRows);
        _store = GC.AllocateArray<float>(FeatureSlots * FeatureWidth, pinned: true);
        _batch = GC.AllocateArray<float>(Math.Max(1, maxRows) * FeatureWidth, pinned: true);
    }

    public IDraftProjection Projection { get; }

    public int Layer => _c.LayerCount;

    public string Device => "cpu";

    public int FeatureWidth => _c.HiddenWidth;

    public int MaxRows => _hidden.Capacity;

    public int FeatureSlots { get; }

    public KvCache CreateCache(int capacity) => new([_attn], capacity, firstLayer: Layer);

    public void StoreFeatures(HiddenState hidden, int slot)
    {
        int n = hidden.NTokens, w = FeatureWidth;
        CheckSlots(slot, n);
        fixed (float* store = _store)
        {
            float* feature = store + (long)slot * w;
            if (_trunkNorm == null)
            {
                Buffer.MemoryCopy(hidden.Pointer, feature, (long)n * w * sizeof(float), (long)n * w * sizeof(float));
                return;
            }
            CpuBlockUtil.NormRows(_b.Pool, hidden.Pointer, _trunkNorm, feature, n, w, _c.RmsEps);
        }
    }

    public void MoveFeature(int from, int to)
    {
        CheckSlots(from, 1);
        CheckSlots(to, 1);
        Array.Copy(_store, (long)from * FeatureWidth, _store, (long)to * FeatureWidth, FeatureWidth);
    }

    private void CheckSlots(int slot, int count)
    {
        if (slot < 0 || count < 0 || slot + count > FeatureSlots)
        {
            throw new ArgumentOutOfRangeException(nameof(slot), $"slots [{slot}, {slot + count}) of {FeatureSlots}");
        }
    }

    public void Run(ReadOnlySpan<int> tokens, ReadOnlySpan<int> slots, KvCache kv, bool decode,
        CancellationToken ct = default)
    {
        int n = tokens.Length;
        if (n == 0 || n > MaxRows || slots.Length != n)
        {
            throw new ArgumentOutOfRangeException(nameof(tokens), $"{n} rows (1 to {MaxRows}), {slots.Length} slots");
        }
        int nEmbd = _c.EmbeddingLength, w = FeatureWidth, hc = w / nEmbd;
        float eps = _c.RmsEps;
        long t0 = CpuProfiler.Start();
        float* e = _b.Scratch("mtp.e", (long)n * nEmbd);
        float* h = _b.Scratch("mtp.h", (long)n * w);
        float* cat = _b.Scratch("mtp.cat", (long)n * hc * 2 * nEmbd);
        fixed (float* store = _store)
        fixed (float* features = _batch)
        {
            for (int t = 0; t < n; t++)
            {
                var row = new Span<float>(features + (long)t * w, w);
                if (slots[t] < 0)
                {
                    row.Clear();
                }
                else
                {
                    CheckSlots(slots[t], 1);
                    new ReadOnlySpan<float>(store + (long)slots[t] * w, w).CopyTo(row);
                }
            }
            for (int t = 0; t < n; t++)
            {
                int id = tokens[t];
                if ((uint)id >= (uint)_embd.Rows)
                {
                    throw new ArgumentOutOfRangeException(nameof(tokens), $"Token id {id} out of range [0, {_embd.Rows})");
                }
                Dequant.Row(_embd.Type, _embd.Row(id), e + (long)t * nEmbd, nEmbd);
            }
            CpuBlockUtil.NormRows(_b.Pool, e, _enorm, e, n, nEmbd, eps);
            CpuBlockUtil.NormRows(_b.Pool, features, _hnorm, h, n, w, eps);
        }
        // [e_t; h_t,s] per stream s: eh_proj maps each into stream s of the layer's residual.
        long rowBytes = (long)nEmbd * sizeof(float);
        for (int t = 0; t < n; t++)
        {
            for (int s = 0; s < hc; s++)
            {
                float* dst = cat + ((long)t * hc + s) * 2 * nEmbd;
                Buffer.MemoryCopy(e + (long)t * nEmbd, dst, rowBytes, rowBytes);
                Buffer.MemoryCopy(h + (long)t * w + (long)s * nEmbd, dst + nEmbd, rowBytes, rowBytes);
            }
        }
        _hidden.Resize(n);
        _b.MatMul.Run(_ehProj, cat, n * hc, _hidden.Pointer);
        CpuProfiler.Stop("mtp.input", t0);
        var ctx = new BlockContext(kv.Length, kv, ct, decode) { Tokens = kv.Stage(tokens) };
        t0 = CpuProfiler.Start();
        _attn.Run(_hidden, ctx);
        CpuProfiler.Stop("mtp.attention", t0);
        t0 = CpuProfiler.Start();
        _ffn.Run(_hidden, ctx);
        CpuProfiler.Stop("mtp.ffn", t0);
        kv.Advance(n);
    }

    public void Feature(int row, int slot)
    {
        CheckSlots(slot, 1);
        fixed (float* store = _store)
        {
            float* feature = store + (long)slot * FeatureWidth;
            if (_normedFeature)
            {
                _headNorm.Rows(_hidden.Pointer, _hidden.NEmbd, [row], feature);
                return;
            }
            long bytes = (long)FeatureWidth * sizeof(float);
            Buffer.MemoryCopy(_hidden.Pointer + (long)row * _hidden.NEmbd, feature, bytes, bytes);
        }
    }

    public int Draft(int row)
    {
        long t0 = CpuProfiler.Start();
        float* normed = _b.Scratch("mtp.normed", _c.EmbeddingLength);
        _headNorm.Rows(_hidden.Pointer, _hidden.NEmbd, [row], normed);
        int token = Projection.Argmax(normed);
        CpuProfiler.Stop("mtp.draft", t0);
        return token;
    }

    public void Dispose()
    {
        _attn.Dispose();
        _ffn.Dispose();
        Projection.Dispose();
    }
}

/// <summary>The draft projection on the CPU: the head matrix's first rows over one row.</summary>
public sealed unsafe class CpuDraftProjection : IDraftProjection
{
    private readonly CpuBackend _b;
    private readonly WeightRef _w;

    /// <param name="rows">Vocabulary rows to pick from; 0 or more than the vocabulary: all of it.</param>
    public CpuDraftProjection(CpuBackend backend, GgufFile f, int rows)
    {
        _b = backend;
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        _w = WeightRef.From(f, t);
        int vocab = backend.Config.VocabSize;
        Rows = rows > 0 ? Math.Min(rows, vocab) : vocab;
    }

    public int Rows { get; }

    public bool WholeVocabulary { get; set; }

    public int Argmax(float* x)
    {
        int rows = WholeVocabulary ? _w.Rows : Rows;
        float* y = _b.Scratch("mtp.logits", _w.Rows);
        _b.MatMul.Run(_w, x, 1, y, 0, rows);
        return CpuOps.Argmax(y, rows);
    }

    public void Dispose()
    {
    }
}
