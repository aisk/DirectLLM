using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>The multi-token-prediction (nextn) draft head, on the CPU: the MTP layer stored after the trunk
/// (blk.{n_layer}) with its input projection and its own head norm, over the trunk's shared output matrix.
///
/// A row at position p reads the token at p and the trunk's feature of position p - 1 (the hidden state that
/// predicted that token): x = eh_proj · [enorm(embd(token)); hnorm(h)], then the layer's attention (over its own KV
/// cache, <see cref="CreateCache"/>) and FFN, then the head norm and the projection give a guess for position p + 1.
/// The layer's output feature can stand in for the trunk's to chain another step (ds4, llama.cpp).
/// <list type="bullet">
/// <item>Qwen4: h is the hc-stream residual before the head mixer, hnorm one RMSNorm over all hc x n_embd values, and
/// eh_proj maps [e; h_s] per stream s into the layer's hc streams; the head norm is the nextn.hc_head_ mixer, the
/// chained feature the layer's residual.</item>
/// <item>Qwen3.5: h is the trunk's output after output_norm; the head norm is nextn.shared_head_norm (else
/// output_norm), whose output is both the chained feature and the projection's input.</item>
/// </list>
/// Every part reads the mmap (the MTP layer's experts too), so the head costs no VRAM; only the projection runs where
/// the trunk's head does (<see cref="IDraftProjection"/>).</summary>
public sealed unsafe class CpuMtpHead : IDisposable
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

    /// <param name="attention">The MTP layer's attention block (on the CPU, at layer n_layer).</param>
    /// <param name="ffn">Its FFN block (on the CPU, experts from the mmap).</param>
    /// <param name="maxRows">Most rows per <see cref="Run"/> (the forward pass's chunk size).</param>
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
    }

    public IDraftProjection Projection { get; }

    /// <summary>The MTP layer's number (n_layer).</summary>
    public int Layer => _c.LayerCount;

    /// <summary>Floats per feature row (the trunk's hidden width).</summary>
    public int FeatureWidth => _c.HiddenWidth;

    /// <summary>Most rows per <see cref="Run"/>.</summary>
    public int MaxRows => _hidden.Capacity;

    /// <summary>A KV cache of the MTP layer, positions as in the trunk's cache.</summary>
    public KvCache CreateCache(int capacity) => new([_attn], capacity, firstLayer: Layer);

    /// <summary>The draft head's input from the trunk's final hidden state: <paramref name="n"/> rows of
    /// <paramref name="hidden"/> into <paramref name="feature"/> (Qwen3.5: output_norm; Qwen4: as is).</summary>
    public void TrunkFeature(float* hidden, int n, float* feature)
    {
        int w = FeatureWidth;
        if (_trunkNorm == null)
        {
            Buffer.MemoryCopy(hidden, feature, (long)n * w * sizeof(float), (long)n * w * sizeof(float));
            return;
        }
        CpuBlockUtil.NormRows(_b.Pool, hidden, _trunkNorm, feature, n, w, _c.RmsEps);
    }

    /// <summary>Runs the MTP layer over <paramref name="tokens"/> at positions [kv.Length, kv.Length + n), row i with
    /// the feature of the position before it in <paramref name="features"/> [n x <see cref="FeatureWidth"/>], and
    /// appends them to <paramref name="kv"/>. <paramref name="decode"/>: a draft step (a few rows).</summary>
    public void Run(ReadOnlySpan<int> tokens, float* features, KvCache kv, bool decode, CancellationToken ct = default)
    {
        int n = tokens.Length;
        if (n == 0 || n > MaxRows)
        {
            throw new ArgumentOutOfRangeException(nameof(tokens), $"{n} rows (1 to {MaxRows})");
        }
        int nEmbd = _c.EmbeddingLength, w = FeatureWidth, hc = w / nEmbd;
        float eps = _c.RmsEps;
        long t0 = CpuProfiler.Start();
        float* e = _b.Scratch("mtp.e", (long)n * nEmbd);
        float* h = _b.Scratch("mtp.h", (long)n * w);
        float* cat = _b.Scratch("mtp.cat", (long)n * hc * 2 * nEmbd);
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

    /// <summary>The output feature of row <paramref name="row"/> of the last <see cref="Run"/> into
    /// <paramref name="feature"/> [<see cref="FeatureWidth"/>]: the input of a chained step at the next position.</summary>
    public void Feature(int row, float* feature)
    {
        if (_normedFeature)
        {
            _headNorm.Rows(_hidden.Pointer, _hidden.NEmbd, [row], feature);
            return;
        }
        long bytes = (long)FeatureWidth * sizeof(float);
        Buffer.MemoryCopy(_hidden.Pointer + (long)row * _hidden.NEmbd, feature, bytes, bytes);
    }

    /// <summary>The draft for the position after row <paramref name="row"/> of the last <see cref="Run"/>: the head
    /// norm, then the projection's argmax.</summary>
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

    public int Argmax(float* x)
    {
        float* y = _b.Scratch("mtp.logits", _w.Rows);
        _b.MatMul.Run(_w, x, 1, y, 0, Rows);
        return CpuOps.Argmax(y, Rows);
    }

    public void Dispose()
    {
    }
}
