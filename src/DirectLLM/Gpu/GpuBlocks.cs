using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>A weight matrix resident in the GPU weight arena (GGUF layout). BF16 matrices (Qwen4's indexer
/// projections and output mixer) are widened to F32 on upload: exact, and they are small.</summary>
public readonly record struct GpuWeight(string Name, GgmlType Type, int Cols, int Rows, GpuBufferRange Range)
{
    public static GpuWeight Upload(GpuBackend b, GgufFile f, string name, int cols, int rows)
    {
        GgufTensor t = f.GetTensor(name);
        if (t.Dims.Length > 2 || t.Ne(0) != cols || t.Ne(1) != rows)
        {
            throw new InvalidDataException($"{name}: expected {cols}x{rows}, got [{string.Join(", ", t.Dims)}]");
        }
        CheckSupported(t, cols);
        if (t.Type == GgmlType.BF16)
        {
            return new GpuWeight(name, GgmlType.F32, cols, rows, b.UploadAsF32(f, t));
        }
        return new GpuWeight(name, t.Type, cols, rows, b.UploadTensor(f, t));
    }

    /// <summary>Arena bytes of <paramref name="t"/> as <see cref="Upload"/> stores it (BF16 widened to F32).</summary>
    public static ulong UploadBytes(GgufTensor t) =>
        t.Type == GgmlType.BF16 ? (ulong)t.ElementCount * 4 : (ulong)t.ByteSize;

    public static void CheckSupported(GgufTensor t, int cols)
    {
        GgmlType type = t.Type == GgmlType.BF16 ? GgmlType.F32 : t.Type;
        if (!GpuKernels.SupportsMatMul(type))
        {
            throw new NotSupportedException($"{t.Name}: weight type {t.Type} has no GPU kernel (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K)");
        }
        if (cols % GpuKernels.RowGranularity(type) != 0)
        {
            throw new NotSupportedException($"{t.Name}: row length {cols} is not a multiple of {GpuKernels.RowGranularity(type)}");
        }
    }

    /// <summary>Y (+)= X W^T for <paramref name="n"/> rows of X.</summary>
    public void MatMul(GpuKernels k, GpuBufferRange x, int n, GpuBufferRange y, bool accumulate = false) =>
        k.MatMul(Type, Range, Cols, Rows, x, n, y, accumulate);
}

/// <summary>KV storage of one layer in VRAM: K and V as fp16, [capacity x n_kv_head x head_dim] each.</summary>
public sealed class GpuKvLayer : IKvLayer
{
    public GpuKvLayer(GpuDevice device, int layer, int capacity, int kvDim)
    {
        Capacity = capacity;
        ulong bytes = (ulong)capacity * (ulong)kvDim * 2;
        K = device.CreateBuffer(bytes, GpuBufferKind.Device, $"kv.{layer}.k");
        try
        {
            V = device.CreateBuffer(bytes, GpuBufferKind.Device, $"kv.{layer}.v");
        }
        catch
        {
            K.Dispose();
            throw;
        }
    }

    public GpuBuffer K { get; }
    public GpuBuffer V { get; }
    public int Capacity { get; }
    public string Device => "gpu";
    public long Bytes => (long)(K.Size + V.Size);

    public static ulong BytesFor(int capacity, int kvDim) => 2UL * (ulong)capacity * (ulong)kvDim * 2;

    public void Dispose()
    {
        K.Dispose();
        V.Dispose();
    }
}

/// <summary>x += Wo · attention(rope(qk_norm(Wq,Wk,Wv · rms(x)))) on the GPU, with the layer's KV cache in VRAM.
/// Records only; the hidden state stays on the GPU.</summary>
public sealed class GpuAttnBlock : IAttentionBlock
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _attnNorm, _qkNorm;
    private readonly GpuWeight _wq, _wk, _wv, _wo;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "gpu";

    public GpuAttnBlock(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        if (c.HeadDim is not (64 or 128 or 256))
        {
            throw new NotSupportedException($"GPU attention supports head_dim 64, 128 or 256, not {c.HeadDim}");
        }
        string p = $"blk.{layer}.";
        _attnNorm = backend.UploadVectors(f, p + "attn_norm", c.EmbeddingLength, p + "attn_norm.weight");
        _qkNorm = backend.UploadVectors(f, p + "attn_qk_norm", c.HeadDim, p + "attn_q_norm.weight", p + "attn_k_norm.weight");
        _wq = GpuWeight.Upload(backend, f, p + "attn_q.weight", c.EmbeddingLength, c.QDim);
        _wk = GpuWeight.Upload(backend, f, p + "attn_k.weight", c.EmbeddingLength, c.KvDim);
        _wv = GpuWeight.Upload(backend, f, p + "attn_v.weight", c.EmbeddingLength, c.KvDim);
        _wo = GpuWeight.Upload(backend, f, p + "attn_output.weight", c.QDim, c.EmbeddingLength);
    }

    /// <summary>Weight bytes this block uploads (for VRAM planning).</summary>
    public static ulong WeightBytes(GgufFile f, int layer)
    {
        string p = $"blk.{layer}.";
        return new[] { "attn_norm", "attn_q_norm", "attn_k_norm", "attn_q", "attn_k", "attn_v", "attn_output" }
            .Aggregate(0UL, (s, n) => s + GpuArena.Footprint((ulong)f.GetTensor(p + n + ".weight").ByteSize));
    }

    /// <summary>Weight-arena requests of this block in upload order (raw bytes; see <see cref="GpuArena.Simulate"/>).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        yield return (ulong)c.EmbeddingLength * 4;
        yield return (ulong)c.HeadDim * 8;
        foreach (string n in new[] { "attn_q", "attn_k", "attn_v", "attn_output" })
        {
            yield return (ulong)f.GetTensor(p + n + ".weight").ByteSize;
        }
    }

    public IKvLayer CreateKvLayer(int capacity)
    {
        _b.RopeTable(capacity);
        _b.CheckKvBudget(GpuKvLayer.BytesFor(capacity, _b.Config.KvDim));
        return new GpuKvLayer(_b.Device, Layer, capacity, _b.Config.KvDim);
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        ModelConfig c = _b.Config;
        var kv = (GpuKvLayer)ctx.Kv[Layer];
        int n = hidden.NTokens;
        int pos0 = ctx.Pos0;
        if (pos0 + n > kv.Capacity)
        {
            throw new InvalidOperationException($"Context overflow: {pos0 + n} > {kv.Capacity}");
        }
        _b.EnsureOnGpu(hidden);
        Record(_b, _attnNorm, _qkNorm, _wq, _wk, _wv, _wo, kv.K, kv.V, kv.Capacity, n, pos0);
        hidden.MarkOnDevice(_b);
    }

    /// <summary>Records the block for the <paramref name="n"/> tokens in <see cref="GpuBackend.Hidden"/> at
    /// <paramref name="pos0"/>, with the given weights and a KV cache of <paramref name="kvCapacity"/> slots (also
    /// used by <see cref="GpuLayerStream"/>, whose weights and KV are streamed in).</summary>
    internal static void Record(GpuBackend b, GpuBufferRange attnNorm, GpuBufferRange qkNorm, in GpuWeight wq,
        in GpuWeight wk, in GpuWeight wv, in GpuWeight wo, GpuBufferRange kCache, GpuBufferRange vCache,
        int kvCapacity, int n, int pos0)
    {
        ModelConfig c = b.Config;
        GpuKernels k = b.Kernels;
        k.RmsNorm(b.Hidden, attnNorm, b.Norm, n, c.EmbeddingLength, c.RmsEps);
        wq.MatMul(k, b.Norm, n, b.Q);
        wk.MatMul(k, b.Norm, n, b.K);
        wv.MatMul(k, b.Norm, n, b.V);
        k.QkNormRope(b.Q, b.K, b.V, qkNorm, b.RopeTable(kvCapacity), kCache, vCache, n, pos0, c.HeadCount,
            c.HeadCountKv, c.HeadDim, c.RmsEps, GpuBackend.RoundQueryLikeCpu && n < 64);
        k.Attention(b.Q, kCache, vCache, b.Att, b.Partials, b.AttentionSlots, n, pos0, c.HeadCount, c.HeadCountKv,
            c.HeadDim);
        wo.MatMul(k, b.Att, n, b.Hidden, accumulate: true);
    }

    public void Dispose()
    {
    }
}

/// <summary>x += W_down · (silu(W_gate · h) * (W_up · h)), h = rms(x) on the GPU. Ends a GPU layer
/// (<see cref="GpuBackend.EndLayer"/> may submit).</summary>
public sealed class GpuFfnBlock : IBlockExecutor
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _norm;
    private readonly GpuWeight _gate, _up, _down;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Ffn;
    public string Device => "gpu";

    public GpuFfnBlock(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        Layer = layer;
        ModelConfig c = backend.Config;
        string p = $"blk.{layer}.";
        _norm = backend.UploadVectors(f, p + "ffn_norm", c.EmbeddingLength, p + c.FfnNormName);
        _gate = GpuWeight.Upload(backend, f, p + "ffn_gate.weight", c.EmbeddingLength, c.FeedForwardLength);
        _up = GpuWeight.Upload(backend, f, p + "ffn_up.weight", c.EmbeddingLength, c.FeedForwardLength);
        _down = GpuWeight.Upload(backend, f, p + "ffn_down.weight", c.FeedForwardLength, c.EmbeddingLength);
    }

    public static ulong WeightBytes(GgufFile f, ModelConfig c, int layer) =>
        ArenaRequests(f, c, layer).Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));

    /// <summary>Weight-arena requests of this block in upload order (raw bytes).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        yield return (ulong)c.EmbeddingLength * 4;
        foreach (string n in new[] { "ffn_gate", "ffn_up", "ffn_down" })
        {
            yield return (ulong)f.GetTensor(p + n + ".weight").ByteSize;
        }
    }

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        int n = hidden.NTokens;
        _b.EnsureOnGpu(hidden);
        Record(_b, _norm, _gate, _up, _down, n);
        hidden.MarkOnDevice(_b);
        _b.EndLayer(n);
    }

    /// <summary>Records the block for the <paramref name="n"/> tokens in <see cref="GpuBackend.Hidden"/> with the
    /// given weights (also used by <see cref="GpuLayerStream"/>).</summary>
    internal static void Record(GpuBackend b, GpuBufferRange norm, in GpuWeight gate, in GpuWeight up,
        in GpuWeight down, int n)
    {
        ModelConfig c = b.Config;
        GpuKernels k = b.Kernels;
        k.RmsNorm(b.Hidden, norm, b.Norm, n, c.EmbeddingLength, c.RmsEps);
        gate.MatMul(k, b.Norm, n, b.Gate);
        up.MatMul(k, b.Norm, n, b.Up);
        k.SiluMul(b.Gate, b.Up, n * c.FeedForwardLength);
        down.MatMul(k, b.Gate, n, b.Hidden, accumulate: true);
    }

    public void Dispose()
    {
    }
}

/// <summary>Final RmsNorm and output projection on the GPU, only for the requested rows (the last token during
/// prefill). Uses token_embd when output.weight is absent (tied). Waits for the logits.</summary>
public sealed unsafe class GpuOutputHead : IOutputHead
{
    private const int MaxRowsPerPass = 32;

    private readonly GpuBackend _b;
    private readonly GpuBufferRange _norm;
    private readonly GpuWeight _w;
    private readonly GpuBuffer _normed;
    private readonly GpuBuffer _logits;
    private readonly GpuBuffer _readback;

    public GpuOutputHead(GpuBackend backend, GgufFile f)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        _norm = backend.UploadVectors(f, "output_norm", c.EmbeddingLength, "output_norm.weight");
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        _w = GpuWeight.Upload(backend, f, t.Name, c.EmbeddingLength, checked((int)t.Ne(1)));
        if (_w.Rows < c.VocabSize)
        {
            throw new InvalidDataException($"{t.Name} has {_w.Rows} rows, vocabulary has {c.VocabSize}");
        }
        int rows = Math.Min(MaxRowsPerPass, backend.MaxBatch);
        _normed = backend.Device.CreateBuffer((ulong)rows * (ulong)c.EmbeddingLength * 4, GpuBufferKind.Device, "head-norm");
        _logits = backend.Device.CreateBuffer((ulong)rows * (ulong)_w.Rows * 4, GpuBufferKind.Device, "logits");
        _readback = backend.Device.CreateBuffer((ulong)rows * (ulong)_w.Rows * 4, GpuBufferKind.Readback, "logits-readback");
    }

    public static ulong WeightBytes(GgufFile f, ModelConfig c, int maxBatch)
    {
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        int rows = Math.Min(MaxRowsPerPass, maxBatch);
        return GpuArena.Footprint((ulong)t.ByteSize) + GpuArena.Footprint((ulong)c.EmbeddingLength * 4) +
               (ulong)rows * (ulong)c.EmbeddingLength * 4 + (ulong)rows * (ulong)t.Ne(1) * 4;
    }

    /// <summary>Weight-arena requests of the head in upload order (output_norm, then the matrix).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c)
    {
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        return [(ulong)c.EmbeddingLength * 4, (ulong)t.ByteSize];
    }

    /// <summary>Whether the head matrix has a GPU kernel (the planner keeps the head on the CPU otherwise).</summary>
    public static bool Supported(GgufFile f, ModelConfig c)
    {
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        return GpuKernels.SupportsMatMul(t.Type) && t.Ne(0) == c.EmbeddingLength &&
               t.Ne(0) % GpuKernels.RowGranularity(t.Type) == 0;
    }

    public bool Tied => _w.Name == "token_embd.weight";

    /// <summary>Writes logits [rows.Length x vocab]. A head matrix with more rows than the vocabulary (padded
    /// output tensors) computes them all; only the first <see cref="ModelConfig.VocabSize"/> of each row are
    /// copied out.</summary>
    public void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits)
    {
        ModelConfig c = _b.Config;
        int stride = _w.Rows;
        int vocab = c.VocabSize;
        int m = rows.Length;
        if (logits.Length < (long)m * vocab)
        {
            throw new ArgumentException($"Logits buffer too small: {logits.Length} < {m} x {vocab}");
        }
        _b.EnsureOnGpu(hidden);
        GpuKernels k = _b.Kernels;
        int perPass = (int)(_normed.Size / ((ulong)c.EmbeddingLength * 4));
        for (int done = 0; done < m;)
        {
            int count = Math.Min(perPass, m - done);
            // Normalize the requested rows into a dense [count x n_embd] block (one dispatch per contiguous run).
            for (int i = 0; i < count;)
            {
                int run = 1;
                while (i + run < count && rows[done + i + run] == rows[done + i] + run)
                {
                    run++;
                }
                int row = rows[done + i];
                if ((uint)row >= (uint)hidden.NTokens)
                {
                    throw new ArgumentOutOfRangeException(nameof(rows), $"row {row} of {hidden.NTokens}");
                }
                k.RmsNorm(_b.Hidden, _norm, _normed.Slice((ulong)i * (ulong)c.EmbeddingLength * 4), run,
                    c.EmbeddingLength, c.RmsEps, row);
                i += run;
            }
            _w.MatMul(k, _normed, count, _logits);
            ulong bytes = (ulong)count * (ulong)stride * 4;
            _b.Device.Copy(_readback.Slice(0, bytes), _logits.Slice(0, bytes));
            long t0 = Cpu.CpuProfiler.Start();
            _b.WaitSpin(_b.Submit("logits"));
            Cpu.CpuProfiler.Stop("gpu.wait-logits", t0);
            if (stride == vocab)
            {
                new ReadOnlySpan<float>(_readback.MappedPointer, count * vocab)
                    .CopyTo(logits.Slice(done * vocab, count * vocab));
            }
            else
            {
                for (int r = 0; r < count; r++)
                {
                    new ReadOnlySpan<float>((float*)_readback.MappedPointer + (long)r * stride, vocab)
                        .CopyTo(logits.Slice((done + r) * vocab, vocab));
                }
            }
            done += count;
        }
    }

    public void Dispose()
    {
        _normed.Dispose();
        _logits.Dispose();
        _readback.Dispose();
    }
}
