using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>A weight matrix resident in the GPU weight arena (GGUF layout). Two types are widened on upload, both
/// exactly: BF16 (Qwen4's indexer projections and output mixer) to F32, and Q4_0 (Qwen4's MTP layer) to Q8_0, which
/// has the matvec, GEMM and fused mixer kernels. They are small.</summary>
public readonly unsafe record struct GpuWeight(string Name, GgmlType Type, int Cols, int Rows, GpuBufferRange Range)
{
    public static GpuWeight Upload(GpuBackend b, GgufFile f, string name, int cols, int rows)
    {
        GgufTensor t = f.GetTensor(name);
        if (t.Dims.Length > 2 || t.Ne(0) != cols || t.Ne(1) != rows)
        {
            throw new InvalidDataException($"{name}: expected {cols}x{rows}, got [{string.Join(", ", t.Dims)}]");
        }
        CheckSupported(t, cols);
        return t.Type switch
        {
            GgmlType.BF16 => new GpuWeight(name, GgmlType.F32, cols, rows, b.UploadAsF32(f, t)),
            GgmlType.Q4_0 => UploadColumns(b, f, name, 0, cols, rows),
            _ => new GpuWeight(name, t.Type, cols, rows, b.UploadTensor(f, t)),
        };
    }

    /// <summary>Columns [<paramref name="colStart"/>, colStart + <paramref name="cols"/>) of every row of the
    /// <paramref name="rows"/>-row matrix <paramref name="name"/>, stored as <see cref="StoredType"/>: a matrix that
    /// multiplies one part of a concatenated input (the MTP layer's eh_proj over [embedding; hidden]). The range
    /// must start and end on block boundaries.</summary>
    public static GpuWeight UploadColumns(GpuBackend b, GgufFile f, string name, int colStart, int cols, int rows)
    {
        GgufTensor t = f.GetTensor(name);
        int n = checked((int)t.Ne(0));
        if (t.Dims.Length > 2 || t.Ne(1) != rows || colStart < 0 || cols <= 0 || colStart + cols > n)
        {
            throw new InvalidDataException(
                $"{name}: columns [{colStart}, {colStart + cols}) of {rows} rows, got [{string.Join(", ", t.Dims)}]");
        }
        CheckSupported(t, cols);
        int block = GgmlTypeInfo.BlockSize(t.Type);
        if (colStart % block != 0 || cols % block != 0)
        {
            throw new NotSupportedException($"{name}: columns [{colStart}, {colStart + cols}) split {t.Type} blocks");
        }
        GgmlType stored = StoredType(t.Type);
        long srcRow = GgmlTypeInfo.RowSize(t.Type, n);
        long srcStart = GgmlTypeInfo.RowSize(t.Type, colStart);
        long dstRow = GgmlTypeInfo.RowSize(stored, cols);
        var data = new byte[dstRow * rows];
        float[] widened = t.Type == GgmlType.BF16 ? new float[n] : [];
        byte* src = f.TensorData(t);
        fixed (byte* dst = data)
        fixed (float* w = widened)
        {
            for (long r = 0; r < rows; r++)
            {
                byte* s = src + r * srcRow;
                byte* d = dst + r * dstRow;
                if (t.Type == GgmlType.Q4_0)
                {
                    Q4_0ToQ8_0(s + srcStart, d, cols / 32);
                }
                else if (t.Type == GgmlType.BF16)
                {
                    Quant.Dequant.Row(t.Type, s, w, n);
                    Buffer.MemoryCopy(w + colStart, d, dstRow, dstRow);
                }
                else
                {
                    Buffer.MemoryCopy(s + srcStart, d, dstRow, dstRow);
                }
            }
            string label = colStart == 0 && cols == n ? name : $"{name}[{colStart}:{colStart + cols}]";
            GpuBufferRange range = b.Weights.Allocate((ulong)data.Length, label);
            b.Device.Upload(range, dst, (ulong)data.Length);
            return new GpuWeight(label, stored, cols, rows, range);
        }
    }

    /// <summary>Q4_0 blocks {half d; uint8 qs[16]} to Q8_0 blocks {half d; int8 qs[32]}: the same d, element j the
    /// nibble minus 8 (exact).</summary>
    private static void Q4_0ToQ8_0(byte* src, byte* dst, int blocks)
    {
        for (int i = 0; i < blocks; i++, src += 18, dst += 34)
        {
            dst[0] = src[0];
            dst[1] = src[1];
            for (int j = 0; j < 16; j++)
            {
                int q = src[2 + j];
                dst[2 + j] = (byte)(sbyte)((q & 0xF) - 8);
                dst[18 + j] = (byte)(sbyte)((q >> 4) - 8);
            }
        }
    }

    /// <summary>The type a GGUF type is stored as in VRAM (<see cref="Upload"/>).</summary>
    public static GgmlType StoredType(GgmlType type) => type switch
    {
        GgmlType.BF16 => GgmlType.F32,
        GgmlType.Q4_0 => GgmlType.Q8_0,
        _ => type,
    };

    /// <summary>Arena bytes of <paramref name="t"/> as <see cref="Upload"/> stores it (BF16 widened to F32, Q4_0 to
    /// Q8_0).</summary>
    public static ulong UploadBytes(GgufTensor t) =>
        (ulong)GgmlTypeInfo.RowSize(StoredType(t.Type), t.Ne(0)) * (ulong)(t.ElementCount / t.Ne(0));

    public static void CheckSupported(GgufTensor t, int cols)
    {
        if (Problem(t, cols) is { } problem)
        {
            throw new NotSupportedException(problem);
        }
    }

    /// <summary>Why the GPU matmul kernels cannot use <paramref name="t"/> with rows of <paramref name="cols"/>, or
    /// null when they can.</summary>
    public static string? Problem(GgufTensor t, int cols)
    {
        GgmlType type = StoredType(t.Type);
        if (!GpuKernels.SupportsMatMul(type))
        {
            return $"{t.Name}: weight type {t.Type} has no GPU kernel (F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K)";
        }
        return cols % GpuKernels.RowGranularity(type) != 0
            ? $"{t.Name}: row length {cols} is not a multiple of {GpuKernels.RowGranularity(type)}"
            : null;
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
        CheckShapes(c);
        string p = $"blk.{layer}.";
        _attnNorm = backend.UploadVectors(f, p + "attn_norm", c.EmbeddingLength, p + "attn_norm.weight");
        _qkNorm = backend.UploadVectors(f, p + "attn_qk_norm", c.HeadDim, p + "attn_q_norm.weight", p + "attn_k_norm.weight");
        _wq = GpuWeight.Upload(backend, f, p + "attn_q.weight", c.EmbeddingLength, c.QDim);
        _wk = GpuWeight.Upload(backend, f, p + "attn_k.weight", c.EmbeddingLength, c.KvDim);
        _wv = GpuWeight.Upload(backend, f, p + "attn_v.weight", c.EmbeddingLength, c.KvDim);
        _wo = GpuWeight.Upload(backend, f, p + "attn_output.weight", c.QDim, c.EmbeddingLength);
    }

    /// <summary>Throws when the GPU attention kernels do not cover the config: head dims 64, 128 or 256, and
    /// qk_norm_rope rotates whole heads (a [slot][head_dim] table; only the gated attention rotates part of a
    /// head).</summary>
    public static void CheckShapes(ModelConfig c)
    {
        if (c.HeadDim is not (64 or 128 or 256))
        {
            throw new NotSupportedException($"GPU attention supports head_dim 64, 128 or 256, not {c.HeadDim}");
        }
        if (c.RopeDims != c.HeadDim)
        {
            throw new NotSupportedException($"GPU RoPE needs rope dims == head_dim ({c.RopeDims} vs {c.HeadDim})");
        }
    }

    /// <summary>The block's manifest: its weights in upload order and its decode kernels (norm, q, k, v,
    /// qk_norm_rope, attention split and combine, o).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        return BlockManifest.Of(8,
        [
            WeightSpec.Vectors(c.EmbeddingLength, p + "attn_norm.weight"),
            WeightSpec.Vectors(c.HeadDim, p + "attn_q_norm.weight", p + "attn_k_norm.weight"),
            WeightSpec.Matrix(f, p + "attn_q.weight"),
            WeightSpec.Matrix(f, p + "attn_k.weight"),
            WeightSpec.Matrix(f, p + "attn_v.weight"),
            WeightSpec.Matrix(f, p + "attn_output.weight"),
        ], () => CheckShapes(c)).As(WeightRole.Attention);
    }

    /// <summary>Scratch of the attention parts (this block, <see cref="GpuGatedAttention"/>): Q, K, V, the
    /// attention output and the RoPE table (<see cref="GpuBackend.RopeTable"/>, grown with the context).</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
    [
        ScratchBuffer.PerToken(ScratchNames.Q, c.QDim),
        ScratchBuffer.PerToken(ScratchNames.K, c.KvDim),
        ScratchBuffer.PerToken(ScratchNames.V, c.KvDim),
        ScratchBuffer.PerToken(ScratchNames.Att, c.QDim),
        ScratchBuffer.OfContext(ScratchNames.Rope, (_, context) => (ulong)context * (ulong)c.RopeDims * 4),
    ];

    /// <summary>VRAM of one session's KV cache at <paramref name="contextSize"/> positions.</summary>
    public static ulong SessionBytes(ModelConfig c, int contextSize) => GpuKvLayer.BytesFor(contextSize, c.KvDim);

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
            c.HeadCountKv, c.HeadDim, c.RmsEps, b.Attention.RoundsQuery(n));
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

    /// <summary>The block's manifest: its weights in upload order and its decode kernels (norm, gate, up, silu,
    /// down).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        return BlockManifest.Of(5,
        [
            WeightSpec.Vectors(c.EmbeddingLength, p + c.FfnNormName),
            WeightSpec.Matrix(f, p + "ffn_gate.weight"),
            WeightSpec.Matrix(f, p + "ffn_up.weight"),
            WeightSpec.Matrix(f, p + "ffn_down.weight"),
        ]).As(WeightRole.DenseFfn);
    }

    /// <summary>Scratch: the gate and up activations.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
    [
        ScratchBuffer.PerToken(ScratchNames.Gate, c.FeedForwardLength),
        ScratchBuffer.PerToken(ScratchNames.Up, c.FeedForwardLength),
    ];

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
