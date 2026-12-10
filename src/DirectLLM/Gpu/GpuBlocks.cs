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
        if (Problem(t, cols) is { } problem)
        {
            throw new NotSupportedException(problem);
        }
    }

    /// <summary>Why the GPU matmul kernels cannot use <paramref name="t"/> with rows of <paramref name="cols"/>, or
    /// null when they can.</summary>
    public static string? Problem(GgufTensor t, int cols)
    {
        GgmlType type = t.Type == GgmlType.BF16 ? GgmlType.F32 : t.Type;
        if (!GpuKernels.SupportsMatMul(type))
        {
            return $"{t.Name}: weight type {t.Type} has no GPU kernel (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K)";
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
