using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Qwen3.5's gated full attention on the GPU (see <see cref="CpuGatedAttnBlock"/>): [q | gate] per head
/// from one projection, QK RMSNorm and partial NEOX RoPE (gated_qk_norm_rope.hlsl), the shared attention kernels
/// (own or DirectML) at head dim 256, then attn * sigmoid(gate) (sigmoid_gate.hlsl) and the output projection with
/// the residual add. The KV cache lives in VRAM (<see cref="GpuKvLayer"/>).</summary>
public sealed class GpuGatedAttnBlock : IAttentionBlock
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _attnNorm, _qkNorm;
    private readonly GpuWeight _wq, _wk, _wv, _wo;

    public int Layer { get; }
    public BlockKind Kind => BlockKind.Attention;
    public string Device => "gpu";

    public GpuGatedAttnBlock(GpuBackend backend, GgufFile f, int layer)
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
        _wq = GpuWeight.Upload(backend, f, p + "attn_q.weight", c.EmbeddingLength, 2 * c.QDim);
        _wk = GpuWeight.Upload(backend, f, p + "attn_k.weight", c.EmbeddingLength, c.KvDim);
        _wv = GpuWeight.Upload(backend, f, p + "attn_v.weight", c.EmbeddingLength, c.KvDim);
        _wo = GpuWeight.Upload(backend, f, p + "attn_output.weight", c.QDim, c.EmbeddingLength);
    }

    /// <summary>Weight-arena requests of this block in upload order (raw bytes).</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer) =>
        GpuAttnBlock.ArenaRequests(f, c, layer);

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
        GpuBackend b = _b;
        GpuKernels k = b.Kernels;
        GpuBuffer qg = b.Qkvz!;
        k.RmsNorm(b.Hidden, _attnNorm, b.Norm, n, c.EmbeddingLength, c.RmsEps);
        _wq.MatMul(k, b.Norm, n, qg);
        _wk.MatMul(k, b.Norm, n, b.K);
        _wv.MatMul(k, b.Norm, n, b.V);
        k.GatedQkNormRope(qg, b.Q, b.K, b.V, _qkNorm, b.RopeTable(kv.Capacity), kv.K, kv.V, n, pos0, c.HeadCount,
            c.HeadCountKv, c.HeadDim, c.RopeDims, c.RmsEps, GpuBackend.RoundQueryLikeCpu && n < 64);
        k.Attention(b.Q, kv.K, kv.V, b.Att, b.Partials, b.AttentionSlots, n, pos0, c.HeadCount, c.HeadCountKv,
            c.HeadDim);
        k.SigmoidGate(qg, b.Att, n, c.QDim, c.HeadDim);
        _wo.MatMul(k, b.Att, n, b.Hidden, accumulate: true);
        hidden.MarkOnDevice(_b);
    }

    public void Dispose()
    {
    }
}
