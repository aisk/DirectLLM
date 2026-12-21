using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>The Qwen3 MoE / Qwen3.5 wrapper around a CPU body (as <see cref="Gpu.GpuPreNormBlock"/> on the GPU):
/// x += body(rms_norm(x)). The body adds its output into the hidden state, which it also reads as the residual.</summary>
internal unsafe class CpuPreNormBlock : IBlockExecutor
{
    private readonly CpuBackend _b;
    private readonly float* _norm;
    private readonly CpuStep? _prefetch;

    /// <param name="normTensor">The norm in front of the body.</param>
    /// <param name="prefetch">The step a one-token batch announces before the norm, so idle threads prefetch the
    /// next one meanwhile (<see cref="CpuBackend.PrefetchNext"/>; null: none).</param>
    public CpuPreNormBlock(CpuBackend backend, GgufFile f, int layer, BlockKind kind, string normTensor, ICpuBody body,
        CpuStep? prefetch = null)
    {
        _b = backend;
        Layer = layer;
        Kind = kind;
        _norm = CpuBlockUtil.F32Vector(f, normTensor, backend.Config.EmbeddingLength);
        _prefetch = prefetch;
        Body = body;
    }

    public int Layer { get; }
    public BlockKind Kind { get; }
    public string Device => "cpu";
    public ICpuBody Body { get; }

    /// <summary>The MoE block of layer <paramref name="layer"/> under the layer's FFN norm (ffn_norm, Qwen3.5's
    /// post_attention_norm): the routed experts, with the shared expert when the model has one
    /// (<see cref="CpuSharedExpertBody.CreateMoe"/>). The experts come from <paramref name="store"/> (null: the
    /// mmap).</summary>
    public static CpuPreNormBlock Moe(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null) =>
        new(backend, f, layer, BlockKind.Moe, $"blk.{layer}.{backend.Config.FfnNormName}",
            CpuSharedExpertBody.CreateMoe(backend, f, layer, store), CpuStep.FfnIn);

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        int n = hidden.NTokens;
        if (n == 1 && _prefetch is { } step)
        {
            _b.PrefetchNext(Layer, step);
        }
        float* norm = Normed(hidden);
        float* x = hidden.Pointer;
        Body.Forward(norm, n, x, accumulate: true, residual: x, ctx);
    }

    /// <summary>The body's input: the hidden state's rows normed (scratch).</summary>
    protected float* Normed(HiddenState hidden)
    {
        ModelConfig c = _b.Config;
        int n = hidden.NTokens, nEmbd = c.EmbeddingLength;
        float* norm = _b.Scratch("norm", (long)n * nEmbd);
        CpuBlockUtil.NormRows(_b.Pool, hidden.Pointer, _norm, norm, n, nEmbd, c.RmsEps);
        return norm;
    }

    public void Dispose() => Body.Dispose();
}

/// <summary>A pre-norm token mixer (Qwen3.5's gated attention and Gated DeltaNet): the layer's attn_norm, then the
/// body, which also creates the layer's session state.</summary>
internal sealed class CpuPreNormAttention(CpuBackend backend, GgufFile f, int layer, ICpuAttentionBody body)
    : CpuPreNormBlock(backend, f, layer, BlockKind.Attention, $"blk.{layer}.attn_norm.weight", body), IKvFillBlock
{
    public IKvLayer CreateKvLayer(int capacity) => ((ICpuAttentionBody)Body).CreateKvLayer(capacity);

    public bool CanFillKv => Body is ICpuKvFillBody;

    public unsafe void FillKv(HiddenState hidden, in BlockContext ctx)
    {
        int n = hidden.NTokens;
        float* norm = Normed(hidden);
        ((ICpuKvFillBody)Body).FillKv(norm, n, ctx);
    }
}
