using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The Qwen3 / Qwen3.5 wrapper around a GPU body: x += body(rms_norm(x)). The norm of
/// <see cref="GpuBackend.Hidden"/> goes to <see cref="GpuBackend.Norm"/>, the body's input; the body adds its output
/// into the hidden state. An FFN or MoE block ends the layer (<see cref="GpuBackend.EndLayer"/> may submit).</summary>
internal class GpuPreNormBlock : IBlockExecutor
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _norm;
    private GpuBodyOutput _output;

    /// <summary>Uploads the norm <paramref name="normTensor"/>, then creates the body (the weight arena is filled in
    /// <see cref="Manifest"/> order: norm first).</summary>
    public GpuPreNormBlock(GpuBackend backend, GgufFile f, int layer, BlockKind kind, string normTensor,
        Func<IGpuBody> body)
    {
        _b = backend;
        Layer = layer;
        Kind = kind;
        _norm = backend.UploadVectors(f, normTensor[..normTensor.LastIndexOf('.')], backend.Config.EmbeddingLength,
            normTensor);
        Body = body();
        _output = new GpuBodyOutput(backend.Hidden);
    }

    public int Layer { get; }
    public BlockKind Kind { get; }
    public string Device => "gpu";
    public IGpuBody Body { get; }

    /// <summary>The FFN or MoE block of layer <paramref name="layer"/> over <paramref name="body"/>, normalized by the
    /// layer's FFN norm (ffn_norm, Qwen3.5's post_attention_norm).</summary>
    public static GpuPreNormBlock Ffn(GpuBackend backend, GgufFile f, int layer, BlockKind kind, Func<IGpuBody> body) =>
        new(backend, f, layer, kind, FfnNorm(backend.Config, layer), body);

    /// <summary>The MoE block of layer <paramref name="layer"/>: the routed experts (<see cref="GpuMoeBody"/>), with
    /// the shared expert when the model has one (<see cref="GpuSharedExpertBody"/>).</summary>
    public static GpuPreNormBlock Moe(GpuBackend backend, GpuMoeShared moe, GgufFile f, int layer) =>
        Ffn(backend, f, layer, BlockKind.Moe, () => GpuSharedExpertBody.CreateMoe(backend, moe, f, layer));

    /// <summary>A pre-norm block's manifest: the norm <paramref name="normTensor"/> and its kernel, then the
    /// body's.</summary>
    public static BlockManifest Manifest(ModelConfig c, string normTensor, BlockManifest body) =>
        BlockManifest.Of(1, [WeightSpec.Vectors(c.EmbeddingLength, normTensor)]).Then(body);

    /// <summary>The FFN norm tensor of layer <paramref name="layer"/> (ffn_norm, Qwen3.5's post_attention_norm).</summary>
    public static string FfnNorm(ModelConfig c, int layer) => $"blk.{layer}.{c.FfnNormName}";

    /// <summary>The attention norm tensor of layer <paramref name="layer"/>.</summary>
    public static string AttentionNorm(int layer) => $"blk.{layer}.attn_norm.weight";

    public void Run(HiddenState hidden, in BlockContext ctx)
    {
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        int n = hidden.NTokens;
        b.EnsureOnGpu(hidden);
        Body.Begin(n, ctx);
        b.Kernels.RmsNorm(b.Hidden, _norm, b.Norm, n, c.EmbeddingLength, c.RmsEps);
        if (!ReferenceEquals(_output.Range.Buffer, b.Hidden))
        {
            _output = new GpuBodyOutput(b.Hidden); // the MTP layer runs on its own hidden state (UseHidden)
        }
        Body.Record(b.Norm, n, ctx, _output, accumulate: true);
        hidden.MarkOnDevice(b);
        Body.End(n, ctx);
        if (Kind != BlockKind.Attention)
        {
            b.EndLayer(n);
        }
    }

    public void Dispose() => Body.Dispose();
}

/// <summary>A pre-norm token mixer (Qwen3.5's gated attention and Gated DeltaNet): the layer's attn_norm, then the
/// body, which also creates the layer's session state.</summary>
internal sealed class GpuPreNormAttention(GpuBackend backend, GgufFile f, int layer, Func<IGpuAttentionBody> body)
    : GpuPreNormBlock(backend, f, layer, BlockKind.Attention, AttentionNorm(layer), body), IAttentionBlock
{
    public IKvLayer CreateKvLayer(int capacity) => ((IGpuAttentionBody)Body).CreateKvLayer(capacity);
}
