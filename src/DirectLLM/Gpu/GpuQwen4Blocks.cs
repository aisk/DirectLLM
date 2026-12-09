using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The GPU blocks of a Qwen4 (qwen4exp) model, graph as the CPU blocks in <see cref="Qwen4Blocks"/>. The
/// hidden state is the hyper-connection residual [n x hc x n_embd] in <see cref="GpuBackend.Hidden"/>. Each block is
/// the hyper-connection wrapper (<see cref="GpuHyperConnectionBlock"/>) around the body Qwen3.5 uses under its
/// pre-norm: Gated DeltaNet with a sigmoid gate, gated attention with QSA as its key selector, MoE with the shared
/// expert.</summary>
public static class GpuQwen4Blocks
{
    public static IAttentionBlock CreateAttention(GpuBackend backend, GgufFile f, int layer)
    {
        ModelConfig c = backend.Config;
        bool recurrent = c.Linear!.IsRecurrent(layer), ple = c.Qwen4!.PleLayer == layer;
        if (ple && !recurrent)
        {
            throw new NotSupportedException($"The n-gram embedding layer {layer} must be a recurrent layer");
        }
        // The n-gram embedding keeps its conv history and last tokens in the DeltaNet layer's state.
        return new GpuHyperConnectionAttention(backend, f, layer,
            recurrent
                ? () => new GpuDeltaNetBody(backend, f, layer, sigmoidGate: true, PleStateFloats(c, layer),
                    PleHostInts(c, layer))
                : () => new GpuGatedAttention(backend, f, layer, () => new GpuQsaIndexer(backend, f, layer)),
            ple ? () => new GpuPle(backend, f, layer) : null);
    }

    public static IBlockExecutor CreateFfn(GpuBackend backend, GpuMoeShared moe, GgufFile f, int layer)
    {
        if (!backend.Config.IsMoe)
        {
            throw new NotSupportedException("Dense Qwen4 (no experts) is not supported yet");
        }
        return new GpuHyperConnectionBlock(backend, f, layer, BlockKind.Moe, $"blk.{layer}.hc_ffn_",
            () => GpuSharedExpertBody.CreateMoe(backend, moe, f, layer));
    }

    /// <summary>Layer <paramref name="layer"/>'s manifest, in the order <see cref="CreateAttention"/> and
    /// <see cref="CreateFfn"/> upload: the attention mixer, the DeltaNet or the gated attention with its QSA indexer,
    /// the n-gram embedding on its layer; the FFN mixer and the MoE body. Session state: the recurrent state (with the
    /// n-gram conv history on the PLE layer) times (1 + checkpoints), or K/V with the indexer keys.</summary>
    public static LayerManifest Describe(GgufFile f, ModelConfig c, int layer)
    {
        bool recurrent = c.Linear!.IsRecurrent(layer), ple = c.Qwen4!.PleLayer == layer;
        BlockManifest body = recurrent
            ? GpuDeltaNetBody.Manifest(f, c, layer)
            : GpuGatedAttention.Manifest(f, c, layer).Then(GpuQsaIndexer.Manifest(f, c, layer));
        BlockManifest attention = GpuHyperConnectionBlock.Manifest(f, c, $"blk.{layer}.hc_attn_", body,
            ple ? GpuPle.Manifest(f, c, layer) : null).As(WeightRole.Attention);
        BlockManifest ffn = GpuHyperConnectionBlock.Manifest(f, c, $"blk.{layer}.hc_ffn_",
            GpuSharedExpertBody.MoeManifest(f, c, layer)).As(WeightRole.Router);
        long pleState = PleStateFloats(c, layer);
        return new LayerManifest(layer, attention, ffn, recurrent
            ? _ => GpuDeltaNetBody.SessionBytes(c, pleState)
            : context => GpuGatedAttention.SessionBytes(c, context, qsa: true));
    }

    /// <summary>The output head's manifest: its mixer, then the output matrix.</summary>
    public static BlockManifest DescribeHead(GgufFile f, ModelConfig c) => GpuOutputHead.HyperConnectionManifest(f, c);

    /// <summary>Scratch of every Qwen4 part: the hyper-connection wrappers (and the head's mixer), the DeltaNet, the
    /// gated attention with its indexer, the n-gram embedding and the MoE body.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
        GpuHyperConnectionBlock.Scratch(c)
            .Concat(GpuDeltaNetBody.Scratch(c))
            .Concat(GpuGatedAttention.Scratch(c))
            .Concat(GpuQsaIndexer.Scratch(c))
            .Concat(c.Qwen4!.HasPle ? GpuPle.Scratch(c) : [])
            .Concat(GpuSharedExpertBody.MoeScratch(c));

    /// <summary>VRAM floats of the n-gram conv history on layer <paramref name="layer"/> (0 elsewhere).</summary>
    public static long PleStateFloats(ModelConfig c, int layer) =>
        c.Qwen4!.PleLayer == layer ? (long)c.Qwen4.PleConvHistory * c.HiddenWidth : 0;

    /// <summary>Host ints of the n-gram embedding's state on layer <paramref name="layer"/> (0 elsewhere): the last
    /// ngram_size - 1 token ids (+ 1, 0 = none).</summary>
    public static int PleHostInts(ModelConfig c, int layer) =>
        c.Qwen4!.PleLayer == layer ? c.Qwen4.PleNgramSize - 1 : 0;
}
