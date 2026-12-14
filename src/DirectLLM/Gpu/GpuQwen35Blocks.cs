using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The GPU attention blocks of a Qwen3.5 (qwen35) hybrid model: the attn_norm pre-norm wrapper
/// (<see cref="GpuPreNormAttention"/>) around <see cref="GpuDeltaNetBody"/> for the recurrent layers and
/// <see cref="GpuGatedAttention"/> (dense) for the others (graph as the CPU blocks in <see cref="Qwen35Blocks"/>). The
/// FFN is <see cref="GpuFfnBlock"/> or the pre-norm MoE (its norm is post_attention_norm).</summary>
internal static class GpuQwen35Blocks
{
    public static IAttentionBlock Create(GpuBackend backend, GgufFile f, int layer) =>
        new GpuPreNormAttention(backend, f, layer, backend.Config.Linear!.IsRecurrent(layer)
            ? () => new GpuDeltaNetBody(backend, f, layer)
            : () => new GpuGatedAttention(backend, f, layer));

    /// <summary>Layer <paramref name="layer"/>'s manifest: the attn_norm pre-norm around the Gated DeltaNet or the
    /// gated attention, the FFN of <paramref name="ffn"/>, and the session state (the recurrent state with its
    /// checkpoints and speculation slots, <see cref="GpuDeltaNetStateLayer.TotalBytesFor"/>, or the KV cache).</summary>
    public static LayerManifest Describe(GgufFile f, ModelConfig c, int layer, BlockManifest ffn)
    {
        bool recurrent = c.Linear!.IsRecurrent(layer);
        BlockManifest body = recurrent ? GpuDeltaNetBody.Manifest(f, c, layer) : GpuGatedAttention.Manifest(f, c, layer);
        return new LayerManifest(layer,
            GpuPreNormBlock.Manifest(c, GpuPreNormBlock.AttentionNorm(layer), body).As(WeightRole.Attention), ffn,
            recurrent ? _ => GpuDeltaNetBody.SessionBytes(c) : context => GpuGatedAttention.SessionBytes(c, context, qsa: false));
    }

    /// <summary>Scratch of the attention parts: the Gated DeltaNet's and the gated attention's.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
        GpuDeltaNetBody.Scratch(c).Concat(GpuGatedAttention.Scratch(c));
}
