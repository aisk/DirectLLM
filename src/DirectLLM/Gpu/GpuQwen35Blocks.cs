using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The GPU attention blocks of a Qwen3.5 (qwen35) hybrid model: the attn_norm pre-norm wrapper
/// (<see cref="GpuPreNormAttention"/>) around <see cref="GpuDeltaNetBody"/> for the recurrent layers and
/// <see cref="GpuGatedAttention"/> (dense) for the others (graph as the CPU blocks in <see cref="Qwen35Blocks"/>). The
/// FFN is <see cref="GpuFfnBlock"/> or the pre-norm MoE (its norm is post_attention_norm).</summary>
public static class GpuQwen35Blocks
{
    public static IAttentionBlock Create(GpuBackend backend, GgufFile f, int layer) =>
        new GpuPreNormAttention(backend, f, layer, backend.Config.Linear!.IsRecurrent(layer)
            ? () => new GpuDeltaNetBody(backend, f, layer)
            : () => new GpuGatedAttention(backend, f, layer));

    /// <summary>Weight bytes (GPU footprint) of layer <paramref name="layer"/>'s attention block.</summary>
    public static ulong WeightBytes(GgufFile f, ModelConfig c, int layer) =>
        ArenaRequests(f, c, layer).Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));

    /// <summary>Weight-arena requests of layer <paramref name="layer"/>'s attention block in upload order: the norm,
    /// then the body.</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, int layer) =>
        GpuPreNormBlock.ArenaRequests(c, c.Linear!.IsRecurrent(layer)
            ? GpuDeltaNetBody.ArenaRequests(f, c, layer)
            : GpuGatedAttention.ArenaRequests(f, c, layer));

    /// <summary>Matrix tensors of layer <paramref name="layer"/>'s attention block (for the GPU type check).</summary>
    public static IEnumerable<string> MatrixNames(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        if (!c.Linear!.IsRecurrent(layer))
        {
            return new[] { "attn_q", "attn_k", "attn_v", "attn_output" }.Select(n => p + n + ".weight");
        }
        return new[] { "attn_qkv_gate", "attn_qkv", "attn_gate", "ssm_beta_alpha", "ssm_beta", "ssm_alpha", "ssm_out" }
            .Select(n => p + n + ".weight").Where(n => f.FindTensor(n) is not null);
    }

    /// <summary>VRAM of one session's state for layer <paramref name="layer"/>: the KV cache of a full-attention
    /// layer, or the recurrent state with its checkpoints (<see cref="DeltaNetStateLayer.MaxCheckpoints"/>) of a
    /// Gated DeltaNet layer.</summary>
    public static ulong SessionBytes(ModelConfig c, int layer, int contextSize) =>
        c.Linear!.IsRecurrent(layer)
            ? GpuDeltaNetStateLayer.TotalBytesFor(c.Linear)
            : GpuKvLayer.BytesFor(contextSize, c.KvDim);
}
