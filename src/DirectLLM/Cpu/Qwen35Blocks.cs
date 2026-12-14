using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>The CPU attention blocks of a Qwen3.5 (qwen35) hybrid model, graph as in llama.cpp src/models/qwen35.cpp:
/// the attn_norm pre-norm wrapper (<see cref="CpuPreNormAttention"/>) around <see cref="CpuDeltaNetBody"/> for the
/// recurrent layers and <see cref="CpuGatedAttention"/> (dense) for the others. The FFN is the dense
/// <see cref="CpuFfnBlock"/> or the pre-norm MoE (<see cref="CpuPreNormBlock.Moe"/>); its norm is
/// post_attention_norm.</summary>
internal static class Qwen35Blocks
{
    public static IAttentionBlock CreateCpu(CpuBackend backend, GgufFile f, int layer) =>
        new CpuPreNormAttention(backend, f, layer, backend.Config.Linear!.IsRecurrent(layer)
            ? new CpuDeltaNetBody(backend, f, layer)
            : new CpuGatedAttention(backend, f, layer));
}
