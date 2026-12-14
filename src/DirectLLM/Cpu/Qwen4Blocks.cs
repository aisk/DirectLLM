using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>The CPU blocks of a Qwen4 (qwen4exp) model, graph as in llama.cpp src/models/qwen4exp.cpp. The hidden
/// state is the hyper-connection residual, [n_tokens x hc x n_embd]: hc parallel streams that start as copies of the
/// token embedding. Each block is the hyper-connection wrapper (<see cref="CpuHyperConnectionBlock"/>) around the body
/// Qwen3.5 uses under its pre-norm: Gated DeltaNet with a sigmoid output gate, gated attention with QSA as its key
/// selector, MoE with the shared expert. The head's mixer replaces output_norm
/// (<see cref="CpuOutputHead.HyperConnection"/>).</summary>
internal static class Qwen4Blocks
{
    public static IAttentionBlock CreateAttention(CpuBackend backend, GgufFile f, int layer)
    {
        ModelConfig c = backend.Config;
        bool recurrent = c.Linear!.IsRecurrent(layer), isPle = c.Qwen4!.PleLayer == layer;
        if (isPle && !recurrent)
        {
            throw new NotSupportedException($"The n-gram embedding layer {layer} must be a recurrent layer");
        }
        // The n-gram embedding keeps its conv history and last tokens in the DeltaNet layer's state.
        CpuPle? ple = isPle ? new CpuPle(backend, f, layer) : null;
        ICpuAttentionBody body = recurrent
            ? new CpuDeltaNetBody(backend, f, layer, sigmoidGate: true, ple?.StateFloats ?? 0)
            : new CpuGatedAttention(backend, f, layer, new CpuQsaIndexer(backend, f, layer));
        return new CpuHyperConnectionAttention(backend, f, layer, body, ple);
    }

    /// <param name="store">The host expert arena the experts are read from (null = the mmap).</param>
    public static IBlockExecutor CreateFfn(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null)
    {
        if (!backend.Config.IsMoe)
        {
            throw new NotSupportedException("Dense Qwen4 (no experts) is not supported yet");
        }
        return new CpuHyperConnectionBlock(backend, f, layer, BlockKind.Moe, $"blk.{layer}.hc_ffn_",
            CpuSharedExpertBody.CreateMoe(backend, f, layer, store));
    }
}
