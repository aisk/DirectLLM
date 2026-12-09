using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>The CPU blocks of a Qwen4 (qwen4exp) model, graph as in llama.cpp src/models/qwen4exp.cpp. The hidden
/// state is the hyper-connection residual, [n_tokens x hc x n_embd]: hc parallel streams that start as copies of the
/// token embedding. Each block mixes the streams into one n_embd input (<see cref="CpuHcMixer"/>, which replaces the
/// pre-norm), runs the Qwen3.5 body on it (Gated DeltaNet with a sigmoid output gate, gated attention with QSA, MoE
/// with the shared expert) and adds the output back into every stream with its own weight; the final mixer replaces
/// output_norm.</summary>
public static class Qwen4Blocks
{
    public static IAttentionBlock CreateAttention(CpuBackend backend, GgufFile f, int layer) =>
        new CpuQwen4AttnBlock(backend, f, layer);

    /// <param name="store">The host expert arena the experts are read from (null = the mmap).</param>
    public static IBlockExecutor CreateFfn(CpuBackend backend, GgufFile f, int layer, ExpertStore? store = null)
    {
        ModelConfig c = backend.Config;
        if (!c.IsMoe)
        {
            throw new NotSupportedException("Dense Qwen4 (no experts) is not supported yet");
        }
        return new CpuQwen4FfnBlock(backend, f, layer, store);
    }
}
