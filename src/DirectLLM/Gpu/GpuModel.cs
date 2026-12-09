using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>GPU-specific checks of a model build (the build itself is <c>Runtime.ModelBuilder</c>): which tensors the
/// GPU kernels support, and the warnings after the weights are uploaded.</summary>
public static class GpuModel
{
    /// <summary>Throws when a tensor of the first <paramref name="gpuLayers"/> layers, or of the output head when
    /// <paramref name="headOnGpu"/>, has no GPU kernel. Called before any upload, so an unsupported layer or head fails
    /// fast instead of after loading every layer.</summary>
    public static void CheckSupported(GgufFile file, ModelConfig config, int gpuLayers, bool headOnGpu)
    {
        for (int i = 0; i < gpuLayers; i++)
        {
            CheckLayerTypes(file, config, i);
        }
        if (headOnGpu && config.IsQwen4)
        {
            foreach (string n in new[] { "output_hc_down.weight", "output_hc_up.weight" })
            {
                GgufTensor t = file.GetTensor(n);
                GpuWeight.CheckSupported(t, checked((int)t.Ne(0)));
            }
        }
        if (headOnGpu)
        {
            GgufTensor headTensor = file.FindTensor("output.weight") ?? file.GetTensor("token_embd.weight");
            GpuWeight.CheckSupported(headTensor, config.EmbeddingLength);
            if (headTensor.Ne(1) < config.VocabSize)
            {
                throw new InvalidDataException(
                    $"{headTensor.Name} has {headTensor.Ne(1)} rows, vocabulary has {config.VocabSize}");
            }
        }
    }

    /// <summary>Checks after loading: the weight arena against the plan's simulation, and video memory usage against
    /// the budget (over budget, Windows demotes resources to system memory: a silent performance cliff).</summary>
    internal static IEnumerable<string> LoadWarnings(ulong arenaReserved, ulong arenaPlanned, ulong usage, ulong budget)
    {
        if (arenaReserved > arenaPlanned)
        {
            yield return $"the weight arena reserved {arenaReserved >> 20} MiB, the plan assumed {arenaPlanned >> 20} MiB";
        }
        if (budget > 0 && usage > budget)
        {
            yield return $"video memory usage {usage >> 20} MiB exceeds the budget of {budget >> 20} MiB; Windows " +
                         "may move resources to system memory (slow). Use fewer --gpu-layers or a smaller context";
        }
    }

    private static void CheckLayerTypes(GgufFile file, ModelConfig config, int layer)
    {
        string p = $"blk.{layer}.";
        var names = new List<string>();
        if (config.IsQwen4)
        {
            GpuDeltaNetBlock.CheckShapes(config.Linear!);
            if (config.Qwen4!.IsQsa(layer))
            {
                GpuQsaAttention.CheckIndexer(config);
            }
            if (config.Qwen4.PleLayer == layer)
            {
                GpuPle.CheckShapes(config);
            }
            foreach (string n in GpuQwen4Blocks.MatrixNames(file, config, layer))
            {
                GgufTensor t = file.GetTensor(n);
                GpuWeight.CheckSupported(t, checked((int)t.Ne(0)));
            }
            return;
        }
        if (config.Linear is { } lc)
        {
            GpuDeltaNetBlock.CheckShapes(lc);
            names.AddRange(GpuQwen35Blocks.MatrixNames(file, config, layer));
        }
        else
        {
            names.AddRange(new[] { "attn_q", "attn_k", "attn_v", "attn_output" }.Select(n => p + n + ".weight"));
        }
        names.AddRange((config.IsMoe ? ["ffn_gate_inp"] : new[] { "ffn_gate", "ffn_up", "ffn_down" })
            .Select(n => p + n + ".weight"));
        if (config.HasSharedExpert)
        {
            names.AddRange(GpuSharedExpertBlock.MatrixNames(layer));
        }
        foreach (string n in names)
        {
            GgufTensor t = file.GetTensor(n);
            GpuWeight.CheckSupported(t, checked((int)t.Ne(0)));
        }
    }
}
