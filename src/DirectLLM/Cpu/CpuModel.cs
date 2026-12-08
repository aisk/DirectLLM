using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>Builds a <see cref="Transformer"/> with every block on the CPU.</summary>
public static class CpuModel
{
    public static Transformer Create(GgufFile file, ModelConfig config, int threads, int maxBatch)
    {
        var backend = new CpuBackend(config, threads);
        try
        {
            var attn = new IAttentionBlock[config.LayerCount];
            var ffn = new IBlockExecutor[config.LayerCount];
            for (int i = 0; i < config.LayerCount; i++)
            {
                attn[i] = new CpuAttnBlock(backend, file, i);
                ffn[i] = config.IsMoe ? new CpuMoeBlock(backend, file, i) : new CpuFfnBlock(backend, file, i);
            }
            return new Transformer(config, new CpuEmbedding(file), attn, ffn, new CpuOutputHead(backend, file), maxBatch, backend);
        }
        catch
        {
            backend.Dispose();
            throw;
        }
    }
}
