using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Cpu;

/// <summary>Builds a <see cref="Transformer"/> with every block on the CPU.</summary>
public static class CpuModel
{
    /// <summary><paramref name="createStore"/>: builds the host expert arena of a MoE model (null = experts from the
    /// mmap).</summary>
    public static Transformer Create(GgufFile file, ModelConfig config, int threads, int maxBatch,
        Func<CpuBackend, ExpertStore?>? createStore = null)
    {
        var backend = new CpuBackend(config, threads);
        ExpertStore? store = null;
        var built = new List<IDisposable>();
        try
        {
            store = config.IsMoe ? createStore?.Invoke(backend) : null;
            var attn = new IAttentionBlock[config.LayerCount];
            var ffn = new IBlockExecutor[config.LayerCount];
            for (int i = 0; i < config.LayerCount; i++)
            {
                attn[i] = new CpuAttnBlock(backend, file, i);
                built.Add(attn[i]);
                ffn[i] = config.IsMoe ? new CpuMoeBlock(backend, file, i, store) : new CpuFfnBlock(backend, file, i);
                built.Add(ffn[i]);
            }
            IDisposable[] owned = store is not null ? [store, backend] : [backend];
            return new Transformer(config, new CpuEmbedding(file), attn, ffn, new CpuOutputHead(backend, file), maxBatch,
                owned)
            {
                ExpertStats = store?.Stats,
            };
        }
        catch
        {
            foreach (IDisposable d in built)
            {
                d.Dispose();
            }
            store?.Dispose();
            backend.Dispose();
            throw;
        }
    }
}
