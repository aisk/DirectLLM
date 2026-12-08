using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>How a model was placed: the first <see cref="GpuLayers"/> layers on the GPU, the rest on the CPU, and
/// the output head on the GPU only when every layer is (like llama.cpp's -ngl).</summary>
public sealed record GpuPlacement(int GpuLayers, int LayerCount, bool HeadOnGpu, bool MoeOnCpu, ulong WeightBytes,
    ulong KvBytes, ulong ScratchBytes, ulong AvailableBytes, string Adapter)
{
    public ulong TotalBytes => WeightBytes + KvBytes + ScratchBytes;

    public override string ToString() =>
        $"{GpuLayers}/{LayerCount} layers on {Adapter}{(HeadOnGpu ? " + output head" : "")}" +
        $"{(MoeOnCpu && GpuLayers > 0 ? " (MoE FFN on CPU)" : "")}: weights {WeightBytes >> 20} MiB, KV {KvBytes >> 20} MiB, " +
        $"scratch {ScratchBytes >> 20} MiB of {AvailableBytes >> 20} MiB available";
}

/// <summary>Builds a <see cref="Transformer"/> with a GPU prefix of layers and a CPU suffix (static placement,
/// device-owned KV). Weights for GPU layers are uploaded once into VRAM arenas.</summary>
public static class GpuModel
{
    /// <summary>Fraction of the free VRAM budget the planner may use.</summary>
    public const double BudgetFraction = 0.92;

    /// <summary>Free VRAM the planner always leaves (desktop composition, driver allocations). Filling the budget to
    /// within a few percent makes the OS demote resources to system memory, which costs more than running the layers
    /// on the CPU (measured: 19/36 8B layers in a 2.8 GiB budget decoded at 6 tok/s, 16 layers at 10 tok/s).</summary>
    public const ulong ReserveBytes = 512UL << 20;

    private static ulong Usable(ulong free) =>
        Math.Min((ulong)(free * BudgetFraction), free > ReserveBytes ? free - ReserveBytes : 0);

    public sealed record Options
    {
        /// <summary>Layers on the GPU; -1 = all (reduced automatically when they do not fit).</summary>
        public int GpuLayers { get; init; } = -1;

        public int AdapterIndex { get; init; } = -1;

        /// <summary>VRAM to occupy before planning, to simulate a smaller card.</summary>
        public long VramHog { get; init; }

        public int MaxBatch { get; init; } = 256;

        public int ContextSize { get; init; } = 4096;

        public int Threads { get; init; }

        public Action<string>? Log { get; init; }
    }

    public static Transformer Create(GgufFile file, ModelConfig config, Options options, out GpuPlacement placement)
    {
        Action<string> log = options.Log ?? (_ => { });
        int threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
        var device = new GpuDevice(new GpuDeviceOptions { AdapterIndex = options.AdapterIndex });
        IDisposable? hog = null;
        GpuBackend? gpu = null;
        CpuBackend? cpu = null;
        var built = new List<IDisposable>();
        try
        {
            if (options.VramHog > 0)
            {
                hog = device.HoldVideoMemory((ulong)options.VramHog);
            }
            placement = Plan(file, config, options, device);
            log($"GPU: {placement}");
            if (placement.GpuLayers == 0)
            {
                hog?.Dispose();
                hog = null;
                device.Dispose();
                return CpuModel.Create(file, config, threads, options.MaxBatch);
            }

            gpu = new GpuBackend(device, config, options.MaxBatch, hog);
            hog = null; // owned by the backend now
            cpu = new CpuBackend(config, threads);
            int n = placement.GpuLayers;
            ulong expected = 0;
            for (int i = 0; i < n; i++)
            {
                expected += GpuAttnBlock.WeightBytes(file, i) + (config.IsMoe ? 0 : GpuFfnBlock.WeightBytes(file, i));
            }
            gpu.Weights.ExpectedBytes = expected + (placement.HeadOnGpu
                ? GpuArena.Footprint((ulong)(file.FindTensor("output.weight") ?? file.GetTensor("token_embd.weight")).ByteSize) +
                  GpuArena.Footprint((ulong)config.EmbeddingLength * 4)
                : 0);

            var attn = new IAttentionBlock[config.LayerCount];
            var ffn = new IBlockExecutor[config.LayerCount];
            for (int i = 0; i < config.LayerCount; i++)
            {
                bool onGpu = i < n;
                attn[i] = onGpu ? new GpuAttnBlock(gpu, file, i) : new CpuAttnBlock(cpu, file, i);
                built.Add(attn[i]);
                ffn[i] = config.IsMoe ? new CpuMoeBlock(cpu, file, i)
                    : onGpu ? new GpuFfnBlock(gpu, file, i)
                    : new CpuFfnBlock(cpu, file, i);
                built.Add(ffn[i]);
            }
            IOutputHead head = placement.HeadOnGpu ? new GpuOutputHead(gpu, file) : new CpuOutputHead(cpu, file);
            built.Add(head);
            // Wait for the weight uploads before the first forward (and to surface errors here).
            device.Wait(device.LastSubmittedFence);
            (ulong usage, ulong budget, _) = device.VideoMemory();
            log($"GPU: uploaded {gpu.Weights.AllocatedBytes >> 20} MiB of weights; video memory {usage >> 20}/{budget >> 20} MiB");
            // Disposal order: blocks (by the Transformer), then the CPU backend, then the GPU backend (device last).
            return new Transformer(config, new CpuEmbedding(file), attn, ffn, head, options.MaxBatch, cpu, gpu);
        }
        catch
        {
            foreach (IDisposable d in built)
            {
                d.Dispose();
            }
            cpu?.Dispose();
            if (gpu is not null)
            {
                gpu.Dispose();
            }
            else
            {
                hog?.Dispose();
                device.Dispose();
            }
            throw;
        }
    }

    /// <summary>Decide how many layers go to the GPU so weights, KV and scratch fit the free VRAM budget.</summary>
    public static GpuPlacement Plan(GgufFile file, ModelConfig config, Options options, GpuDevice device)
    {
        int layers = config.LayerCount;
        int maxBatch = Math.Max(1, options.MaxBatch);
        ulong kvPerLayer = GpuKvLayer.BytesFor(options.ContextSize, config.KvDim);
        ulong scratch = GpuBackend.ScratchBytes(config, maxBatch) +
                        (ulong)options.ContextSize * (ulong)config.HeadDim * 4 + // rope table
                        (2UL << 20) * 4;                                       // staging, rounding
        var perLayer = new ulong[layers];
        for (int i = 0; i < layers; i++)
        {
            perLayer[i] = GpuAttnBlock.WeightBytes(file, i) + (config.IsMoe ? 0 : GpuFfnBlock.WeightBytes(file, i));
            CheckLayerTypes(file, config, i);
        }
        ulong head = GpuOutputHead.WeightBytes(file, config, maxBatch);

        (ulong usage, ulong budget, _) = device.VideoMemory();
        ulong available = budget > usage ? Usable(budget - usage) : 0;
        if (budget == 0)
        {
            available = Usable(device.DedicatedVideoMemory);
        }

        ulong Need(int n, bool withHead)
        {
            ulong w = 0;
            for (int i = 0; i < n; i++)
            {
                w += perLayer[i];
            }
            return w + (ulong)n * kvPerLayer + scratch + (withHead ? head : 0);
        }

        int requested = options.GpuLayers < 0 ? layers : Math.Min(options.GpuLayers, layers);
        int count = requested;
        if (Need(count, count == layers) > available)
        {
            if (options.GpuLayers >= 0)
            {
                int fit = 0;
                while (fit < layers && Need(fit + 1, fit + 1 == layers) <= available)
                {
                    fit++;
                }
                throw new OutOfVideoMemoryException(
                    $"{requested} GPU layers need {Need(requested, requested == layers) >> 20} MiB of video memory, " +
                    $"{available >> 20} MiB are available; at most {fit} layers fit (--gpu-layers {fit})");
            }
            count = 0;
            while (count < layers && Need(count + 1, count + 1 == layers) <= available)
            {
                count++;
            }
        }
        bool headOnGpu = count == layers;
        ulong weights = 0;
        for (int i = 0; i < count; i++)
        {
            weights += perLayer[i];
        }
        if (headOnGpu)
        {
            weights += head;
        }
        return new GpuPlacement(count, layers, headOnGpu, config.IsMoe, weights, (ulong)count * kvPerLayer,
            count > 0 ? scratch : 0, available, device.AdapterName);
    }

    private static void CheckLayerTypes(GgufFile file, ModelConfig config, int layer)
    {
        string p = $"blk.{layer}.";
        var names = new List<string> { "attn_q", "attn_k", "attn_v", "attn_output" };
        if (!config.IsMoe)
        {
            names.AddRange(["ffn_gate", "ffn_up", "ffn_down"]);
        }
        foreach (string n in names)
        {
            GgufTensor t = file.GetTensor(p + n + ".weight");
            GpuWeight.CheckSupported(t, checked((int)t.Ne(0)));
        }
    }
}
