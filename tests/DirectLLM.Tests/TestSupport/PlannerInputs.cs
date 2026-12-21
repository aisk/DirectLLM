using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>Synthetic planner inputs: model inventories, a measured cost model and machines.</summary>
internal static class PlannerInputs
{
    /// <summary>A Qwen3-shaped inventory (dense or MoE) with uniform layer sizes.</summary>
    public static ModelInventory Inventory(int layers, bool moe, ulong attn = 100 << 20, ulong ffn = 300 << 20,
        ulong expert = 3 << 20, int experts = 128)
    {
        var c = new ModelConfig
        {
            Architecture = moe ? "qwen3moe" : "qwen3",
            Name = "synthetic",
            LayerCount = layers,
            ContextLength = 32768,
            EmbeddingLength = 2048,
            FeedForwardLength = 6144,
            HeadCount = 32,
            HeadCountKv = 4,
            HeadDim = 128,
            ValueDim = 128,
            RmsEps = 1e-6f,
            RopeFreqBase = 1e6f,
            RopeDims = 128,
            VocabSize = 151936,
            ExpertCount = moe ? experts : 0,
            ExpertUsedCount = moe ? 8 : 0,
            ExpertFeedForwardLength = moe ? 768 : 0,
        };
        return new ModelInventory
        {
            Config = c,
            AttentionBytes = Enumerable.Repeat(attn, layers).ToArray(),
            FfnBytes = Enumerable.Repeat(moe ? 0 : ffn, layers).ToArray(),
            MoeSharedBytes = Enumerable.Repeat(moe ? 1UL << 20 : 0, layers).ToArray(),
            ExpertBytes = Enumerable.Repeat(moe ? expert : 0, layers).ToArray(),
            ExpertSlotBytes = Enumerable.Repeat(moe ? expert + 256 : 0, layers).ToArray(),
            ExpertGpuSupported = Enumerable.Repeat(moe, layers).ToArray(),
            HeadTensorBytes = 250 << 20,
            HeadRows = 151936,
            EmbeddingBytes = 170 << 20,
            FileBytes = 1,
        };
    }

    /// <summary>Qwen3-8B Q4_K_M-shaped: 36 layers of 4096 x 12288, 24 MiB of attention and 86 MiB of FFN each,
    /// a 41 MiB largest stream part.</summary>
    public static ModelInventory Dense8B()
    {
        const int layers = 36;
        var c = new ModelConfig
        {
            Architecture = "qwen3",
            Name = "synthetic-8b",
            LayerCount = layers,
            ContextLength = 40960,
            EmbeddingLength = 4096,
            FeedForwardLength = 12288,
            HeadCount = 32,
            HeadCountKv = 8,
            HeadDim = 128,
            ValueDim = 128,
            RmsEps = 1e-6f,
            RopeFreqBase = 1e6f,
            RopeDims = 128,
            VocabSize = 151936,
        };
        return new ModelInventory
        {
            Config = c,
            AttentionBytes = Enumerable.Repeat(24UL << 20, layers).ToArray(),
            FfnBytes = Enumerable.Repeat(86UL << 20, layers).ToArray(),
            MoeSharedBytes = new ulong[layers],
            ExpertBytes = new ulong[layers],
            ExpertSlotBytes = new ulong[layers],
            ExpertGpuSupported = new bool[layers],
            StreamLayerBytes = Enumerable.Repeat(41UL << 20, layers).ToArray(),
            HeadTensorBytes = 486 << 20,
            HeadRows = 151936,
            EmbeddingBytes = 333 << 20,
            FileBytes = 1,
        };
    }

    /// <summary>Qwen3-30B-A3B-shaped: 48 layers x 128 experts of 3 MiB (18 GiB of experts).</summary>
    public static ModelInventory Moe30B()
    {
        const int layers = 48;
        var c = new ModelConfig
        {
            Architecture = "qwen3moe",
            Name = "synthetic",
            LayerCount = layers,
            ContextLength = 32768,
            EmbeddingLength = 2048,
            FeedForwardLength = 6144,
            HeadCount = 32,
            HeadCountKv = 4,
            HeadDim = 128,
            ValueDim = 128,
            RmsEps = 1e-6f,
            RopeFreqBase = 1e6f,
            RopeDims = 128,
            VocabSize = 151936,
            ExpertCount = 128,
            ExpertUsedCount = 8,
            ExpertFeedForwardLength = 768,
        };
        const ulong expert = 3UL << 20;
        return new ModelInventory
        {
            Config = c,
            AttentionBytes = Enumerable.Repeat(10UL << 20, layers).ToArray(),
            FfnBytes = new ulong[layers],
            MoeSharedBytes = Enumerable.Repeat(1UL << 20, layers).ToArray(),
            ExpertBytes = Enumerable.Repeat(expert, layers).ToArray(),
            ExpertSlotBytes = Enumerable.Repeat(expert + 256, layers).ToArray(),
            ExpertGpuSupported = Enumerable.Repeat(true, layers).ToArray(),
            HeadTensorBytes = 250 << 20,
            HeadRows = 151936,
            EmbeddingBytes = 170 << 20,
            FileBytes = 1,
        };
    }

    /// <summary>Calibrated costs close to the dev machine's (RX 6800, Ryzen 7 5700X).</summary>
    public static readonly CostModel Measured = new()
    {
        VramBandwidth = 405e9,
        CpuBandwidth = 34e9,
        UploadBandwidth = 11e9,
        CopyBandwidth = 14e9,
        SyncSeconds = 60e-6,
        SubmitSeconds = 9e-6,
        DispatchSeconds = 3.7e-6,
        CpuCallSeconds = 65e-6,
        CpuPrefillFlops = 460e9,
        GpuGemmFlops = 8.9e12,
        Calibrated = true,
        Key = "test",
    };

    /// <summary>A machine with <paramref name="vramGiB"/> of VRAM budget (0 = no GPU) and <paramref name="ramGiB"/>
    /// of free RAM; <paramref name="cost"/> defaults to the uncalibrated cost model.</summary>
    public static HardwareInfo Machine(double vramGiB, double ramGiB = 32, CostModel? cost = null) => new()
    {
        Adapter = "test",
        GpuAvailable = vramGiB > 0,
        VramBudget = (ulong)(vramGiB * (1L << 30)),
        RamAvailable = (ulong)(ramGiB * (1L << 30)),
        Cost = cost ?? CostModel.Default,
    };

    /// <summary>The measured costs with a SATA SSD (0.5 GB/s) on D:.</summary>
    public static readonly CostModel SataSsd = Measured with { SsdRandomBandwidth = 0.5e9, SsdSequentialBandwidth = 0.5e9, SsdVolume = "D:\\" };

    public static readonly PlanOptions Ctx4K = new() { ContextSize = 4096, MaxBatch = 256 };

    /// <summary><paramref name="hw"/> whose kernel paths took <paramref name="path"/> for prefill attention (selector
    /// attn-prefill measured it, or kernel=attn-prefill forced it).</summary>
    public static HardwareInfo WithPrefillAttention(this HardwareInfo hw, PrefillAttentionPath path) =>
        hw with { Kernels = hw.Kernels with { Paths = hw.Kernels.Paths with { PrefillAttention = path } } };

    /// <summary><paramref name="t"/> with the debug key kernel=attn-prefill:own or :dml.</summary>
    public static TuningOptions WithPrefillAttention(this TuningOptions t, PrefillAttentionPath path) =>
        t with
        {
            Kernels =
            [
                .. t.Kernels, new Runtime.Selection.KernelForce(Runtime.Selection.AttnPrefillSelector.SelectorId,
                    path == PrefillAttentionPath.Dml ? Runtime.Selection.AttnPrefillSelector.Dml : Runtime.Selection.AttnPrefillSelector.Own),
            ],
        };
}
