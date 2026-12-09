using System.Runtime.InteropServices;
using System.Text;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>Bytes per tensor class, read from GGUF headers only (no weights are touched). GPU sizes include the
/// weight arena's padding (<see cref="GpuArena.Footprint"/>), so they match what the GPU blocks allocate.</summary>
public sealed record ModelInventory
{
    public required ModelConfig Config { get; init; }

    /// <summary>Attention weights + norms per layer (GPU footprint).</summary>
    public required ulong[] AttentionBytes { get; init; }

    /// <summary>Dense FFN weights + norm per layer (GPU footprint; 0 for MoE).</summary>
    public required ulong[] FfnBytes { get; init; }

    /// <summary>MoE norm + router per layer (GPU footprint; 0 for dense).</summary>
    public required ulong[] MoeSharedBytes { get; init; }

    /// <summary>Bytes of one routed expert (gate + up + down) per layer, in the file.</summary>
    public required ulong[] ExpertBytes { get; init; }

    /// <summary>VRAM slot stride of one expert per layer (<see cref="ExpertSlotLayout.SlotBytes"/>).</summary>
    public required ulong[] ExpertSlotBytes { get; init; }

    /// <summary>Whether the GPU expert kernels support each layer's expert types.</summary>
    public required bool[] ExpertGpuSupported { get; init; }

    /// <summary>Output head tensor (output.weight, or token_embd when tied) bytes and rows.</summary>
    public required ulong HeadTensorBytes { get; init; }

    public required int HeadRows { get; init; }

    public required ulong EmbeddingBytes { get; init; }

    public required ulong FileBytes { get; init; }

    /// <summary>Weight-arena requests (raw tensor bytes, in upload order) per layer: attention, then dense FFN or MoE
    /// norm + router. With <see cref="HeadArenaRequests"/> the solver simulates the arena
    /// (<see cref="GpuArena.Simulate"/>) instead of summing <see cref="AttentionBytes"/> etc., which counts the
    /// space wasted at the end of each 1 GiB chunk. Null: sum the footprints.</summary>
    public ulong[][]? LayerArenaRequests { get; init; }

    /// <summary>Arena requests of the output head (output_norm, matrix), uploaded after every layer.</summary>
    public ulong[]? HeadArenaRequests { get; init; }

    /// <summary>Whether the output head's matrix type has a GPU kernel.</summary>
    public bool HeadGpuSupported { get; init; } = true;

    public int Layers => Config.LayerCount;

    /// <summary>VRAM of the weight arena holding the first <paramref name="gpuLayers"/> layers (and the head):
    /// simulated chunking when the request lists are known, else the sum of footprints.</summary>
    public ulong ArenaBytes(int gpuLayers, bool withHead)
    {
        if (LayerArenaRequests is { } layers && HeadArenaRequests is { } head)
        {
            if (gpuLayers == 0 && !withHead)
            {
                return 0;
            }
            IEnumerable<ulong> requests = layers.Take(gpuLayers).SelectMany(r => r);
            return GpuArena.Simulate(withHead ? requests.Concat(head) : requests);
        }
        ulong w = 0;
        for (int i = 0; i < gpuLayers; i++)
        {
            w += AttentionBytes[i] + FfnBytes[i] + MoeSharedBytes[i];
        }
        if (withHead)
        {
            w += GpuArena.Footprint(HeadTensorBytes) + GpuArena.Footprint((ulong)Config.EmbeddingLength * 4);
        }
        return w;
    }

    /// <summary>The head's VRAM besides its arena weights: the normalized-rows and logits buffers.</summary>
    public ulong HeadBufferBytes(int maxBatch)
    {
        int rows = Math.Min(32, Math.Max(1, maxBatch));
        return (ulong)rows * (ulong)Config.EmbeddingLength * 4 + (ulong)rows * (ulong)HeadRows * 4;
    }

    public ulong TotalExpertBytes => (ulong)Config.ExpertCount * ExpertBytes.Aggregate(0UL, (s, b) => s + b);

    public static ModelInventory FromGguf(GgufFile f)
    {
        ModelConfig c = ModelConfig.FromGguf(f);
        int n = c.LayerCount;
        var attn = new ulong[n];
        var ffn = new ulong[n];
        var moe = new ulong[n];
        var expert = new ulong[n];
        var slot = new ulong[n];
        var supported = new bool[n];
        var requests = new ulong[n][];
        for (int i = 0; i < n; i++)
        {
            attn[i] = GpuAttnBlock.WeightBytes(f, i);
            requests[i] = GpuAttnBlock.ArenaRequests(f, c, i)
                .Concat(c.IsMoe ? GpuMoeBlock.ArenaRequests(f, c, i) : GpuFfnBlock.ArenaRequests(f, c, i)).ToArray();
            if (c.IsMoe)
            {
                moe[i] = GpuMoeBlock.SharedWeightBytes(f, i);
                ExpertSlotLayout l = ExpertSlotLayout.Of(f, i, c);
                expert[i] = l.Bytes;
                slot[i] = l.SlotBytes;
                supported[i] = l.GpuSupported(c);
            }
            else
            {
                ffn[i] = GpuFfnBlock.WeightBytes(f, i);
            }
        }
        GgufTensor head = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        return new ModelInventory
        {
            Config = c,
            AttentionBytes = attn,
            FfnBytes = ffn,
            MoeSharedBytes = moe,
            ExpertBytes = expert,
            ExpertSlotBytes = slot,
            ExpertGpuSupported = supported,
            HeadTensorBytes = (ulong)head.ByteSize,
            HeadRows = checked((int)head.Ne(1)),
            EmbeddingBytes = (ulong)f.GetTensor("token_embd.weight").ByteSize,
            FileBytes = (ulong)new FileInfo(f.Path).Length,
            LayerArenaRequests = requests,
            HeadArenaRequests = GpuOutputHead.ArenaRequests(f, c).ToArray(),
            HeadGpuSupported = GpuOutputHead.Supported(f, c),
        };
    }

    /// <summary>Output head VRAM: weights, norm and the logits/normalized-row buffers (as <see cref="GpuOutputHead"/>).</summary>
    public ulong HeadGpuBytes(int maxBatch)
    {
        int rows = Math.Min(32, Math.Max(1, maxBatch));
        return GpuArena.Footprint(HeadTensorBytes) + GpuArena.Footprint((ulong)Config.EmbeddingLength * 4) +
               (ulong)rows * (ulong)Config.EmbeddingLength * 4 + (ulong)rows * (ulong)HeadRows * 4;
    }

    /// <summary>Largest expert (gate + up + down) of any layer: the host arena's slot size.</summary>
    public ulong MaxExpertBytes => ExpertBytes.Length > 0 ? ExpertBytes.Max() : 0;

    /// <summary>Weight bytes read per decoded token by layer <paramref name="i"/> (attention + dense FFN or router +
    /// k experts).</summary>
    public ulong ActiveBytes(int i) => AttentionBytes[i] + FfnBytes[i] + MoeSharedBytes[i] +
                                       (ulong)Config.ExpertUsedCount * ExpertBytes[i];
}

/// <summary>What the planner knows about the machine.</summary>
public sealed record HardwareInfo
{
    public string Adapter { get; init; } = "none";
    public bool GpuAvailable { get; init; }

    /// <summary>DXGI local budget and current usage (0 when unknown).</summary>
    public ulong VramBudget { get; init; }
    public ulong VramUsage { get; init; }
    public ulong DedicatedVram { get; init; }
    public ulong RamAvailable { get; init; }
    public ulong RamTotal { get; init; }

    /// <summary>Inputs of the decode cost model: measured (<see cref="HardwareCalibration"/>) or the defaults.</summary>
    public CostModel Cost { get; init; } = CostModel.Default;

    /// <summary>VRAM the planner may fill: min(92% of the free budget, free - 512 MiB). Filling the budget makes
    /// Windows demote resources to system memory (measured: 6 vs 10 tok/s), a cliff rather than an error.</summary>
    public ulong UsableVram
    {
        get
        {
            ulong free = VramBudget > 0 ? (VramBudget > VramUsage ? VramBudget - VramUsage : 0) : DedicatedVram;
            return Math.Min((ulong)(free * PlacementSolver.BudgetFraction),
                free > PlacementSolver.ReserveBytes ? free - PlacementSolver.ReserveBytes : 0);
        }
    }

    /// <summary>Probes RAM, and VRAM through <paramref name="device"/> (after any hog it holds), and loads the cached
    /// calibration for this device and <paramref name="threads"/> CPU threads (0 = default), if any, with the SSD
    /// rates of the volume holding <paramref name="modelPath"/> (when measured there).</summary>
    public static HardwareInfo Probe(GpuDevice? device, int threads = 0, string? modelPath = null)
    {
        (ulong avail, ulong total) = Memory();
        CostModel cost = HardwareCalibration.WithSsdOf(
            HardwareCalibration.LoadOrDefault(device, threads > 0 ? threads : Cpu.CpuThreadPool.DefaultThreads), modelPath);
        if (device is null)
        {
            return new HardwareInfo { RamAvailable = avail, RamTotal = total, Cost = cost };
        }
        (ulong usage, ulong budget, _) = device.VideoMemory();
        return new HardwareInfo
        {
            Adapter = device.AdapterName,
            GpuAvailable = true,
            VramBudget = budget,
            VramUsage = usage,
            DedicatedVram = device.DedicatedVideoMemory,
            RamAvailable = avail,
            RamTotal = total,
            Cost = cost,
        };
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint Length;
        public uint MemoryLoad;
        public ulong TotalPhys;
        public ulong AvailPhys;
        public ulong TotalPageFile;
        public ulong AvailPageFile;
        public ulong TotalVirtual;
        public ulong AvailVirtual;
        public ulong AvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx status);

    private static (ulong Available, ulong Total) Memory()
    {
        var s = new MemoryStatusEx { Length = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        return OperatingSystem.IsWindows() && GlobalMemoryStatusEx(ref s) ? (s.AvailPhys, s.TotalPhys) : (0, 0);
    }
}

public sealed record PlanOptions
{
    /// <summary>Layers on the GPU, from the first; -1 = as many as fit.</summary>
    public int GpuLayers { get; init; } = -1;

    public int ContextSize { get; init; } = 4096;

    public int MaxBatch { get; init; } = 256;

    /// <summary>Force an expert mode for GPU MoE layers (null = solver decides).</summary>
    public ExpertMode? ExpertMode { get; init; }

    /// <summary>Cap on expert cache slots (0 = as many as fit).</summary>
    public int MaxExpertSlots { get; init; }

    public ExpertMissPolicy DecodeMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

    /// <summary>Sessions whose KV caches the plan reserves VRAM for (each session has its own).</summary>
    public int Sessions { get; init; } = 1;

    /// <summary>Host copy of the routed experts: mmap, arena, or decided by the solver.</summary>
    public ExpertSource ExpertSource { get; init; } = ExpertSource.Auto;

    /// <summary>Bytes of host RAM for the expert arena (0 = automatic). Setting it selects the arena unless the mmap
    /// is forced; with it a machine with less RAM can be simulated (reads bypass the page cache).</summary>
    public long RamBudget { get; init; }
}

/// <summary>The solver's decision. Dense: the first <see cref="GpuLayers"/> layers on the GPU (like -ngl), the head
/// too when all are. MoE: GPU layers keep attention, norms and router resident; their routed experts are resident,
/// cached in <see cref="ExpertSlots"/> VRAM slots, or computed on the CPU (<see cref="ExpertMode"/>).</summary>
public sealed record PlacementPlan
{
    public required int GpuLayers { get; init; }
    public required int LayerCount { get; init; }
    public required bool HeadOnGpu { get; init; }
    public required bool IsMoe { get; init; }
    public required ExpertMode ExpertMode { get; init; }
    public required int ExpertSlots { get; init; }
    public required ulong ExpertSlotBytes { get; init; }

    /// <summary>VRAM: resident non-expert weights (incl. head), experts, KV, scratch, and what was available.</summary>
    public required ulong WeightBytes { get; init; }
    public required ulong ExpertVramBytes { get; init; }
    public required ulong KvBytes { get; init; }
    public required ulong ScratchBytes { get; init; }
    public required ulong AvailableBytes { get; init; }

    /// <summary>Bytes of the model the CPU reads from RAM (page cache of the mmap): CPU layers, embeddings, head when
    /// on the CPU, and the experts not in VRAM.</summary>
    public required ulong RamBytes { get; init; }

    public required string Adapter { get; init; }

    /// <summary>Estimated decode hit rate of the expert cache (<see cref="PlacementSolver.EstimateHitRate"/>).</summary>
    public required double EstimatedHitRate { get; init; }

    /// <summary>Estimated bytes per decoded token: read from VRAM, uploaded over PCIe, read by the CPU from RAM.</summary>
    public required ulong VramReadPerToken { get; init; }
    public required ulong PcieBytesPerToken { get; init; }
    public required ulong RamReadPerToken { get; init; }

    /// <summary>Cost-model decode estimates (tokens/s) for this plan and for running everything on the CPU.</summary>
    public required double EstimatedTokensPerSecond { get; init; }
    public required double EstimatedCpuTokensPerSecond { get; init; }

    /// <summary>The cost model inputs the estimates used (calibrated or defaults).</summary>
    public CostModel CostModel { get; init; } = CostModel.Default;

    /// <summary>Where the host copy of the routed experts lives (Mmap for dense models).</summary>
    public ExpertSource ExpertSource { get; init; } = ExpertSource.Mmap;

    /// <summary>Host expert arena slots and slot size (Arena source).</summary>
    public int ArenaSlots { get; init; }
    public ulong ArenaSlotBytes { get; init; }
    public ulong ArenaBytes => (ulong)ArenaSlots * ArenaSlotBytes;

    /// <summary>Routed expert bytes the host tiers back (every expert not resident in VRAM).</summary>
    public ulong HostExpertBytes { get; init; }

    /// <summary>Estimated share of the decode expert lookups that reach the host and are served from RAM (arena or
    /// page cache) rather than the SSD.</summary>
    public double EstimatedRamHitRate { get; init; } = 1;

    /// <summary>Estimated bytes read from the SSD per decoded token (expert misses of every tier).</summary>
    public ulong SsdReadPerToken { get; init; }

    /// <summary>Remarks of the solver (e.g. a RAM budget raised to the minimum).</summary>
    public IReadOnlyList<string> Notes { get; init; } = [];

    public bool GpuBeatsCpu => GpuLayers > 0 && EstimatedTokensPerSecond > EstimatedCpuTokensPerSecond;

    public ulong TotalBytes => WeightBytes + ExpertVramBytes + KvBytes + ScratchBytes;

    /// <summary>The old one-line summary.</summary>
    public override string ToString() =>
        $"{GpuLayers}/{LayerCount} layers on {Adapter}{(HeadOnGpu ? " + output head" : "")}" +
        (IsMoe && GpuLayers > 0 ? $", experts {ExpertModeText}" : "") +
        $": weights {WeightBytes >> 20} MiB, {(ExpertVramBytes > 0 ? $"experts {ExpertVramBytes >> 20} MiB, " : "")}" +
        $"KV {KvBytes >> 20} MiB, scratch {ScratchBytes >> 20} MiB of {AvailableBytes >> 20} MiB available";

    public string ExpertModeText => ExpertMode switch
    {
        ExpertMode.Resident => "resident",
        ExpertMode.Cache => $"cached ({ExpertSlots} slots)",
        _ => "on CPU",
    };

    public string Describe()
    {
        static string M(ulong b) => $"{b / (1024.0 * 1024):F0} MiB";
        var s = new StringBuilder();
        s.AppendLine($"GPU: {Adapter}, {M(AvailableBytes)} usable VRAM");
        s.AppendLine($"Layers: {GpuLayers}/{LayerCount} on GPU{(HeadOnGpu ? ", output head on GPU" : ", output head on CPU")}");
        if (IsMoe)
        {
            s.AppendLine($"Experts: {ExpertModeText}" + (ExpertMode == ExpertMode.Cache
                ? $", slot {ExpertSlotBytes / 1024} KiB, est. decode hit rate {EstimatedHitRate:P0}" : ""));
        }
        s.AppendLine($"VRAM: weights {M(WeightBytes)}, experts {M(ExpertVramBytes)}, KV {M(KvBytes)}, scratch {M(ScratchBytes)} = {M(TotalBytes)}");
        s.AppendLine($"RAM (mmap page cache): {M(RamBytes - (ExpertSource == ExpertSource.Arena ? HostExpertBytes : 0))} " +
                     "read by the CPU or copied on demand");
        if (IsMoe && HostExpertBytes > 0)
        {
            s.AppendLine(ExpertSource == ExpertSource.Arena
                ? $"RAM arena: {ArenaSlots} slots of {ArenaSlotBytes / 1024} KiB = {M(ArenaBytes)} for {M(HostExpertBytes)} of experts, " +
                  $"est. hit rate {EstimatedRamHitRate:P0} of the host lookups"
                : $"Experts on the host: {M(HostExpertBytes)} through the mmap (page cache), est. hit rate {EstimatedRamHitRate:P0}");
            s.AppendLine($"SSD: est. {M(SsdReadPerToken)} per decoded token at {CostModel.SsdRandomBandwidth / 1e6:F0} MB/s " +
                         $"= {SsdReadPerToken / CostModel.SsdRandomBandwidth * 1e3:F1} ms" +
                         (ExpertSource == ExpertSource.Arena ? " (unbuffered reads)" : ""));
        }
        foreach (string note in Notes)
        {
            s.AppendLine("Note: " + note);
        }
        s.AppendLine($"Per decoded token: VRAM read {M(VramReadPerToken)}, PCIe upload {M(PcieBytesPerToken)}, RAM read {M(RamReadPerToken)}");
        s.AppendLine($"Cost model: {CostModel}");
        s.Append($"Estimated decode: {EstimatedTokensPerSecond:F1} tok/s (CPU only: {EstimatedCpuTokensPerSecond:F1} tok/s) -> " +
                 (GpuBeatsCpu ? "GPU" : "CPU") + (CostModel.Calibrated ? "" : " (uncalibrated estimate)"));
        return s.ToString();
    }
}

/// <summary>The pure placement solver: inventory + hardware + options -> plan. No device access, unit-testable.</summary>
public static class PlacementSolver
{
    public const double BudgetFraction = 0.92;
    public const ulong ReserveBytes = 512UL << 20;

    // The cost model's inputs come from HardwareInfo.Cost: measured by HardwareCalibration, or CostModel.Default
    // (the constants fitted on the dev machine, RX 6800 / Ryzen 7 5700X).

    /// <summary>Dependent GPU kernels per decoded token and layer (launch + barrier cost, see
    /// <see cref="CostModel.DispatchSeconds"/>): attention (norm, q, k, v, rope, attention, combine, o), dense FFN
    /// (norm, gate, up, silu, down), MoE by expert mode (norm, router, top-k, [map], gate/up, swiglu, down, combine).</summary>
    public const int AttentionKernels = 8, DenseFfnKernels = 5, MoeResidentKernels = 7, MoeCacheKernels = 8,
        MoeCpuKernels = 4, HeadKernels = 2;

    /// <summary>VRAM left free on top of <see cref="ReserveBytes"/> when sizing the expert cache (at most 1/8 of the
    /// usable VRAM). The cache can fill
    /// the budget to the last slot, and with less than about 1 GiB of headroom Windows started demoting the dense
    /// weights to system memory (measured with --hog 8: attention matvecs 15x slower, 10 tok/s).</summary>
    public const ulong ExpertReserveBytes = 768UL << 20;

    /// <summary>Fewest cache slots worth using (below this the experts run on the CPU); a smaller explicit cap
    /// (<see cref="PlanOptions.MaxExpertSlots"/>) is an error.</summary>
    public static int MinSlots(ModelConfig c) => 2 * c.ExpertUsedCount;

    public static ulong ScratchBytes(ModelConfig c, int maxBatch, int contextSize) =>
        GpuBackend.ScratchBytes(c, maxBatch) + (ulong)contextSize * (ulong)c.HeadDim * 4 + (2UL << 20) * 4 +
        (c.IsMoe ? GpuMoeShared.ScratchBytes(c, maxBatch) : 0);

    /// <summary>Decode hit rate of an LRU that can hold fraction <paramref name="f"/> of the experts it serves.
    /// Routing is skewed and consecutive tokens share experts, so hits beat the uniform estimate f: miss rate
    /// exp(-5.7 f^0.75), fitted to Qwen3-30B-A3B decode with the CPU miss policy (global LRU: f 0.68 -> 98.6%,
    /// 0.26 -> 89.6%; per-layer partitions: f 0.041 -> 36.8%).</summary>
    public static double EstimateHitRate(double f) =>
        f <= 0 ? 0 : 1 - Math.Exp(-5.7 * Math.Pow(Math.Min(1, f), 0.75));

    /// <summary>Decode hit rate of a cache of <paramref name="slots"/> slots over <paramref name="gpuLayers"/> MoE
    /// layers, by partition mode (<see cref="GpuMoeShared.UsesPerLayerPartitions"/>): per-layer partitions hold
    /// slots / layers experts of each layer (and can hit at most that many of a token's k); a global LRU smaller
    /// than one token's working set (layers x k) evicts every layer's experts before the next token needs them.</summary>
    public static double EstimateHitRate(int slots, int gpuLayers, ModelConfig c, bool? perLayerOption = null)
    {
        if (slots <= 0 || gpuLayers <= 0)
        {
            return 0;
        }
        int k = c.ExpertUsedCount, nExp = c.ExpertCount;
        if (GpuMoeShared.UsesPerLayerPartitions(slots, gpuLayers, k, perLayerOption))
        {
            double s = (double)slots / gpuLayers;
            return Math.Min(EstimateHitRate(s / nExp), s / k);
        }
        if (slots < (long)gpuLayers * k)
        {
            return 0;
        }
        return EstimateHitRate((double)slots / ((long)gpuLayers * nExp));
    }

    /// <summary>Per-token decode estimate of a placement (see <see cref="Estimate"/>).</summary>
    public readonly record struct DecodeEstimate(double Seconds, double HitRate, ulong VramRead, ulong RamRead,
        ulong Pcie)
    {
        public double TokensPerSecond => Seconds > 0 ? 1 / Seconds : 0;

        /// <summary>Expert bytes read from the SSD per token.</summary>
        public ulong SsdRead { get; init; }

        /// <summary>Share of the host expert lookups served from RAM.</summary>
        public double RamHitRate { get; init; } = 1;
    }

    /// <summary>The mmap source is chosen while the host experts and the other host-read weights take at most this
    /// share of the free RAM; above it the arena (a fixed budget, no page-cache thrashing) is used.</summary>
    public const double MmapComfortFraction = 0.75;

    /// <summary>RAM left to the OS and other programs when sizing an automatic arena.</summary>
    public const ulong HostReserveBytes = 4UL << 30;

    /// <summary>RAM the page cache is assumed to leave to others when estimating mmap SSD reads.</summary>
    public const ulong PageCacheReserveBytes = 2UL << 30;

    /// <summary>Share of decode expert lookups served by VRAM or RAM when together they hold fraction
    /// <paramref name="f"/> of the experts: miss rate exp(-6.2 f^1.15), fitted to Qwen3-30B-A3B at --hog 12 with a
    /// 4 and 8 GiB arena (combined fraction 0.27 -> 25% of lookups from the SSD, 0.50 -> 6%; 128 tokens after a
    /// 128-token prompt). Steeper than the VRAM-only curve: the arena sees the VRAM misses, the less local part of
    /// the stream. Normalized by the miss rate at f = 1 (0.2%) so full coverage is exactly 1.</summary>
    public static double EstimateHostHitRate(double f) =>
        f <= 0 ? 0 : f >= 1 ? 1 : (1 - Math.Exp(-6.2 * Math.Pow(f, 1.15))) / (1 - Math.Exp(-6.2));

    /// <summary>Probability that a host lookup of an expert of a layer misses RAM, given the VRAM cache holds a
    /// fraction <paramref name="vramFraction"/> of the layer's experts and RAM a fraction
    /// <paramref name="ramFraction"/> of the host-backed experts (inclusive tiers, LRU hit-rate curve
    /// <see cref="EstimateHostHitRate"/> over the combined capacity). Returns (P(lookup reaches the host),
    /// P(it reaches the SSD)).</summary>
    public static (double Host, double Ssd) TierMissRates(double vramHit, double vramFraction, double ramFraction)
    {
        double host = 1 - vramHit;
        if (ramFraction >= 1)
        {
            return (host, 0);
        }
        double combined = EstimateHostHitRate(Math.Min(1, vramFraction + ramFraction));
        double ssd = Math.Clamp(1 - Math.Max(combined, vramHit), 0, host);
        return (host, ssd);
    }

    /// <summary>The decode cost model for <paramref name="count"/> GPU layers with the given expert placement.
    /// Serial per token: GPU time (weights read at <see cref="CostModel.VramBandwidth"/> plus a launch/barrier cost
    /// per dependent kernel), host syncs (a submit/fence round trip and two submits per cache- or CPU-mode MoE layer,
    /// the GPU->CPU boundary, the logits), and CPU time (CPU layers, the head when on the CPU, and expert misses at
    /// <see cref="CostModel.CpuBandwidth"/> plus a fixed cost per CPU expert call). Misses with the Upload policy
    /// are copied synchronously; with the Cpu policy one per layer that missed is copied in the background: the
    /// memcpy runs on a worker (taking memory bandwidth from the CPU experts), the GPU copy sits in the queue in
    /// line with the decode work (<see cref="CostModel.CopyBandwidth"/>).</summary>
    public static DecodeEstimate Estimate(ModelInventory inv, CostModel m, int count, bool headOnGpu, ExpertMode mode,
        int slots, ExpertMissPolicy missPolicy, bool? perLayerOption = null,
        double ramExpertBytes = double.PositiveInfinity)
    {
        ModelConfig c = inv.Config;
        int layers = c.LayerCount, k = c.ExpertUsedCount;
        double hit = !c.IsMoe || count == 0 ? 0 : mode switch
        {
            ExpertMode.Resident => 1,
            ExpertMode.Cache => EstimateHitRate(slots, count, c, perLayerOption),
            _ => 0,
        };
        double pLayerMiss = 1 - Math.Pow(hit, k); // a layer with any miss runs the CPU expert path
        ulong vramRead = 0, ramRead = 0, pcie = 0, background = 0;
        double gpu = 0, host = 0, cpu = 0;
        // Host tiers: the experts not resident in VRAM are backed by RAM (arena or page cache) of ramExpertBytes.
        double hostExperts = 0;
        for (int i = 0; i < layers && c.IsMoe; i++)
        {
            if (i >= count || mode != ExpertMode.Resident)
            {
                hostExperts += (double)c.ExpertCount * inv.ExpertBytes[i];
            }
        }
        double ramFraction = hostExperts <= 0 ? 1 : Math.Min(1, ramExpertBytes / hostExperts);
        double vramFraction = mode == ExpertMode.Cache && count > 0 ? (double)slots / ((double)count * c.ExpertCount) : 0;
        double ssdBytes = 0, hostLookups = 0, ssdLookups = 0;
        for (int i = 0; i < layers && c.IsMoe; i++)
        {
            bool gpuLayer = i < count;
            if (gpuLayer && mode == ExpertMode.Resident)
            {
                continue;
            }
            (double pHost, double pSsd) = gpuLayer && mode == ExpertMode.Cache
                ? TierMissRates(hit, vramFraction, ramFraction)
                : TierMissRates(0, 0, ramFraction);
            hostLookups += k * pHost;
            ssdLookups += k * pSsd;
            ssdBytes += k * pSsd * inv.ExpertBytes[i];
        }
        for (int i = 0; i < layers; i++)
        {
            ulong dense = inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i];
            ulong experts = (ulong)k * inv.ExpertBytes[i];
            if (i >= count)
            {
                ramRead += dense + experts;
                cpu += (dense + experts) / m.CpuBandwidth + (c.IsMoe ? m.CpuCallSeconds : 0);
                continue;
            }
            vramRead += dense;
            gpu += dense / m.VramBandwidth;
            int kernels = AttentionKernels;
            if (!c.IsMoe)
            {
                kernels += DenseFfnKernels;
            }
            else if (mode == ExpertMode.Resident)
            {
                kernels += MoeResidentKernels;
                vramRead += experts;
                gpu += experts / m.VramBandwidth;
            }
            else if (mode == ExpertMode.Cache)
            {
                kernels += MoeCacheKernels;
                ulong hitBytes = (ulong)(hit * experts), missBytes = experts - hitBytes;
                vramRead += hitBytes;
                gpu += hitBytes / m.VramBandwidth;
                host += m.SyncSeconds + 2 * m.SubmitSeconds;
                if (missPolicy == ExpertMissPolicy.Upload)
                {
                    pcie += missBytes;
                    host += missBytes / m.UploadBandwidth;
                }
                else
                {
                    ramRead += missBytes;
                    cpu += missBytes / m.CpuBandwidth + pLayerMiss * m.CpuCallSeconds;
                    // One background upload per layer that missed (GpuMoeOptions.CpuPolicyUploadsPerLayer).
                    background += (ulong)(pLayerMiss * inv.ExpertBytes[i]);
                }
            }
            else
            {
                kernels += MoeCpuKernels;
                ramRead += experts;
                cpu += experts / m.CpuBandwidth + m.CpuCallSeconds;
                host += m.SyncSeconds + m.SubmitSeconds;
            }
            gpu += kernels * m.DispatchSeconds;
        }
        if (headOnGpu)
        {
            vramRead += inv.HeadTensorBytes;
            gpu += inv.HeadTensorBytes / m.VramBandwidth + HeadKernels * m.DispatchSeconds;
        }
        else
        {
            ramRead += inv.HeadTensorBytes;
            cpu += inv.HeadTensorBytes / m.CpuBandwidth;
        }
        if (count > 0)
        {
            // Logits (or the hidden state at the GPU->CPU boundary) are waited for once per token.
            host += m.SyncSeconds + m.SubmitSeconds;
        }
        pcie += background;
        cpu += background / m.CpuBandwidth; // the background memcpy reads RAM too
        gpu += background / m.CopyBandwidth;
        double ssd = ssdBytes / m.SsdRandomBandwidth; // serial with the rest: the step waits for its misses
        double seconds = gpu + host + cpu + ssd;
        return new DecodeEstimate(seconds, hit, vramRead, ramRead, pcie)
        {
            SsdRead = (ulong)ssdBytes,
            RamHitRate = hostLookups > 0 ? 1 - ssdLookups / hostLookups : 1,
        };
    }

    /// <summary>The host side of the experts: which source backs them and how much RAM it has for them.</summary>
    public readonly record struct HostTier(ExpertSource Source, int ArenaSlots, ulong SlotBytes, ulong HostExpertBytes,
        double RamExpertBytes, string? Note);

    /// <summary>Picks the host expert source and sizes the arena. Explicit: <paramref name="o"/>.ExpertSource, or a
    /// RAM budget (arena). Auto: the mmap while the host experts plus the other weights the host reads fit in
    /// <see cref="MmapComfortFraction"/> of the free RAM, else an arena of the free RAM minus
    /// <see cref="HostReserveBytes"/>. The arena gets at least <see cref="ExpertStore.MinSlots"/> slots.</summary>
    public static HostTier PlanHostTier(ModelInventory inv, HardwareInfo hw, PlanOptions o, int count, bool headOnGpu,
        ExpertMode mode)
    {
        ModelConfig c = inv.Config;
        ulong hostExperts = 0, otherHost = inv.EmbeddingBytes + (headOnGpu ? 0 : inv.HeadTensorBytes);
        int hostLayers = 0;
        for (int i = 0; i < c.LayerCount; i++)
        {
            if (i >= count)
            {
                otherHost += inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i];
            }
            if (c.IsMoe && (i >= count || mode != ExpertMode.Resident))
            {
                hostExperts += (ulong)c.ExpertCount * inv.ExpertBytes[i];
                hostLayers++;
            }
        }
        if (!c.IsMoe || hostExperts == 0 || o.ExpertSource == ExpertSource.Mmap ||
            (o.ExpertSource == ExpertSource.Auto && o.RamBudget <= 0 &&
             (hw.RamAvailable == 0 || hostExperts + otherHost <= MmapComfortFraction * hw.RamAvailable)))
        {
            double cache = hw.RamAvailable == 0 ? double.PositiveInfinity
                : Math.Max(0, (double)hw.RamAvailable - otherHost - PageCacheReserveBytes);
            return new HostTier(ExpertSource.Mmap, 0, 0, hostExperts, cache, null);
        }
        ulong slotBytes = (inv.MaxExpertBytes + 63) / 64 * 64;
        long budget = o.RamBudget > 0 ? o.RamBudget
            : hw.RamAvailable > otherHost + HostReserveBytes ? (long)(hw.RamAvailable - otherHost - HostReserveBytes) : 0;
        long maxSlots = (long)hostLayers * c.ExpertCount;
        long slots = Math.Min(budget / (long)slotBytes, maxSlots);
        string? note = null;
        int min = ExpertStore.MinSlots(c);
        if (slots < min)
        {
            note = $"the RAM budget ({budget >> 20} MiB) is below the arena minimum; using {min} slots " +
                   $"({((ulong)min * slotBytes) >> 20} MiB)";
            slots = min;
        }
        return new HostTier(ExpertSource.Arena, (int)slots, slotBytes, hostExperts, (double)slots * slotBytes, note);
    }

    public static PlacementPlan Solve(ModelInventory inv, HardwareInfo hw, PlanOptions o)
    {
        ModelConfig c = inv.Config;
        int layers = c.LayerCount;
        int maxBatch = Math.Max(1, o.MaxBatch);
        // KV is per session: reserve it for every session the caller plans to keep at once.
        ulong kvPerLayer = GpuKvLayer.BytesFor(o.ContextSize, c.KvDim) * (ulong)Math.Max(1, o.Sessions);
        ulong scratch = ScratchBytes(c, maxBatch, o.ContextSize);
        ulong headBuffers = inv.HeadBufferBytes(maxBatch);
        ulong available = hw.GpuAvailable ? hw.UsableVram : 0;
        var perLayer = new ulong[layers];
        for (int i = 0; i < layers; i++)
        {
            perLayer[i] = inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i];
        }

        // The head runs on the GPU only when every layer does and its matrix type has a kernel.
        bool HeadWith(int n) => n == layers && n > 0 && inv.HeadGpuSupported;

        ulong Weights(int n, bool withHead) => inv.ArenaBytes(n, withHead) + (withHead ? headBuffers : 0);

        ulong Need(int n, bool withHead) =>
            Weights(n, withHead) + (ulong)n * kvPerLayer + (n > 0 ? scratch : 0);

        int Fit()
        {
            int fit = 0;
            while (fit < layers && Need(fit + 1, HeadWith(fit + 1)) <= available)
            {
                fit++;
            }
            return fit;
        }

        int count = !hw.GpuAvailable ? 0 : o.GpuLayers < 0 ? layers : Math.Min(o.GpuLayers, layers);
        if (count > 0 && Need(count, HeadWith(count)) > available)
        {
            if (o.GpuLayers >= 0)
            {
                int fit = Fit();
                throw new OutOfVideoMemoryException(
                    $"{count} GPU layers need {Need(count, HeadWith(count)) >> 20} MiB of video memory, " +
                    $"{available >> 20} MiB are available; at most {fit} layers fit (--gpu-layers {fit})");
            }
            count = Fit();
        }
        bool headOnGpu = HeadWith(count);
        ulong weights = Weights(count, headOnGpu);
        ulong used = Need(count, headOnGpu);

        if (c.IsMoe && o.MaxExpertSlots > 0 && o.MaxExpertSlots < MinSlots(c) && o.ExpertMode != ExpertMode.Cpu)
        {
            throw new ArgumentOutOfRangeException(nameof(o), o.MaxExpertSlots,
                $"--expert-slots {o.MaxExpertSlots} is below the smallest useful expert cache ({MinSlots(c)} slots, two " +
                $"tokens' worth of top-{c.ExpertUsedCount} experts); use 0 (as many as fit), at least {MinSlots(c)}, " +
                "or --experts cpu to compute the experts on the CPU");
        }

        // Experts of the GPU layers: resident if they all fit, else a slot cache, else the CPU.
        ExpertMode mode = ExpertMode.Cpu;
        int slots = 0;
        ulong slotBytes = 0, expertVram = 0;
        ulong gpuExperts = 0;
        bool gpuSupported = true;
        for (int i = 0; i < count && c.IsMoe; i++)
        {
            slotBytes = Math.Max(slotBytes, inv.ExpertSlotBytes[i]);
            gpuExperts += (ulong)c.ExpertCount;
            gpuSupported &= inv.ExpertGpuSupported[i];
        }
        if (c.IsMoe && count > 0 && gpuSupported)
        {
            ulong reserve = Math.Min(ExpertReserveBytes, available / 8);
            ulong free = available > used + reserve ? available - used - reserve : 0;
            ulong resident = 0;
            for (int i = 0; i < count; i++)
            {
                resident += (ulong)c.ExpertCount * inv.ExpertSlotBytes[i];
            }
            ulong maxCache = (ulong)ExpertPages.MaxPages * ((new GpuMoeOptions().MaxPageBytes / slotBytes) * slotBytes);
            long fitSlots = (long)(Math.Min(free, maxCache) / slotBytes);
            if (o.MaxExpertSlots > 0)
            {
                fitSlots = Math.Min(fitSlots, o.MaxExpertSlots);
            }
            fitSlots = Math.Min(fitSlots, (long)gpuExperts);
            ExpertMode? forced = o.ExpertMode;
            if (forced is ExpertMode.Resident && resident > free)
            {
                throw new OutOfVideoMemoryException(
                    $"resident experts need {resident >> 20} MiB, {free >> 20} MiB are left after the other weights");
            }
            if (forced is ExpertMode.Cache && fitSlots < MinSlots(c))
            {
                throw new OutOfVideoMemoryException($"{free >> 20} MiB leave room for only {fitSlots} expert slots");
            }
            if (forced is ExpertMode.Resident || (forced is null && resident <= free && o.MaxExpertSlots == 0))
            {
                mode = ExpertMode.Resident;
                expertVram = resident;
            }
            else if (forced is ExpertMode.Cache || (forced is null && fitSlots >= MinSlots(c)))
            {
                mode = ExpertMode.Cache;
                slots = (int)fitSlots;
                expertVram = (ulong)slots * slotBytes;
            }
        }

        // Host tiers (RAM arena or page cache, then the SSD) of the experts not resident in VRAM. Cache and Cpu
        // expert modes back the same experts on the host, so the comparison below keeps the tier.
        HostTier tier = PlanHostTier(inv, hw, o, count, headOnGpu, mode);
        double ramExperts = tier.RamExpertBytes;

        // Cost model per decoded token; a small cache is only used when it beats computing the experts on the CPU.
        CostModel cost = hw.Cost;
        DecodeEstimate est = Estimate(inv, cost, count, headOnGpu, mode, slots, o.DecodeMissPolicy, null, ramExperts);
        if (mode == ExpertMode.Cache && o.ExpertMode is null)
        {
            DecodeEstimate cpuExperts = Estimate(inv, cost, count, headOnGpu, ExpertMode.Cpu, 0, o.DecodeMissPolicy,
                null, ramExperts);
            if (cpuExperts.Seconds < est.Seconds)
            {
                mode = ExpertMode.Cpu;
                slots = 0;
                expertVram = 0;
                est = cpuExperts;
            }
        }
        // CPU only: every expert on the host, with the RAM the same source would have.
        HostTier cpuTier = PlanHostTier(inv, hw, o, 0, false, ExpertMode.Cpu);
        DecodeEstimate cpuOnly = Estimate(inv, cost, 0, false, ExpertMode.Cpu, 0, o.DecodeMissPolicy, null,
            cpuTier.RamExpertBytes);

        ulong ramBytes = inv.EmbeddingBytes + (headOnGpu ? 0 : inv.HeadTensorBytes);
        for (int i = 0; i < layers; i++)
        {
            ulong allExperts = (ulong)c.ExpertCount * inv.ExpertBytes[i];
            ramBytes += i < count
                ? (mode == ExpertMode.Resident ? 0 : allExperts)
                : perLayer[i] + allExperts;
        }

        return new PlacementPlan
        {
            GpuLayers = count,
            LayerCount = layers,
            HeadOnGpu = headOnGpu,
            IsMoe = c.IsMoe,
            ExpertMode = mode,
            ExpertSlots = slots,
            ExpertSlotBytes = slotBytes,
            WeightBytes = weights,
            ExpertVramBytes = expertVram,
            KvBytes = (ulong)count * kvPerLayer,
            ScratchBytes = count > 0 ? scratch : 0,
            AvailableBytes = available,
            RamBytes = ramBytes,
            Adapter = hw.Adapter,
            EstimatedHitRate = est.HitRate,
            VramReadPerToken = est.VramRead,
            PcieBytesPerToken = est.Pcie,
            RamReadPerToken = est.RamRead,
            EstimatedTokensPerSecond = count > 0 ? est.TokensPerSecond : cpuOnly.TokensPerSecond,
            EstimatedCpuTokensPerSecond = cpuOnly.TokensPerSecond,
            CostModel = cost,
            ExpertSource = count > 0 ? tier.Source : cpuTier.Source,
            ArenaSlots = count > 0 ? tier.ArenaSlots : cpuTier.ArenaSlots,
            ArenaSlotBytes = count > 0 ? tier.SlotBytes : cpuTier.SlotBytes,
            HostExpertBytes = count > 0 ? tier.HostExpertBytes : cpuTier.HostExpertBytes,
            EstimatedRamHitRate = count > 0 ? est.RamHitRate : cpuOnly.RamHitRate,
            SsdReadPerToken = count > 0 ? est.SsdRead : cpuOnly.SsdRead,
            Notes = (count > 0 ? tier.Note : cpuTier.Note) is { } note ? [note] : [],
        };
    }
}
