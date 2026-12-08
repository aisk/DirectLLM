using System.Runtime.InteropServices;
using System.Text;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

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

    /// <summary>Probes RAM, and VRAM through <paramref name="device"/> (after any hog it holds).</summary>
    public static HardwareInfo Probe(GpuDevice? device)
    {
        (ulong avail, ulong total) = Memory();
        if (device is null)
        {
            return new HardwareInfo { RamAvailable = avail, RamTotal = total };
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
        s.AppendLine($"RAM (mmap page cache): {M(RamBytes)} read by the CPU or copied on demand");
        s.AppendLine($"Per decoded token: VRAM read {M(VramReadPerToken)}, PCIe upload {M(PcieBytesPerToken)}, RAM read {M(RamReadPerToken)}");
        s.Append($"Estimated decode: {EstimatedTokensPerSecond:F1} tok/s (CPU only: {EstimatedCpuTokensPerSecond:F1} tok/s) -> " +
                 (GpuBeatsCpu ? "GPU" : "CPU"));
        return s.ToString();
    }
}

/// <summary>The pure placement solver: inventory + hardware + options -> plan. No device access, unit-testable.</summary>
public static class PlacementSolver
{
    public const double BudgetFraction = 0.92;
    public const ulong ReserveBytes = 512UL << 20;

    // Cost model (calibrated on RX 6800 / Ryzen 7 5700X, see docs/design.md "Phase 4 notes").
    public const double VramBandwidth = 350e9;
    public const double CpuBandwidth = 25e9;
    public const double UploadBandwidth = 9e9;

    /// <summary>VRAM left free on top of <see cref="ReserveBytes"/> when sizing the expert cache (at most 1/8 of the
    /// usable VRAM). The cache can fill
    /// the budget to the last slot, and with less than about 1 GiB of headroom Windows started demoting the dense
    /// weights to system memory (measured with --hog 8: attention matvecs 15x slower, 10 tok/s).</summary>
    public const ulong ExpertReserveBytes = 768UL << 20;

    /// <summary>Host round trip per cache-mode MoE layer (submit, wait for the router, plan).</summary>
    public const double SyncSeconds = 0.25e-3;

    /// <summary>Fewest cache slots worth using (below this the experts run on the CPU).</summary>
    public static int MinSlots(ModelConfig c) => 2 * c.ExpertUsedCount;

    public static ulong ScratchBytes(ModelConfig c, int maxBatch, int contextSize) =>
        GpuBackend.ScratchBytes(c, maxBatch) + (ulong)contextSize * (ulong)c.HeadDim * 4 + (2UL << 20) * 4 +
        (c.IsMoe ? GpuMoeShared.ScratchBytes(c, maxBatch) : 0);

    /// <summary>Decode hit rate of an expert cache holding fraction <paramref name="f"/> of the experts. Routing is
    /// skewed and consecutive tokens share experts, so hits beat the uniform estimate f; fitted to Qwen3-30B-A3B
    /// (f 0.73 -> 97%, 0.26 -> 75-80%, 0.06 -> 10%).</summary>
    public static double EstimateHitRate(double f) => f <= 0 ? 0 : 1 - Math.Pow(1 - Math.Min(1, f), 3);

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

        // Cost model per decoded token.
        double hit = mode switch
        {
            ExpertMode.Resident => 1,
            ExpertMode.Cache => EstimateHitRate(gpuExperts > 0 ? (double)slots / gpuExperts : 0),
            _ => 0,
        };
        ulong vramRead = 0, ramRead = 0, pcie = 0;
        double seconds = 0;
        for (int i = 0; i < layers; i++)
        {
            ulong dense = inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i];
            ulong experts = (ulong)c.ExpertUsedCount * inv.ExpertBytes[i];
            if (i < count)
            {
                vramRead += dense;
                ulong missBytes = (ulong)((1 - hit) * experts);
                vramRead += experts - (mode == ExpertMode.Cpu ? experts : 0);
                if (mode == ExpertMode.Cpu)
                {
                    ramRead += experts;
                }
                else if (o.DecodeMissPolicy == ExpertMissPolicy.Upload)
                {
                    pcie += missBytes;
                }
                else
                {
                    ramRead += missBytes;
                }
                if (c.IsMoe && mode != ExpertMode.Resident)
                {
                    seconds += SyncSeconds;
                }
            }
            else
            {
                ramRead += dense + experts;
            }
        }
        ulong headRead = inv.HeadTensorBytes;
        if (headOnGpu)
        {
            vramRead += headRead;
        }
        else
        {
            ramRead += headRead;
        }
        seconds += vramRead / VramBandwidth + ramRead / CpuBandwidth + pcie / UploadBandwidth;
        ulong cpuAll = headRead;
        for (int i = 0; i < layers; i++)
        {
            cpuAll += inv.ActiveBytes(i);
        }
        double cpuSeconds = cpuAll / CpuBandwidth;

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
            EstimatedHitRate = hit,
            VramReadPerToken = vramRead,
            PcieBytesPerToken = pcie,
            RamReadPerToken = ramRead,
            EstimatedTokensPerSecond = seconds > 0 ? 1 / seconds : 0,
            EstimatedCpuTokensPerSecond = 1 / cpuSeconds,
        };
    }
}
