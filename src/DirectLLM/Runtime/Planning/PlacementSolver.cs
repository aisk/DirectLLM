using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>The pure placement solver: inventory + hardware + options -> plan. No device access, unit-testable.</summary>
public static partial class PlacementSolver
{
    public const double BudgetFraction = 0.92;
    public const ulong ReserveBytes = 512UL << 20;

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

    /// <summary>The mmap source is chosen while the host experts and the other host-read weights take at most this
    /// share of the free RAM; above it the arena (a fixed budget, no page-cache thrashing) is used.</summary>
    public const double MmapComfortFraction = 0.75;

    /// <summary>RAM left to the OS and other programs when sizing an automatic arena.</summary>
    public const ulong HostReserveBytes = 4UL << 30;

    /// <summary>RAM the page cache is assumed to leave to others when estimating mmap SSD reads.</summary>
    public const ulong PageCacheReserveBytes = 2UL << 30;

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
