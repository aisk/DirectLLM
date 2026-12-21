using System.Globalization;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>The pure placement solver: inventory + hardware + options -> plan. No device access, unit-testable.</summary>
internal static partial class PlacementSolver
{
    public const double BudgetFraction = 0.92;
    public const ulong ReserveBytes = 512UL << 20;

    /// <summary>VRAM left free on top of <see cref="ReserveBytes"/> when sizing the expert cache (at most 1/8 of the
    /// usable VRAM). The cache can fill
    /// the budget to the last slot, and with less than about 1 GiB of headroom Windows started demoting the dense
    /// weights to system memory (measured with --hog 8: attention matvecs 15x slower, 10 tok/s).</summary>
    public const ulong ExpertReserveBytes = 768UL << 20;

    /// <summary>Fewest cache slots worth using (below this the experts run on the CPU); a smaller explicit cap
    /// (<see cref="TuningOptions.MaxExpertSlots"/>) is an error.</summary>
    public static int MinSlots(ModelConfig c) => 2 * c.ExpertUsedCount;

    /// <summary>VRAM besides weights, KV and the declared scratch that a GPU build allocates or loses to rounding
    /// (the MoE status words and slot map, DirectML descriptors, buffer alignment).</summary>
    public const ulong MiscVramBytes = 8UL << 20;

    /// <summary>The GPU scratch of a build for batches of <paramref name="maxBatch"/> and sessions of
    /// <paramref name="contextSize"/>: the union of what the architecture's GPU parts declare
    /// (<see cref="IModelArchitecture.GpuScratch"/>, the list <see cref="GpuBackend"/> allocates from) plus
    /// <see cref="MiscVramBytes"/>.</summary>
    public static ulong ScratchBytes(ModelConfig c, int maxBatch, int contextSize) =>
        ScratchBuffer.TotalBytes(GpuBackend.CoreScratch(c).Concat(ModelArchitectures.Of(c).GpuScratch(c)), maxBatch,
            contextSize) + MiscVramBytes;

    /// <summary>A super-batch of <paramref name="tokens"/> rounded down to whole batches; 0 when that is fewer than two
    /// batches (<see cref="Model.Transformer.SuperBatchTokens"/>).</summary>
    public static int SuperBatchRound(int tokens, int maxBatch) =>
        maxBatch > 0 && tokens >= 2 * maxBatch ? tokens / maxBatch * maxBatch : 0;

    /// <summary>The VRAM of a super-batch's other sub-batches' hidden states (<see cref="Model.Transformer.SuperBatchTokens"/>,
    /// <see cref="Gpu.GpuBackend.ReserveHiddenSlots"/>): one batch of the widest hidden state per sub-batch after the
    /// first. A forced size (super-batch=N) is reserved like scratch in a plan with every layer on the GPU; auto takes
    /// it from the expert cache (<see cref="ExpertChoice.SuperBatchBytes"/>).</summary>
    public static ulong SuperBatchBytes(ModelConfig c, int tokens, int maxBatch)
    {
        int t = SuperBatchRound(tokens, maxBatch);
        return t == 0 ? 0 : (ulong)(t / maxBatch - 1) * (ulong)maxBatch * (ulong)c.HiddenWidth * 4;
    }

    /// <summary>The largest share of the VRAM left for the expert cache that super-batch=auto gives the sub-batches'
    /// hidden states; a smaller cache keeps its slots and prefills batch-major.</summary>
    public const double AutoSuperBatchCacheShare = 0.05;

    /// <summary>The mmap source is chosen while the host experts and the other host-read weights take at most this
    /// share of the free RAM; above it the arena (a fixed budget, no page-cache thrashing) is used.</summary>
    public const double MmapComfortFraction = 0.75;

    /// <summary>RAM left to the OS and other programs when sizing an automatic arena.</summary>
    public const ulong HostReserveBytes = 4UL << 30;

    /// <summary>The largest automatic prefix cache budget (llama.cpp's --cache-ram default).</summary>
    public const ulong PrefixCacheCap = 8UL << 30;

    /// <summary>An automatic prefix cache budget below this is off.</summary>
    public const ulong PrefixCacheMin = 512UL << 20;

    /// <summary>Conversations the automatic budget keeps when the mmap's page cache takes the RAM
    /// (<see cref="PrefixCacheAuto"/>).</summary>
    public const int PrefixCachePageCacheEntries = 2;

    /// <summary>The automatic prefix cache budget (docs/design-prefix-cache.md 6.1): a quarter of the RAM left after the
    /// plan's host items (<paramref name="hostBytes"/>, <paramref name="pageCacheBytes"/> of experts read through the
    /// mmap) and <see cref="HostReserveBytes"/>, at most <see cref="PrefixCacheCap"/>, 0 below
    /// <see cref="PrefixCacheMin"/>; with the reason when 0. When the page cache leaves less, the budget is
    /// <see cref="PrefixCachePageCacheEntries"/> conversations of <paramref name="entryBytes"/> (at least the
    /// minimum): a parked conversation saves a prefill of seconds to minutes, the page cache it displaces costs a few
    /// SSD reads. A RAM limit caps the RAM counted on.</summary>
    internal static (ulong Bytes, string Note) PrefixCacheAuto(HardwareInfo hw, ulong hostBytes, ulong pageCacheBytes = 0,
        ulong entryBytes = 0)
    {
        ulong ram = hw.RamLimit > 0 && hw.RamAvailable > 0 ? Math.Min(hw.RamAvailable, hw.RamLimit) : hw.RamLimit > 0 ? hw.RamLimit : hw.RamAvailable;
        if (ram == 0)
        {
            return (0, "free RAM unknown");
        }
        ulong host = hostBytes + pageCacheBytes;
        ulong free = ram > host + HostReserveBytes ? ram - host - HostReserveBytes : 0;
        ulong bytes = Math.Min(PrefixCacheCap, free / 4);
        if (pageCacheBytes > 0 && ram > hostBytes + HostReserveBytes)
        {
            ulong entries = Math.Min(Math.Max(PrefixCacheMin, PrefixCachePageCacheEntries * entryBytes),
                (ram - hostBytes - HostReserveBytes) / 4);
            if (entries > bytes && entries >= PrefixCacheMin)
            {
                return (Math.Min(PrefixCacheCap, entries), "auto, beside the mmap's page cache");
            }
        }
        return bytes >= PrefixCacheMin ? (bytes, "auto") : (0, $"less than {PrefixCacheMin >> 20} MiB of RAM to spare after the plan");
    }

    /// <summary>The prefix cache budget of a plan with <paramref name="hostBytes"/> of host items: the option's, or
    /// <see cref="PrefixCacheAuto"/>.</summary>
    internal static (ulong Bytes, string Note) PrefixCache(HardwareInfo hw, PlanOptions o, ulong hostBytes,
        ulong pageCacheBytes = 0, ulong entryBytes = 0) =>
        o.PrefixCacheBytes switch
        {
            null => PrefixCacheAuto(hw, hostBytes, pageCacheBytes, entryBytes),
            0 => (0, "off"),
            long b => ((ulong)b, "set"),
        };

    /// <summary>RAM the page cache is assumed to leave to others when estimating mmap SSD reads.</summary>
    public const ulong PageCacheReserveBytes = 2UL << 30;

    /// <summary>The smallest RAM pool a UMA plan trusts (<see cref="UmaPool"/>): below it the free RAM says more about
    /// what else runs now than about what the GPU can hold, and the plan takes the DXGI bound instead.</summary>
    public const ulong MinUmaPoolBytes = 1UL << 30;

    /// <summary>Whether <paramref name="hw"/> is planned as a UMA adapter: an integrated GPU whose buffers are system
    /// RAM, with the free RAM known. Not a software adapter (WARP reports UMA, but plans for it are test plans of a
    /// GPU, whose layers the RAM bound would only cut).</summary>
    internal static bool PlansAsUma(HardwareInfo hw) => hw.Uma && hw.Caps?.Software != true && hw.RamAvailable > 0;

    /// <summary>RAM a UMA plan leaves to the system: <see cref="HostReserveBytes"/>, but at most a quarter of the
    /// RAM (at least 1 GiB) so an 8 GB laptop keeps a GPU pool.</summary>
    internal static ulong UmaReserveBytes(HardwareInfo hw) =>
        hw.RamTotal > 0 ? Math.Min(HostReserveBytes, Math.Max(1UL << 30, hw.RamTotal / 4)) : HostReserveBytes;

    /// <summary>On a UMA adapter (integrated GPU) the GPU's buffers are system RAM: the most the plan may put there is
    /// the free RAM minus <see cref="UmaReserveBytes"/>. Null: not planned as UMA (<see cref="PlansAsUma"/>), or the
    /// pool would be below <see cref="MinUmaPoolBytes"/> (<see cref="UmaPoolTooSmall"/>: the plan falls back to the
    /// DXGI bound, with a note). The planner takes the smaller of this and the DXGI bound
    /// (<see cref="HardwareInfo.UsableVram"/>).</summary>
    internal static ulong? UmaPool(HardwareInfo hw)
    {
        if (!PlansAsUma(hw))
        {
            return null;
        }
        ulong reserve = UmaReserveBytes(hw);
        ulong pool = hw.RamAvailable > reserve ? hw.RamAvailable - reserve : 0;
        return pool >= MinUmaPoolBytes ? pool : null;
    }

    /// <summary>A UMA adapter whose RAM pool is below <see cref="MinUmaPoolBytes"/>: planned with the DXGI bound.</summary>
    internal static bool UmaPoolTooSmall(HardwareInfo hw) => PlansAsUma(hw) && UmaPool(hw) is null;

    /// <summary>What the host side of a plan sees of <paramref name="hw"/> once the GPU holds
    /// <paramref name="gpuBytes"/>: on a UMA adapter those bytes come out of the free RAM (one pool for the GPU's
    /// buffers, the host-read weights, the page cache and the prefix cache); elsewhere <paramref name="hw"/>.</summary>
    internal static HardwareInfo HostView(HardwareInfo hw, ulong gpuBytes) =>
        PlansAsUma(hw)
            ? hw with { RamAvailable = hw.RamAvailable > gpuBytes ? hw.RamAvailable - gpuBytes : 0 }
            : hw;

    /// <summary>The host side of the experts: which source backs them and how much RAM it has for them.</summary>
    public readonly record struct HostTier(ExpertSource Source, int ArenaSlots, ulong SlotBytes, ulong HostExpertBytes,
        double RamExpertBytes, string? Note);

    /// <summary>Picks the host expert source and sizes the arena. Explicit: <paramref name="o"/>.ExpertSource, or a
    /// RAM budget (arena). Auto: the mmap while the host experts the host keeps reading plus the other weights it
    /// reads fit in <see cref="MmapComfortFraction"/> of the free RAM, else an arena of the free RAM minus
    /// <see cref="HostReserveBytes"/>. The arena gets at least <see cref="ExpertStore.MinSlots"/> slots.
    ///
    /// <paramref name="vramCacheBytes"/>: experts a VRAM slot cache holds (Cache mode). Once it is warm, the host only
    /// serves its misses, so those bytes do not count against the page cache: the mmap then keeps the file in the OS
    /// page cache across runs, while the arena starts cold every time (its unbuffered reads bypass the page cache),
    /// e.g. Qwen3.5-35B-A3B prefill at 14 tok/s from a cold arena vs 150 from a warm page cache.</summary>
    internal static HostTier PlanHostTier(ModelInventory inv, HardwareInfo hw, PlanOptions o, int count, bool headOnGpu,
        ExpertMode mode, ulong vramCacheBytes = 0)
    {
        ModelConfig c = inv.Config;
        ulong hostExperts = 0, otherHost = inv.EmbeddingBytes + (headOnGpu ? 0 : inv.HeadTensorBytes) + inv.VisionBytes +
                                           inv.LoraBytes;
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
        // --ram-limit: the host-read weights must fit under it as well as in the comfortable share of the free RAM.
        ulong limit = hw.RamLimit;
        ulong hostRead = hostExperts - Math.Min(hostExperts, vramCacheBytes) + otherHost;
        if (!c.IsMoe || hostExperts == 0 || o.Tuning.ExpertSource == ExpertSource.Mmap ||
            (o.Tuning.ExpertSource == ExpertSource.Auto && o.Tuning.ExpertArena <= 0 &&
             (hw.RamAvailable == 0 || hostRead <= MmapComfortFraction * hw.RamAvailable) &&
             (limit == 0 || hostRead <= limit)))
        {
            double cache = hw.RamAvailable == 0 ? double.PositiveInfinity
                : Math.Max(0, (double)hw.RamAvailable - otherHost - PageCacheReserveBytes);
            if (limit > 0)
            {
                cache = Math.Min(cache, Math.Max(0, (double)limit - otherHost));
            }
            return new HostTier(ExpertSource.Mmap, 0, 0, hostExperts, cache, null);
        }
        ulong slotBytes = (inv.MaxExpertBytes + 63) / 64 * 64;
        long budget = o.Tuning.ExpertArena > 0 ? o.Tuning.ExpertArena
            : hw.RamAvailable > otherHost + HostReserveBytes ? (long)(hw.RamAvailable - otherHost - HostReserveBytes) : 0;
        if (limit > 0 && o.Tuning.ExpertArena <= 0)
        {
            // The arena gets what the limit leaves after the other host-read weights.
            budget = Math.Min(budget, limit > otherHost ? (long)(limit - otherHost) : 0);
        }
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

    /// <summary>A warning when the dense weights read on the host (embeddings, the head on the CPU, the CPU layers
    /// without their experts) exceed <see cref="HardwareInfo.RamLimit"/>: they are read through the page cache, which
    /// the OS owns, so the limit cannot be enforced for them.</summary>
    private static string? RamLimitNote(ModelInventory inv, HardwareInfo hw, int gpuLayers, bool headOnGpu)
    {
        if (hw.RamLimit == 0)
        {
            return null;
        }
        ulong dense = inv.EmbeddingBytes + (headOnGpu ? 0 : inv.HeadTensorBytes);
        for (int i = gpuLayers; i < inv.Layers; i++)
        {
            dense += inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i];
        }
        return dense > hw.RamLimit
            ? $"the dense weights read on the host ({dense >> 20} MiB) exceed the RAM limit ({hw.RamLimit >> 20} MiB); " +
              "they go through the OS page cache, so the limit is not enforced for them"
            : null;
    }

    /// <summary>Row caps (rows per DirectML attention pass) Auto tries, fastest first: at 8K keys a 256-row pass
    /// costs 0.068 ms per row, 128 rows 0.086, 64 rows 0.103 (8B, RX 6800), while the temporary shrinks ~2x per
    /// step.</summary>
    public static readonly int[] DmlRowLadder = [DmlAttention.MaxRows, 128, DmlAttention.MinRows];

    /// <summary>Share of the estimated decode speed an expert cache may lose to the DirectML attention reservation
    /// (Auto): below it the cache keeps the VRAM.</summary>
    public const double DmlCacheTolerance = 0.02;

    /// <summary>Share of the estimated decode speed an expert cache may lose to the GPU MTP draft head: a CPU draft
    /// layer costs a speculative step about 5 ms (Qwen4-35B-A3B, about 10% of a step), the GPU one well under 1 ms.
    /// Above it the draft head runs on the CPU.</summary>
    public const double MtpCacheTolerance = 0.05;

    /// <summary>Where the MTP draft head of a plan with <paramref name="count"/> GPU layers goes: on the GPU (its
    /// VRAM) when every layer and the head are there, the kernels cover it and it fits, costing a slot cache at most
    /// <see cref="MtpCacheTolerance"/> of its estimated speed and resident experts nothing; else on the CPU, with a
    /// note. Returns the expert choice next to it.</summary>
    private static (ulong Bytes, string? Note, ExpertChoice Experts) PlanMtp(ModelInventory inv, HardwareInfo hw,
        PlanOptions o, int count, bool headOnGpu, ulong available, ulong used, ExpertChoice experts)
    {
        ModelConfig c = inv.Config;
        if (!o.Mtp || c.NextnLayers < 1 || count == 0)
        {
            return (0, null, experts);
        }
        if (!inv.MtpGpuSupported)
        {
            return (0, "the GPU kernels do not cover the MTP layer", experts);
        }
        if (count < c.LayerCount || !headOnGpu)
        {
            return (0, "the trunk is not all on the GPU", experts);
        }
        ulong bytes = inv.MtpBytes(count, o.ContextSize, o.Sessions, Math.Max(1, o.MaxBatch));
        string noRoom = $"no VRAM for its {bytes >> 20} MiB next to the trunk";
        if (used + bytes > available)
        {
            return (0, noRoom, experts);
        }
        ExpertChoice with;
        try
        {
            with = Experts(inv, o, count, available, used + bytes);
        }
        catch (OutOfVideoMemoryException)
        {
            return (0, noRoom, experts);
        }
        if (with.Mode != experts.Mode)
        {
            return (0, $"its {bytes >> 20} MiB would turn the experts from {experts.Mode} to {with.Mode}", experts);
        }
        if (experts.Mode == ExpertMode.Cache)
        {
            double ram = PlanHostTier(inv, hw, o, count, headOnGpu, experts.Mode, experts.VramBytes).RamExpertBytes;
            DecodeEstimate full = Estimate(inv, hw.Cost, count, headOnGpu, experts.Mode, experts.Slots,
                o.Tuning.DecodeMissPolicy, null, ram, o.DecodeKeys);
            DecodeEstimate smaller = Estimate(inv, hw.Cost, count, headOnGpu, with.Mode, with.Slots,
                o.Tuning.DecodeMissPolicy, null, ram, o.DecodeKeys);
            if (with.Slots < MinSlots(c) || smaller.TokensPerSecond < (1 - MtpCacheTolerance) * full.TokensPerSecond)
            {
                return (0, $"its {bytes >> 20} MiB would cost the expert cache {experts.Slots - with.Slots} slots, " +
                           $"est. {full.TokensPerSecond:F1} -> {smaller.TokensPerSecond:F1} tok/s", experts);
            }
        }
        return (bytes, null, with);
    }

    /// <summary>Where the vision encoder of a plan with <paramref name="count"/> GPU layers runs: on the GPU (its
    /// weights and the activations of the largest image, <see cref="ModelInventory.VisionVramBytes"/>) when the first
    /// layer is there (the image embeddings enter the trunk) and they fit without turning the experts to another mode
    /// or an expert cache below <see cref="MinSlots"/>; else on the CPU, with a note. An image encodes in tens of
    /// milliseconds on the GPU and in seconds on the CPU, so a few cache slots are worth it. Returns the expert
    /// choice next to it.</summary>
    private static (ulong Bytes, string? Note, ExpertChoice Experts) PlanVision(ModelInventory inv, PlanOptions o,
        int count, ulong available, ulong used, ExpertChoice experts)
    {
        ulong bytes = inv.VisionVramBytes;
        if (inv.VisionBytes == 0)
        {
            return (0, null, experts);
        }
        if (bytes == 0)
        {
            return (0, "the GPU kernels do not cover the encoder", experts);
        }
        if (count == 0)
        {
            return (0, "no GPU layers", experts);
        }
        string noRoom = $"no VRAM for its {bytes >> 20} MiB next to the trunk";
        if (used + bytes > available)
        {
            return (0, noRoom, experts);
        }
        ExpertChoice with;
        try
        {
            with = Experts(inv, o, count, available, used + bytes);
        }
        catch (OutOfVideoMemoryException)
        {
            return (0, noRoom, experts);
        }
        if (with.Mode != experts.Mode)
        {
            return (0, $"its {bytes >> 20} MiB would turn the experts from {experts.Mode} to {with.Mode}", experts);
        }
        if (with.Mode == ExpertMode.Cache && with.Slots < MinSlots(inv.Config))
        {
            return (0, $"its {bytes >> 20} MiB would leave the expert cache {with.Slots} slots", experts);
        }
        return (bytes, null, with);
    }

    /// <summary>The smallest key count of a prefill batch that uses DirectML attention: the debug key, else the
    /// adapter's default (<see cref="AdapterDefaults"/>).</summary>
    internal static int DmlAttentionMinKeys(HardwareInfo hw, PlanOptions o) =>
        o.Tuning.DmlAttentionMinKeys ?? hw.Defaults.DmlAttentionMinKeys;

    /// <summary>Why the plan cannot use DirectML attention at all (mode off, device or model unsupported, context
    /// below the threshold), else null.</summary>
    internal static string? DmlAttentionUnavailable(ModelConfig c, HardwareInfo hw, PlanOptions o)
    {
        if (o.Tuning.DmlAttention == DmlAttentionMode.Off)
        {
            return "off";
        }
        if (!hw.GpuAvailable)
        {
            return "no GPU";
        }
        if (hw.DmlAttentionUnsupported is { } why)
        {
            return why;
        }
        int minKeys = DmlAttentionMinKeys(hw, o);
        if (o.ContextSize < Math.Max(minKeys, DmlAttention.MinQueries))
        {
            return $"context {o.ContextSize} below the {minKeys}-key threshold";
        }
        if (o.Tuning.DmlAttention == DmlAttentionMode.Auto && !hw.DmlAttentionBeatsGroupedKernel &&
            GpuKernels.GroupedShape(c.HeadCount, c.HeadCountKv, c.HeadDim))
        {
            return "the own grouped kernel is as fast here; dml-attention=on forces it";
        }
        if (o.Tuning.DmlAttention == DmlAttentionMode.Auto && o.Tuning.TiledAttention != TiledAttentionMode.Off &&
            AttnTileConfig.Covers(c.HeadCount, c.HeadCountKv, c.HeadDim))
        {
            return "the own tiled kernel covers the shape; dml-attention=on forces it";
        }
        return null;
    }

    /// <summary>Prefill batches the planner chooses from, largest first (<see cref="ChooseBatch"/>).</summary>
    public static readonly int[] BatchCandidates = [512, 256, 128];

    /// <summary>Share of the decode estimate a larger prefill batch may cost (its scratch takes VRAM).</summary>
    public const double BatchTolerance = 0.02;

    /// <summary>The prefill batch of a GPU plan when none is forced: the largest of <see cref="BatchCandidates"/>
    /// whose plan keeps the GPU layers, the output head and the expert mode of the plan at the smallest one and
    /// whose decode estimate is within <see cref="BatchTolerance"/> of it. Larger batches prefill faster on the GPU
    /// (fewer passes over the weights) but take scratch VRAM.</summary>
    internal static int ChooseBatch(ModelInventory inv, HardwareInfo hw, PlanOptions o)
    {
        // A batch whose heaviest layer would run longer than a submission should (WorkBudgets) is not a candidate;
        // below the smallest candidate the batch shrinks to fit (not on a software adapter, which has no TDR).
        int cap = hw.Caps?.Software == true ? int.MaxValue
            : WorkBudgets.MaxPrefillBatch(MaxLayerFlopsPerToken(inv), hw.Cost);
        if (cap < BatchCandidates[^1])
        {
            int floor = (int)(System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Math.Max(1, cap) + 1) / 2);
            return Math.Max(MinTimedBatch, floor);
        }
        int smallest = BatchCandidates[^1];
        PlacementPlan at;
        try
        {
            at = Solve(inv, hw, o with { MaxBatch = smallest });
        }
        catch (OutOfVideoMemoryException)
        {
            return smallest;
        }
        if (UploadBound(at))
        {
            return ChooseUploadBoundBatch(inv, hw, o, at, cap);
        }
        foreach (int batch in BatchCandidates[..^1].Where(b => b <= cap))
        {
            try
            {
                PlacementPlan p = Solve(inv, hw, o with { MaxBatch = batch });
                if (p.GpuLayers == at.GpuLayers && p.HeadOnGpu == at.HeadOnGpu && p.ExpertMode == at.ExpertMode &&
                    p.EstimatedTokensPerSecond >= (1 - BatchTolerance) * at.EstimatedTokensPerSecond)
                {
                    return batch;
                }
            }
            catch (OutOfVideoMemoryException)
            {
                // Try a smaller batch.
            }
        }
        return smallest;
    }

    /// <summary>Whether a plan's prefill uploads the routed experts per batch: a MoE plan with GPU layers whose
    /// experts are not resident (a slot cache, or CPU experts with prefill slots). Each batch copies the distinct
    /// experts its tokens pick, so a larger batch copies far fewer bytes per token.</summary>
    internal static bool UploadBound(PlacementPlan p) =>
        p.IsMoe && p.GpuLayers > 0 && (p.ExpertMode == ExpertMode.Cache || p.PrefillExpertSlots > 0);

    /// <summary>Prefill batches an upload-bound plan also chooses from (<see cref="ChooseUploadBoundBatch"/>).</summary>
    public static readonly int[] UploadBoundBatchCandidates = [4096, 2048, 1024];

    /// <summary>The reference turn of the batch choice of an upload-bound plan: a cold request of
    /// <see cref="AgentTurn.ColdPromptTokens"/> from position 0 and the tokens decoded after it.</summary>
    public const int BatchTurnDecodeTokens = 256;

    /// <summary>Share of the decode estimate an upload-bound plan's larger batch may cost (its scratch takes expert
    /// slots). Measured decode lost more than the estimate (Qwen3.5-35B-A3B at 4096: estimate -7%, measured -10%;
    /// docs/decisions.md, "Prefill batch chosen by the planner").</summary>
    public const double UploadBoundBatchTolerance = 0.03;

    /// <summary>The prefill batch of an upload-bound plan (<see cref="UploadBound"/>): of
    /// <see cref="UploadBoundBatchCandidates"/> and <see cref="BatchCandidates"/>, among those whose plan keeps the
    /// GPU layers, the output head and the expert mode of <paramref name="at"/> (the plan at the smallest batch) and
    /// whose decode estimate is within <see cref="UploadBoundBatchTolerance"/> of the best of these plans', the one
    /// with the shortest estimated turn: <see cref="AgentTurn.ColdPromptTokens"/> prefilled (at most the context;
    /// the estimate costs the uploads per batch) plus <see cref="BatchTurnDecodeTokens"/> decoded with the context
    /// half full. The best estimate, not the smallest batch's, is the reference: what else the plan places (the MTP
    /// head) can make the smallest batch's estimate the lower one. Batches above <paramref name="cap"/> (the
    /// submission time cap) are not candidates.</summary>
    private static int ChooseUploadBoundBatch(ModelInventory inv, HardwareInfo hw, PlanOptions o, PlacementPlan at,
        int cap)
    {
        var plans = new List<(int Batch, PlacementPlan Plan)> { (BatchCandidates[^1], at) };
        foreach (int batch in UploadBoundBatchCandidates.Concat(BatchCandidates[..^1]).Where(b => b <= cap))
        {
            try
            {
                PlacementPlan p = Solve(inv, hw, o with { MaxBatch = batch });
                if (p.GpuLayers == at.GpuLayers && p.HeadOnGpu == at.HeadOnGpu && p.ExpertMode == at.ExpertMode &&
                    UploadBound(p))
                {
                    plans.Add((batch, p));
                }
            }
            catch (OutOfVideoMemoryException)
            {
                // Try a smaller batch.
            }
        }
        int prompt = Math.Min(AgentTurn.ColdPromptTokens, o.ContextSize - 1);
        double Turn(PlacementPlan p) =>
            p.Prefill is null || p.EstimatedTokensPerSecond <= 0 ? double.PositiveInfinity
                : p.Prefill.Seconds(prompt, 0) + BatchTurnDecodeTokens / p.EstimatedTokensPerSecond;
        double floor = (1 - UploadBoundBatchTolerance) * plans.Max(x => x.Plan.EstimatedTokensPerSecond);
        return plans.Where(x => x.Plan.EstimatedTokensPerSecond >= floor)
            .MinBy(x => Turn(x.Plan)).Batch;
    }

    /// <summary>The smallest prefill batch the submission time cap (<see cref="WorkBudgets.MaxPrefillBatch"/>) picks.</summary>
    public const int MinTimedBatch = 16;

    /// <summary>Matmul FLOPs per token of the heaviest layer (its dense weights and the experts a token uses).</summary>
    internal static double MaxLayerFlopsPerToken(ModelInventory inv)
    {
        int k = Math.Max(1, inv.Config.ExpertUsedCount);
        double max = 0;
        for (int i = 0; i < inv.Config.LayerCount; i++)
        {
            (double dense, double expert) = LayerParams(inv, i);
            max = Math.Max(max, 2 * (dense + k * expert));
        }
        return max;
    }

    /// <summary>Share of the free RAM the KV cache of the CPU layers may take when the context is chosen.</summary>
    public const double HostKvFraction = 0.25;

    /// <summary>The context of <see cref="ContextSize.Auto"/>: the largest of <see cref="ContextSize.AutoFloor"/>
    /// doubled up to <paramref name="ceiling"/> (and <paramref name="ceiling"/> itself) whose plan keeps the GPU
    /// layers, the output head, the expert mode and DirectML attention of the plan at the floor, whose estimated
    /// decode speed with the context full keeps <see cref="ContextSize.AutoFullDecodeShare"/> of the floor plan's
    /// estimate, and whose KV cache of the CPU layers fits in <see cref="HostKvFraction"/> of the free RAM. The rule
    /// knows no family: what decode attention reads per cached key comes from the architecture
    /// (<see cref="DecodeAttentionBytes"/>), and the expert slots a larger KV cache takes lower the estimate through
    /// the hit curve. <paramref name="hardware"/> gives the hardware for a context (the DirectML attention probe
    /// depends on it). Returns the context and a note with the estimates that decided it.</summary>
    internal static (int Context, string Note) ChooseContext(ModelInventory inv, Func<int, HardwareInfo> hardware,
        PlanOptions o, int ceiling)
    {
        int floor = Math.Min(ContextSize.AutoFloor, ceiling);
        PlacementPlan? Try(int ctx)
        {
            try
            {
                return Solve(inv, hardware(ctx), o with { ContextSize = ctx });
            }
            catch (OutOfVideoMemoryException)
            {
                return null;
            }
        }
        if (Try(floor) is not { } at)
        {
            return (floor, "auto");
        }
        if (ceiling <= floor)
        {
            return (floor, "auto: the model's trained length");
        }
        var candidates = new List<int>();
        for (int ctx = floor * 2; ctx < ceiling; ctx *= 2)
        {
            candidates.Add(ctx);
        }
        candidates.Add(ceiling);
        HardwareInfo hw = hardware(floor);
        double baseline = at.EstimatedTokensPerSecond;
        static string Pct(double x) => (x * 100).ToString("F0", CultureInfo.InvariantCulture) + "%";
        string Full(int ctx, double tps) =>
            $"{tps.ToString("F1", CultureInfo.InvariantCulture)} ({Pct(tps / baseline)}) with {ctx} full";
        string? next = null; // why the next larger candidate was not taken
        foreach (int ctx in Enumerable.Reverse(candidates))
        {
            string? why = null;
            PlacementPlan? p = null;
            ulong hostKv = inv.SessionBytes(inv.Layers, ctx, o.Sessions) - inv.SessionBytes(at.GpuLayers, ctx, o.Sessions);
            if (hw.RamAvailable > 0 && hostKv > HostKvFraction * hw.RamAvailable)
            {
                why = $"{ctx} would put over {Pct(HostKvFraction)} of the free RAM in the CPU layers' KV";
            }
            else if ((p = Try(ctx)) is null)
            {
                why = $"{ctx} does not fit";
            }
            else if (p.GpuLayers != at.GpuLayers || p.HeadOnGpu != at.HeadOnGpu)
            {
                why = $"{ctx} would cost GPU layers ({p.GpuLayers}/{p.LayerCount}{(p.HeadOnGpu ? "" : ", head on CPU")})";
            }
            else if (p.ExpertMode != at.ExpertMode)
            {
                why = $"{ctx} would change the expert mode ({p.ExpertModeText})";
            }
            else if (p.DmlAttention != at.DmlAttention)
            {
                why = $"{ctx} would cost DirectML prefill attention";
            }
            else if (p.EstimatedFullTokensPerSecond < ContextSize.AutoFullDecodeShare * baseline)
            {
                why = Full(ctx, p.EstimatedFullTokensPerSecond);
            }
            if (why is null)
            {
                string reason = ctx < ceiling
                    ? $"the largest that keeps {Pct(ContextSize.AutoFullDecodeShare)} of the decode estimate at {floor} when full"
                    : ctx == inv.Config.ContextLength ? "the model's trained length"
                    : ctx == ContextSize.AutoCeiling ? $"the auto ceiling (trained for {inv.Config.ContextLength})"
                    : "the ceiling";
                // The empty estimate is a short chat's: the KV cache is allocated in full, so the expert slots it
                // takes cost every token, not only those of a long conversation.
                return (ctx, $"auto: {reason}; est. decode {baseline.ToString("F1", CultureInfo.InvariantCulture)} tok/s at {floor}, " +
                             $"{p!.EstimatedEmptyTokensPerSecond.ToString("F1", CultureInfo.InvariantCulture)} empty and " +
                             Full(ctx, p.EstimatedFullTokensPerSecond) + (next is null ? "" : $"; {next}"));
            }
            next = why;
        }
        return (floor, $"auto: est. decode {baseline.ToString("F1", CultureInfo.InvariantCulture)} tok/s at {floor}; {next}");
    }

    /// <summary>Most keys a DirectML attention pass sees at a context of <paramref name="contextSize"/>: the context,
    /// unless the family's attention layers switch to sparse attention past a fixed window
    /// (<see cref="IModelArchitecture.DmlKeyCapacity"/>); then the reservation is sized for that window and does not
    /// grow with the context.</summary>
    public static int DmlKeyCapacity(ModelConfig c, int contextSize) =>
        ModelArchitectures.Of(c).DmlKeyCapacity(c, contextSize);

    /// <summary>VRAM of DirectML attention with <paramref name="rows"/> rows per pass at a context of
    /// <paramref name="contextSize"/> keys: the execution temporary of the largest pass (as DirectML reported it
    /// when probed, <see cref="HardwareInfo.DmlAttentionBytes"/>, else <see cref="DmlAttention.EstimateTemporaryBytes"/>)
    /// plus its causal mask.</summary>
    public static ulong DmlAttentionReserve(ModelConfig c, HardwareInfo hw, int rows, int contextSize)
    {
        int capacity = DmlKeyCapacity(c, contextSize);
        int keys = DmlAttention.KeyBucket(capacity, capacity);
        ulong temp = hw.DmlAttentionBytes is { } measured && measured.TryGetValue((rows, keys), out ulong m)
            ? m
            : DmlAttention.EstimateTemporaryBytes(c.HeadCount, c.HeadCountKv, c.HeadDim, rows, keys);
        return temp + DmlAttention.MaskBytes(rows, keys);
    }

    /// <summary>VRAM of the prefill stream (<see cref="GpuLayerStream"/>) for the CPU layers from
    /// <paramref name="firstCpuLayer"/> on: the largest streamable layer plus the KV buffers. 0 for MoE models and
    /// when no such layer can be streamed.</summary>
    public static ulong StreamReserve(ModelInventory inv, int contextSize, int firstCpuLayer)
    {
        ulong max = 0;
        for (int i = firstCpuLayer; i < inv.Layers; i++)
        {
            max = Math.Max(max, inv.StreamBytes(i));
        }
        return max == 0 ? 0 : GpuLayerStream.VramBytes(max, inv.Config, contextSize);
    }

    /// <summary>Largest stream part and number of streamable layers from <paramref name="firstCpuLayer"/> on.</summary>
    private static (ulong MaxPart, int Layers) StreamLayers(ModelInventory inv, int firstCpuLayer)
    {
        ulong max = 0;
        int n = 0;
        for (int i = firstCpuLayer; i < inv.Layers; i++)
        {
            ulong b = inv.StreamBytes(i);
            max = Math.Max(max, b);
            n += b > 0 ? 1 : 0;
        }
        return (max, n);
    }

    /// <summary>Host memory of the prefill stream for the CPU layers from <paramref name="firstCpuLayer"/> on
    /// (<see cref="GpuLayerStream.HostBytesFor"/>: staging ring and K/V readback).</summary>
    public static ulong StreamHostBytes(ModelInventory inv, int firstCpuLayer, int maxBatch)
    {
        (ulong maxPart, int n) = StreamLayers(inv, firstCpuLayer);
        return GpuLayerStream.HostBytesFor(inv.Config, maxPart, n, Math.Max(1, maxBatch));
    }

    /// <summary>Margin of the stream decision with measured rates (<see cref="StreamCostModel.Margin"/>); 2 when
    /// the prefill rates are the defaults.</summary>
    public const double CalibratedStreamMargin = 1.2;

    /// <summary>The per-batch cost model of the prefill stream for the CPU layers from
    /// <paramref name="firstCpuLayer"/> on: the calibrated upload, GPU GEMM and CPU prefill rates (the defaults
    /// and a 2x margin when not measured), the layers' mean weight bytes and the model's FLOPs per token.</summary>
    public static StreamCostModel StreamCost(ModelInventory inv, CostModel m, TuningOptions po, int firstCpuLayer)
    {
        ModelConfig c = inv.Config;
        double bytes = 0;
        int n = 0;
        for (int i = firstCpuLayer; i < inv.Layers; i++)
        {
            if (inv.StreamBytes(i) > 0)
            {
                bytes += inv.AttentionBytes[i] + inv.FfnBytes[i];
                n++;
            }
        }
        double e = c.EmbeddingLength;
        return new StreamCostModel
        {
            UploadBandwidth = m.UploadBandwidth,
            GpuFlops = m.GpuMatmulFlops,
            CpuFlops = m.CpuPrefillFlops > 0 ? m.CpuPrefillFlops : CostModel.DefaultCpuPrefillFlops,
            CpuBandwidth = m.CpuBandwidth,
            SubmitSeconds = m.SubmitSeconds > 0 ? m.SubmitSeconds : 30e-6,
            Margin = m.PrefillCalibrated ? CalibratedStreamMargin : 2,
            LayerBytes = n > 0 ? bytes / n : 0,
            LayerFlopsPerToken = 2 * (e * c.QDim + 2 * e * c.KvDim + (double)c.QDim * e + 3 * e * c.FeedForwardLength),
            AttentionFlopsPerKey = 4.0 * c.QDim,
            KvBytesPerPosition = 2.0 * c.KvDim * 2,
            MinTokensOverride = po.PrefillStreamMinTokens,
            Force = po.PrefillStream == PrefillStreamMode.On,
            Calibrated = m.PrefillCalibrated,
        };
    }

    /// <summary>The turn <see cref="StreamPaysOff"/> weighs: a prompt of this many new tokens (prefilled from
    /// position 0 in batches of the configured size) ...</summary>
    public const int TypicalPromptTokens = 512;

    /// <summary>... followed by this many decoded tokens.</summary>
    public const int TypicalGenerationTokens = 256;

    /// <summary>Estimated prefill seconds of <paramref name="tokens"/> new tokens from position 0 with
    /// <paramref name="gpuLayers"/> resident GPU layers and the rest on the CPU, streamed per batch as
    /// <paramref name="m"/> decides when <paramref name="stream"/>.</summary>
    public static double PrefillSeconds(StreamCostModel m, int gpuLayers, int layers, bool stream, int tokens, int maxBatch)
    {
        double t = 0;
        for (int pos = 0; pos < tokens; pos += maxBatch)
        {
            int n = Math.Min(maxBatch, tokens - pos);
            t += gpuLayers * m.GpuSeconds(n, pos) +
                 (layers - gpuLayers) * (stream ? m.LayerSeconds(n, pos) : m.CpuSeconds(n, pos));
        }
        return t;
    }

    /// <summary>The reservation rule when the stream costs GPU layers (Auto): reserve it only if a typical turn
    /// (<see cref="TypicalPromptTokens"/> new prompt tokens, then <see cref="TypicalGenerationTokens"/> decoded
    /// ones) gets faster: the prefill time the stream saves, with <paramref name="withStream"/> GPU layers instead
    /// of <paramref name="without"/>, must exceed the decode time lost per token times the generated tokens.
    /// When the stream fits next to the layers (no GPU layer lost) it is always reserved: then each batch still
    /// picks the faster side, so it cannot lose.</summary>
    internal static (bool Pays, double Gain, double Loss) StreamPaysOff(ModelInventory inv, HardwareInfo hw,
        PlanOptions o, int withStream, int without, Func<int, bool> headWith)
    {
        ModelConfig c = inv.Config;
        int maxBatch = Math.Max(1, o.MaxBatch);
        StreamCostModel m = StreamCost(inv, hw.Cost, o.Tuning, withStream);
        double gain = PrefillSeconds(m, without, c.LayerCount, false, TypicalPromptTokens, maxBatch) -
                      PrefillSeconds(m, withStream, c.LayerCount, true, TypicalPromptTokens, maxBatch);
        double decodeWith = Estimate(inv, hw.Cost, withStream, headWith(withStream), ExpertMode.Cpu, 0,
            o.Tuning.DecodeMissPolicy, keys: o.DecodeKeys).Seconds;
        double decodeWithout = Estimate(inv, hw.Cost, without, headWith(without), ExpertMode.Cpu, 0,
            o.Tuning.DecodeMissPolicy, keys: o.DecodeKeys).Seconds;
        double loss = TypicalGenerationTokens * (decodeWith - decodeWithout);
        return (gain > loss, gain, loss);
    }

    /// <summary>Expert placement of the GPU layers: mode, cache slots, slot size and VRAM.</summary>
    /// <summary><see cref="FitSlots"/>: cache slots that fit (whatever the mode; the prefill-only slots of Cpu
    /// mode). <see cref="SuperBatchBytes"/>: VRAM super-batch=auto took from the slots for the sub-batches' hidden
    /// states (a slot cache with every layer on the GPU; 0: no super-batches).</summary>
    public readonly record struct ExpertChoice(ExpertMode Mode, int Slots, ulong SlotBytes, ulong VramBytes,
        int FitSlots = 0, ulong SuperBatchBytes = 0);

    /// <summary>Experts of the first <paramref name="count"/> layers: resident if they all fit next to
    /// <paramref name="used"/> bytes, else a slot cache, else the CPU (or the forced mode; throws
    /// <see cref="OutOfVideoMemoryException"/> when that does not fit).</summary>
    internal static ExpertChoice Experts(ModelInventory inv, PlanOptions o, int count, ulong available, ulong used)
    {
        ModelConfig c = inv.Config;
        ExpertMode mode = ExpertMode.Cpu;
        int slots = 0, fit = 0;
        ulong slotBytes = 0, expertVram = 0, superBatchTaken = 0;
        ulong gpuExperts = 0;
        bool gpuSupported = true;
        for (int i = 0; i < count && c.IsMoe; i++)
        {
            slotBytes = Math.Max(slotBytes, inv.ExpertSlotBytes[i]);
            gpuExperts += (ulong)c.ExpertCount;
            gpuSupported &= inv.ExpertGpuSupported[i];
        }
        if (c.IsMoe && count > 0 && !gpuSupported && o.Tuning.ExpertMode is ExpertMode.Resident or ExpertMode.Cache)
        {
            throw new NotSupportedException(
                $"experts={o.Tuning.ExpertMode.ToString()!.ToLowerInvariant()}: the GPU expert kernels do not cover this " +
                "model's expert weight types (they cover Q8_0, Q4_0, Q4_K, Q5_K and Q6_K); use experts=cpu or auto");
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
            // super-batch=auto with every layer on the GPU: the sub-batches' hidden states come out of the slots,
            // when they take a small share of them.
            ulong superBatch = count == c.LayerCount && o.Tuning.SuperBatchTokens is null
                ? SuperBatchBytes(c, TuningOptions.AutoSuperBatchTokens, Math.Max(1, o.MaxBatch))
                : 0;
            if (superBatch > Math.Min(free, maxCache) * AutoSuperBatchCacheShare)
            {
                superBatch = 0;
            }
            long fitSlots = (long)((Math.Min(free, maxCache) - superBatch) / slotBytes);
            if (o.Tuning.MaxExpertSlots > 0)
            {
                fitSlots = Math.Min(fitSlots, o.Tuning.MaxExpertSlots);
            }
            fitSlots = Math.Min(fitSlots, (long)gpuExperts);
            fit = (int)Math.Max(0, fitSlots);
            ExpertMode? forced = o.Tuning.ExpertMode;
            if (forced is ExpertMode.Resident && resident > free)
            {
                throw new OutOfVideoMemoryException(
                    $"resident experts need {resident >> 20} MiB, {free >> 20} MiB are left after the other weights");
            }
            if (forced is ExpertMode.Cache && fitSlots < MinSlots(c))
            {
                throw new OutOfVideoMemoryException($"{free >> 20} MiB leave room for only {fitSlots} expert slots");
            }
            if (forced is ExpertMode.Resident || (forced is null && resident <= free && o.Tuning.MaxExpertSlots == 0))
            {
                mode = ExpertMode.Resident;
                expertVram = resident;
                superBatch = 0;
            }
            else if (forced is ExpertMode.Cache || (forced is null && fitSlots >= MinSlots(c)))
            {
                mode = ExpertMode.Cache;
                slots = (int)fitSlots;
                expertVram = (ulong)slots * slotBytes;
            }
            // Cache mode, or the prefill-only slots of Cpu mode (ChooseExpertMode).
            superBatchTaken = superBatch;
        }
        return new ExpertChoice(mode, slots, slotBytes, expertVram, fit, superBatchTaken);
    }
}
