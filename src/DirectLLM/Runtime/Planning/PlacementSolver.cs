using System.Globalization;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>The pure placement solver: inventory + hardware + options -> plan. No device access, unit-testable.</summary>
internal static partial class PlacementSolver
{
    /// <summary>Share of the free DXGI budget a plan may use where <see cref="BudgetFractionWithPhysical"/> does not
    /// apply, and in the second try of a load that Windows demoted (<see cref="ModelBuilder.CheckPlacedInVram"/>).</summary>
    public const double BudgetFraction = 0.92;

    /// <summary>The share where the physically free VRAM bounds the plan too and demotion can be read after the load
    /// (docs/decisions.md, "The budget share is 95%").</summary>
    public const double BudgetFractionWithPhysical = 0.95;

    public const ulong ReserveBytes = 512UL << 20;

    /// <summary>A session takes its whole KV at the start where the plan leaves less usable VRAM than this
    /// (<see cref="PlacementPlan.KvHeldFromStart"/>). With more to spare, other programs must take over 1 GiB after the
    /// load before the budget refuses a growth (256 MiB did it in a full card), and a short chat should not hold gigabytes
    /// they could use.</summary>
    public const ulong KvHoldSpareBytes = 1UL << 30;

    /// <summary>VRAM left free on top of <see cref="ReserveBytes"/> when sizing the expert cache (at most 1/8 of the
    /// usable VRAM). The cache can fill
    /// the budget to the last slot, and with less than about 1 GiB of headroom Windows started demoting the dense
    /// weights to system memory (measured with --hog 8: attention matvecs 15x slower, 10 tok/s).</summary>
    public const ulong ExpertReserveBytes = 768UL << 20;

    /// <summary>Fewest cache slots worth using (below this the experts run on the CPU); a smaller explicit cap
    /// (<see cref="DebugOptions.MaxExpertSlots"/>) is an error.</summary>
    public static int MinSlots(ModelConfig c) => 2 * c.ExpertUsedCount;

    /// <summary>VRAM besides weights, KV and the declared scratch that a GPU build allocates or loses to rounding
    /// (the MoE status words and slot map, DirectML descriptors, buffer alignment).</summary>
    public const ulong MiscVramBytes = 8UL << 20;

    /// <summary>The GPU scratch of a build for batches of <paramref name="maxBatch"/> and sessions of
    /// <paramref name="contextSize"/>: the union of what the architecture's GPU parts declare
    /// (<see cref="IModelArchitecture.GpuScratch"/>, the list <see cref="GpuBackend"/> allocates from) plus
    /// <see cref="MiscVramBytes"/>. <paramref name="gpuExperts"/>: <see cref="PlacementPlan.ExpertsOnGpu"/>.</summary>
    public static ulong ScratchBytes(ModelConfig c, int maxBatch, int contextSize, bool gpuExperts = true) =>
        ScratchBuffer.TotalBytes(GpuBackend.CoreScratch(c, gpuExperts).Concat(ModelArchitectures.Of(c).GpuScratch(c)), maxBatch,
            contextSize) + MiscVramBytes;

    /// <summary>A super-batch of <paramref name="tokens"/> rounded down to whole batches; 0 when that is fewer than two
    /// batches (<see cref="Model.Transformer.SuperBatchTokens"/>).</summary>
    public static int SuperBatchRound(int tokens, int maxBatch) =>
        maxBatch > 0 && tokens >= 2 * maxBatch ? tokens / maxBatch * maxBatch : 0;

    /// <summary>The VRAM of a super-batch's other sub-batches' hidden states (<see cref="Model.Transformer.SuperBatchTokens"/>,
    /// <see cref="Gpu.GpuBackend.ReserveHiddenSlots"/>): one batch of the widest hidden state per sub-batch after the
    /// first, and with <paramref name="routeAhead"/> (a MoE model whose experts go through the slot cache, route-ahead
    /// on) one batch of the FFN input that route-ahead copies the routed experts' input to
    /// (<see cref="Gpu.GpuMoeShared.AheadInput"/>). A forced size (super-batch=N) is reserved like scratch in a plan
    /// with every layer on the GPU; auto takes it from the expert cache (<see cref="ExpertChoice.SuperBatchBytes"/>).</summary>
    public static ulong SuperBatchBytes(ModelConfig c, int tokens, int maxBatch, bool routeAhead)
    {
        int t = SuperBatchRound(tokens, maxBatch);
        return t == 0 ? 0 : (ulong)(t / maxBatch - 1) * (ulong)maxBatch * (ulong)c.HiddenWidth * 4 +
            (routeAhead && c.IsMoe ? (ulong)maxBatch * (ulong)c.EmbeddingLength * 4 : 0);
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

    /// <summary>The automatic prefix cache budget (docs/design-prefix-cache.md, "Host memory"): a quarter of the RAM
    /// left after the plan's host items (<paramref name="hostBytes"/>, <paramref name="pageCacheBytes"/> of experts
    /// read through the mmap) and <see cref="HostReserveBytes"/>, at most <see cref="PrefixCacheCap"/>, 0 below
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

    /// <summary>How much worse each speed of <see cref="KvFirstLoss"/> may get for the RAM of parked conversations under
    /// <see cref="PlanOptions.KvFirst"/>.</summary>
    public const double KvFirstTolerance = 0.10;

    private const ulong KvFirstStep = 256UL << 20;

    /// <summary>The RAM that conversations and host experts share: free after <paramref name="fixedBytes"/> (the other
    /// host items) and the reserve, within a RAM limit.</summary>
    private static ulong SharedRam(HardwareInfo hw, ulong fixedBytes)
    {
        ulong taken = fixedBytes + HostReserveBytes;
        ulong shared = hw.RamAvailable > taken ? hw.RamAvailable - taken : 0;
        return hw.RamLimit == 0 ? shared : Math.Min(shared, hw.RamLimit > fixedBytes ? hw.RamLimit - fixedBytes : 0);
    }

    /// <summary>What becomes of a replaced conversation when a plan leaves no RAM to park it.</summary>
    internal const string KvFirstWithoutRam =
        "With no RAM to park them, a long conversation is held in VRAM beside a short request, or written to the disk cache " +
        "(if it is on, within its daily limit); a short one that cannot be held and never came back is dropped, which costs under 30 s of prefill";

    /// <summary>The RAM split of <see cref="PlanOptions.KvFirst"/> (docs/design-prefix-cache.md, "Host memory"): the
    /// plan with the largest budget for parked conversations, in steps of <see cref="KvFirstStep"/>, that keeps every
    /// speed of an agent's turn within <see cref="KvFirstTolerance"/> of <paramref name="off"/>, the plan without the
    /// option (the estimates of <see cref="PlacementPlan.Shown"/>); that plan, with the reason, when no larger budget
    /// than its own does. The conversations ask for <paramref name="longest"/> of the <paramref name="shared"/> RAM
    /// (<see cref="SharedRam"/>), at most <see cref="PrefixCacheCap"/>. <paramref name="with"/> builds the plan of a host
    /// tier and a budget.</summary>
    internal static PlacementPlan KvFirstSplit(ModelConfig c, HostTier host, ulong shared, ulong longest, PlacementPlan off,
        Func<HostTier, ulong, PlacementPlan> with)
    {
        ulong today = off.PrefixCacheBytes, ask = Math.Min(Math.Min(PrefixCacheCap, shared), longest);
        PlacementPlan against = off.Shown;
        string reason = shared == 0 ? "no free RAM is left to share"
            : today > 0 && ask <= today ? "the conversations' budget without it is as large as they ask for"
            : longest < PrefixCacheMin ? $"a conversation of the whole context takes {longest >> 20} MiB, and a budget starts at {PrefixCacheMin >> 20} MiB"
            : $"{shared >> 20} MiB of RAM are left to share, and a budget starts at {PrefixCacheMin >> 20} MiB";
        for (ulong bytes = ask; bytes >= PrefixCacheMin && bytes > today; bytes = (bytes - 1) / KvFirstStep * KvFirstStep)
        {
            if (host.Source == ExpertSource.Arena && (shared - bytes) / host.SlotBytes < (ulong)ExpertStore.MinSlots(c))
            {
                reason = $"a budget of {bytes >> 20} MiB would leave the RAM expert arena too small";
                continue;
            }
            PlacementPlan plan = with(host.Beside(c, bytes, shared), bytes);
            (double loss, string what) = KvFirstLoss(against, plan);
            if (loss <= KvFirstTolerance)
            {
                return KvFirstPlan(host, bytes, off, plan) with { KvFirstNote = plan.KvFirstSplitText(against) };
            }
            reason = $"a budget of {bytes >> 20} MiB would slow {what} by an estimated {loss * 100:F0}%";
        }
        return off with
        {
            KvFirstNote = today > 0 ? $"the RAM split is the same as with it off: {reason}"
                : $"no RAM for parked conversations: {reason}",
        };
    }

    /// <summary>The plan of a rebuild: the store keeps the budget of the load (<paramref name="atLoad"/>) and the arena
    /// takes what is left of the <paramref name="shared"/> RAM, whatever it costs. Where that is less than the arena's
    /// minimum, the budget gives way (<see cref="PlacementPlan.PrefixCacheBytes"/>) until a rebuild finds the RAM
    /// again.</summary>
    internal static PlacementPlan KvFirstKeep(ModelConfig c, HostTier host, ulong shared, ulong atLoad, PlacementPlan off,
        Func<HostTier, ulong, PlacementPlan> with)
    {
        const string Kept = "the RAM split of the first build stays";
        if (atLoad == 0)
        {
            return off with { PrefixCacheBytes = 0, PrefixCacheNote = "off since the load", BudgetEstimates = null, KvFirstNote = Kept };
        }
        ulong bytes = atLoad;
        HostTier beside = host.Beside(c, bytes, shared);
        if (host.Source == ExpertSource.Arena)
        {
            ulong arena = (ulong)beside.ArenaSlots * beside.SlotBytes;
            bytes = Math.Min(bytes, shared > arena ? shared - arena : 0);
        }
        PlacementPlan plan = with(beside, bytes);
        return KvFirstPlan(host, bytes, off, plan) with { KvFirstNote = Kept };
    }

    /// <summary>The plan with a budget of <paramref name="bytes"/>. An arena is smaller from the start:
    /// <paramref name="plan"/>, on the side that <paramref name="off"/> chose. The page cache gives way only as
    /// conversations are parked: <paramref name="off"/> with the budget, whose cost the shown estimates count.</summary>
    private static PlacementPlan KvFirstPlan(HostTier host, ulong bytes, PlacementPlan off, PlacementPlan plan) =>
        host.Source == ExpertSource.Arena
            ? plan with { AutoUsesGpuWithoutSplit = off.AutoUsesGpu }
            : off with
            {
                PrefixCacheBytes = bytes, PrefixCacheNote = plan.PrefixCacheNote, BudgetEstimates = new BudgetEstimates(() => plan),
            };

    /// <summary>The worst relative loss of <paramref name="on"/> against <paramref name="off"/> among decode with the
    /// context half full and full, a steady agent turn and a cold first request (<see cref="AgentTurn"/>), and which
    /// it is.</summary>
    internal static (double Loss, string What) KvFirstLoss(PlacementPlan off, PlacementPlan on)
    {
        static double Slower(double off, double on) => off > 0 ? 1 - on / off : 0;
        static double Longer(double off, double on) => off > 0 && double.IsFinite(off) ? on / off - 1 : 0;
        return new[]
        {
            (Slower(off.SideTokensPerSecond, on.SideTokensPerSecond), "decode with the context half full"),
            (Slower(off.EstimatedFullTokensPerSecond, on.EstimatedFullTokensPerSecond), "decode with the context full"),
            (Longer(off.SteadyTurnSeconds, on.SteadyTurnSeconds), "a steady agent turn"),
            (Longer(off.ColdTurnSeconds, on.ColdTurnSeconds), $"a {AgentTurn.ColdPromptTokens / 1000}K first request"),
        }.MaxBy(x => x.Item1);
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

    /// <summary>The host side of the experts: which source backs them and how much RAM it has for them.</summary>
    public readonly record struct HostTier(ExpertSource Source, int ArenaSlots, ulong SlotBytes, ulong HostExpertBytes,
        double RamExpertBytes, string? Note)
    {
        /// <summary>The tier with <paramref name="bytes"/> less RAM for the page cache of its experts.</summary>
        public HostTier Less(ulong bytes) => this with { RamExpertBytes = Math.Max(0, RamExpertBytes - bytes) };

        /// <summary>The tier beside <paramref name="bytes"/> of parked conversations: an arena of what they leave of the
        /// <paramref name="shared"/> RAM (never under its minimum), or that much less page cache.</summary>
        public HostTier Beside(ModelConfig c, ulong bytes, ulong shared)
        {
            if (Source != ExpertSource.Arena)
            {
                return Less(bytes);
            }
            ulong left = shared > bytes ? (shared - bytes) / SlotBytes : 0;
            int slots = Math.Min(ArenaSlots, Math.Max(ExpertStore.MinSlots(c), (int)Math.Min(left, int.MaxValue)));
            return this with { ArenaSlots = slots, RamExpertBytes = (double)slots * SlotBytes };
        }
    }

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
        if (!c.IsMoe || hostExperts == 0 || o.Debug.ExpertSource == ExpertSource.Mmap ||
            (o.Debug.ExpertSource == ExpertSource.Auto && o.Debug.ExpertArena <= 0 &&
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
        long budget = o.Debug.ExpertArena > 0 ? o.Debug.ExpertArena
            : hw.RamAvailable > otherHost + HostReserveBytes ? (long)(hw.RamAvailable - otherHost - HostReserveBytes) : 0;
        if (limit > 0 && o.Debug.ExpertArena <= 0)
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

    /// <summary>Share of the estimated plain decode speed, with the context full, an expert cache may lose to the GPU MTP
    /// draft head. Above it a head that joins the plan is left out (<see cref="PlanOptions.MtpJoins"/>). A few
    /// percent of plain speed buy 18-28% on repetitive text, which is what agents write (Qwen4-35B-A3B, docs/decisions.md,
    /// "The draft head joins the plan without it").</summary>
    public const double MtpCacheTolerance = 0.10;

    /// <summary>The same share where the head does not join (<see cref="PlanOptions.MtpJoins"/>) but is planned with the
    /// context and the batch: <c>--speculative on</c>, whose head runs on the CPU instead (a speculative step costs about 5 ms
    /// there, 1.4 on the GPU), a trunk with CPU layers, and the search for a longer context.</summary>
    public const double MtpPlannedCacheTolerance = 0.05;

    /// <summary><c>--speculative auto</c> beside a trunk that is wholly on the GPU: <paramref name="off"/>, the options chosen
    /// without the draft head (the context and the prefill batch of <c>--speculative off</c>), with the head and the
    /// speculation of <paramref name="o"/>. The solver
    /// then places the head or leaves it out, so neither it nor its limit can move the context or the batch. It is left out as
    /// well where the plan with it would read a context past <see cref="ContextSize.AgentTarget"/> in more than
    /// <paramref name="readSeconds"/>. Null: the trunk is not wholly on the GPU.</summary>
    internal static PlanOptions? WithDraftHead(ModelInventory inv, HardwareInfo hw, PlanOptions off, PlanOptions o, double? readSeconds)
    {
        PlacementPlan? Try(PlanOptions options)
        {
            try
            {
                return Solve(inv, hw, options with { KvFirst = false }); // as the context search reads it
            }
            catch (OutOfVideoMemoryException)
            {
                return null;
            }
        }
        if (Try(off) is not { } plain || plain.GpuLayers < plain.LayerCount || !plain.HeadOnGpu)
        {
            return null;
        }
        PlanOptions with = off with { Mtp = o.Mtp, MtpOnGpuOnly = true, MtpJoins = true, Speculation = o.Speculation };
        if (readSeconds is { } most && off.ContextSize > ContextSize.AgentTarget &&
            Try(with) is { MtpOnGpu: true, ReadSeconds: var read } && read > most)
        {
            string minutes = (read / 60).ToString("F1", CultureInfo.InvariantCulture);
            return with with { Mtp = false, NoMtpNote = $"with it, {off.ContextSize} tokens would take {minutes} min to read from nothing (at most {most / 60:F0})" };
        }
        return with;
    }

    /// <summary>Where the MTP draft head of a plan with <paramref name="count"/> GPU layers goes: on the GPU (its
    /// VRAM) when every layer and the head are there, the kernels cover it and it fits, costing a slot cache at most
    /// <see cref="MtpCacheTolerance"/> (<see cref="MtpPlannedCacheTolerance"/>) of its estimated speed and resident experts nothing; else on the CPU, with a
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
            with = Experts(inv, o, count, available, used + bytes, o.MtpJoins ? bytes : 0);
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
                o.Debug.DecodeMissPolicy, null, ram, o.DecodeKeys, uploads: DecodeUploadsOf(hw, o));
            DecodeEstimate smaller = Estimate(inv, hw.Cost, count, headOnGpu, with.Mode, with.Slots,
                o.Debug.DecodeMissPolicy, null, ram, o.DecodeKeys, uploads: DecodeUploadsOf(hw, o));
            if (with.Slots < MinSlots(c) || smaller.TokensPerSecond < (1 - (o.MtpJoins ? MtpCacheTolerance : MtpPlannedCacheTolerance)) * full.TokensPerSecond)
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
        int count, ulong available, ulong used, ulong draftHead, ExpertChoice experts)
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
            with = Experts(inv, o, count, available, used + bytes, draftHead);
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

    /// <summary>Expert placement of the GPU layers: mode, cache slots, slot size and VRAM.</summary>
    /// <summary><see cref="FitSlots"/>: cache slots that fit (whatever the mode; the prefill-only slots of Cpu
    /// mode). <see cref="SuperBatchBytes"/>: VRAM super-batch=auto took from the slots for the sub-batches' hidden
    /// states (a slot cache with every layer on the GPU; 0: no super-batches).</summary>
    public readonly record struct ExpertChoice(ExpertMode Mode, int Slots, ulong SlotBytes, ulong VramBytes,
        int FitSlots = 0, ulong SuperBatchBytes = 0);

    /// <summary>Experts of the first <paramref name="count"/> layers: resident if they all fit next to
    /// <paramref name="used"/> bytes, else a slot cache, else the CPU (or the forced mode; throws
    /// <see cref="OutOfVideoMemoryException"/> when that does not fit). <paramref name="draftHead"/>: the part of
    /// <paramref name="used"/> that is the MTP draft head, which costs the cache slots but not its super-batches (<see cref="PlanOptions.MtpJoins"/>; 0 elsewhere).</summary>
    internal static ExpertChoice Experts(ModelInventory inv, PlanOptions o, int count, ulong available, ulong used,
        ulong draftHead = 0)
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
        if (c.IsMoe && count > 0 && !gpuSupported && o.Debug.ExpertMode is ExpertMode.Resident or ExpertMode.Cache)
        {
            throw new NotSupportedException(
                $"experts={o.Debug.ExpertMode.ToString()!.ToLowerInvariant()}: the GPU expert kernels do not cover this " +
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
            ulong superBatch = count == c.LayerCount && o.Debug.SuperBatchTokens is null
                ? SuperBatchBytes(c, DebugOptions.AutoSuperBatchTokens, Math.Max(1, o.MaxBatch), o.Debug.RouteAhead)
                : 0;
            if (superBatch > Math.Min(free + draftHead, maxCache) * AutoSuperBatchCacheShare)
            {
                superBatch = 0;
            }
            long fitSlots = (long)((Math.Min(free, maxCache) - superBatch) / slotBytes);
            if (o.Debug.MaxExpertSlots > 0)
            {
                fitSlots = Math.Min(fitSlots, o.Debug.MaxExpertSlots);
            }
            fitSlots = Math.Min(fitSlots, (long)gpuExperts);
            fit = (int)Math.Max(0, fitSlots);
            ExpertMode? forced = o.Debug.ExpertMode;
            if (forced is ExpertMode.Resident && resident > free)
            {
                throw new OutOfVideoMemoryException(
                    $"resident experts need {resident >> 20} MiB, {free >> 20} MiB are left after the other weights");
            }
            if (forced is ExpertMode.Cache && fitSlots < MinSlots(c))
            {
                throw new OutOfVideoMemoryException($"{free >> 20} MiB leave room for only {fitSlots} expert slots");
            }
            if (forced is ExpertMode.Resident || (forced is null && resident <= free && o.Debug.MaxExpertSlots == 0))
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
