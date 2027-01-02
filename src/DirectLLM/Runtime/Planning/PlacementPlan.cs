using System.Globalization;
using System.Text;
using DirectLLM.Gpu;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>The decode estimate (tokens/s) of a plan's side with <c>keys</c> positions in the cache, and optionally
/// a given expert-cache hit rate instead of the estimated one (to tell the hit-rate model from the rest of the cost
/// model). Not part of the plan's identity: two plans with the same decisions estimate the same, so any two
/// estimators compare equal.</summary>
internal sealed class DecodeEstimator(Func<int, double?, double> estimate)
{
    public double At(int keys, double? cacheHitRate = null) => estimate(keys, cacheHitRate);

    public override bool Equals(object? obj) => obj is DecodeEstimator;

    public override int GetHashCode() => 0;
}

/// <summary>The decode estimate with speculative decoding (one MTP draft per step,
/// <see cref="PlacementSolver.SpeculativeTokensPerSecond"/>), at the assumed draft acceptance
/// (<see cref="PlacementSolver.SpeculativeAcceptance"/>) and at the ends of its range. It depends on the text, so it
/// stands beside the plain estimate and decides nothing (the context, the picks and the placement use the plain
/// one). <see cref="Adaptive"/>: <c>--speculative auto</c>, which decodes plainly where drafts lose, so it is never
/// below the plain estimate.</summary>
internal sealed record SpeculationEstimate(double TokensPerSecond, double LowTokensPerSecond, double HighTokensPerSecond,
    double DraftSeconds, bool Adaptive)
{
    public override string ToString() =>
        $"{TokensPerSecond:F1} tok/s at {PlacementSolver.SpeculativeAcceptance:P0} draft acceptance " +
        $"({LowTokensPerSecond:F1}-{HighTokensPerSecond:F1} at {PlacementSolver.SpeculativeAcceptanceLow:P0}-" +
        $"{PlacementSolver.SpeculativeAcceptanceHigh:P0}; draft {DraftSeconds * 1e3:F1} ms" +
        (Adaptive ? ", auto: plain steps where drafts lose" : "") + ")";
}

/// <summary>The estimates of a plan with its prefix cache budget full (<see cref="PlacementPlan.Shown"/>), made when first
/// shown. Not part of the plan's identity, like <see cref="DecodeEstimator"/>.</summary>
internal sealed class BudgetEstimates(Func<PlacementPlan> build)
{
    private readonly Lazy<PlacementPlan> _plan = new(build);

    public PlacementPlan Plan => _plan.Value;

    public override bool Equals(object? obj) => obj is BudgetEstimates;

    public override int GetHashCode() => 0;
}

/// <summary>The solver's decision. Dense: the first <see cref="GpuLayers"/> layers on the GPU (like -ngl), the head
/// too when all are. MoE: GPU layers keep attention, norms and router resident; their routed experts are resident,
/// cached in <see cref="ExpertSlots"/> VRAM slots, or computed on the CPU (<see cref="ExpertMode"/>).</summary>
internal sealed record PlacementPlan
{
    public required int GpuLayers { get; init; }
    public required int LayerCount { get; init; }
    public required bool HeadOnGpu { get; init; }
    public required bool IsMoe { get; init; }
    public required ExpertMode ExpertMode { get; init; }
    public required int ExpertSlots { get; init; }
    public required ulong ExpertSlotBytes { get; init; }

    /// <summary>Cpu expert mode: VRAM slots that only prefill batches use, uploading their experts for the grouped
    /// GEMM (<see cref="GpuMoeOptions.PrefillCacheSlots"/>); counted in <see cref="ExpertVramBytes"/>.</summary>
    public int PrefillExpertSlots { get; init; }

    /// <summary>Tokens a long prompt runs layer by layer over (<see cref="Model.Transformer.SuperBatchTokens"/>; 0:
    /// batch-major): super-batch=N rounded down to whole batches, or auto's when the expert cache gave up the VRAM of
    /// the sub-batches' hidden states (<see cref="PlacementSolver.ExpertChoice.SuperBatchBytes"/>, counted in
    /// <see cref="ScratchBytes"/>). Only with every layer on the GPU.</summary>
    public int SuperBatchTokens { get; init; }

    /// <summary>Whether a load of the plan puts the prefill's expert uploads on the GPU's copy queue (copy-queue=auto:
    /// <see cref="Gpu.AdapterDefaults.CopyQueueFor"/>), where they run beside the kernels.</summary>
    public bool ExpertCopyQueue { get; init; }

    /// <summary>VRAM: resident non-expert weights (incl. head), experts, KV, scratch, and what was available.</summary>
    public required ulong WeightBytes { get; init; }
    public required ulong ExpertVramBytes { get; init; }
    public required ulong KvBytes { get; init; }

    /// <summary>KV (and recurrent state) of the GPU layers for every session: when a session is created
    /// (<see cref="KvStartContext"/> positions) and with its context full. In a full card a session takes the full
    /// context's at once (<see cref="KvHeldFromStart"/>), else KV grows on demand; <see cref="KvBytes"/> is what the plan reserves: the start's when the expert cache lends the rest (<see cref="ExpertSlotsFull"/>),
    /// else the full context's.</summary>
    public ulong KvStartBytes { get; init; }
    public ulong KvFullBytes { get; init; }
    public int KvStartContext { get; init; }

    /// <summary>Live expert slots with every session's context full: the cache gives pages back to the KV as it grows
    /// (<see cref="ExpertSlots"/> at the start; equal when nothing is lent).</summary>
    public int ExpertSlotsFull { get; init; }

    /// <summary>Slots per expert-cache page when the cache lends VRAM to the KV (the governor gives back whole
    /// pages); 0: pages of <see cref="GpuMoeOptions.MaxPageBytes"/>.</summary>
    public int ExpertPageSlots { get; init; }

    /// <summary>When the cache lends VRAM to the KV: what the sessions' KV may grow into beyond
    /// <see cref="KvBytes"/> before it takes cache pages (the plan's free VRAM less the cache's reserve).</summary>
    public ulong KvSpareBytes { get; init; }

    /// <summary>Estimated decode hit rate with the context full (<see cref="ExpertSlotsFull"/> slots).</summary>
    public double EstimatedFullHitRate { get; init; }

    /// <summary>Whether the expert cache gives pages back as the KV grows.</summary>
    public bool KvLendsToCache => ExpertMode == ExpertMode.Cache && ExpertSlotsFull < ExpertSlots;

    /// <summary>Whether a session takes the KV of its whole context when it is created: nothing borrows that VRAM, and the
    /// plan leaves less than <see cref="PlacementSolver.KvHoldSpareBytes"/> beside it, so a growth could be refused once
    /// other programs take some.</summary>
    public bool KvHeldFromStart => !KvLendsToCache &&
        AvailableBytes < TotalBytes + (KvFullBytes - KvBytes) + PlacementSolver.KvHoldSpareBytes;

    public required ulong ScratchBytes { get; init; }
    public required ulong AvailableBytes { get; init; }

    /// <summary>What limited <see cref="AvailableBytes"/> (null = no GPU): the DXGI budget, the physically free VRAM
    /// or a user limit (<see cref="HardwareInfo.VramBoundBy"/>).</summary>
    public VramBound? VramBound { get; init; }

    /// <summary>Bytes of the model the CPU reads from RAM (page cache of the mmap): CPU layers, embeddings, head when
    /// on the CPU, and the experts not in VRAM.</summary>
    public required ulong RamBytes { get; init; }

    /// <summary>Qwen4's n-gram table (<see cref="ModelInventory.PleTableBytes"/>): read from the mmap a few rows
    /// per token, so in neither the VRAM nor the RAM figures.</summary>
    public ulong PleTableBytes { get; init; }

    /// <summary>Host memory of the vision encoder (<see cref="ModelInventory.VisionBytes"/>); 0 without one.</summary>
    public ulong VisionBytes { get; init; }

    /// <summary>VRAM of the vision encoder on the GPU (<see cref="Vision.GpuVisionEncoder"/>); 0 = it runs on the CPU
    /// (<see cref="VisionNote"/> says why), or there is no mmproj.</summary>
    public ulong VisionVramBytes { get; init; }

    /// <summary>Whether the vision encoder runs on the GPU.</summary>
    public bool VisionOnGpu => VisionVramBytes > 0;

    /// <summary>VRAM reserved for the LoRA adapters' pairs (<see cref="ModelInventory.LoraVramBytes"/>); 0 without
    /// adapters or GPU layers.</summary>
    public ulong LoraVramBytes { get; init; }

    /// <summary>Host memory of the LoRA adapters' pairs (<see cref="ModelInventory.LoraBytes"/>).</summary>
    public ulong LoraBytes { get; init; }

    /// <summary>Why an mmproj's encoder stays on the CPU (null: on the GPU, or no mmproj).</summary>
    public string? VisionNote { get; init; }

    public required string Adapter { get; init; }

    /// <summary>Estimated decode hit rate of the expert cache (<see cref="PlacementSolver.EstimateHitRate"/>).</summary>
    public required double EstimatedHitRate { get; init; }

    /// <summary>Estimated bytes per decoded token: read from VRAM, uploaded over PCIe, read by the CPU from RAM.</summary>
    public required ulong VramReadPerToken { get; init; }
    public required ulong PcieBytesPerToken { get; init; }
    public required ulong RamReadPerToken { get; init; }

    /// <summary>Cost-model decode estimates (tokens/s) for this plan and for running everything on the CPU, with
    /// half the context in the cache (<see cref="PlanOptions.DecodeKeys"/>).</summary>
    public required double EstimatedTokensPerSecond { get; init; }
    public required double EstimatedCpuTokensPerSecond { get; init; }

    /// <summary>The decode estimate of the plan's side (GPU, or the CPU when the plan has no GPU layer) with an empty
    /// cache and with a full one: attention reads every cached key, so decode slows down as the context fills.</summary>
    public double EstimatedEmptyTokensPerSecond { get; init; }
    public double EstimatedFullTokensPerSecond { get; init; }

    /// <summary>The decode estimate of the plan's side with speculative decoding, with the context half full; null
    /// when the build decodes plainly (<c>--speculative off</c>, no MTP layer, a family that does not speculate
    /// there).</summary>
    public SpeculationEstimate? Speculation { get; init; }

    /// <summary>The decode estimate of the plan's side at any fill of the cache, for comparing the cost model with a
    /// measurement (<c>dllm dev ctxbench</c>).</summary>
    public DecodeEstimator? Estimator { get; init; }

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

    /// <summary>DirectML prefill attention: rows per pass (0 = off, the own kernel only), the VRAM reserved for its
    /// temporary and mask, the batches it applies to (pos0 + n keys at least), and why it is off.</summary>
    public int DmlAttentionRows { get; init; }
    public ulong DmlAttentionBytes { get; init; }
    public int DmlAttentionMinKeys { get; init; } = Gpu.AdapterDefaults.Fallback.DmlAttentionMinKeys;
    public string? DmlAttentionNote { get; init; }

    public bool DmlAttention => DmlAttentionRows > 0;

    /// <summary><paramref name="paths"/> with the prefill attention a load of this plan runs: DirectML
    /// (<see cref="PrefillAttentionPath.Dml"/> over <see cref="DmlAttentionMinKeys"/> keys) only where the plan reserved
    /// its VRAM, the own kernels otherwise. The load's kernels and the plan's prefill estimate both take their
    /// attention kernel from these paths (<see cref="PrefillAttention.KernelFor"/>).</summary>
    public KernelPaths WithAttention(KernelPaths paths) => paths with
    {
        PrefillAttention = DmlAttention ? PrefillAttentionPath.Dml : PrefillAttentionPath.Own,
        DmlAttentionMinKeys = DmlAttentionMinKeys,
    };

    /// <summary>VRAM of the MTP draft head on the GPU (<see cref="Gpu.GpuMtpHead"/>: the MTP layer's weights, its
    /// resident experts, its KV for every planned session and its buffers); 0 = the draft head runs on the CPU, is left
    /// out (<see cref="NoMtp"/>), or is not wanted.</summary>
    public ulong MtpBytes { get; init; }

    /// <summary>The part of <see cref="MtpBytes"/> that is the MTP layer's KV with the context full (every planned session):
    /// it grows with the context like the trunk's, so it counts in the VRAM the KV shares with the expert cache
    /// (<see cref="Gpu.GpuBackend.KvShareBytes"/>) instead of taking cache pages the plan left the cache.</summary>
    public ulong MtpKvBytes { get; init; }

    /// <summary>Whether the MTP draft head runs on the GPU.</summary>
    public bool MtpOnGpu => MtpBytes > 0;

    /// <summary>Whether routed experts run on the GPU in prefill: resident or cached ones, the prefill-only slots of
    /// experts on the CPU, or the MTP layer's (always resident).</summary>
    public bool ExpertsOnGpu =>
        IsMoe && GpuLayers > 0 && (ExpertMode != ExpertMode.Cpu || PrefillExpertSlots > 0 || MtpOnGpu);

    /// <summary>A wanted MTP draft head is not loaded (<see cref="PlanOptions.MtpOnGpuOnly"/>): the model decodes
    /// plainly.</summary>
    public bool NoMtp { get; init; }

    /// <summary>Why a wanted MTP draft head stays on the CPU, or is left out (<see cref="NoMtp"/>); null: on the GPU, or not
    /// wanted.</summary>
    public string? MtpNote { get; init; }

    /// <summary>VRAM of the prefill stream (<see cref="GpuLayerStream"/>): prefill batches of the CPU layers run on
    /// the GPU with their weights streamed in. 0 = the CPU layers prefill on the CPU.</summary>
    public ulong StreamBytes { get; init; }

    /// <summary>Host memory of the prefill stream: its write-combined staging ring and K/V readback buffer.</summary>
    public ulong StreamHostBytes { get; init; }

    /// <summary>The prefill stream's per-batch decision (null = no stream).</summary>
    public StreamCostModel? StreamCost { get; init; }

    /// <summary>Why the stream is reserved (spare VRAM, or the gain that pays for the GPU layers it costs).</summary>
    public string? StreamReason { get; init; }

    /// <summary>The prefix cache's RAM budget (docs/design-prefix-cache.md, "Host memory"): conversations a request
    /// would replace are parked in RAM up to this many bytes (a ceiling, not a reservation); 0 = off.</summary>
    public ulong PrefixCacheBytes { get; init; }

    /// <summary>How <see cref="PrefixCacheBytes"/> was chosen: "auto", "off", "set" (given), or why auto is 0.</summary>
    public string PrefixCacheNote { get; init; } = "off";

    /// <summary>Conversations come before expert speed (<see cref="EngineOptions.KvFirst"/>).</summary>
    public bool KvFirst { get; init; }

    /// <summary>The share of the host experts that lost its RAM to parked conversations
    /// (<see cref="PlacementSolver.KvFirstSplit"/>): read from the SSD when needed, in the decode and prefill estimates.</summary>
    public double KvFirstExpertShare { get; init; }

    /// <summary>The plan with the RAM its prefix cache budget takes from the experts' page cache counted in the estimates;
    /// null where the budget takes none. For <see cref="Shown"/> alone.</summary>
    internal BudgetEstimates? BudgetEstimates { get; init; }

    /// <summary>This plan with the estimates to show: those of <see cref="BudgetEstimates"/>, so that plans with
    /// different budgets compare on one basis. What a choice reads (the GPU or the CPU, the context, the batch, the
    /// agent fit, a recommendation) are the estimates of the plan itself, which count the page cache as the experts'
    /// alone: the budget is a ceiling, and the store may be empty.</summary>
    internal PlacementPlan Shown => BudgetEstimates?.Plan is not { } p ? this : this with
    {
        BudgetEstimates = null,
        EstimatedTokensPerSecond = p.EstimatedTokensPerSecond,
        EstimatedCpuTokensPerSecond = p.EstimatedCpuTokensPerSecond,
        EstimatedEmptyTokensPerSecond = p.EstimatedEmptyTokensPerSecond,
        EstimatedFullTokensPerSecond = p.EstimatedFullTokensPerSecond,
        EstimatedHitRate = p.EstimatedHitRate,
        EstimatedFullHitRate = p.EstimatedFullHitRate,
        EstimatedRamHitRate = p.EstimatedRamHitRate,
        VramReadPerToken = p.VramReadPerToken,
        PcieBytesPerToken = p.PcieBytesPerToken,
        RamReadPerToken = p.RamReadPerToken,
        SsdReadPerToken = p.SsdReadPerToken,
        Speculation = p.Speculation,
        Estimator = p.Estimator,
        Prefill = p.Prefill,
    };

    /// <summary>What <see cref="KvFirst"/> did to the RAM, or why nothing; null where it does not apply.</summary>
    public string? KvFirstNote { get; init; }

    /// <summary>The plan's line about <see cref="KvFirst"/>.</summary>
    public string KvFirstText =>
        KvFirst ? "on (recommended for agents): " + (KvFirstNote ?? "the RAM split is the same as with it off") : "off";

    /// <summary>What the RAM split of <see cref="PlacementSolver.KvFirstSplit"/> gave and costs against
    /// <paramref name="off"/>.</summary>
    internal string KvFirstSplitText(PlacementPlan off)
    {
        static string G(double b) => $"{b / (1UL << 30):F1} GiB";
        string rest = ExpertSource == ExpertSource.Arena
            ? $", {G(ArenaBytes)} for experts ({G(off.ArenaBytes)} with it off)"
            : KvFirstExpertShare > 0
                ? $", from the experts' page cache (the SSD serves {G(KvFirstExpertShare * HostExpertBytes)} of them when it is full)"
                : ", the experts keep theirs";
        return $"{G(PrefixCacheBytes)} of RAM for parked conversations ({G(off.PrefixCacheBytes)} with it off){rest}; est. decode {SideTokensPerSecond:F1} tok/s with " +
               $"the context half full ({off.SideTokensPerSecond:F1} with it off), an agent turn {SteadyTurnSeconds:F1} s ({off.SteadyTurnSeconds:F1})";
    }

    /// <summary>Host bytes of one parked conversation of <see cref="PrefixCacheExampleTokens"/> tokens.</summary>
    public ulong PrefixEntryBytes { get; init; }

    /// <summary>The conversation length the plan's prefix cache line counts in (an agent's first prompt).</summary>
    public const int PrefixCacheExampleTokens = 17 * 1024;

    /// <summary>"up to 4.0 GiB of RAM (about 5 conversations of 17K tokens)", or "off (...)".</summary>
    public string PrefixCacheText
    {
        get
        {
            static string G(ulong b) => $"{b / (double)(1UL << 30):F1} GiB";
            if (PrefixCacheBytes == 0)
            {
                return PrefixCacheNote == "off" ? "off" : $"off ({PrefixCacheNote})";
            }
            string count = PrefixEntryBytes == 0 ? ""
                : PrefixCacheBytes >= PrefixEntryBytes
                    ? $" (about {PrefixCacheBytes / PrefixEntryBytes} conversations of {PrefixCacheExampleTokens / 1024}K tokens)"
                    : $" (a conversation of {PrefixCacheExampleTokens / 1024}K tokens takes {G(PrefixEntryBytes)})";
            return $"up to {G(PrefixCacheBytes)} of RAM{count}" + (PrefixCacheNote == "auto" ? "" : $", {PrefixCacheNote}");
        }
    }

    /// <summary>Prefill batch size the plan was made for.</summary>
    public int MaxBatch { get; init; } = 256;

    /// <summary>KV capacity per session the plan was made for, in tokens.</summary>
    public int ContextSize { get; init; } = 4096;

    /// <summary>How the context was chosen (null = it was given).</summary>
    public string? ContextNote { get; init; }

    /// <summary>The target of <c>--context auto:N</c> the context was chosen for; null for any other goal.</summary>
    public int? AgentTarget { get; init; }

    /// <summary>That target is the one of <see cref="Runtime.ContextSize.Agents"/>, not one the user named.</summary>
    public bool AgentsGoal { get; init; }

    /// <summary>How well the plan serves code agents: set for <c>auto:N</c> plans (<see cref="AgentTarget"/>),
    /// null otherwise.</summary>
    public AgentFit? AgentFit { get; init; }

    /// <summary>What an <c>auto:N</c> plan paid from the first token for its context; null when it paid nothing.</summary>
    public AgentCost? AgentCost { get; init; }

    /// <summary>The prefill estimate of the plan's side (null for plans built without one).</summary>
    public PrefillEstimator? Prefill { get; init; }

    /// <summary>Estimated prefill tok/s of <paramref name="tokens"/> new prompt tokens from
    /// <paramref name="position"/> (0 without an estimate); <paramref name="cold"/>: the expert cache starts empty, as
    /// in the first request after a load without hot experts.</summary>
    public double EstimatedPrefillTokensPerSecond(int tokens, int position, bool cold = false) =>
        Prefill?.TokensPerSecond(Math.Min(tokens, ContextSize), Math.Clamp(position, 0, ContextSize - Math.Min(tokens, ContextSize)), cold) ?? 0;

    /// <summary>Estimated prefill tok/s of a steady agent turn: <see cref="AgentTurn.SteadyPromptTokens"/> with the
    /// context half full.</summary>
    public double EstimatedSteadyPrefillTokensPerSecond =>
        EstimatedPrefillTokensPerSecond(AgentTurn.SteadyPromptTokens, ContextSize / 2);

    /// <summary>Estimated prefill tok/s of a cold first request: <see cref="AgentTurn.ColdPromptTokens"/> (at most
    /// the context) from position 0. The speed floors apply to it: it is the wait an agent's request timeout
    /// meets.</summary>
    public double EstimatedColdPrefillTokensPerSecond =>
        EstimatedPrefillTokensPerSecond(Math.Min(AgentTurn.ColdPromptTokens, ContextSize - 1), 0);

    /// <summary>The decode estimate of the plan's side with the context half full.</summary>
    internal double SideTokensPerSecond => GpuLayers > 0 ? EstimatedTokensPerSecond : EstimatedCpuTokensPerSecond;

    /// <summary>Estimated seconds of a cold first request (<see cref="AgentTurn.ColdPromptTokens"/> from position
    /// 0, at most the context) before the first token.</summary>
    public double ColdTurnSeconds => Prefill?.Seconds(Math.Min(AgentTurn.ColdPromptTokens, ContextSize - 1), 0) ?? 0;

    /// <summary>Estimated seconds to read a full context from nothing: what losing the KV cache of a long conversation
    /// costs (0 without an estimate).</summary>
    public double ReadSeconds => Prefill?.Seconds(ContextSize, 0) ?? 0;

    /// <summary>Estimated seconds of a steady agent turn: <see cref="AgentTurn.SteadyPromptTokens"/> prefilled and
    /// <see cref="AgentTurn.SteadyDecodeTokens"/> decoded with the context half full.</summary>
    public double SteadyTurnSeconds
    {
        get
        {
            double prefill = EstimatedSteadyPrefillTokensPerSecond, decode = SideTokensPerSecond;
            return prefill <= 0 || decode <= 0 ? double.PositiveInfinity
                : Math.Min(AgentTurn.SteadyPromptTokens, ContextSize) / prefill + AgentTurn.SteadyDecodeTokens / decode;
        }
    }

    /// <summary>The speed warnings of an agent plan (docs/design.md, "Agent turns, speed lines and fit"): decode
    /// with the context full under <see cref="ContextSize.AgentDecodeWarn"/> or the cold first request's prefill under
    /// <see cref="ContextSize.AgentPrefillWarn"/>, both counted (times <see cref="ContextSize.AgentSafetyFactor"/>).</summary>
    public IReadOnlyList<string> AgentSpeedWarnings => AgentWarningsOf(this);

    /// <summary>The warnings that apply to <paramref name="choice"/>, with this plan's figures (<see cref="Shown"/>).</summary>
    internal IReadOnlyList<string> AgentWarningsOf(PlacementPlan choice)
    {
        var list = new List<string>();
        if (choice.SlowAgentDecode)
        {
            list.Add($"decode with the context full est. {EstimatedFullTokensPerSecond:F1} tok/s");
        }
        if (choice.SlowAgentPrefill)
        {
            list.Add($"prefill est. {EstimatedColdPrefillTokensPerSecond:F0} tok/s: a {AgentTurn.ColdPromptTokens / 1000}K first request about {ColdTurnSeconds:F0} s");
        }
        return list;
    }

    /// <summary>The decode warning of <see cref="AgentSpeedWarnings"/> applies.</summary>
    public bool SlowAgentDecode => EstimatedFullTokensPerSecond > 0 &&
        EstimatedFullTokensPerSecond * Runtime.ContextSize.AgentSafetyFactor < Runtime.ContextSize.AgentDecodeWarn;

    /// <summary>The prefill warning of <see cref="AgentSpeedWarnings"/> applies.</summary>
    public bool SlowAgentPrefill => EstimatedColdPrefillTokensPerSecond is > 0 and var prefill &&
        prefill * Runtime.ContextSize.AgentSafetyFactor < Runtime.ContextSize.AgentPrefillWarn;

    /// <summary>Whether <see cref="ContextSize.AutoTarget"/> refuses the plan: counted decode with the context full
    /// under <see cref="Runtime.ContextSize.AgentDecodeRefuse"/> or prefill under <see cref="Runtime.ContextSize.AgentPrefillRefuse"/>.</summary>
    public bool BelowAgentFloors =>
        EstimatedFullTokensPerSecond * Runtime.ContextSize.AgentSafetyFactor < Runtime.ContextSize.AgentDecodeRefuse ||
        (Prefill is not null && EstimatedColdPrefillTokensPerSecond * Runtime.ContextSize.AgentSafetyFactor < Runtime.ContextSize.AgentPrefillRefuse);

    /// <summary>Prompt lengths from position 0 whose prefill estimate <see cref="PrefillText"/> lists (those under the
    /// context, then the context itself).</summary>
    public static readonly int[] PrefillTextPrompts = [512, 4096, 16384, 65536];

    /// <summary>The prefill estimate line of <see cref="Describe"/>: tok/s of prompts from position 0 and the term that
    /// costs each most (<see cref="PrefillTerms.Bound"/>), and for a plan that uploads experts per batch the first
    /// request after a load, whose expert cache starts empty: "Prefill estimate from position 0: 512 tokens 1015 tok/s
    /// (GEMM), 4K 981 (GEMM), ...". Null without an estimate.</summary>
    public string? PrefillText
    {
        get
        {
            if (Prefill is null || ContextSize <= 1)
            {
                return null;
            }
            static string K(int n) => n % 1024 == 0 ? $"{n / 1024}K" : n.ToString(CultureInfo.InvariantCulture);
            var parts = new List<string>();
            foreach (int n in PrefillTextPrompts.Where(n => n < ContextSize).Append(ContextSize))
            {
                PrefillTerms t = Prefill.Terms(Math.Min(n, ContextSize), 0);
                parts.Add(string.Create(CultureInfo.InvariantCulture,
                    $"{(parts.Count == 0 ? $"{K(n)} tokens" : K(n))} {n / t.Total:F0}{(parts.Count == 0 ? " tok/s" : "")} ({t.Bound})"));
            }
            string text = "Prefill estimate from position 0: " + string.Join(", ", parts);
            if (IsMoe && GpuLayers > 0 && (ExpertMode == ExpertMode.Cache || PrefillExpertSlots > 0))
            {
                int n = Math.Min(4096, ContextSize);
                text += string.Create(CultureInfo.InvariantCulture,
                    $"; the first request after a load (expert cache empty): {K(n)} {Prefill.TokensPerSecond(n, 0, cold: true):F0}");
            }
            return text;
        }
    }

    /// <summary>Batch sizes whose stream decision <see cref="Describe"/> lists.</summary>
    public static readonly int[] StreamDecisionBatches = [16, 32, 64, 256];

    /// <summary>The stream decision of each of <see cref="StreamDecisionBatches"/> (within the batch size) at
    /// <paramref name="pos0"/>: "64: GPU 14.2 vs CPU 52.0 ms/layer".</summary>
    public string StreamDecisions(int pos0)
    {
        if (StreamCost is not { } m)
        {
            return "";
        }
        return string.Join(", ", StreamDecisionBatches.Where(n => n <= MaxBatch).Select(n =>
            $"{n}: {(m.Streams(n, pos0) ? "GPU" : "CPU")} {m.StreamSeconds(n, pos0) * 1e3:F1} vs {m.CpuSeconds(n, pos0) * 1e3:F1}"));
    }

    public string DmlAttentionText => DmlAttention
        ? $"DirectML for prefill batches over {DmlAttentionMinKeys}+ keys, {DmlAttentionRows} rows per pass, " +
          $"{DmlAttentionBytes / (1024.0 * 1024):F0} MiB reserved"
        : $"own kernels (DirectML: {DmlAttentionNote ?? "off"})";

    public bool GpuBeatsCpu => GpuLayers > 0 && EstimatedTokensPerSecond > EstimatedCpuTokensPerSecond;

    /// <summary>Whether <see cref="ComputeDevice.Auto"/> builds this plan on the GPU. A MoE plan needs the GPU estimate
    /// to beat the CPU's (its CPU path is often faster). A dense plan stays on the GPU unless the CPU clearly wins on
    /// measured rates (<see cref="CpuClearlyBeatsGpu"/>): on the uncalibrated defaults (the RX 6800's, which say
    /// nothing about this GPU) it always stays, and a near tie (an integrated GPU on the same RAM as the CPU) must not
    /// flip with calibration noise.</summary>
    public bool AutoUsesGpu => GpuLayers > 0 && (AutoUsesGpuWithoutSplit ?? (IsMoe ? GpuBeatsCpu : !CpuClearlyBeatsGpu));

    /// <summary><see cref="AutoUsesGpu"/> of the plan without the RAM split of <see cref="KvFirst"/>, which does not move
    /// that choice; null without a split.</summary>
    public bool? AutoUsesGpuWithoutSplit { get; init; }

    /// <summary>The decode estimate to show, with the plan's own beside it where the two differ: it is what a choice
    /// read.</summary>
    internal string SpeedText
    {
        get
        {
            string shown = $"{Shown.EstimatedTokensPerSecond:F1}", own = $"{EstimatedTokensPerSecond:F1}";
            return shown == own ? $"{shown} tok/s" : $"{shown} tok/s ({own} with no conversation parked)";
        }
    }

    /// <summary>Why <see cref="AutoUsesGpu"/> is not the side with the higher shown estimate; empty when it is.</summary>
    internal string ChoiceReason
    {
        get
        {
            PlacementPlan s = Shown;
            if (GpuLayers == 0 || AutoUsesGpu == s.EstimatedTokensPerSecond >= s.EstimatedCpuTokensPerSecond)
            {
                return "";
            }
            return IsMoe ? " (chosen without the RAM of parked conversations)"
                : CostModel.Calibrated ? " (the CPU is not clearly faster)" : " (the cost model is not calibrated)";
        }
    }

    /// <summary>How much faster the CPU's decode estimate must be before Auto moves a dense model off the GPU.</summary>
    public const double DenseCpuMargin = 1.3;

    /// <summary>A dense plan on measured rates where the CPU decodes at least <see cref="DenseCpuMargin"/> times faster
    /// than the plan and also prefills at least as fast (GEMM rate against the CPU's batched matmul; an unmeasured
    /// rate counts as its default). WARP (3 GB/s, 10 GFLOP/s) qualifies; an integrated GPU that decodes a little
    /// slower but prefills several times faster does not.</summary>
    public bool CpuClearlyBeatsGpu
    {
        get
        {
            if (!CostModel.Calibrated || EstimatedCpuTokensPerSecond < DenseCpuMargin * EstimatedTokensPerSecond)
            {
                return false;
            }
            double gpuGemm = CostModel.GpuGemmFlops > 0 ? CostModel.GpuGemmFlops : CostModel.DefaultGpuGemmFlops;
            double cpuGemm = CostModel.CpuPrefillFlops > 0 ? CostModel.CpuPrefillFlops : CostModel.DefaultCpuPrefillFlops;
            return cpuGemm >= gpuGemm;
        }
    }

    public ulong TotalBytes =>
        WeightBytes + ExpertVramBytes + KvBytes + ScratchBytes + DmlAttentionBytes + StreamBytes + MtpBytes +
        VisionVramBytes + LoraVramBytes;

    /// <summary>The window of the sliding-window layers (0: none), and the positions behind it they keep: how far a
    /// conversation can go back without being read again (<see cref="Model.KvWindow"/>).</summary>
    public int Window { get; init; }
    public int WindowReserve { get; init; }

    /// <summary>What the layers and the output head on the GPU take: their weights, and their KV with the context
    /// full. It orders two placements of a model by size where the head makes the layer count alone wrong (4 layers and
    /// the head may take more than 9 layers without it).</summary>
    public ulong PlacedBytes => WeightBytes + KvFullBytes;

    /// <summary>The VRAM an output head on the CPU would take beside the GPU layers; 0 where it is on the GPU, cannot run
    /// there or has no GPU layer beside it.</summary>
    public ulong MovableHeadBytes { get; init; }

    /// <summary>The placement in words: the GPU layers, and the output head where the count does not tell.</summary>
    public string PlacedText => $"{GpuLayers} GPU layers" +
        (HeadOnGpu == (GpuLayers == LayerCount) ? "" : HeadOnGpu ? " and the output head" : " without the output head");

    /// <summary>The old one-line summary.</summary>
    public override string ToString() =>
        $"{GpuLayers}/{LayerCount} layers on {Adapter}{(HeadOnGpu ? " + output head" : "")}" +
        (IsMoe && GpuLayers > 0 ? $", experts {ExpertModeText}" : "") +
        $": weights {WeightBytes >> 20} MiB, {(ExpertVramBytes > 0 ? $"experts {ExpertVramBytes >> 20} MiB, " : "")}" +
        $"KV {KvBytes >> 20} MiB, scratch {ScratchBytes >> 20} MiB" +
        (DmlAttention ? $", DML attention {DmlAttentionBytes >> 20} MiB" : "") +
        (StreamBytes > 0 ? $", prefill stream {StreamBytes >> 20} MiB" : "") +
        (MtpBytes > 0 ? $", MTP draft head {MtpBytes >> 20} MiB" : "") +
        (VisionVramBytes > 0 ? $", vision encoder {VisionVramBytes >> 20} MiB" : "") +
        (LoraVramBytes > 0 ? $", LoRA {LoraVramBytes >> 20} MiB" : "") + $" of {AvailableBytes >> 20} MiB available";

    /// <summary>Where the experts of a MoE plan are.</summary>
    public ExpertPlacement Experts => new(ExpertMode, ExpertSlots, PrefillExpertSlots);

    public string ExpertModeText => Experts.ToString();

    public string Describe() => Shown.Describe((AutoUsesGpu ? "GPU" : "CPU") + ChoiceReason);

    private string Describe(string choice)
    {
        static string M(ulong b) => $"{b / (1024.0 * 1024):F0} MiB";
        var s = new StringBuilder();
        s.AppendLine($"GPU: {Adapter}, {M(AvailableBytes)} usable VRAM" + VramBound switch
        {
            Runtime.VramBound.PhysicalFree => " (bound by the physically free VRAM: other processes hold memory)",
            Runtime.VramBound.Limit => " (bound by the VRAM limit)",
            Runtime.VramBound.Budget => " (bound by the DXGI budget)",
            _ => "",
        });
        bool grows = GpuLayers > 0 && !KvHeldFromStart && KvFullBytes > KvStartBytes;
        s.AppendLine($"Context: {ContextSize} tokens per session" +
                     (grows ? $", KV {M(KvStartBytes)} in VRAM at the start ({KvStartContext} tokens), {M(KvFullBytes)} full"
                         : GpuLayers > 0 ? $", KV {M(KvFullBytes)} in VRAM" : "") +
                     (ContextNote is { } why ? $" ({why})" : ""));
        if (grows)
        {
            s.AppendLine("  KV grows as the context fills" + (KvLendsToCache
                ? $"; until then the expert cache holds that VRAM and gives it back a page at a time: {ExpertSlots} " +
                  $"slots at the start, {ExpertSlotsFull} with the context full (est. decode hit rate " +
                  $"{EstimatedFullHitRate:P0} full)"
                : "; the plan keeps the VRAM of the full context free for it"));
        }
        if (Window > 0 && Model.KvWindow.RowsFor(ContextSize, Window, WindowReserve) is int rows && rows < ContextSize)
        {
            s.AppendLine($"  sliding-window layers keep the last {rows} tokens (window {Window}): a conversation goes back up " +
                         $"to {WindowReserve} tokens at once, and further by reading the prompt again");
        }
        s.AppendLine(SuperBatchTokens > 0
            ? $"Prefill batch: {MaxBatch} tokens per pass, layer by layer over super-batches of {SuperBatchTokens}"
            : $"Prefill batch: {MaxBatch} tokens per pass");
        if (PrefillText is { } prefill)
        {
            s.AppendLine(prefill);
        }
        s.AppendLine($"Layers: {GpuLayers}/{LayerCount} on GPU{(HeadOnGpu ? ", output head on GPU" : ", output head on CPU")}");
        if (IsMoe)
        {
            s.AppendLine($"Experts: {ExpertModeText}" + (ExpertMode == ExpertMode.Cache
                ? $", slot {ExpertSlotBytes / 1024} KiB, est. decode hit rate {EstimatedHitRate:P0}" : ""));
        }
        s.AppendLine($"VRAM: weights {M(WeightBytes)}, experts {M(ExpertVramBytes)}, KV {M(KvBytes)}, scratch {M(ScratchBytes)}, " +
                     $"DML attention {M(DmlAttentionBytes)}" + (StreamBytes > 0 ? $", prefill stream {M(StreamBytes)}" : "") +
                     (MtpBytes > 0 ? $", MTP draft head {M(MtpBytes)}" : "") +
                     (VisionVramBytes > 0 ? $", vision encoder {M(VisionVramBytes)}" : "") +
                     (LoraVramBytes > 0 ? $", LoRA {M(LoraVramBytes)}" : "") + $" = {M(TotalBytes)}");
        if (GpuLayers > 0)
        {
            s.AppendLine($"Prefill attention: {DmlAttentionText}");
        }
        if (MtpOnGpu || MtpNote is not null)
        {
            s.AppendLine("MTP draft head: " + (MtpOnGpu ? $"on GPU ({M(MtpBytes)}, experts resident)"
                : NoMtp ? $"none, speculative decoding is off ({MtpNote}; on the CPU it would slow the prompts down, " +
                          "--speculative on loads it there)"
                : $"on CPU ({MtpNote})"));
        }
        if (StreamBytes > 0 && StreamCost is { } sc)
        {
            int at0 = sc.MinStreamedTokens(0, MaxBatch), at2k = sc.MinStreamedTokens(2048, MaxBatch);
            static string From(int n) => n > 0 ? $"{n}+ tokens" : "none";
            s.AppendLine($"Prefill of the CPU layers: streamed through the GPU per batch when the cost model says it is " +
                         $"faster ({StreamReason}); batches at position 0: {From(at0)}, at 2048: {From(at2k)}");
            s.AppendLine($"  ms per CPU layer, streamed vs CPU, at position 0: {StreamDecisions(0)}; at 2048: {StreamDecisions(2048)}");
            s.AppendLine($"  stream cost model: {sc}" + (sc.MinTokensOverride > 0
                ? $" (prefill-stream-min-tokens={sc.MinTokensOverride} overrides it)" : sc.Force ? " (forced on)" : ""));
            s.AppendLine($"  host memory: {M(StreamHostBytes)} (staging ring + K/V readback)");
        }
        s.AppendLine($"RAM (mmap page cache): {M(RamBytes - (ExpertSource == ExpertSource.Arena ? HostExpertBytes : 0))} " +
                     "read by the CPU or copied on demand");
        if (PleTableBytes > 0)
        {
            s.AppendLine($"n-gram table: {M(PleTableBytes)} left in the mmap (only the rows each token hashes to are read)");
        }
        if (VisionBytes > 0)
        {
            s.AppendLine(VisionOnGpu
                ? $"vision encoder: on GPU, {M(VisionVramBytes)} VRAM (mmproj weights + activations of the largest image)"
                : $"vision encoder: on CPU, {M(VisionBytes)} host memory (mmproj weights + activations of the largest image)" +
                  (VisionNote is { } note ? $" ({note})" : ""));
        }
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
        s.AppendLine($"Prefix cache: {PrefixCacheText}");
        s.AppendLine($"KV first: {KvFirstText}");
        foreach (string note in Notes)
        {
            s.AppendLine("Note: " + note);
        }
        s.AppendLine($"Per decoded token: VRAM read {M(VramReadPerToken)}, PCIe upload {M(PcieBytesPerToken)}, RAM read {M(RamReadPerToken)}");
        s.AppendLine($"Cost model: {CostModel}");
        s.Append($"Estimated decode: {EstimatedTokensPerSecond:F1} tok/s with the context half full ({EstimatedEmptyTokensPerSecond:F1} empty, " +
                 $"{EstimatedFullTokensPerSecond:F1} full; CPU only: {EstimatedCpuTokensPerSecond:F1} tok/s) -> " +
                 choice + (CostModel.Calibrated ? "" : " (uncalibrated estimate)"));
        if (Speculation is { } spec)
        {
            s.AppendLine();
            s.Append($"With speculative decoding (one MTP draft per step): {spec}; the acceptance depends on the text " +
                     "(code high, prose in other languages low), so this is a range, not a promise");
        }
        return s.ToString();
    }
}
