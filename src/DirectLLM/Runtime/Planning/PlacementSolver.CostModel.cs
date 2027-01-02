using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>The decode cost model of the solver: expert cache and host-tier hit rates and the per-token estimate.</summary>
internal static partial class PlacementSolver
{
    // The cost model's inputs come from HardwareInfo.Cost: measured by CostCalibration, or CostModel.Default
    // (the constants fitted on the dev machine, RX 6800 / Ryzen 7 5700X).

    /// <summary>Qwen3's dependent GPU kernels per decoded token and layer, for inventories without a manifest
    /// (synthetic ones): attention (norm, q, k, v, rope, attention, combine, o), dense FFN (norm, gate, up, silu,
    /// down), the MoE FFN's norm; the head's norm and projection. A manifest's counts come from the architecture's
    /// blocks (<see cref="LayerManifest.DecodeKernels"/>); the routed experts add theirs by expert mode
    /// (<see cref="GpuMoeBody.DecodeKernels"/>).</summary>
    public const int AttentionKernels = 8, DenseFfnKernels = 5, MoeNormKernels = 1, HeadKernels = 2;

    /// <summary>Dependent GPU kernels per decoded token of layer <paramref name="i"/> besides its routed experts
    /// (launch + barrier cost, see <see cref="CostModel.DispatchSeconds"/>).</summary>
    public static int LayerKernels(ModelInventory inv, int i) =>
        inv.LayerKernels?[i] ?? AttentionKernels + (inv.Config.IsMoe ? MoeNormKernels : DenseFfnKernels);

    /// <summary>Decode hit rate of an LRU that can hold fraction <paramref name="f"/> of the experts it serves, on
    /// the family's curve (<see cref="ExpertHitCurve"/>; null: <see cref="ExpertHitCurve.Default"/>).</summary>
    public static double EstimateHitRate(double f, ExpertHitCurve? curve = null) =>
        (curve ?? ExpertHitCurve.Default).HitRate(f);

    /// <summary>Decode hit rate of a cache of <paramref name="slots"/> slots over <paramref name="gpuLayers"/> MoE
    /// layers, by partition mode (<see cref="GpuMoeShared.UsesPerLayerPartitions"/>): per-layer partitions hold
    /// slots / layers experts of each layer (and can hit at most that many of a token's k); a global LRU smaller
    /// than one token's working set (layers x k) evicts every layer's experts before the next token needs them.</summary>
    public static double EstimateHitRate(int slots, int gpuLayers, ModelConfig c, bool? perLayerOption = null,
        ExpertHitCurve? curve = null)
    {
        if (slots <= 0 || gpuLayers <= 0)
        {
            return 0;
        }
        int k = c.ExpertUsedCount, nExp = c.ExpertCount;
        if (GpuMoeShared.UsesPerLayerPartitions(slots, gpuLayers, k, perLayerOption))
        {
            double s = (double)slots / gpuLayers;
            return Math.Min(ExpertHitCurve.PerLayer.HitRate(s / nExp), s / k);
        }
        if (slots < (long)gpuLayers * k)
        {
            return 0;
        }
        return EstimateHitRate((double)slots / ((long)gpuLayers * nExp), curve);
    }

    /// <summary>What a dense CPU layer costs a decoded token beyond its weights at <see cref="CostModel.CpuBandwidth"/>:
    /// the fork and join of its matmuls, in <see cref="CostModel.CpuCallSeconds"/>, and the fp16 K and V it converts, as a
    /// multiple of their bytes. Fitted to Qwen3.5-0.8B, Qwen3-0.6B and Qwen3-8B with 9 to 23 GPU layers, 512 to 3900 keys and
    /// the output head on either device: 48 decode rates within 3% on average, 21% without the two (docs/decisions.md). They
    /// decide between CPU layers and a CPU head, which has neither cost.</summary>
    public const double DenseCpuLayerCalls = 2.5, CpuKvCost = 1.75;

    /// <summary>K and V bytes a decoded token reads in layer <paramref name="layer"/> with <paramref name="keys"/>
    /// positions in the cache, as <see cref="ModelConfig.Kv"/> stores them: which rows the layer reads
    /// is the family's (<see cref="IModelArchitecture.DecodeAttentionBytes"/>: all of them, none in a recurrent layer,
    /// or what a sparse layer selects). <paramref name="onGpu"/>: the own decode kernels read each row once per query
    /// head where attn_group.hlsl does not cover the shape (<see cref="GpuKernels.GroupedShape"/>).</summary>
    public static double DecodeAttentionBytes(ModelConfig c, int layer, int keys, bool onGpu) =>
        DecodeAttentionBytes(c, layer, keys, onGpu, c.KvRowBytes);

    /// <summary>The bytes whose read takes as long as <see cref="DecodeAttentionBytes(ModelConfig, int, int, bool)"/>'s on
    /// the GPU: those of fp16 rows, and for q8 ones, which the kernels also decode, a measured share of fp16's.</summary>
    internal static double GpuDecodeAttentionCost(ModelConfig c, int layer, int keys) =>
        DecodeAttentionBytes(c, layer, keys, onGpu: true, c.KvDim * 4.0 * (c.Kv.K.Coding == KvCoding.F16 ? 1 : Q8KeyCost(c)));

    /// <summary>Seconds a decoded token spends on a further key of q8 rows, over fp16 rows' (RX 6800, GpuBench attnq8 from 8K
    /// to 64K keys; docs/decisions.md). Groups of 4 are bound by the bytes, larger ones by the arithmetic, which q8 adds to;
    /// the per-head kernel, which runs every shape but these five (<see cref="GpuKernels.GroupedShape"/>; head dim 64 and
    /// groups of 3 or 6 among them), reads each row once per query head.</summary>
    internal static double Q8KeyCost(ModelConfig c) => (c.HeadCount / c.HeadCountKv, c.HeadDim) switch
    {
        _ when !GpuKernels.GroupedShape(c.HeadCount, c.HeadCountKv, c.HeadDim) => 0.5,
        (4, 128) => 0.6,
        (4, 256) => 0.54,
        (8, 128) => 1.2,
        (8, 256) => 0.94,
        _ => 1.5, // (16, 128), Muse Glimmer
    };

    private static double DecodeAttentionBytes(ModelConfig c, int layer, int keys, bool onGpu, double row)
    {
        if (keys <= 0)
        {
            return 0;
        }
        if (onGpu && !GpuKernels.GroupedShape(c.HeadCount, c.HeadCountKv, c.HeadDim))
        {
            row *= c.HeadCount / Math.Max(1, c.HeadCountKv);
        }
        return ModelArchitectures.Of(c).DecodeAttentionBytes(c, layer, keys, row);
    }

    /// <summary>Draft acceptance the speculative estimate assumes for one draft per step, and the range it reports:
    /// measured 50-91% on Qwen4-35B-A3B and 64-90% on Qwen3.5-9B (code highest, Chinese prose and sampled replies
    /// lowest; docs/design.md, Speculative decoding). The text decides it, so the estimate is a range.</summary>
    public const double SpeculativeAcceptance = 0.65, SpeculativeAcceptanceLow = 0.5, SpeculativeAcceptanceHigh = 0.9;

    /// <summary>What a draft costs a speculative step: the MTP layer, its input and the wait for its logits, on the GPU
    /// (<see cref="Gpu.GpuMtpHead"/>) or the CPU (<see cref="Cpu.CpuMtpHead"/>); measured on Qwen4-35B-A3B.</summary>
    public const double GpuDraftSeconds = 1.4e-3, CpuDraftSeconds = 5e-3;

    /// <summary>What the verify pass of [token, draft] costs beyond a plain step, as a share of the plain step: the
    /// second row's expert misses (uploaded), the multi-row matvecs, the speculation slots of the recurrent layers and
    /// the MTP rows of the accepted tokens. Fitted to the A/B runs (step time minus the draft, over the plain step):
    /// Qwen4-35B-A3B on the GPU 0.34-0.76 (higher on code, whose two rows miss more experts), on the CPU 0.43,
    /// Qwen3.5-9B 0.44-0.50.</summary>
    public const double VerifyStepShare = 0.5;

    /// <summary>Decode tok/s with one draft per step when plain decoding runs <paramref name="plain"/> tok/s: a
    /// speculative step costs the plain step times (1 + <see cref="VerifyStepShare"/>) plus the draft and decides
    /// 1 + <paramref name="acceptance"/> tokens. <paramref name="adaptive"/> (<see cref="SpeculativeMode.Auto"/>):
    /// the session falls back to plain steps where speculation loses (<see cref="SpeculationController"/>), so it
    /// is never below <paramref name="plain"/>.</summary>
    public static double SpeculativeTokensPerSecond(double plain, double acceptance, double draftSeconds, bool adaptive)
    {
        if (plain <= 0)
        {
            return 0;
        }
        double speculative = (1 + acceptance) / ((1 + VerifyStepShare) / plain + draftSeconds);
        return adaptive ? Math.Max(plain, speculative) : speculative;
    }

    /// <summary>The speculative estimate beside a plan's plain one (null: the build does not speculate).</summary>
    internal static SpeculationEstimate? Speculate(SpeculativeMode? mode, double plain, bool draftOnGpu)
    {
        if (mode is not { } m || m == SpeculativeMode.Off || plain <= 0)
        {
            return null;
        }
        bool adaptive = m == SpeculativeMode.Auto;
        double draft = draftOnGpu ? GpuDraftSeconds : CpuDraftSeconds;
        return new SpeculationEstimate(
            SpeculativeTokensPerSecond(plain, SpeculativeAcceptance, draft, adaptive),
            SpeculativeTokensPerSecond(plain, SpeculativeAcceptanceLow, draft, adaptive),
            SpeculativeTokensPerSecond(plain, SpeculativeAcceptanceHigh, draft, adaptive),
            draft, adaptive);
    }

    /// <summary>Background uploads a Cache-mode decode starts per CPU-path layer with admission on
    /// (<see cref="Gpu.ExpertAdmission"/>, <c>decode-admit</c>): the uploads per step the simulator replayed with
    /// admission (<c>dllm dev expert-sim</c>, <c>lru+admit</c>) over the CPU-path layers of the same traces, 0.49-1.0
    /// on the bench prompt and after 16K of Qwen3-30B-A3B, Qwen3.5-35B-A3B and Qwen4-35B-A3B (fewer where the cache
    /// misses more); without admission every CPU-path layer starts one.</summary>
    public const double AdmittedUploadsPerCpuLayer = 0.7;

    /// <summary>What a Cache-mode decode's background uploads cost (<see cref="Gpu.GpuMoeShared.CommitUploads"/>):
    /// uploads per CPU-path layer (and row), and whether their GPU copies run on the copy queue, beside the decode
    /// kernels, instead of in line with them.</summary>
    public readonly record struct DecodeUploads(double PerCpuLayer, bool CopyQueue)
    {
        /// <summary>One upload per CPU-path layer, copied in line with the decode kernels.</summary>
        public static DecodeUploads InLine => new(1, false);
    }

    /// <summary>The background uploads the build of <paramref name="o"/> runs on <paramref name="hw"/>: the uploads
    /// per layer and row (<c>decode-uploads</c>), a share of them with admission, on the copy queue when the load
    /// puts the expert uploads there (<see cref="CopyQueueOf"/>) and <c>decode-copies=queue</c>.</summary>
    internal static DecodeUploads DecodeUploadsOf(HardwareInfo hw, PlanOptions o) =>
        new(o.Debug.DecodeUploads * (o.Debug.DecodeAdmitHalfLife > 0 ? AdmittedUploadsPerCpuLayer : 1),
            o.Debug.DecodeCopyQueue && CopyQueueOf(hw, o));

    /// <summary>Whether a load on <paramref name="hw"/> puts its expert uploads on the copy queue
    /// (<c>copy-queue</c>, else <see cref="AdapterDefaults.CopyQueueFor"/>).</summary>
    internal static bool CopyQueueOf(HardwareInfo hw, PlanOptions o) =>
        o.Debug.ExpertCopyQueue ?? AdapterDefaults.CopyQueueFor(hw.Adapter, hw.AdapterId,
            (hw.Caps ?? new DeviceCaps()) with { Uma = hw.Uma || hw.Caps?.Uma == true });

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
    /// are copied synchronously; with the Cpu policy <paramref name="uploads"/> (null:
    /// <see cref="DecodeUploads.InLine"/>) says how many per layer that missed are copied in the background: the
    /// memcpy runs on a worker after the layer's CPU experts, beside the wait for the next layer's routing, and costs
    /// the step nothing measurable; the GPU copy either sits in the compute queue in line with the decode work
    /// (<see cref="CostModel.CopyBandwidth"/>) or runs on the copy queue beside it, where it costs nothing measurable
    /// either (decisions.md, "Decode copies on the copy queue": an upload of 1.8 MiB costs 0.19-0.24 ms in line, about
    /// its copy at the PCIe rate, and 0.03-0.07 ms on the copy queue). Attention reads the K and V of
    /// <paramref name="keys"/> cached positions per layer (<see cref="DecodeAttentionBytes"/>) at the bandwidth of the
    /// layer's device: the grouped decode kernel streams them at about the matvec rate (Qwen3-8B, RX 6800: 445 GB/s
    /// against 405 calibrated; ctxbench in docs/decisions.md). <paramref name="cacheHitRate"/> replaces the
    /// estimated hit rate of a slot cache (a measured one, to check the rest of the model).</summary>
    public static DecodeEstimate Estimate(ModelInventory inv, CostModel m, int count, bool headOnGpu, ExpertMode mode,
        int slots, ExpertMissPolicy missPolicy, bool? perLayerOption = null,
        double ramExpertBytes = double.PositiveInfinity, int keys = 0, double? cacheHitRate = null,
        DecodeUploads? uploads = null)
    {
        DecodeUploads up = uploads ?? DecodeUploads.InLine;
        ModelConfig c = inv.Config;
        int layers = c.LayerCount, k = c.ExpertUsedCount;
        double hit = !c.IsMoe || count == 0 ? 0 : mode switch
        {
            ExpertMode.Resident => 1,
            ExpertMode.Cache => cacheHitRate ?? EstimateHitRate(slots, count, c, perLayerOption, inv.HitCurve),
            _ => 0,
        };
        double pLayerMiss = inv.HitCurve.LayerMissRate(hit, k); // a layer with any miss runs the CPU expert path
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
                ulong cpuKv = (ulong)DecodeAttentionBytes(c, i, keys, onGpu: false);
                ramRead += dense + experts + cpuKv;
                cpu += c.IsMoe
                    ? (dense + experts + cpuKv) / m.CpuBandwidth + (m.CpuCallSeconds + inv.CpuExpertLayerSeconds)
                    : (dense + CpuKvCost * cpuKv) / m.CpuBandwidth + DenseCpuLayerCalls * m.CpuCallSeconds;
                continue;
            }
            ulong kv = (ulong)DecodeAttentionBytes(c, i, keys, onGpu: true);
            vramRead += dense + kv;
            gpu += (dense + (ulong)GpuDecodeAttentionCost(c, i, keys)) / m.VramBandwidth;
            int kernels = LayerKernels(inv, i) + (c.IsMoe ? GpuMoeBody.DecodeKernels(mode) : 0);
            if (!c.IsMoe)
            {
                gpu += kernels * m.DispatchSeconds;
                continue;
            }
            if (mode == ExpertMode.Resident)
            {
                vramRead += experts;
                gpu += experts / m.VramBandwidth;
            }
            else if (mode == ExpertMode.Cache)
            {
                ulong hitBytes = (ulong)(hit * experts), missBytes = experts - hitBytes;
                vramRead += hitBytes;
                gpu += hitBytes / m.VramBandwidth;
                // The round trip and the rest of the step were fitted to the copies; the direct readback, which only
                // decode with CPU misses runs, saves its share of it.
                double saved = missPolicy == ExpertMissPolicy.Cpu ? m.ReadbackSavedSeconds : 0;
                host += Math.Max(0, m.SyncSeconds + 2 * m.SubmitSeconds - saved);
                if (missPolicy == ExpertMissPolicy.Upload)
                {
                    pcie += missBytes;
                    host += missBytes / m.UploadBandwidth;
                }
                else
                {
                    ramRead += missBytes;
                    cpu += missBytes / m.CpuBandwidth + pLayerMiss * (m.CpuCallSeconds + inv.CpuExpertLayerSeconds);
                    // Background uploads per layer that missed (GpuMoeOptions.CpuPolicyUploadsPerLayer, admission).
                    background += (ulong)(up.PerCpuLayer * pLayerMiss * inv.ExpertBytes[i]);
                }
            }
            else
            {
                ramRead += experts;
                cpu += experts / m.CpuBandwidth + m.CpuCallSeconds + inv.CpuExpertLayerSeconds;
                host += m.SyncSeconds + m.SubmitSeconds;
            }
            gpu += kernels * m.DispatchSeconds;
        }
        if (headOnGpu)
        {
            vramRead += inv.HeadTensorBytes;
            gpu += inv.HeadTensorBytes / m.VramBandwidth + (inv.HeadKernels ?? HeadKernels) * m.DispatchSeconds;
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
        if (headOnGpu && count < layers)
        {
            // Both: the CPU layers wait for the hidden state, then the GPU head's logits are waited for.
            host += m.SyncSeconds + m.SubmitSeconds;
        }
        // Qwen4's n-gram embedding gathers its rows from the mmap on the forward thread before the first layer.
        host += inv.PleRowsPerToken * m.MappedRowSeconds;
        pcie += background;
        if (!up.CopyQueue)
        {
            gpu += background / m.CopyBandwidth;
        }
        double ssd = ssdBytes / m.SsdRandomBandwidth; // serial with the rest: the step waits for its misses
        double seconds = gpu + host + cpu + ssd;
        return new DecodeEstimate(seconds, hit, vramRead, ramRead, pcie)
        {
            SsdRead = (ulong)ssdBytes,
            RamHitRate = hostLookups > 0 ? 1 - ssdLookups / hostLookups : 1,
        };
    }
}
