using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>The prefill estimate of a plan (docs/design.md, "Prefill estimate").</summary>
internal static partial class PlacementSolver
{
    /// <summary>Bits per weight assumed for a layer without known element counts (synthetic inventories): Q4_K.</summary>
    private const double AssumedBitsPerWeight = 4.5;

    /// <summary>Weights a token multiplies in layer <paramref name="i"/> outside its routed experts, and in one routed
    /// expert.</summary>
    private static (double Dense, double Expert) LayerParams(ModelInventory inv, int i)
    {
        ModelConfig c = inv.Config;
        double dense = inv.LayerParams?[i] ??
                       (inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i]) * 8 / AssumedBitsPerWeight;
        double expert = c.IsMoe && inv.ExpertBytes[i] > 0 ? 3.0 * c.EmbeddingLength * c.ExpertFeedForwardLength : 0;
        return (dense, expert);
    }

    /// <summary>Keys a token of layer <paramref name="i"/> attends to with <paramref name="keys"/> positions cached:
    /// what the family's decode reads (all, none in a recurrent layer, the selected window of a sparse one).</summary>
    private static double AttendedKeys(ModelConfig c, int i, double keys)
    {
        const double row = 1 << 20; // large, so a sparse layer's indexer bytes do not count as keys
        return ModelArchitectures.Of(c).DecodeAttentionBytes(c, i, (int)Math.Min(int.MaxValue, keys), row) / row;
    }

    /// <summary>The attention kernel a prefill batch of <paramref name="n"/> tokens over <paramref name="keys"/> keys
    /// runs on <paramref name="paths"/>, a load's of the plan (<see cref="PlacementPlan.WithAttention"/>), by the
    /// rule the GPU kernels follow (<see cref="PrefillAttention.KernelFor"/>); a QSA layer past its dense window runs
    /// the sparse kernel (its indexer, which scores the pooled keys, is priced apart at
    /// <see cref="PrefillConstants.IndexerShare"/>).</summary>
    internal static PrefillAttentionKernel AttentionKernelOf(ModelConfig c, KernelPaths paths, int n, int keys,
        bool sparse) =>
        sparse ? PrefillAttentionKernel.Sparse
            : PrefillAttention.KernelFor(c.HeadCount, c.HeadCountKv, c.HeadDim, n, keys, paths);

    /// <summary>The prefill estimate of a placement (<see cref="PrefillConstants"/> holds the fitted rates). Per
    /// batch of the plan's size (<see cref="PlacementPlan.MaxBatch"/>), each GPU layer:
    /// <list type="bullet">
    /// <item>its matmuls at the GEMM rate: the calibrated rate of the chosen GEMM path
    /// (<see cref="CostModel.GpuMatmulFlops"/>) times <see cref="PrefillConstants.GemmScale"/> times rows / (rows +
    /// <see cref="PrefillConstants.GemmHalfRows"/>) for the dense weights (rows: the batch), and times
    /// <see cref="PrefillConstants.ExpertGemmScale"/> times rows / (rows + <see cref="PrefillConstants.ExpertHalfRows"/>)
    /// for the routed experts (rows: the batch's picks per expert), plus a fixed
    /// <see cref="PrefillConstants.RouteReadbackSeconds"/> per MoE layer;</item>
    /// <item>its attention at the share of the calibrated GEMM rate of the kernel that runs it
    /// (<see cref="AttentionKernelOf"/>, <see cref="PrefillConstants.AttentionShare"/>) over the keys the family
    /// attends to at the batch's middle position;</item>
    /// <item>a recurrent (Gated DeltaNet) layer's token-by-token state update
    /// (<see cref="PrefillConstants.RecurrentFlopsPerState"/> per state float at the calibrated rate);</item>
    /// <item>routed experts not resident in VRAM: the distinct experts the tokens of an upload group pick (the family's
    /// skewed routing, <see cref="ExpertHitCurve.DistinctShare"/>), less those the cache holds from before the group
    /// (<see cref="PrefillConstants.RetainShare"/> times the family's decode hit rate at the share of the experts it
    /// holds, raised to <see cref="PrefillConstants.RetainExponent"/>; none in the first group when <c>cold</c>: the
    /// cache of a fresh load is empty, and that group's uploads reach only <see cref="PrefillConstants.ColdUploadShare"/>
    /// of the rate), uploaded at the calibrated upload rate. An upload group
    /// is a batch, or a super-batch (<see cref="PlacementPlan.SuperBatchTokens"/>, whose sub-batches share one upload
    /// per layer); without prefill slots the experts are computed on the CPU. On the copy queue
    /// (<see cref="PlacementPlan.ExpertCopyQueue"/>) the uploads run beside the group's kernels and cost only what
    /// <see cref="PrefillConstants.CopyQueueOverlap"/> of its GEMM time does not cover, or
    /// <see cref="PrefillConstants.RouteAheadOverlap"/> with route-ahead in a super-batch of two or more sub-batches,
    /// whose first sub-batch's route readbacks then run behind the later ones' token mixers.</item>
    /// <item>a cache that cannot keep a layer's experts between batches (per-layer partitions of a few slots, or a
    /// global cache smaller than a token's experts of every layer) streams them: every batch uploads what it picks less
    /// what the layer's slots hold, in passes of those slots (<see cref="PrefillConstants.StreamPassSeconds"/> per
    /// restart), with no super-batch reuse and the copies behind the GEMMs.</item>
    /// </list>
    /// Each CPU layer is streamed through the GPU or computed on the CPU as the stream model decides (reading its
    /// weights and the experts its tokens pick at the CPU's bandwidth). A wanted MTP draft head adds its layer (the weights of
    /// the last full-attention layer, attending to the keys its own kind selects: Qwen4's MTP layer is a QSA layer), on
    /// the GPU in groups of <see cref="GpuMtpHead.MaxRowsCap"/> rows, each reading its routes back, or on the CPU,
    /// where it computes only the KV of the prompt's rows (<see cref="MtpFillFlops"/>) while the GPU waits.</summary>
    internal static PrefillEstimator PrefillOf(ModelInventory inv, PlacementPlan p, PlanOptions o, PrefillConstants k)
    {
        ModelConfig c = inv.Config;
        CostModel m = p.CostModel;
        double calibrated = m.GpuGemmFlops > 0 ? m.GpuGemmFlops : CostModel.DefaultGpuGemmFlops;
        double gemm = m.GpuMatmulFlops * k.GemmScale;
        double cpuFlops = m.CpuPrefillFlops > 0 ? m.CpuPrefillFlops : CostModel.DefaultCpuPrefillFlops;
        // The routed experts run Cpu.CpuExpertCompute, not the batched matmul: their own rate, where it was calibrated.
        double cpuExpertFlops = m.CpuExpertFlops > 0 ? m.CpuExpertFlops * k.CpuExpertShare : cpuFlops;
        int count = p.GpuLayers, maxBatch = Math.Max(1, p.MaxBatch);
        int superBatch = p.SuperBatchTokens > maxBatch ? p.SuperBatchTokens : maxBatch;
        int layers = c.LayerCount, used = Math.Max(1, c.ExpertUsedCount), experts = Math.Max(1, c.ExpertCount);
        ExpertMode mode = p.ExpertMode;
        // The share of the GPU layers' experts the cache holds at a position: a cache that lends the KV's VRAM gives it
        // back as the context fills (ExpertSlots at the start's context, ExpertSlotsFull with the context full).
        double Cached(double position)
        {
            if (!c.IsMoe || count == 0)
            {
                return 0;
            }
            if (mode == ExpertMode.Resident)
            {
                return 1;
            }
            double slots = mode == ExpertMode.Cache ? p.ExpertSlots : p.PrefillExpertSlots;
            if (p.KvLendsToCache && position > p.KvStartContext && p.ContextSize > p.KvStartContext)
            {
                double filled = Math.Min(1, (position - p.KvStartContext) / (p.ContextSize - p.KvStartContext));
                slots -= (p.ExpertSlots - p.ExpertSlotsFull) * filled;
            }
            return Math.Min(1, slots / ((double)count * experts));
        }
        bool gpuExperts = mode is ExpertMode.Resident or ExpertMode.Cache || p.PrefillExpertSlots > 0;
        // A cache that cannot keep a layer's experts from one batch to the next (per-layer partitions of a few slots, or
        // a global LRU smaller than one token's experts of every layer: GpuMoeShared.UsesPerLayerPartitions) streams
        // them: each batch uploads the experts its tokens pick that the layer's slots do not hold, in passes of the
        // layer's slots, each pass's copies after the GEMMs that read the slots before. Super-batches keep nothing
        // there (the slots cannot hold a sub-batch's pins and the next one's experts).
        int cacheSlots = mode == ExpertMode.Cache ? p.ExpertSlots : p.PrefillExpertSlots;
        bool perLayer = GpuMoeShared.UsesPerLayerPartitions(cacheSlots, count, used, o.Debug.ExpertPerLayer);
        bool streaming = c.IsMoe && count > 0 && gpuExperts && mode != ExpertMode.Resident && cacheSlots > 0 &&
                         (perLayer || cacheSlots < count * used);
        double layerSlots = perLayer ? (double)cacheSlots / count : cacheSlots, kept = perLayer ? layerSlots : 0;
        ExpertHitCurve routing = ModelArchitectures.Of(c).ExpertHitCurve;
        if (streaming)
        {
            superBatch = maxBatch;
        }
        StreamCostModel? stream = p.StreamCost;
        double qFlopsPerKey = 4.0 * c.QDim;
        // The attention paths a load of this plan runs: the debug key attn-tile, DirectML where the plan reserved it.
        KernelPaths paths = p.WithAttention(KernelPaths.Defaults(new DeviceCaps()) with
        {
            TiledAttention = o.Debug.TiledAttention,
        }).WithKv(c.Kv);
        int lastAttention = Enumerable.Range(0, layers).LastOrDefault(i => c.Linear?.RecurrentLayers[i] != true);
        // The MTP layer runs over every prompt token (it fills its own KV): on the GPU when the plan placed it there,
        // else on the CPU (the KV only).
        bool mtp = o.Mtp && !p.NoMtp && c.NextnLayers > 0;
        bool mtpGpu = mtp && p.MtpOnGpu;
        double Efficiency(double rows) => rows / (rows + k.GemmHalfRows);
        double Touched(int n) => experts * (1 - Math.Pow(1 - (double)used / experts, n));

        // The MTP layer (layer n_layer of the per-layer settings) attends as its kind does: Qwen4's selects its keys.
        double AttentionSeconds(int i, int n, int p0, bool mtpLayer)
        {
            int layer = mtpLayer ? layers : i;
            double mid = p0 + (n + 1) / 2.0, keys = AttendedKeys(c, layer, mid);
            if (keys <= 0)
            {
                return 0;
            }
            bool sparse = c.Qwen4 is { } q && q.IsQsa(layer) && mid > q.SparseFrom;
            // The kernels see the rows a sliding window leaves the batch (GpuKernels.Attention).
            int seen = p0 + n - KvWindow.FirstKey(p0, c.WindowOf(layer));
            PrefillAttentionKernel kernel = AttentionKernelOf(c, paths, n, seen, sparse);
            double flops = n * qFlopsPerKey * keys, indexer = 0;
            if (sparse)
            {
                // The indexer scores every pool of keys before the selection, at its own kernels' rate.
                Qwen4Config qsa = c.Qwen4!;
                indexer = n * 2.0 * qsa.IndexerHeads * qsa.IndexerDim * mid / qsa.CompressRatios[layer] /
                          (calibrated * k.IndexerShare);
            }
            // DirectML runs only where the attn-prefill kernel path measured it faster than the own kernels (or a
            // kernel= key forces it), so it is priced at the share of the own kernel it replaces.
            if (kernel == PrefillAttentionKernel.DirectML)
            {
                kernel = PrefillAttention.OwnKernelFor(c.HeadCount, c.HeadCountKv, c.HeadDim, n, seen, paths.TiledAttention);
            }
            int group = c.HeadCount / Math.Max(1, c.HeadCountKv);
            double share = k.AttentionShare(kernel, c.HeadDim, group);
            if (c.Kv.K.Coding != KvCoding.F16)
            {
                share *= PrefillConstants.Q8AttentionRate(kernel, c.HeadDim, group);
            }
            return flops / (calibrated * share) +
                   indexer;
        }

        // One GPU layer's compute for a batch (its uploads come per group).
        PrefillTerms GpuLayer(int i, int n, int p0, bool withExperts, bool mtpLayer = false, bool routesHidden = false)
        {
            (double dense, double expert) = LayerParams(inv, i);
            double matmul = n * 2 * dense / (gemm * Efficiency(n));
            if (withExperts && expert > 0)
            {
                double rows = (double)n * used / c.ExpertCount;
                matmul += n * 2 * used * expert / (m.GpuMatmulFlops * k.ExpertGemmScale * rows / (rows + k.ExpertHalfRows));
            }
            double recurrent = c.Linear is { } lin && lin.IsRecurrent(i)
                ? n * lin.StateFloats * k.RecurrentFlopsPerState / calibrated : 0;
            // A MoE layer reads its routes back each batch: the GPU drains while the CPU builds the expert lists.
            double routes = withExperts && expert > 0 && !routesHidden ? k.RouteReadbackSeconds : 0;
            return new PrefillTerms(matmul + recurrent + routes, AttentionSeconds(i, n, p0, mtpLayer), 0, 0);
        }

        // A CPU layer's attention: dense at the CPU's prefill rate, a QSA layer past its dense window (its selected keys
        // and the indexer's scores) at the share of it the CPU's sparse kernel reaches.
        double CpuAttentionSeconds(int i, int n, int p0)
        {
            double mid = p0 + (n + 1) / 2.0, flops = n * qFlopsPerKey * AttendedKeys(c, i, mid);
            if (c.Qwen4 is not { } q || !q.IsQsa(i) || mid <= q.SparseFrom)
            {
                return flops / cpuFlops;
            }
            flops += n * 2.0 * q.IndexerHeads * q.IndexerDim * mid / q.CompressRatios[i];
            return flops / (cpuFlops * k.CpuSparseShare);
        }

        // One CPU layer for a batch: streamed through the GPU or computed from RAM.
        PrefillTerms CpuLayer(int i, int n, int p0)
        {
            (double dense, double expert) = LayerParams(inv, i);
            if (stream is { } s && inv.StreamBytes(i) > 0 && s.Streams(n, p0))
            {
                return new PrefillTerms(0, 0, 0, s.StreamSeconds(n, p0));
            }
            double bytes = inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i] + Touched(n) * inv.ExpertBytes[i];
            return new PrefillTerms(0, 0, 0, bytes / m.CpuBandwidth + n * 2 * dense / cpuFlops +
                n * 2 * used * expert / cpuExpertFlops + CpuAttentionSeconds(i, n, p0));
        }

        PrefillTerms Terms(int tokens, int position, bool cold)
        {
            var t = new PrefillTerms();
            bool first = true;
            for (int g = position; g < position + tokens; g += superBatch)
            {
                int group = Math.Min(superBatch, position + tokens - g);
                // Uploads: once per layer and group, of the distinct experts the group's tokens pick.
                double uploads = 0, uploadedBytes = 0;
                if (streaming)
                {
                    // Every batch: the distinct experts it picks less what the layer's slots kept (nothing when cold),
                    // and a pass restart per filling of the slots.
                    double distinct = experts * routing.DistinctShare(group, experts, used);
                    double missed = Math.Max(0, distinct - (cold && first ? 0 : kept));
                    double restarts = Math.Max(0, Math.Ceiling(missed / Math.Max(1, layerSlots)) - 1);
                    for (int i = 0; i < count; i++)
                    {
                        if (inv.ExpertBytes[i] > 0)
                        {
                            uploads += missed * inv.ExpertBytes[i] / m.UploadBandwidth + restarts * k.StreamPassSeconds;
                            uploadedBytes += missed * inv.ExpertBytes[i];
                        }
                    }
                }
                else if (c.IsMoe && count > 0)
                {
                    double touched = experts * routing.DistinctShare(group, experts, used);
                    double share = cold && first ? 1
                        : Math.Max(0, 1 - Math.Min(1, k.RetainShare * Math.Pow(routing.HitRate(Cached(g + group / 2.0)), k.RetainExponent)));
                    for (int i = 0; i < count; i++)
                    {
                        if (inv.ExpertBytes[i] > 0 && gpuExperts && mode != ExpertMode.Resident)
                        {
                            uploads += touched * share * inv.ExpertBytes[i] / m.UploadBandwidth;
                            uploadedBytes += touched * share * inv.ExpertBytes[i];
                        }
                    }
                }
                if (cold && first && !streaming)
                {
                    // A fresh load reads the experts' pages of the mapped file for the first time.
                    uploads /= k.ColdUploadShare;
                }
                first = false;
                if (cold && g == position && c.IsMoe && p.ExpertSource == Storage.ExpertSource.Mmap)
                {
                    // The CPU's experts touch their pages of the mapped file for the first time (the arena reads the file itself).
                    double mapped = 0;
                    for (int i = 0; i < layers; i++)
                    {
                        mapped += i >= count || !gpuExperts ? Touched(group) * inv.ExpertBytes[i] : 0;
                    }
                    t += new PrefillTerms(0, 0, 0, mapped * k.ColdTouchSecondsPerByte);
                }
                if (cold && g == position && count > 0)
                {
                    t += new PrefillTerms(k.ColdStartSeconds, 0, 0, 0);
                }
                // Route-ahead: in a super-batch of two or more sub-batches, the later sub-batches' token mixers run
                // while the CPU resolves the first one's routes and the copy queue uploads its experts.
                bool ahead = o.Debug.RouteAhead && p.ExpertCopyQueue && group > maxBatch && uploads > 0;
                var gpu = new PrefillTerms();
                for (int b = g; b < g + group; b += maxBatch)
                {
                    int n = Math.Min(maxBatch, g + group - b);
                    for (int i = 0; i < layers; i++)
                    {
                        if (i >= count)
                        {
                            t += CpuLayer(i, n, b);
                            continue;
                        }
                        gpu += GpuLayer(i, n, b, gpuExperts, routesHidden: ahead && b == g);
                        if (!gpuExperts && inv.ExpertBytes[i] > 0)
                        {
                            (_, double expert) = LayerParams(inv, i);
                            t += new PrefillTerms(0, 0, 0,
                                n * 2 * used * expert / cpuExpertFlops + Touched(n) * inv.ExpertBytes[i] / m.CpuBandwidth);
                        }
                    }
                    if (mtp && !mtpGpu)
                    {
                        t += new PrefillTerms(0, 0, 0, n * MtpFillFlops(c) / (cpuFlops * k.CpuMtpFillShare));
                    }
                    for (int r = 0; mtpGpu && r < n; r += GpuMtpHead.MaxRowsCap)
                    {
                        gpu += GpuLayer(lastAttention, Math.Min(GpuMtpHead.MaxRowsCap, n - r), b + r, withExperts: true, mtpLayer: true);
                    }
                }
                if (p.KvFirstExpertShare > 0)
                {
                    // The host experts whose RAM parked conversations took: each is read from the SSD before the upload or
                    // the CPU's GEMM. The worst case, until a run measures it: VRAM holds none of them.
                    double onCpu = 0;
                    for (int i = 0; i < layers; i++)
                    {
                        onCpu += i >= count || !gpuExperts ? Touched(group) * inv.ExpertBytes[i] : 0;
                    }
                    t += new PrefillTerms(0, 0, 0, 0)
                    {
                        Ssd = p.KvFirstExpertShare * (uploadedBytes + onCpu) / m.SsdRandomBandwidth,
                    };
                }
                // On the copy queue the uploads run beside the GPU's kernels, hidden up to a share of the GEMM time.
                double overlap = !p.ExpertCopyQueue || streaming ? 0 : ahead ? k.RouteAheadOverlap : k.CopyQueueOverlap;
                t += gpu + new PrefillTerms(0, 0, Math.Max(0, uploads - overlap * gpu.Gemm), 0, uploadedBytes);
            }
            return t;
        }
        return new PrefillEstimator(Terms);
    }

    /// <summary>FLOPs per prompt token of the MTP layer on the CPU, which fills only its KV over a prompt
    /// (<see cref="Model.IMtpHead.Fill"/>): the input projection eh_proj (Qwen4's four streams share the embedding half,
    /// computed once), Qwen4's hyper-connection mixer in front of the attention, and the K, V and indexer key
    /// projections.</summary>
    internal static double MtpFillFlops(ModelConfig c)
    {
        double nEmbd = c.EmbeddingLength;
        double macs;
        if (c.Qwen4 is { } q)
        {
            double hcDim = (double)q.HcCount * nEmbd;
            macs = (q.HcCount + 1) * nEmbd * nEmbd + hcDim * (2.0 * q.HcLowRank + q.HcCount);
            if (q.IsQsa(c.LayerCount))
            {
                macs += nEmbd * q.IndexerDim;
            }
        }
        else
        {
            macs = 2 * nEmbd * nEmbd;
        }
        return 2 * (macs + 2 * nEmbd * c.KvDim);
    }
}

/// <summary>Seconds of a prefill by the term that costs them: the GPU's matmuls (and recurrent state updates), its
/// attention, the routed experts' uploads, and the CPU's share (CPU layers, the prefill stream, CPU experts, an MTP
/// head on the CPU). <paramref name="Uploads"/> is what the uploads add to the GPU's kernels;
/// <paramref name="UploadedBytes"/> is all they copy, hidden behind the kernels or not, and not a time.</summary>
internal readonly record struct PrefillTerms(double Gemm, double Attention, double Uploads, double Cpu,
    double UploadedBytes = 0)
{
    /// <summary>Reads of experts from the SSD that KV first adds (<see cref="PlacementPlan.KvFirstExpertShare"/>).</summary>
    public double Ssd { get; init; }

    public double Total => Gemm + Attention + Uploads + Cpu + Ssd;

    /// <summary>The largest term: "GEMM", "attention", "uploads", "CPU" or "SSD".</summary>
    public string Bound =>
        Ssd > Math.Max(Math.Max(Gemm, Attention), Math.Max(Uploads, Cpu)) ? "SSD" :
        Gemm >= Attention && Gemm >= Uploads && Gemm >= Cpu ? "GEMM"
        : Attention >= Uploads && Attention >= Cpu ? "attention"
        : Uploads >= Cpu ? "uploads"
        : "CPU";

    public static PrefillTerms operator +(PrefillTerms a, PrefillTerms b) =>
        new(a.Gemm + b.Gemm, a.Attention + b.Attention, a.Uploads + b.Uploads, a.Cpu + b.Cpu,
            a.UploadedBytes + b.UploadedBytes) { Ssd = a.Ssd + b.Ssd };
}

/// <summary>The fitted constants of the prefill estimate (<see cref="PlacementSolver.PrefillOf"/>). <see cref="Fitted"/>
/// is fitted to the ctxbench segments of Qwen3-8B, Qwen3-30B-A3B, Qwen3.5-35B-A3B and Qwen4-35B-A3B on the RX 6800
/// (<c>PrefillEstimateFitTests</c> holds the measurements and the estimate against them; docs/decisions.md, "Prefill
/// estimate").</summary>
internal sealed record PrefillConstants
{
    /// <summary>The rate of the prefill matmuls against the calibrated GEMM (one Q4_K matmul of 256 tokens on the chosen
    /// path) at a large batch: the model's own shapes run faster than the calibration's (Qwen3-8B, 2026-12-24). A ratio of two GEMMs, so other GPUs
    /// get it on their own calibrated rate.</summary>
    public required double GemmScale { get; init; }

    /// <summary>Rows at which a dense weight's GEMM runs at half the rate (rate x rows / (rows + this)): the batch.</summary>
    public required double GemmHalfRows { get; init; }

    /// <summary>The rate of the routed experts' GEMMs against the calibrated GEMM with many rows per expert (their
    /// shapes are smaller than the calibration's and their rows are gathered per expert).</summary>
    public required double ExpertGemmScale { get; init; }

    /// <summary>The same as <see cref="GemmHalfRows"/> for the routed experts, whose rows are the batch's picks per
    /// expert (n k / E): an expert's rows fill whole tiles.</summary>
    public required double ExpertHalfRows { get; init; }


    /// <summary>Share of the calibrated GEMM rate of the tiled kernel at head dim 64 and 128 (RX 6800: 6.7-6.8
    /// TFLOP/s on Qwen3-8B and Qwen3-0.6B, GpuBench <c>attntile</c> and <c>dmlsweep</c>; 6.3 on Qwen3-30B-A3B's groups
    /// of 8 from its ctxbench segments) ...</summary>
    public required double TiledShare { get; init; }

    /// <summary>... at head dim 256 with groups of 8 (Qwen3.5-35B-A3B and Qwen4-35B-A3B) ...</summary>
    public required double TiledShare256 { get; init; }

    /// <summary>... and with groups of 4 (Qwen3.5-9B: its ctxbench segments to 178K, whose time per token grows
    /// 27.6-28.7 us per 1K keys). Smaller groups get it too, unmeasured.</summary>
    public required double TiledShare256Group4 { get; init; }

    /// <summary>Share of the grouped kernel with groups of 4 (Qwen3-8B: 3.1 TFLOP/s, the earlier fit) ...</summary>
    public required double GroupedShare { get; init; }

    /// <summary>... and with groups of 8 (Qwen3-30B-A3B: 4.4 TFLOP/s from its ctxbench segments with attn-tile=off).</summary>
    public required double GroupedShare8 { get; init; }

    /// <summary>Share of the per-head kernel (Qwen3-0.6B: the tiled kernel is 8.7-9.6x faster).</summary>
    public required double PerHeadShare { get; init; }

    /// <summary>Share of Qwen4's sparse attention past the dense window (the selected keys of each token, read per
    /// token like the grouped kernel).</summary>
    public required double SparseShare { get; init; }

    /// <summary>Share of the GPU indexer's pool scores and selection on Qwen4's QSA layers past the dense window
    /// (2 x heads x dim FLOPs per pool a token sees): 1.64x the sparse attention's rate in a profiled 64K-128K
    /// segment of Qwen4-35B-A3B (qsa_score 1.96 s and qsa_select 0.46 s against 5.3 s of attention, 2026-12-22).</summary>
    public required double IndexerShare { get; init; }

    /// <summary>Share of the CPU's prefill rate its sparse attention reaches on Qwen4's QSA layers (the selected keys
    /// are gathered per token and kv head): fitted to the MTP head's whole attention on the CPU before it filled only
    /// its KV in prefill (0.9-1.07 ms a token at 16K-64K, Ryzen 7 5700X, and its 127K runs), then doubled when the
    /// kernel came to read each selected row once per kv head instead of once per head (its share of that time, 0-16K:
    /// 10.2 s before, 4.9 s after).</summary>
    public required double CpuSparseShare { get; init; }

    /// <summary>Share of the CPU's prefill rate the MTP head's KV fill reaches (<see cref="PlacementSolver.MtpFillFlops"/>;
    /// small GEMMs over a batch of rows: Qwen4-35B-A3B 0.26 ms a token, Ryzen 7 5700X).</summary>
    public required double CpuMtpFillShare { get; init; }

    /// <summary>Share of the experts an upload group picks that the cache holds from before the group, against the
    /// family's decode hit rate at the share of the GPU layers' experts the cache holds (<see cref="ExpertHitCurve"/>),
    /// raised to <see cref="RetainExponent"/>: a group of many tokens picks colder experts than one decoded token, and
    /// the cache's young slots hold fewer hot ones. Fitted to the measured uploads and speeds of hog-vram=0 to 12G
    /// (Qwen3-30B-A3B, Qwen3.5-35B-A3B, Qwen4-35B-A3B, 2026-12-22).</summary>
    public required double RetainShare { get; init; }

    /// <summary>The exponent of the decode hit rate in <see cref="RetainShare"/>'s term.</summary>
    public required double RetainExponent { get; init; }

    /// <summary>The share of the upload rate the first group after a load reaches (its memcpy maps the expert pages
    /// of the file for the first time).</summary>
    public required double ColdUploadShare { get; init; }

    /// <summary>Seconds the first segment after a load costs on the GPU beyond its kernels, once (0.05-0.09 s on
    /// Qwen3-8B and Qwen3.5-9B, warm shader cache). Not calibrated: another GPU or driver gets this figure, which is
    /// a few percent of a first segment of 2K tokens and nothing of a later one.</summary>
    public required double ColdStartSeconds { get; init; }

    /// <summary>Share of the calibrated CPU expert rate (<see cref="CostModel.CpuExpertFlops"/>) a prefill batch
    /// reaches: the calibration gives every expert 16 rows, a batch's rows are skewed over the experts and leave
    /// remainders that run one row at a time. 0.80 on both Qwen3-30B-A3B and Qwen3.5-35B-A3B at experts=cpu,
    /// prefill-miss=cpu. The routing sets it, not the CPU, whose speed is in the calibrated rate.</summary>
    public required double CpuExpertShare { get; init; }

    /// <summary>Seconds per byte of the CPU's experts the first group after a load reads (the first touch of the
    /// mapped file's pages, already in the page cache: 19 GB/s of page faults on a Ryzen 7 5700X with Windows 11).
    /// Apart from the rate, so that later segments do not pay for it; not calibrated, so another CPU gets this figure,
    /// and only in the first segment after a load.</summary>
    public required double ColdTouchSecondsPerByte { get; init; }

    /// <summary>Seconds a MoE layer on the GPU costs per batch for reading its routes back (the GPU drains, the CPU
    /// sorts the tokens by expert and looks the experts up in the cache): with the expert rate, what makes a batch of
    /// 2048 15% faster than one of 512 under super-batches (Qwen3.5-35B-A3B 1178 vs 1025 tok/s at 2K-16K).</summary>
    public required double RouteReadbackSeconds { get; init; }

    /// <summary>Share of the GEMM time of an upload group the expert uploads hide behind on the copy queue
    /// (<see cref="PlacementPlan.ExpertCopyQueue"/>) in batch-major order: a pipelined layer's copies run beside its
    /// earlier passes' expert GEMMs (fitted to batches of 4096 of Qwen3.5-35B-A3B and Qwen4-35B-A3B, 2026-12-22).</summary>
    public required double CopyQueueOverlap { get; init; }

    /// <summary>The same with route-ahead in a super-batch of two or more sub-batches (the later sub-batches' token
    /// mixers run while the first one's routes are resolved and its experts copied, whose route readback then costs
    /// nothing; fitted to the 2026-12-22 clean-card runs of the MoE models under super-batches, which prefill 20-30%
    /// faster than the estimate without it said).</summary>
    public required double RouteAheadOverlap { get; init; }

    /// <summary>Seconds a pass restart costs a streaming layer (a cache that cannot keep a layer's experts between
    /// batches, <see cref="PlacementSolver.PrefillOf"/>): the pass's GEMMs are submitted and the next copies wait for
    /// them.</summary>
    public required double StreamPassSeconds { get; init; }

    /// <summary>FLOPs (at the calibrated GEMM rate) per float of a recurrent layer's state and token: the Gated DeltaNet
    /// recurrence runs token by token within a batch. Fitted to Qwen3.5-9B, which has no routed experts to hide it; a
    /// kernel profile of Qwen4-35B-A3B says 20-25, so it carries costs of these layers that nothing else prices. Other
    /// GPUs scale it by their GEMM rate, which need not follow a token-by-token kernel.</summary>
    public required double RecurrentFlopsPerState { get; init; }

    /// <summary>The share of the calibrated GEMM rate the own <paramref name="kernel"/> reaches on the shape (DirectML
    /// attention is priced as the own kernel it replaces).</summary>
    public double AttentionShare(PrefillAttentionKernel kernel, int headDim, int group) => kernel switch
    {
        PrefillAttentionKernel.Tiled => headDim <= 128 ? TiledShare : group >= 8 ? TiledShare256 : TiledShare256Group4,
        PrefillAttentionKernel.Grouped => group >= 8 ? GroupedShare8 : GroupedShare,
        PrefillAttentionKernel.PerHead => PerHeadShare,
        PrefillAttentionKernel.Sparse => SparseShare,
        _ => throw new ArgumentOutOfRangeException(nameof(kernel), kernel, "not an own attention kernel"),
    };

    /// <summary>The own <paramref name="kernel"/>'s rate over q8 KV rows against its rate over fp16 ones, the rotations
    /// included (RX 6800, GpuBench attntile and attntileq8, 512 rows at 8K and 32K keys; docs/decisions.md). Estimates, not
    /// measured: the sparse attention in batches, which takes the grouped kernel's, and the grouped kernel with groups of 16,
    /// which takes that of 8.</summary>
    public static double Q8AttentionRate(PrefillAttentionKernel kernel, int headDim, int group) => kernel switch
    {
        PrefillAttentionKernel.Tiled => headDim > 128 ? 0.95 : 0.88,
        PrefillAttentionKernel.PerHead => 2.4,
        _ => group < 8 ? 1.15 : headDim > 128 ? 0.93 : 0.7,
    };

    /// <summary>The constants fitted on the RX 6800 (see the type's summary).</summary>
    public static readonly PrefillConstants Fitted = new()
    {
        GemmScale = 2.3,
        GemmHalfRows = 7,
        ExpertGemmScale = 3.4,
        ExpertHalfRows = 17,
        TiledShare = 0.7,
        TiledShare256 = 0.6,
        TiledShare256Group4 = 0.52,
        GroupedShare = 0.35,
        GroupedShare8 = 0.49,
        PerHeadShare = 0.08,
        SparseShare = 0.25,
        IndexerShare = 0.4,
        CpuSparseShare = 0.14,
        CpuMtpFillShare = 0.45,
        RetainShare = 0.75,
        RetainExponent = 2.6,
        ColdUploadShare = 0.8,
        ColdStartSeconds = 0.085,
        CpuExpertShare = 0.8,
        ColdTouchSecondsPerByte = 52e-12,
        RecurrentFlopsPerState = 75,
        RouteReadbackSeconds = 1e-3,
        CopyQueueOverlap = 0.24,
        RouteAheadOverlap = 0.26,
        StreamPassSeconds = 0.27e-3,
    };
}
