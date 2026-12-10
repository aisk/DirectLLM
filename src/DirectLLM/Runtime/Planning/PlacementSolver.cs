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
        ulong hostExperts = 0, otherHost = inv.EmbeddingBytes + (headOnGpu ? 0 : inv.HeadTensorBytes) + inv.VisionBytes;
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
            ? $"the dense weights read on the host ({dense >> 20} MiB) exceed --ram-limit ({hw.RamLimit >> 20} MiB); " +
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
        foreach (int batch in BatchCandidates[..^1])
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

    /// <summary>Share of the free RAM the KV cache of the CPU layers may take when the context is chosen.</summary>
    public const double HostKvFraction = 0.25;

    /// <summary>The context of <see cref="ContextSize.Auto"/>: the largest of <see cref="ContextSize.AutoFloor"/>
    /// doubled up to <paramref name="ceiling"/> (and <paramref name="ceiling"/> itself) whose plan keeps the GPU
    /// layers, the output head, the expert mode and DirectML attention of the plan at the floor, whose estimated
    /// decode speed stays within <see cref="ContextSize.AutoTolerance"/> of it, and whose KV cache of the CPU layers
    /// fits in <see cref="HostKvFraction"/> of the free RAM. <paramref name="hardware"/> gives the hardware for a
    /// context (the DirectML attention probe depends on it). Returns the context and why it was chosen.</summary>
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
        var candidates = new List<int>();
        for (int ctx = floor * 2; ctx < ceiling; ctx *= 2)
        {
            candidates.Add(ctx);
        }
        if (ceiling > floor)
        {
            candidates.Add(ceiling);
        }
        HardwareInfo hw = hardware(floor);
        foreach (int ctx in Enumerable.Reverse(candidates))
        {
            ulong hostKv = inv.SessionBytes(inv.Layers, ctx, o.Sessions) - inv.SessionBytes(at.GpuLayers, ctx, o.Sessions);
            if (hw.RamAvailable > 0 && hostKv > HostKvFraction * hw.RamAvailable)
            {
                continue;
            }
            if (Try(ctx) is { } p && p.GpuLayers == at.GpuLayers && p.HeadOnGpu == at.HeadOnGpu &&
                p.ExpertMode == at.ExpertMode && p.DmlAttention == at.DmlAttention &&
                p.EstimatedTokensPerSecond >= (1 - ContextSize.AutoTolerance) * at.EstimatedTokensPerSecond)
            {
                return (ctx, ctx == ceiling && ceiling < ContextSize.AutoCeiling
                    ? "auto: the model's trained length"
                    : $"auto: the largest of {floor}..{ceiling} within {ContextSize.AutoTolerance:P0} of the decode estimate at {floor}");
            }
        }
        return (floor, ceiling > floor
            ? $"auto: a larger context would cost GPU layers, the expert mode or over {ContextSize.AutoTolerance:P0} of decode speed"
            : "auto: the model's trained length");
    }

    /// <summary>Most keys a DirectML attention pass sees at a context of <paramref name="contextSize"/>: the context,
    /// except for a Qwen4 model whose attention layers all select keys with QSA. Those run dense attention, and with
    /// it DirectML, only while the last query is below <see cref="Qwen4Config.SparseFrom"/> (2051 keys for
    /// Qwen4-35B-A3B; <see cref="GpuQsaIndexer"/>), so the reservation is sized for that window's key bucket and does
    /// not grow with the context.</summary>
    public static int DmlKeyCapacity(ModelConfig c, int contextSize)
    {
        if (c.Qwen4 is not { } q)
        {
            return contextSize;
        }
        for (int i = 0; i < c.LayerCount; i++)
        {
            if (c.Linear?.RecurrentLayers[i] != true && !q.IsQsa(i))
            {
                return contextSize;
            }
        }
        return Math.Min(contextSize, DmlAttention.KeyBucket(q.SparseFrom, contextSize));
    }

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
            GpuFlops = m.GpuGemmFlops > 0 ? m.GpuGemmFlops : CostModel.DefaultGpuGemmFlops,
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
    /// mode).</summary>
    public readonly record struct ExpertChoice(ExpertMode Mode, int Slots, ulong SlotBytes, ulong VramBytes,
        int FitSlots = 0);

    /// <summary>Experts of the first <paramref name="count"/> layers: resident if they all fit next to
    /// <paramref name="used"/> bytes, else a slot cache, else the CPU (or the forced mode; throws
    /// <see cref="OutOfVideoMemoryException"/> when that does not fit).</summary>
    internal static ExpertChoice Experts(ModelInventory inv, PlanOptions o, int count, ulong available, ulong used)
    {
        ModelConfig c = inv.Config;
        ExpertMode mode = ExpertMode.Cpu;
        int slots = 0, fit = 0;
        ulong slotBytes = 0, expertVram = 0;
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
            long fitSlots = (long)(Math.Min(free, maxCache) / slotBytes);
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
            }
            else if (forced is ExpertMode.Cache || (forced is null && fitSlots >= MinSlots(c)))
            {
                mode = ExpertMode.Cache;
                slots = (int)fitSlots;
                expertVram = (ulong)slots * slotBytes;
            }
        }
        return new ExpertChoice(mode, slots, slotBytes, expertVram, fit);
    }

    internal static PlacementPlan Solve(ModelInventory inv, HardwareInfo hw, PlanOptions o)
    {
        ModelConfig c = inv.Config;
        int layers = c.LayerCount;
        int maxBatch = Math.Max(1, o.MaxBatch);
        // KV (and a hybrid model's recurrent state) is per session: reserve it for every session the caller plans to
        // keep at once.
        ulong Kv(int n) => inv.SessionBytes(n, o.ContextSize, o.Sessions);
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

        // DirectML attention forced on: its VRAM counts like weights (it may cost layers). Auto decides below.
        int dmlRows = 0;
        ulong dmlBytes = 0;
        string? dmlNote = DmlAttentionUnavailable(c, hw, o);
        if (dmlNote is null && o.Tuning.DmlAttention == DmlAttentionMode.On)
        {
            dmlRows = DmlAttention.MaxRows;
            dmlBytes = DmlAttentionReserve(c, hw, dmlRows, o.ContextSize);
        }

        // Prefill streaming of a dense model's CPU layers: the largest part of a layer plus one layer's KV, reserved
        // like weights whenever some layers stay on the CPU; when that costs GPU layers, only if StreamPaysOff (Auto)
        // or always (On). UMA adapters (Auto) skip it: their "VRAM" is system memory, so the stream would copy
        // weights from RAM to RAM through a staging buffer; the layers themselves are the better use of the budget.
        PrefillStreamMode streamMode = o.Tuning.PrefillStream;
        bool umaSkip = streamMode == PrefillStreamMode.Auto && hw.Uma;
        ulong streamBytes = streamMode != PrefillStreamMode.Off && !umaSkip && !c.IsMoe
            ? StreamReserve(inv, o.ContextSize, 0)
            : 0;
        string? streamNote = null, streamReason = null;

        ulong Need(int n, bool withHead) =>
            Weights(n, withHead) + Kv(n) + (n > 0 ? scratch + dmlBytes : 0) +
            (n > 0 && n < layers ? streamBytes : 0);

        int Fit()
        {
            int fit = 0;
            while (fit < layers && Need(fit + 1, HeadWith(fit + 1)) <= available)
            {
                fit++;
            }
            return fit;
        }

        if (o.Tuning.GpuLayers is < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(o), o.Tuning.GpuLayers, "GPU layers must be at least 0 (null: as many as fit)");
        }
        int count = !hw.GpuAvailable ? 0 : o.Tuning.GpuLayers is int forced ? Math.Min(forced, layers) : layers;
        if (count > 0 && Need(count, HeadWith(count)) > available)
        {
            if (o.Tuning.GpuLayers is not null)
            {
                ulong stream = streamBytes;
                streamBytes = 0;
                if (stream == 0 || Need(count, HeadWith(count)) > available)
                {
                    int fit = Fit();
                    throw new OutOfVideoMemoryException(
                        $"{count} GPU layers need {Need(count, HeadWith(count)) >> 20} MiB of video memory, " +
                        $"{available >> 20} MiB are available; at most {fit} layers fit (gpu-layers={fit})" +
                        (dmlBytes > 0 ? $" (with {dmlBytes >> 20} MiB for DirectML attention; dml-attention=auto keeps layers instead)" : ""));
                }
                if (streamMode == PrefillStreamMode.On)
                {
                    throw new OutOfVideoMemoryException(
                        $"prefill-stream=on needs {stream >> 20} MiB more than gpu-layers={count} leaves " +
                        "(prefill-stream=auto keeps the layers)");
                }
                streamNote = $"prefill streaming needs {stream >> 20} MiB more than gpu-layers={count} leaves; " +
                             "the CPU layers prefill on the CPU";
            }
            else
            {
                count = Fit();
                if (streamBytes > 0)
                {
                    ulong stream = streamBytes;
                    streamBytes = 0;
                    int without = Fit();
                    streamBytes = stream;
                    if (count == 0)
                    {
                        // Not even one layer next to the stream buffer: GPU layers without it.
                        streamBytes = 0;
                        count = without;
                    }
                    else if (count < without)
                    {
                        int lost = without - count;
                        if (streamMode == PrefillStreamMode.On)
                        {
                            streamReason = $"forced (prefill-stream=on), costs {lost} GPU layer(s)";
                        }
                        else
                        {
                            (bool pays, double gain, double loss) = StreamPaysOff(inv, hw, o, count, without, HeadWith);
                            string why = $"a {TypicalPromptTokens}-token prompt prefills {gain:F2} s faster, " +
                                         $"{TypicalGenerationTokens} decoded tokens take {loss:F2} s longer";
                            if (pays)
                            {
                                streamReason = $"costs {lost} GPU layer(s): {why}";
                            }
                            else
                            {
                                streamBytes = 0;
                                count = without;
                                streamNote = $"prefill stream not reserved: it would cost {lost} GPU layer(s), and {why}";
                            }
                        }
                    }
                }
            }
        }
        if (streamBytes > 0)
        {
            // Sized for the layers that actually stay on the CPU (0 when none of them can be streamed).
            streamBytes = count > 0 && count < layers ? StreamReserve(inv, o.ContextSize, count) : 0;
            streamReason ??= "fits next to the layers (no GPU layer lost)";
        }
        if (umaSkip && !c.IsMoe && count > 0 && count < layers)
        {
            streamNote = "UMA adapter: the CPU layers prefill on the CPU (the stream would copy weights from system " +
                         "memory to system memory; prefill-stream=on forces it)";
        }
        StreamCostModel? streamCost = streamBytes > 0 ? StreamCost(inv, hw.Cost, o.Tuning, count) : null;
        ulong streamHost = streamBytes > 0 ? StreamHostBytes(inv, count, maxBatch) : 0;
        bool headOnGpu = HeadWith(count);
        ulong weights = Weights(count, headOnGpu);
        ulong used = Need(count, headOnGpu);

        if (c.IsMoe && o.Tuning.MaxExpertSlots > 0 && o.Tuning.MaxExpertSlots < MinSlots(c) && o.Tuning.ExpertMode != ExpertMode.Cpu)
        {
            throw new ArgumentOutOfRangeException(nameof(o), o.Tuning.MaxExpertSlots,
                $"expert-slots={o.Tuning.MaxExpertSlots} is below the smallest useful expert cache ({MinSlots(c)} slots, two " +
                $"tokens' worth of top-{c.ExpertUsedCount} experts); use 0 (as many as fit), at least {MinSlots(c)}, " +
                "or experts=cpu to compute the experts on the CPU");
        }

        // Experts of the GPU layers: resident if they all fit, else a slot cache, else the CPU.
        ExpertChoice experts = Experts(inv, o, count, available, used);

        // The MTP draft head next to them, before the DirectML reservation (decode speed first).
        (ulong mtpBytes, string? mtpNote, experts) = PlanMtp(inv, hw, o, count, headOnGpu, available, used, experts);
        used += mtpBytes;

        // The vision encoder next to them: on the GPU when the trunk starts there and it fits.
        (ulong visionBytes, string? visionNote, experts) = PlanVision(inv, o, count, available, used, experts);
        used += visionBytes;

        if (count == 0)
        {
            dmlRows = 0;
            dmlBytes = 0;
            dmlNote ??= "no GPU layers";
        }
        else if (dmlNote is null && o.Tuning.DmlAttention == DmlAttentionMode.Auto)
        {
            // Weights first: the reservation only takes VRAM the plan leaves over. It must not cost a layer, the
            // head, resident experts, or more than DmlCacheTolerance of the estimated decode speed of an expert
            // cache (which otherwise fills all free VRAM). Smaller row caps need less (slower per row).
            DecodeEstimate? cacheBase = null;
            foreach (int rows in DmlRowLadder)
            {
                ulong reserve = DmlAttentionReserve(c, hw, rows, o.ContextSize);
                if (used + reserve > available)
                {
                    continue;
                }
                ExpertChoice with;
                try
                {
                    with = Experts(inv, o, count, available, used + reserve);
                }
                catch (OutOfVideoMemoryException)
                {
                    continue;
                }
                if (with.Mode != experts.Mode)
                {
                    continue;
                }
                if (experts.Mode == ExpertMode.Cache)
                {
                    double ram = PlanHostTier(inv, hw, o, count, headOnGpu, experts.Mode,
                        experts.VramBytes).RamExpertBytes;
                    cacheBase ??= Estimate(inv, hw.Cost, count, headOnGpu, experts.Mode, experts.Slots,
                        o.Tuning.DecodeMissPolicy, null, ram, o.DecodeKeys);
                    DecodeEstimate smaller = Estimate(inv, hw.Cost, count, headOnGpu, with.Mode, with.Slots,
                        o.Tuning.DecodeMissPolicy, null, ram, o.DecodeKeys);
                    if (with.Slots < MinSlots(c) ||
                        smaller.TokensPerSecond < (1 - DmlCacheTolerance) * cacheBase.Value.TokensPerSecond)
                    {
                        continue;
                    }
                }
                dmlRows = rows;
                dmlBytes = reserve;
                used += reserve;
                experts = with;
                break;
            }
            if (dmlRows == 0)
            {
                dmlNote = $"not enough spare VRAM (needs {DmlAttentionReserve(c, hw, DmlRowLadder[^1], o.ContextSize) >> 20} MiB " +
                          "at the smallest row cap; weights come first)";
            }
        }
        ExpertMode mode = experts.Mode;
        int slots = experts.Slots;
        ulong slotBytes = experts.SlotBytes, expertVram = experts.VramBytes;

        // Host tiers (RAM arena or page cache, then the SSD) of the experts not resident in VRAM. A slot cache keeps
        // the host side to its misses (see PlanHostTier); the CPU experts compared below read every expert there.
        HostTier tier = PlanHostTier(inv, hw, o, count, headOnGpu, mode, mode == ExpertMode.Cache ? expertVram : 0);
        double ramExperts = tier.RamExpertBytes;

        // Cost model per decoded token; a small cache is only used when it beats computing the experts on the CPU.
        CostModel cost = hw.Cost;
        DecodeEstimate est = Estimate(inv, cost, count, headOnGpu, mode, slots, o.Tuning.DecodeMissPolicy, null, ramExperts,
            o.DecodeKeys);
        int prefillSlots = 0;
        if (mode == ExpertMode.Cache && o.Tuning.ExpertMode is null)
        {
            HostTier cpuHost = PlanHostTier(inv, hw, o, count, headOnGpu, ExpertMode.Cpu);
            DecodeEstimate cpuExperts = Estimate(inv, cost, count, headOnGpu, ExpertMode.Cpu, 0, o.Tuning.DecodeMissPolicy,
                null, cpuHost.RamExpertBytes, o.DecodeKeys);
            if (cpuExperts.Seconds < est.Seconds)
            {
                tier = cpuHost;
                // Decode computes every expert on the CPU. Prefill keeps the slots (Upload policy): uploading a
                // batch's experts and running the grouped GEMM beats the CPU by 4x even when every expert misses.
                mode = ExpertMode.Cpu;
                prefillSlots = o.Tuning.PrefillMissPolicy == ExpertMissPolicy.Upload ? slots : 0;
                slots = 0;
                expertVram = (ulong)prefillSlots * slotBytes;
                est = cpuExperts;
            }
        }
        else if (mode == ExpertMode.Cpu && o.Tuning.ExpertMode is ExpertMode.Cpu && count > 0 &&
                 o.Tuning.PrefillMissPolicy == ExpertMissPolicy.Upload && experts.FitSlots >= MinSlots(c))
        {
            // experts=cpu: decode computes the experts on the CPU as asked, and prefill gets the VRAM that is
            // left as slots like the automatic Cpu choice above (prefill-miss=cpu keeps prefill on the CPU too).
            prefillSlots = experts.FitSlots;
            expertVram = (ulong)prefillSlots * slotBytes;
        }
        // CPU only: every expert on the host, with the RAM the same source would have.
        HostTier cpuTier = PlanHostTier(inv, hw, o, 0, false, ExpertMode.Cpu);
        DecodeEstimate cpuOnly = Estimate(inv, cost, 0, false, ExpertMode.Cpu, 0, o.Tuning.DecodeMissPolicy, null,
            cpuTier.RamExpertBytes, o.DecodeKeys);
        // The chosen side's estimate with an empty and a full cache, for the plan's report.
        double At(int keys) => AtHit(keys, null);
        double AtHit(int keys, double? hit) => count > 0
            ? Estimate(inv, cost, count, headOnGpu, mode, slots, o.Tuning.DecodeMissPolicy, null, tier.RamExpertBytes,
                keys, hit).TokensPerSecond
            : Estimate(inv, cost, 0, false, ExpertMode.Cpu, 0, o.Tuning.DecodeMissPolicy, null, cpuTier.RamExpertBytes,
                keys).TokensPerSecond;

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
            PrefillExpertSlots = prefillSlots,
            ExpertSlotBytes = slotBytes,
            WeightBytes = weights,
            ExpertVramBytes = expertVram,
            KvBytes = Kv(count),
            ScratchBytes = count > 0 ? scratch : 0,
            AvailableBytes = available,
            VramBound = hw.GpuAvailable ? hw.VramBoundBy : null,
            RamBytes = ramBytes,
            PleTableBytes = inv.PleTableBytes,
            VisionBytes = inv.VisionBytes,
            Adapter = hw.Adapter,
            EstimatedHitRate = est.HitRate,
            VramReadPerToken = est.VramRead,
            PcieBytesPerToken = est.Pcie,
            RamReadPerToken = est.RamRead,
            EstimatedTokensPerSecond = count > 0 ? est.TokensPerSecond : cpuOnly.TokensPerSecond,
            EstimatedCpuTokensPerSecond = cpuOnly.TokensPerSecond,
            EstimatedEmptyTokensPerSecond = At(0),
            EstimatedFullTokensPerSecond = At(o.ContextSize),
            Speculation = Speculate(o.Speculation, count > 0 ? est.TokensPerSecond : cpuOnly.TokensPerSecond,
                draftOnGpu: mtpBytes > 0),
            Estimator = new DecodeEstimator(AtHit),
            CostModel = cost,
            ExpertSource = count > 0 ? tier.Source : cpuTier.Source,
            ArenaSlots = count > 0 ? tier.ArenaSlots : cpuTier.ArenaSlots,
            ArenaSlotBytes = count > 0 ? tier.SlotBytes : cpuTier.SlotBytes,
            HostExpertBytes = count > 0 ? tier.HostExpertBytes : cpuTier.HostExpertBytes,
            EstimatedRamHitRate = count > 0 ? est.RamHitRate : cpuOnly.RamHitRate,
            SsdReadPerToken = count > 0 ? est.SsdRead : cpuOnly.SsdRead,
            Notes = new[] { count > 0 ? tier.Note : cpuTier.Note, streamNote, RamLimitNote(inv, hw, count, headOnGpu) }
                .OfType<string>().ToArray(),
            DmlAttentionRows = dmlRows,
            DmlAttentionBytes = dmlBytes,
            DmlAttentionMinKeys = DmlAttentionMinKeys(hw, o),
            DmlAttentionNote = dmlRows > 0 ? null : dmlNote,
            StreamBytes = streamBytes,
            StreamHostBytes = streamHost,
            StreamCost = streamCost,
            StreamReason = streamBytes > 0 ? streamReason : null,
            MaxBatch = maxBatch,
            ContextSize = o.ContextSize,
            ContextNote = o.ContextNote,
            MtpBytes = mtpBytes,
            MtpNote = mtpNote,
            VisionVramBytes = visionBytes,
            VisionNote = visionNote,
        };
    }
}
