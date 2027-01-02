using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

internal static partial class PlacementSolver
{
    /// <summary>The plan for <paramref name="inv"/> on <paramref name="hw"/>: each step below decides one part of it
    /// on a shared <see cref="PlanDraft"/>, in the order the parts claim VRAM. Weights come first (layers and the
    /// prefill stream), then the experts of the GPU layers, the MTP draft head, the vision encoder and DirectML
    /// attention, which only take what the earlier parts leave. The scratch depends on where the experts end up, which
    /// is decided last: a MoE plan is drafted with the expert GEMMs' scratch, and when no expert runs on the GPU
    /// (<see cref="GpuExperts"/>) again without it, which may fit another layer. A dense model with CPU layers is
    /// drafted with the output head in each <see cref="HeadPlacement"/>. A model with sliding-window layers is planned with
    /// the long reserve behind the window, and with the short one where that puts more on the GPU and decodes faster by
    /// <see cref="SmallReserveGain"/>.</summary>
    internal static PlacementPlan Solve(ModelInventory inv, HardwareInfo hw, PlanOptions o)
    {
        if (inv.Config.SlidingLayers is null)
        {
            return SolveKept(inv, hw, o);
        }
        PlacementPlan? plan = null;
        try
        {
            plan = SolveKept(inv, hw, o);
        }
        catch (OutOfVideoMemoryException)
        {
            // A forced count of layers may fit with less behind the window.
        }
        if (plan is { HeadOnGpu: true } && plan.GpuLayers == plan.LayerCount || !hw.GpuAvailable)
        {
            return plan!;
        }
        PlacementPlan less = SolveKept(inv with { WindowReserve = Model.KvWindow.SmallReserve }, hw, o);
        return plan is null || PlacesMore(less, plan) ? less : plan;
    }

    /// <summary>Decode speed (<see cref="DecodeGain"/>) worth the small reserve: with it a client that does not send the
    /// reasoning back has its whole prompt read again after every reply longer than <see cref="Model.KvWindow.SmallReserve"/>
    /// tokens (docs/decisions.md, "Sliding-window KV").</summary>
    internal const double SmallReserveGain = 0.05;

    /// <summary>Whether <paramref name="a"/> has a layer or the head on the GPU that <paramref name="b"/> has not, and decodes
    /// faster by <see cref="SmallReserveGain"/>.</summary>
    private static bool PlacesMore(PlacementPlan a, PlacementPlan b) =>
        (a.GpuLayers, a.HeadOnGpu) != (b.GpuLayers, b.HeadOnGpu) && a.WeightBytes > b.WeightBytes &&
        DecodeGain(a, b) >= SmallReserveGain;

    /// <summary>Decode speed (<see cref="DecodeGain"/>) within which two places of the head count as equal: the faster short
    /// turn then decides, since most chats fill little of a long context.</summary>
    internal const double NearTie = 0.005;

    /// <summary>How much faster <paramref name="a"/> decodes than <paramref name="b"/> (0.05: 5%): the mean ratio of their
    /// speeds, geometric so that it reads the same from either side, with a short chat (<see cref="TypicalPromptTokens"/>
    /// keys) in the cache, with the context half full and with it full. A CPU layer reads its KV from RAM too, so which plan
    /// is faster changes along the context; seconds per token, added up, would let the full context decide alone.</summary>
    internal static double DecodeGain(PlacementPlan a, PlacementPlan b) =>
        MeanGain(a.ContextSize, keys => a.Estimator!.At(keys), keys => b.Estimator!.At(keys));

    /// <summary><see cref="DecodeGain"/> of two speeds by the keys in the cache.</summary>
    private static double MeanGain(int context, Func<int, double> a, Func<int, double> b)
    {
        double Ratio(int keys) => Math.Log(a(keys) / b(keys));
        return Math.Exp((Ratio(Math.Min(TypicalPromptTokens, context)) + Ratio(context / 2) + Ratio(context)) / 3) - 1;
    }

    /// <summary>The plan with the reserve of <paramref name="inv"/>.</summary>
    private static PlacementPlan SolveKept(ModelInventory inv, HardwareInfo hw, PlanOptions o)
    {
        if (inv.Config.SlidingLayers is not null)
        {
            // The cache would cut a larger batch.
            int most = Model.KvWindow.MaxBatchFor(o.ContextSize, inv.Config.SlidingWindow, inv.WindowReserve);
            o = o with { MaxBatch = Math.Min(o.MaxBatch, most) };
        }
        if (o.Debug.HeadOnGpu is bool forced)
        {
            return SolveAt(inv, hw, o, forced ? HeadPlacement.BesideCpuLayers : HeadPlacement.Cpu);
        }
        PlacementPlan plan;
        try
        {
            plan = SolveAt(inv, hw, o, HeadPlacement.AfterLayers);
        }
        catch (OutOfVideoMemoryException) when (!inv.Config.IsMoe && inv.HeadGpuSupported)
        {
            // A forced count of every layer may fit without the head, as the automatic plan would place it.
            if (SolveHead(inv, hw, o, HeadPlacement.Cpu) is { } withoutHead)
            {
                return withoutHead;
            }
            throw;
        }
        if (inv.Config.IsMoe || !inv.HeadGpuSupported || plan.HeadOnGpu || plan.GpuLayers == 0)
        {
            return plan;
        }
        foreach (HeadPlacement head in new[] { HeadPlacement.Cpu, HeadPlacement.BesideCpuLayers })
        {
            if (SolveHead(inv, hw, o, head) is not { } other)
            {
                continue;
            }
            // A stream worth its place for long prompts is neither passed over nor given up for the head's place.
            if (LongPromptPays(other, plan) || !LongPromptPays(plan, other) && DecodeGain(other, plan) >= -NearTie &&
                ReferenceTurnSeconds(other, TypicalPromptTokens) < ReferenceTurnSeconds(plan, TypicalPromptTokens))
            {
                plan = other;
            }
        }
        return plan;
    }

    /// <summary>Where a draft puts the output head. Layers and head come in whole pieces, so one placement leaves less VRAM
    /// empty than the other, and byte for byte a layer costs the CPU more than the head
    /// (<see cref="DenseCpuLayerCalls"/>): a dense model is drafted with each, and the estimates decide.</summary>
    private enum HeadPlacement
    {
        /// <summary>On the GPU with every layer, else on the CPU.</summary>
        AfterLayers,

        /// <summary>On the CPU, so that every layer may fit without it.</summary>
        Cpu,

        /// <summary>On the GPU, with as many layers as fit beside it.</summary>
        BesideCpuLayers,
    }

    /// <summary>The dense plan with the head at <paramref name="head"/>; null when it does not fit there (a forced layer
    /// count) or leaves no layer on the GPU.</summary>
    private static PlacementPlan? SolveHead(ModelInventory inv, HardwareInfo hw, PlanOptions o, HeadPlacement head)
    {
        try
        {
            PlanDraft d = Draft(inv, hw, o, gpuExperts: true, head);
            return d.Count > 0 ? BuildPlan(d) : null;
        }
        catch (OutOfVideoMemoryException)
        {
            return null;
        }
    }

    /// <summary>The plan with the head at <paramref name="head"/>.</summary>
    private static PlacementPlan SolveAt(ModelInventory inv, HardwareInfo hw, PlanOptions o, HeadPlacement head)
    {
        PlanDraft d;
        try
        {
            d = Draft(inv, hw, o, gpuExperts: true, head);
        }
        catch (OutOfVideoMemoryException) when (inv.Config.IsMoe && o.Debug.ExpertMode is null or ExpertMode.Cpu)
        {
            // A forced layer count may fit without the expert scratch.
            d = Draft(inv, hw, o, gpuExperts: false, head);
            if (GpuExperts(d))
            {
                throw;
            }
            return BuildPlan(d);
        }
        if (inv.Config.IsMoe && hw.GpuAvailable && !GpuExperts(d))
        {
            // The scratch given back may just make room for slots, which need it: then the first draft stands.
            PlanDraft without = Draft(inv, hw, o, gpuExperts: false, head);
            d = GpuExperts(without) ? d : without;
        }
        return BuildPlan(d);
    }

    /// <summary><see cref="PlacementPlan.ExpertsOnGpu"/> of a finished draft.</summary>
    private static bool GpuExperts(PlanDraft d) =>
        d.C.IsMoe && d.Count > 0 && (d.Mode != ExpertMode.Cpu || d.PrefillSlots > 0 || d.MtpBytes > 0);

    private static PlanDraft Draft(ModelInventory inv, HardwareInfo hw, PlanOptions o, bool gpuExperts,
        HeadPlacement head)
    {
        var d = new PlanDraft(inv, hw, o, gpuExperts, head);
        ReserveStream(d);
        FitLayers(d);
        SizeStream(d);
        PlaceExperts(d);
        PlanMtp(d);
        PlanVision(d);
        ReserveDml(d);
        ChooseExpertMode(d);
        return d;
    }

    /// <summary>The solver's state between the steps of <see cref="Solve"/>: the inputs, what each step decided, and
    /// the VRAM a set of layers needs next to what is reserved so far.</summary>
    private sealed class PlanDraft(ModelInventory inv, HardwareInfo hw, PlanOptions o, bool gpuExperts, HeadPlacement head)
    {
        public ModelInventory Inv { get; } = inv;
        public HardwareInfo Hw { get; } = hw;
        public PlanOptions O { get; } = o;
        public ModelConfig C => Inv.Config;
        public int Layers => C.LayerCount;
        public int MaxBatch { get; } = Math.Max(1, o.MaxBatch);
        public ulong Scratch { get; } = ScratchBytes(inv.Config, Math.Max(1, o.MaxBatch), o.ContextSize, gpuExperts);
        /// <summary>The hidden states of a forced super-batch (super-batch=N, <see cref="SuperBatchBytes"/>): only a
        /// plan with every layer on the GPU runs super-batches. Auto takes them from the expert cache
        /// (<see cref="ExpertChoice.SuperBatchBytes"/>). Route-ahead's input counts unless the experts are asked to be
        /// resident (the expert mode is chosen later).</summary>
        public ulong SuperBatch { get; } = o.Debug.SuperBatchTokens is int t and > 0
            ? SuperBatchBytes(inv.Config, t, Math.Max(1, o.MaxBatch),
                o.Debug.RouteAhead && o.Debug.ExpertMode != ExpertMode.Resident)
            : 0;
        /// <summary>The scratch of <paramref name="n"/> GPU layers: <see cref="Scratch"/>, with every layer on the GPU
        /// also <see cref="SuperBatch"/>.</summary>
        public ulong ScratchOf(int n) => n <= 0 ? 0 : Scratch + (n == Layers ? SuperBatch : 0);
        public ulong HeadBuffers { get; } = inv.HeadBufferBytes(Math.Max(1, o.MaxBatch));
        /// <summary>What the GPU's buffers may take: the usable VRAM, and on a UMA adapter at most the RAM pool
        /// (<see cref="UmaPool"/>), which the host side then sees reduced by what the GPU holds (<see cref="HostView"/>).</summary>
        public ulong Available { get; } = !hw.GpuAvailable ? 0
            : UmaPool(hw) is { } pool ? Math.Min(hw.UsableVram, pool) : hw.UsableVram;

        /// <summary>The hardware as the host tier sees it next to <paramref name="gpuBytes"/> on the GPU.</summary>
        public HardwareInfo HostHw(ulong gpuBytes) => HostView(Hw, gpuBytes);

        // DirectML attention: rows per pass (0 = none), its VRAM and why it is off.
        public int DmlRows;
        public ulong DmlBytes;
        public string? DmlNote;

        // The prefill stream: whether it is reserved while some layers stay on the CPU, its host memory and cost model.
        public PrefillStreamMode StreamMode;
        public bool UmaSkip;
        public bool Stream;
        private ulong[]? _streamReserve;

        /// <summary>The stream's VRAM beside <paramref name="n"/> GPU layers (counted like weights): 0 without a stream, and
        /// where no layer on the CPU can be streamed.</summary>
        public ulong StreamOf(int n) => !Stream || n <= 0 || n >= Layers ? 0
            : (_streamReserve ??= Enumerable.Range(0, Layers).Select(i => StreamReserve(Inv, O.ContextSize, i)).ToArray())[n];
        public string? StreamNote, StreamReason;
        public StreamCostModel? StreamCost;
        public ulong StreamHost;

        // The layers: how many are on the GPU, the head, and the VRAM reserved so far.
        public int Count;
        public bool HeadOnGpu;
        public ulong Weights;
        public ulong Used;

        // The experts of the GPU layers, then the MTP draft head and the vision encoder next to them.
        public ExpertChoice Experts;
        public ulong MtpBytes;

        /// <summary><see cref="MtpBytes"/> that joined a plan made without the head, whose super-batches stay
        /// (<see cref="WithDraftHead"/>).</summary>
        public ulong JoinedHeadBytes => O.MtpJoins ? MtpBytes : 0;
        public string? MtpNote;
        public bool NoMtp;

        /// <summary>The build speculates, so saved states hold the draft layer's rows too.</summary>
        public bool Drafts => (O.Speculation is not null || O.Mtp) && !NoMtp;
        public ulong VisionBytes;
        public string? VisionNote;

        // The final expert decision: mode, slots, host tier and the decode estimate it was made on.
        public ExpertMode Mode;
        public int Slots, PrefillSlots;
        public ulong SlotBytes, ExpertVram;
        public HostTier Tier;
        public DecodeEstimate Est;

        // KV grows on demand (KvCache.Reserve). With an expert cache the plan is made with the KV full, and the VRAM
        // between that KV and the KV of the start lends the cache more slots, which it gives back page by page as
        // the KV grows: Slots are the start's, SlotsFull those with every session's context full.
        public int SlotsFull;
        public ulong KvLent;

        /// <summary>Positions a session's KV holds when it is created (<see cref="Model.KvCache.InitialPositions"/>).</summary>
        public int StartContext => Math.Min(O.ContextSize, Model.KvCache.InitialPositions);

        /// <summary>KV of the first <paramref name="n"/> layers at the start size, for every session.</summary>
        public ulong KvStart(int n) => Inv.SessionBytes(n, StartContext, O.Sessions);

        /// <summary>KV (and a hybrid model's recurrent state) of the first <paramref name="n"/> layers: it is per
        /// session, so it is reserved for every session the caller plans to keep at once.</summary>
        public ulong Kv(int n) => Inv.SessionBytes(n, O.ContextSize, O.Sessions);

        /// <summary>Whether the head goes to the GPU with <paramref name="n"/> layers: its matrix type has a kernel, and
        /// the draft puts it there (<see cref="HeadPlacement"/>).</summary>
        public bool HeadWith(int n) => n > 0 && Inv.HeadGpuSupported &&
            (head == HeadPlacement.BesideCpuLayers || head == HeadPlacement.AfterLayers && n == Layers);

        public ulong WeightsOf(int n, bool withHead) => Inv.ArenaBytes(n, withHead) + (withHead ? HeadBuffers : 0);

        /// <summary>VRAM of <paramref name="n"/> GPU layers: weights, KV, scratch, the LoRA adapters' pairs, a forced
        /// DirectML reservation and the prefill stream while some layers stay on the CPU.</summary>
        public ulong Need(int n, bool withHead) =>
            WeightsOf(n, withHead) + Kv(n) + ScratchOf(n) + (n > 0 ? Inv.LoraVramBytes + DmlBytes : 0) +
            StreamOf(n);

        /// <summary>Most GPU layers that fit (<see cref="Need"/>).</summary>
        public int Fit()
        {
            int fit = 0;
            while (fit < Layers && Need(fit + 1, HeadWith(fit + 1)) <= Available)
            {
                fit++;
            }
            return fit;
        }
    }

    /// <summary>Prefill streaming of a dense model's CPU layers: one part of a layer, one layer's KV and the norms,
    /// reserved like weights whenever some layers stay on the CPU; when that costs GPU layers, only if
    /// <see cref="StreamPaysOff"/> (Auto) or always (On), as <see cref="FitLayers"/> decides. UMA adapters (Auto) skip
    /// it: their "VRAM" is system memory, so the stream would copy weights from RAM to RAM through a staging buffer;
    /// the layers themselves are the better use of the budget.</summary>
    private static void ReserveStream(PlanDraft d)
    {
        d.StreamMode = d.O.Debug.PrefillStream;
        d.UmaSkip = d.StreamMode == PrefillStreamMode.Auto && d.Hw.Uma;
        d.Stream = d.StreamMode != PrefillStreamMode.Off && !d.UmaSkip && !d.C.IsMoe;
    }

    /// <summary>The GPU layers: all of them (or the forced count) when they fit, else as many as fit. A forced count
    /// that does not fit is an error, unless dropping the prefill stream makes it fit. When the stream costs layers,
    /// <see cref="TradeStreamForLayers"/> decides between them.</summary>
    private static void FitLayers(PlanDraft d)
    {
        PlanOptions o = d.O;
        if (o.Debug.GpuLayers is < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(o), o.Debug.GpuLayers, "GPU layers must be at least 0 (null: as many as fit)");
        }
        d.Count = !d.Hw.GpuAvailable ? 0 : o.Debug.GpuLayers is int forced ? Math.Min(forced, d.Layers) : d.Layers;
        if (d.Count == 0 || d.Need(d.Count, d.HeadWith(d.Count)) <= d.Available)
        {
            return;
        }
        if (o.Debug.GpuLayers is null)
        {
            d.Count = d.Fit();
            TradeStreamForLayers(d);
            return;
        }
        int count = d.Count;
        ulong stream = d.StreamOf(count);
        d.Stream = false;
        if (stream == 0 || d.Need(count, d.HeadWith(count)) > d.Available)
        {
            int fit = d.Fit();
            throw new OutOfVideoMemoryException(
                $"{count} GPU layers need {d.Need(count, d.HeadWith(count)) >> 20} MiB of video memory, " +
                $"{d.Available >> 20} MiB are available; at most {fit} layers fit (gpu-layers={fit})");
        }
        if (d.StreamMode == PrefillStreamMode.On)
        {
            throw new OutOfVideoMemoryException(
                $"prefill-stream=on needs {stream >> 20} MiB more than gpu-layers={count} leaves " +
                "(prefill-stream=auto keeps the layers)");
        }
        d.StreamNote = $"prefill streaming needs {stream >> 20} MiB more than gpu-layers={count} leaves; " +
                       "the CPU layers prefill on the CPU";
    }

    /// <summary>The fitted layers with the stream reserved, against the layers that fit without it: no layer next to
    /// the stream drops it; a lost layer keeps it when forced (On) or when <see cref="StreamPaysOff"/> (Auto).</summary>
    private static void TradeStreamForLayers(PlanDraft d)
    {
        if (!d.Stream)
        {
            return;
        }
        d.Stream = false;
        int without = d.Fit();
        d.Stream = true;
        if (d.Count == 0)
        {
            // Not even one layer next to the stream buffer: GPU layers without it.
            d.Stream = false;
            d.Count = without;
            return;
        }
        if (d.Count >= without)
        {
            return;
        }
        int lost = without - d.Count;
        if (d.StreamMode == PrefillStreamMode.On)
        {
            d.StreamReason = $"forced (prefill-stream=on), costs {lost} GPU layer(s)";
            return;
        }
        (bool pays, double gain, double loss, bool longPrompt) = StreamPaysOff(d.Inv, d.Hw, d.O, d.Count, without, d.HeadWith);
        string why = $"a {TypicalPromptTokens}-token prompt prefills {gain:F2} s faster, " +
                     $"{TypicalGenerationTokens} decoded tokens take {loss:F2} s longer";
        if (pays)
        {
            d.StreamReason = $"costs {lost} GPU layer(s): {why}" + (longPrompt
                ? $", but a cold {LongPromptTokens}-token prompt prefills at least {LongPromptSpeedup}x faster" : "");
        }
        else
        {
            d.Stream = false;
            d.Count = without;
            d.StreamNote = $"prefill stream not reserved: it would cost {lost} GPU layer(s), and {why}";
        }
    }

    /// <summary>The cost model and host memory of the stream (null and 0 when none of the CPU layers can be streamed); then
    /// the head and the VRAM the layers take.</summary>
    private static void SizeStream(PlanDraft d)
    {
        int count = d.Count;
        bool streams = d.StreamOf(count) > 0;
        if (streams)
        {
            d.StreamReason ??= "fits next to the layers (no GPU layer lost)";
        }
        if (d.UmaSkip && !d.C.IsMoe && count > 0 && count < d.Layers)
        {
            d.StreamNote = "UMA adapter: the CPU layers prefill on the CPU (the stream would copy weights from system " +
                           "memory to system memory; prefill-stream=on forces it)";
        }
        d.StreamCost = streams ? StreamCost(d.Inv, d.Hw.Cost, d.O.Debug, count) : null;
        d.StreamHost = streams ? StreamHostBytes(d.Inv, count, d.MaxBatch) : 0;
        d.HeadOnGpu = d.HeadWith(count);
        d.Weights = d.WeightsOf(count, d.HeadOnGpu);
        d.Used = d.Need(count, d.HeadOnGpu);
    }

    /// <summary>Experts of the GPU layers: resident if they all fit, else a slot cache, else the CPU. An explicit slot
    /// cap below <see cref="MinSlots"/> is an error.</summary>
    private static void PlaceExperts(PlanDraft d)
    {
        ModelConfig c = d.C;
        PlanOptions o = d.O;
        if (c.IsMoe && o.Debug.MaxExpertSlots > 0 && o.Debug.MaxExpertSlots < MinSlots(c) && o.Debug.ExpertMode != ExpertMode.Cpu)
        {
            throw new ArgumentOutOfRangeException(nameof(o), o.Debug.MaxExpertSlots,
                $"expert-slots={o.Debug.MaxExpertSlots} is below the smallest useful expert cache ({MinSlots(c)} slots, two " +
                $"tokens' worth of top-{c.ExpertUsedCount} experts); use 0 (as many as fit), at least {MinSlots(c)}, " +
                "or experts=cpu to compute the experts on the CPU");
        }
        d.Experts = Experts(d.Inv, o, d.Count, d.Available, d.Used);
    }

    /// <summary>The MTP draft head next to the experts, before the DirectML reservation (decode speed first); none where
    /// it would have to run on the CPU beside a trunk that is wholly on the GPU
    /// (<see cref="PlanOptions.MtpOnGpuOnly"/>).</summary>
    private static void PlanMtp(PlanDraft d)
    {
        (d.MtpBytes, d.MtpNote, d.Experts) = PlanMtp(d.Inv, d.Hw, d.O, d.Count, d.HeadOnGpu, d.Available, d.Used,
            d.Experts);
        if (d.O.NoMtpNote is { } note)
        {
            (d.NoMtp, d.MtpNote) = (true, note);
        }
        else if (d.O.MtpOnGpuOnly && d.MtpBytes == 0 && d.C.NextnLayers > 0 && d.Count == d.C.LayerCount && d.HeadOnGpu)
        {
            d.NoMtp = true;
            d.MtpNote ??= "its VRAM went to the rest of the plan"; // a smaller build, or an agents' context, gave it up
        }
        d.Used += d.MtpBytes;
    }

    /// <summary>The vision encoder next to the experts: on the GPU when the trunk starts there and it fits.</summary>
    private static void PlanVision(PlanDraft d)
    {
        (d.VisionBytes, d.VisionNote, d.Experts) = PlanVision(d.Inv, d.O, d.Count, d.Available, d.Used, d.JoinedHeadBytes, d.Experts);
        d.Used += d.VisionBytes;
    }

    /// <summary>DirectML attention where the kernel paths chose it (selector <c>attn-prefill</c>, measured faster or
    /// forced by <c>kernel=attn-prefill:dml</c>) and the plan can use it (<see cref="DmlAttentionUnavailable"/>),
    /// weights first: the reservation only takes VRAM the plan leaves over. It must not cost a layer, the head, resident experts, or more than <see cref="DmlCacheTolerance"/> of the
    /// estimated decode speed of an expert cache (which otherwise fills all free VRAM). Smaller row caps need less
    /// (slower per row). Without GPU layers there is none.</summary>
    private static void ReserveDml(PlanDraft d)
    {
        ModelConfig c = d.C;
        PlanOptions o = d.O;
        HardwareInfo hw = d.Hw;
        d.DmlNote = DmlAttentionUnavailable(c, hw, o);
        if (d.DmlNote is null && d.Count == 0)
        {
            d.DmlNote = "no GPU layers";
        }
        if (d.DmlNote is not null)
        {
            return;
        }
        ExpertChoice experts = d.Experts;
        DecodeEstimate? cacheBase = null;
        foreach (int rows in DmlRowLadder)
        {
            ulong reserve = DmlAttentionReserve(c, hw, rows, o.ContextSize);
            if (d.Used + reserve > d.Available)
            {
                continue;
            }
            ExpertChoice with;
            try
            {
                with = Experts(d.Inv, o, d.Count, d.Available, d.Used + reserve, d.JoinedHeadBytes);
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
                double ram = PlanHostTier(d.Inv, hw, o, d.Count, d.HeadOnGpu, experts.Mode,
                    experts.VramBytes).RamExpertBytes;
                cacheBase ??= Estimate(d.Inv, hw.Cost, d.Count, d.HeadOnGpu, experts.Mode, experts.Slots,
                    o.Debug.DecodeMissPolicy, null, ram, o.DecodeKeys, uploads: DecodeUploadsOf(hw, o));
                DecodeEstimate smaller = Estimate(d.Inv, hw.Cost, d.Count, d.HeadOnGpu, with.Mode, with.Slots,
                    o.Debug.DecodeMissPolicy, null, ram, o.DecodeKeys, uploads: DecodeUploadsOf(hw, o));
                if (with.Slots < MinSlots(c) ||
                    smaller.TokensPerSecond < (1 - DmlCacheTolerance) * cacheBase.Value.TokensPerSecond)
                {
                    continue;
                }
            }
            d.DmlRows = rows;
            d.DmlBytes = reserve;
            d.Used += reserve;
            d.Experts = with;
            break;
        }
        if (d.DmlRows == 0)
        {
            d.DmlNote = $"not enough spare VRAM (needs {DmlAttentionReserve(c, hw, DmlRowLadder[^1], o.ContextSize) >> 20} MiB " +
                        "at the smallest row cap; weights come first)";
        }
    }

    /// <summary>The host tier of the experts not resident in VRAM (RAM arena or page cache, then the SSD) and the
    /// decode estimate per token. A slot cache keeps the host side to its misses (see <see cref="PlanHostTier"/>);
    /// a cache the solver chose is only used when it beats computing the experts on the CPU, and the CPU experts keep
    /// the VRAM slots for prefill (Upload policy).</summary>
    private static void ChooseExpertMode(PlanDraft d)
    {
        ModelInventory inv = d.Inv;
        HardwareInfo hw = d.Hw;
        PlanOptions o = d.O;
        int count = d.Count;
        bool headOnGpu = d.HeadOnGpu;
        ExpertChoice experts = d.Experts;
        d.Mode = experts.Mode;
        d.Slots = experts.Slots;
        d.SlotBytes = experts.SlotBytes;
        d.ExpertVram = experts.VramBytes;
        d.PrefillSlots = 0;

        d.Tier = PlanHostTier(inv, d.HostHw(d.Used + d.ExpertVram), o, count, headOnGpu, d.Mode,
            d.Mode == ExpertMode.Cache ? d.ExpertVram : 0);
        CostModel cost = hw.Cost;
        d.Est = Estimate(inv, cost, count, headOnGpu, d.Mode, d.Slots, o.Debug.DecodeMissPolicy, null,
            d.Tier.RamExpertBytes, o.DecodeKeys, uploads: DecodeUploadsOf(hw, o));
        if (PlansAsUma(hw) && d.Mode == ExpertMode.Resident && o.Debug.ExpertMode is null)
        {
            // UMA: resident experts and CPU experts read the same RAM, through the GPU or the CPU cores; the cost
            // model's bandwidths decide, and CPU experts leave their bytes to the page cache or the arena.
            HostTier cpuHost = PlanHostTier(inv, d.HostHw(d.Used), o, count, headOnGpu, ExpertMode.Cpu);
            DecodeEstimate cpuExperts = Estimate(inv, cost, count, headOnGpu, ExpertMode.Cpu, 0, o.Debug.DecodeMissPolicy,
                null, cpuHost.RamExpertBytes, o.DecodeKeys);
            if (cpuExperts.Seconds < d.Est.Seconds)
            {
                d.Tier = cpuHost;
                d.Mode = ExpertMode.Cpu;
                d.Slots = 0;
                d.ExpertVram = 0;
                d.Est = cpuExperts;
            }
        }
        else if (d.Mode == ExpertMode.Cache && o.Debug.ExpertMode is null)
        {
            HostTier cpuHost = PlanHostTier(inv, d.HostHw(d.Used), o, count, headOnGpu, ExpertMode.Cpu);
            DecodeEstimate cpuExperts = Estimate(inv, cost, count, headOnGpu, ExpertMode.Cpu, 0, o.Debug.DecodeMissPolicy,
                null, cpuHost.RamExpertBytes, o.DecodeKeys);
            if (cpuExperts.Seconds < d.Est.Seconds)
            {
                d.Tier = cpuHost;
                // Decode computes every expert on the CPU. Prefill keeps the slots (Upload policy): uploading a
                // batch's experts and running the grouped GEMM beats the CPU by 4x even when every expert misses.
                d.Mode = ExpertMode.Cpu;
                d.PrefillSlots = o.Debug.PrefillMissPolicy == ExpertMissPolicy.Upload ? d.Slots : 0;
                d.Slots = 0;
                d.ExpertVram = (ulong)d.PrefillSlots * d.SlotBytes;
                d.Est = cpuExperts;
            }
        }
        else if (d.Mode == ExpertMode.Cpu && o.Debug.ExpertMode is ExpertMode.Cpu && count > 0 &&
                 o.Debug.PrefillMissPolicy == ExpertMissPolicy.Upload && experts.FitSlots >= MinSlots(d.C))
        {
            // experts=cpu: decode computes the experts on the CPU as asked, and prefill gets the VRAM that is
            // left as slots like the automatic Cpu choice above (prefill-miss=cpu keeps prefill on the CPU too).
            d.PrefillSlots = experts.FitSlots;
            d.ExpertVram = (ulong)d.PrefillSlots * d.SlotBytes;
        }
        LendKvToCache(d);
    }

    /// <summary>Every decision above is made with the KV of the full context. A slot cache then also takes the VRAM
    /// that KV needs only once the sessions fill it: the runtime grows the KV on demand and takes that VRAM back from
    /// the cache's pages (<see cref="Model.KvCache.Reserve"/>), so a short chat decodes with the larger cache. Other
    /// modes keep the full KV in the plan (it is still allocated as it fills, the VRAM stays free until then).</summary>
    private static void LendKvToCache(PlanDraft d)
    {
        d.SlotsFull = d.Slots;
        ulong full = d.Kv(d.Count), start = d.KvStart(d.Count);
        if (d.Mode != ExpertMode.Cache || d.Count == 0 || full <= start || d.SlotBytes == 0)
        {
            return;
        }
        long max = (long)d.Count * d.C.ExpertCount;
        if (d.O.Debug.MaxExpertSlots > 0)
        {
            max = Math.Min(max, d.O.Debug.MaxExpertSlots);
        }
        ulong maxCache = (ulong)ExpertPages.MaxPages * ((new GpuMoeOptions().MaxPageBytes / d.SlotBytes) * d.SlotBytes);
        max = Math.Min(max, (long)(maxCache / d.SlotBytes));
        int slots = (int)Math.Min(max, d.Slots + (long)((full - start) / d.SlotBytes));
        if (slots <= d.Slots)
        {
            return;
        }
        d.KvLent = full - start;
        d.Slots = slots;
        d.ExpertVram = (ulong)slots * d.SlotBytes;
    }

    /// <summary>The plan of the draft, with the CPU-only estimate next to it and the host RAM it reads.</summary>
    /// <summary>Slots the cache keeps when every session's KV holds <paramref name="positions"/>, if it could give back
    /// single slots: what the KV's growth past <paramref name="spare"/> leaves.</summary>
    private static int SlotsKept(PlanDraft d, int count, int positions, ulong spare)
    {
        ulong grown = d.Inv.SessionBytes(count, positions, d.O.Sessions) - d.KvStart(count);
        ulong need = grown > spare ? grown - spare : 0;
        return (int)Math.Max(0, d.Slots - (long)((need + d.SlotBytes - 1) / d.SlotBytes));
    }

    /// <summary>Slots per page of a cache of <paramref name="slots"/> that lends VRAM to the KV: the governor gives
    /// back whole pages, so the pages are sized for <paramref name="kept"/> slots, what the cache keeps with the
    /// context full, to be whole pages (to within a few slots), and a full context costs the cache the slots the
    /// planner counts, not up to a page (1 GiB) more. The largest such pages up to <paramref name="maxPerPage"/>:
    /// a Qwen4-35B-A3B cache in 16 pages of 640 MiB prefilled 3x and decoded 15% slower than in 1 GiB pages.</summary>
    internal static int LendingPageSlots(int slots, int maxPerPage, int kept)
    {
        int smallest = Math.Max(1, (slots + ExpertPages.MaxPages - 1) / ExpertPages.MaxPages);
        for (int pages = 1; pages <= ExpertPages.MaxPages && kept > 0; pages++)
        {
            int size = kept / pages;
            if (size >= smallest && size <= maxPerPage)
            {
                return size;
            }
        }
        return Math.Max(smallest, maxPerPage);
    }

    /// <summary>The note of a UMA plan with <paramref name="gpuBytes"/> on the GPU: they come out of the free RAM, or
    /// the pool was too small to trust and the DXGI bound planned them.</summary>
    private static string? UmaNote(HardwareInfo hw, ulong gpuBytes) =>
        UmaPoolTooSmall(hw)
            ? $"UMA adapter: {hw.RamAvailable >> 20} MiB of RAM free leave less than {MinUmaPoolBytes >> 20} MiB for the " +
              $"GPU after the {UmaReserveBytes(hw) >> 20} MiB the system keeps; planned with the driver's video memory " +
              "budget instead, which may page"
            : PlansAsUma(hw)
                ? $"UMA adapter: the GPU's {gpuBytes >> 20} MiB are system RAM, counted against the {hw.RamAvailable >> 20} " +
                  "MiB free next to the host-read weights, the page cache and the prefix cache"
                : null;

    /// <summary>The draft's plan, with the RAM split of <see cref="PlanOptions.KvFirst"/> where it applies. An automatic
    /// budget of 0 says what then keeps a conversation that a request replaces.</summary>
    private static PlacementPlan BuildPlan(PlanDraft d)
    {
        PlacementPlan p = BuildSplitPlan(d);
        return p.KvFirst && d.O.PrefixCacheBytes is null && p.PrefixCacheBytes == 0
            ? p with { KvFirstNote = $"{p.KvFirstNote}. {KvFirstWithoutRam}" } : p;
    }

    private static PlacementPlan BuildSplitPlan(PlanDraft d)
    {
        PlacementPlan off = BuildPlan(d, null, 0);
        PlanOptions o = d.O;
        if (off.ExpertSource == ExpertSource.Mmap && off.HostExpertBytes > 0 && off.PrefixCacheBytes > 0)
        {
            HostTier less = HostTierOf(d).Less(off.PrefixCacheBytes);
            ulong budget = off.PrefixCacheBytes;
            off = off with { BudgetEstimates = new BudgetEstimates(() => BuildPlan(d, less, budget)) };
        }
        if (!o.KvFirst)
        {
            return off;
        }
        string? without = off.HostExpertBytes == 0 ? "the model has no experts in RAM"
            : o.PrefixCacheBytes == 0 ? "the prefix cache is off"
            : o.PrefixCacheBytes is not null ? "--prefix-cache sets the conversations' RAM"
            : o.Debug.ExpertArena > 0 ? "expert-arena sets the experts' RAM" : null;
        if (without is not null)
        {
            return off with { KvFirst = true, KvFirstNote = $"the RAM split does not apply: {without}" };
        }
        ulong shared = SharedRam(d.Count > 0 ? d.HostHw(off.TotalBytes) : d.Hw, HostFixedBytes(d, d.Count, d.HeadOnGpu));
        PlacementPlan With(HostTier host, ulong bytes) => BuildPlan(d, host, bytes);
        if (o.PrefixCacheAtLoad is { } atLoad)
        {
            return KvFirstKeep(d.C, HostTierOf(d), shared, atLoad, off, With) with { KvFirst = true };
        }
        ulong longest = Math.Max(d.Inv.SnapshotBytes(o.ContextSize, d.Drafts),
            PrefixCachePageCacheEntries * off.PrefixEntryBytes);
        return KvFirstSplit(d.C, HostTierOf(d), shared, longest, off, With) with { KvFirst = true };
    }

    /// <summary>The host tier of the side the draft decodes on, before any RAM split.</summary>
    private static HostTier HostTierOf(PlanDraft d) =>
        d.Count > 0 ? d.Tier : PlanHostTier(d.Inv, d.Hw, d.O, 0, false, ExpertMode.Cpu);

    /// <summary>The host's memory besides the experts: the dense weights the CPU reads, the CPU layers' KV, the vision
    /// encoder and the LoRA pairs.</summary>
    private static ulong HostFixedBytes(PlanDraft d, int count, bool headOnGpu)
    {
        ModelInventory inv = d.Inv;
        ulong bytes = inv.EmbeddingBytes + (headOnGpu ? 0 : inv.HeadTensorBytes) + inv.VisionBytes + inv.LoraBytes;
        for (int i = count; i < d.Layers; i++)
        {
            bytes += inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i] +
                     inv.SessionBytes(i, d.O.ContextSize) * (ulong)Math.Max(1, d.O.Sessions);
        }
        return bytes;
    }

    /// <summary>The draft's plan; with <paramref name="split"/>, on that host tier beside a budget of
    /// <paramref name="splitBytes"/> for parked conversations.</summary>
    private static PlacementPlan BuildPlan(PlanDraft d, HostTier? split, ulong splitBytes)
    {
        ModelInventory inv = d.Inv;
        ModelConfig c = d.C;
        HardwareInfo hw = d.Hw;
        PlanOptions o = d.O;
        CostModel cost = hw.Cost;
        int count = d.Count, layers = d.Layers, slots = d.Slots;
        bool headOnGpu = d.HeadOnGpu;
        ExpertMode mode = d.Mode;
        HostTier tier = count > 0 && split is { } gpuSplit ? gpuSplit : d.Tier;
        DecodeEstimate est = d.Est;
        // super-batch=auto: what the expert cache gave up, when its slots upload a prefill's experts.
        ulong autoSuperBatch = count == layers && (mode == ExpertMode.Cache || d.PrefillSlots > 0)
            ? d.Experts.SuperBatchBytes
            : 0;
        int superBatch = count < layers ? 0
            : o.Debug.SuperBatchTokens is int forced ? SuperBatchRound(forced, d.MaxBatch)
            : autoSuperBatch > 0 ? SuperBatchRound(DebugOptions.AutoSuperBatchTokens, d.MaxBatch)
            : 0;

        // CPU only: every expert on the host, with the RAM the same source would have.
        HostTier cpuTier = count == 0 && split is { } cpuSplit ? cpuSplit : PlanHostTier(inv, hw, o, 0, false, ExpertMode.Cpu);
        if (count > 0 && split is not null)
        {
            // The CPU alone would have the same conversations beside it: both sides on one basis.
            cpuTier = cpuTier.Beside(c, splitBytes, SharedRam(hw, HostFixedBytes(d, 0, false)));
        }
        DecodeEstimate cpuOnly = Estimate(inv, cost, 0, false, ExpertMode.Cpu, 0, o.Debug.DecodeMissPolicy, null,
            cpuTier.RamExpertBytes, o.DecodeKeys);
        // The KV the plan reserves: of the start when it lends the rest to the expert cache, else of the full context.
        bool lends = d.KvLent > 0;
        ulong kvReserved = lends ? d.KvStart(count) : d.Kv(count);
        ulong total = d.Weights + d.ExpertVram + kvReserved + d.ScratchOf(count) + autoSuperBatch +
                      (count > 0 ? inv.LoraVramBytes : 0) +
                      d.DmlBytes + d.StreamOf(d.Count) + d.MtpBytes + d.VisionBytes;
        // What the KV grows into before it takes cache pages: the VRAM the plan leaves, less the reserve the cache
        // keeps free (ExpertReserveBytes).
        ulong reserve = Math.Min(ExpertReserveBytes, d.Available / 8);
        ulong spare = d.Available > total + reserve ? d.Available - total - reserve : 0;
        int perPage = d.SlotBytes == 0 ? 1 : (int)Math.Max(1, new GpuMoeOptions().MaxPageBytes / d.SlotBytes);
        if (lends)
        {
            perPage = LendingPageSlots(slots, perPage, SlotsKept(d, count, o.ContextSize, spare));
        }
        // The live slots with every session's KV grown to hold `keys` positions: the growth beyond the start takes the
        // plan's spare VRAM, then whole cache pages from the end (the last, partial one first), as the runtime does;
        // below the minimum the cache is off.
        int SlotsAt(int keys)
        {
            if (!lends)
            {
                return slots;
            }
            int step = Model.KvCache.InitialPositions;
            int pos = Math.Min(o.ContextSize, (Math.Max(keys, d.StartContext) + step - 1) / step * step);
            ulong grown = inv.SessionBytes(count, pos, o.Sessions) - d.KvStart(count);
            if (grown <= spare)
            {
                return slots;
            }
            ulong need = grown - spare, freed = 0;
            int live = slots;
            int drop = slots % perPage == 0 ? perPage : slots % perPage;
            while (freed < need && live > 0)
            {
                int n = Math.Min(drop, live);
                live -= n;
                freed += (ulong)n * d.SlotBytes;
                drop = perPage;
            }
            return live < MinSlots(c) ? 0 : live;
        }
        DecodeEstimate EstimateAt(int keys, double? hit)
        {
            int s = SlotsAt(keys);
            return Estimate(inv, cost, count, headOnGpu, mode == ExpertMode.Cache && s == 0 ? ExpertMode.Cpu : mode, s,
                o.Debug.DecodeMissPolicy, null, tier.RamExpertBytes, keys, hit, DecodeUploadsOf(hw, o));
        }
        if (lends || (count > 0 && split is not null))
        {
            est = EstimateAt(o.DecodeKeys, null);
        }
        int slotsFull = SlotsAt(o.ContextSize);

        // The prefix cache's share of the RAM the plan leaves: host items are the dense weights the CPU reads, the
        // CPU layers' KV, the expert arena, the vision encoder and the LoRA pairs; experts read through the mmap live in
        // the page cache, which a parked conversation may displace (PrefixCacheAuto).
        HostTier hostTier = count > 0 ? tier : cpuTier;
        ulong hostItems = HostFixedBytes(d, count, headOnGpu) +
                          (hostTier.Source == ExpertSource.Arena ? (ulong)hostTier.ArenaSlots * hostTier.SlotBytes : 0);
        ulong entryBytes = inv.SnapshotBytes(Math.Min(PlacementPlan.PrefixCacheExampleTokens, o.ContextSize),
            d.Drafts);
        // The page cache the mmap's experts would fill: at most the RAM it has (RamExpertBytes), 0 for a dense model.
        ulong pageCache = hostTier.Source == ExpertSource.Mmap
            ? (ulong)Math.Min((double)hostTier.HostExpertBytes, hostTier.RamExpertBytes) : 0;
        (ulong prefixBytes, string prefixNote) = split is not null ? (splitBytes, "auto, KV first")
            : PrefixCache(count > 0 ? d.HostHw(total) : hw, o, hostItems, pageCache, entryBytes);
        static double HostShare(HostTier t) => t.HostExpertBytes == 0 ? 1 : Math.Min(1, t.RamExpertBytes / t.HostExpertBytes);

        // The chosen side's estimate with an empty and a full cache, for the plan's report.
        double At(int keys) => AtHit(keys, null);
        double AtHit(int keys, double? hit) => count > 0
            ? EstimateAt(keys, hit).TokensPerSecond
            : Estimate(inv, cost, 0, false, ExpertMode.Cpu, 0, o.Debug.DecodeMissPolicy, null, cpuTier.RamExpertBytes,
                keys).TokensPerSecond;

        ulong ramBytes = inv.EmbeddingBytes + (headOnGpu ? 0 : inv.HeadTensorBytes);
        for (int i = 0; i < layers; i++)
        {
            ulong allExperts = (ulong)c.ExpertCount * inv.ExpertBytes[i];
            ramBytes += i < count
                ? (mode == ExpertMode.Resident ? 0 : allExperts)
                : inv.AttentionBytes[i] + inv.FfnBytes[i] + inv.MoeSharedBytes[i] + allExperts;
        }

        var plan = new PlacementPlan
        {
            PrefixCacheBytes = prefixBytes,
            PrefixCacheNote = prefixNote,
            KvFirstExpertShare = split is null ? 0 : HostShare(HostTierOf(d)) - HostShare(hostTier),
            PrefixEntryBytes = entryBytes,
            GpuLayers = count,
            LayerCount = layers,
            HeadOnGpu = headOnGpu,
            MovableHeadBytes = count > 0 && !headOnGpu && inv.HeadGpuSupported
                ? d.WeightsOf(count, withHead: true) - d.Weights
                : 0,
            IsMoe = c.IsMoe,
            ExpertMode = mode,
            ExpertSlots = slots,
            PrefillExpertSlots = d.PrefillSlots,
            ExpertSlotBytes = d.SlotBytes,
            WeightBytes = d.Weights,
            ExpertVramBytes = d.ExpertVram,
            KvBytes = kvReserved,
            KvStartBytes = count > 0 ? d.KvStart(count) : 0,
            KvFullBytes = d.Kv(count),
            KvStartContext = d.StartContext,
            Window = c.SlidingLayers is null ? 0 : c.SlidingWindow,
            WindowReserve = inv.WindowReserve,
            ExpertSlotsFull = slotsFull,
            ExpertPageSlots = lends ? perPage : 0,
            KvSpareBytes = lends ? spare : 0,
            EstimatedFullHitRate = count > 0 && mode == ExpertMode.Cache ? EstimateAt(o.ContextSize, null).HitRate : est.HitRate,
            ScratchBytes = d.ScratchOf(count) + autoSuperBatch,
            SuperBatchTokens = superBatch,
            ExpertCopyQueue = count > 0 && CopyQueueOf(hw, o),
            AvailableBytes = d.Available,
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
            Speculation = Speculate(d.NoMtp ? null : o.Speculation, count > 0 ? est.TokensPerSecond : cpuOnly.TokensPerSecond,
                draftOnGpu: d.MtpBytes > 0),
            Estimator = new DecodeEstimator(AtHit),
            CostModel = cost,
            ExpertSource = count > 0 ? tier.Source : cpuTier.Source,
            ArenaSlots = count > 0 ? tier.ArenaSlots : cpuTier.ArenaSlots,
            ArenaSlotBytes = count > 0 ? tier.SlotBytes : cpuTier.SlotBytes,
            HostExpertBytes = count > 0 ? tier.HostExpertBytes : cpuTier.HostExpertBytes,
            EstimatedRamHitRate = count > 0 ? est.RamHitRate : cpuOnly.RamHitRate,
            SsdReadPerToken = count > 0 ? est.SsdRead : cpuOnly.SsdRead,
            Notes = new[] { count > 0 ? tier.Note : cpuTier.Note, d.StreamNote, RamLimitNote(inv, hw, count, headOnGpu),
                    count > 0 ? UmaNote(hw, total) : null }
                .OfType<string>().ToArray(),
            DmlAttentionRows = d.DmlRows,
            DmlAttentionBytes = d.DmlBytes,
            DmlAttentionMinKeys = DmlAttentionMinKeys(hw, o),
            DmlAttentionNote = d.DmlRows > 0 ? null : d.DmlNote,
            StreamBytes = d.StreamOf(d.Count),
            StreamHostBytes = d.StreamHost,
            StreamCost = d.StreamCost,
            StreamReason = d.StreamCost is null ? null : d.StreamReason,
            MaxBatch = d.MaxBatch,
            ContextSize = o.ContextSize,
            ContextNote = o.ContextNote,
            AgentTarget = o.AgentTarget,
            AgentsGoal = o.AgentsGoal,
            AgentFit = o.AgentFit,
            AgentCost = o.AgentCost,
            MtpBytes = d.MtpBytes,
            MtpKvBytes = d.MtpBytes > 0 ? inv.MtpKvBytes(o.ContextSize, o.Sessions) : 0,
            NoMtp = d.NoMtp,
            MtpNote = d.MtpNote,
            VisionVramBytes = d.VisionBytes,
            VisionNote = d.VisionNote,
            LoraVramBytes = count > 0 ? inv.LoraVramBytes : 0,
            LoraBytes = inv.LoraBytes,
        };
        return plan with { Prefill = PrefillOf(inv, plan, o, PrefillConstants.Fitted) };
    }
}
