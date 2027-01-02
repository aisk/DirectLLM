using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using System.Runtime.ExceptionServices;
using DirectLLM.Model;
using DirectLLM.Runtime.Memory;
using DirectLLM.Storage;

namespace DirectLLM.Runtime;

/// <summary>Plans the placement and assembles a <see cref="Transformer"/> from it: a GPU prefix of layers and a CPU
/// suffix (static placement, device-owned KV), or every block on the CPU. Weights for GPU layers are uploaded once
/// into VRAM arenas; MoE layers on the GPU keep their routed experts resident, in a slot cache, or on the CPU, as
/// planned; the host copy of the experts is the mmap or the host expert arena (<see cref="ExpertStore"/>).
///
/// Planning has one path (<c>Plan</c>), used by loading and by <see cref="Engine.Plan"/>
/// (<c>dllm plan</c>), so the printed plan is the one loading builds.</summary>
internal static partial class ModelBuilder
{
    /// <summary>Builds attempted after the first one ran out of video memory (<see cref="BackOff"/>).</summary>
    public const int MaxLoadRetries = 8;

    /// <summary>Plans and builds with GPU layers. Returns null when the plan puts nothing on the GPU or (with
    /// <paramref name="onlyIfFaster"/>, the <see cref="ComputeDevice.Auto"/> rule <see cref="PlacementPlan.AutoUsesGpu"/>)
    /// when the cost model says the CPU is faster; the device is released then.
    ///
    /// An allocation that fails for lack of video memory while building (another program took memory after the
    /// probe, or the free figure was stale) is a size hint, not a fatal error: everything is released, and the build
    /// is planned again with one step less (<see cref="BackOff"/>: an expert-cache page, then DirectML attention, then
    /// GPU layers), up to <see cref="MaxLoadRetries"/> times. Such a retry always asks for less than the build that
    /// failed (<see cref="PlanBelow"/>). Weights that Windows put in system memory are planned once more with a smaller share of
    /// the budget (<see cref="CheckPlacedInVram"/>).</summary>
    internal static Transformer? CreateGpu(GgufFile file, ModelConfig config, Options options, out PlacementPlan placement,
        bool onlyIfFaster = false)
    {
        Action<string> log = options.Log ?? (_ => { });
        Options current = options;
        for (int retry = 0; ; retry++)
        {
            try
            {
                return CreateGpuOnce(file, config, current, out placement, onlyIfFaster);
            }
            catch (BuildOutOfMemoryException e)
            {
                // The context the first plan chose stays: a smaller build gives up memory, not context.
                current = e.Options.WithPlan(e.Plan);
                // The smaller share is a bound of its own and is not checked again: it may hold as much as the plan that
                // was demoted when more memory is free by now.
                (Options Options, string What)? next = e.InnerException is OutOfVideoMemoryException { Demoted: true }
                    ? SmallerBudgetShare(current)
                    : retry < MaxLoadRetries ? BackOff(e.Plan, current with { BelowVram = e.Plan.TotalBytes }, config) : null;
                if (next is null)
                {
                    ExceptionDispatchInfo.Throw(e.InnerException!);
                }
                log($"warning: out of video memory while loading ({e.InnerException!.Message}); planning again with " +
                    next.Value.What);
                current = next.Value.Options;
            }
        }
    }

    /// <summary>The next smaller build after <paramref name="plan"/> ran out of video memory, and what it gives up;
    /// null when nothing is left to give up. Order (cheapest loss first): one expert-cache page (experts on the CPU
    /// below <see cref="PlacementSolver.MinSlots"/>; resident experts become a cache a page smaller; the prefill-only
    /// slots of experts on the CPU shrink alike), then the GPU MTP draft head, then DirectML attention, then an eighth of
    /// the GPU layers (at least one; an output head that was on the CPU stays there), then the output head beside the
    /// last layer.</summary>
    internal static (Options Options, string What)? BackOff(PlacementPlan plan, Options options, ModelConfig config)
    {
        DebugOptions po = options.Debug;
        bool prefillOnly = plan.ExpertMode == ExpertMode.Cpu && plan.PrefillExpertSlots > 0;
        if (plan.GpuLayers > 0 && plan.ExpertSlotBytes > 0 &&
            (prefillOnly || plan.ExpertMode is ExpertMode.Cache or ExpertMode.Resident))
        {
            int perPage = (int)Math.Max(1, new GpuMoeOptions().MaxPageBytes / plan.ExpertSlotBytes);
            int slots = prefillOnly ? plan.PrefillExpertSlots
                : plan.ExpertMode == ExpertMode.Cache ? plan.ExpertSlots
                : plan.GpuLayers * config.ExpertCount;
            int fewer = slots - perPage;
            return fewer >= PlacementSolver.MinSlots(config)
                ? (options with { Debug = po with { ExpertMode = prefillOnly ? ExpertMode.Cpu : null, MaxExpertSlots = fewer } },
                    $"{fewer} expert slots")
                // Without the prefill policy the plan would fill the VRAM just given up with prefill-only slots.
                : (options with { Debug = po with { ExpertMode = ExpertMode.Cpu, MaxExpertSlots = 0,
                        PrefillMissPolicy = ExpertMissPolicy.Cpu } },
                    "the experts on the CPU");
        }
        if (plan.MtpOnGpu)
        {
            return (options with { GpuMtp = false }, "the MTP draft head off the GPU");
        }
        if (plan.DmlAttention)
        {
            Selection.KernelForce own = new(Selection.AttnPrefillSelector.SelectorId, Selection.AttnPrefillSelector.Own);
            return (options with { Debug = po with { Kernels = [.. po.Kernels, own] } }, "DirectML attention off");
        }
        if (plan.GpuLayers > 1)
        {
            int layers = Math.Min(plan.GpuLayers - 1, plan.GpuLayers * 7 / 8);
            // Fewer layers may leave room for a head that was on the CPU, which would take back what they gave up.
            return (options with { Debug = po with { GpuLayers = layers, HeadOnGpu = plan.HeadOnGpu ? po.HeadOnGpu : false } },
                $"{layers} GPU layers");
        }
        if (plan.GpuLayers == 1 && plan.HeadOnGpu)
        {
            return (options with { Debug = po with { GpuLayers = 1, HeadOnGpu = false } }, "the output head on the CPU");
        }
        return null;
    }

    /// <summary>The first plan that takes less video memory than <see cref="Options.BelowVram"/> (0: any): what a step of
    /// <see cref="BackOff"/> gave up may let the planner add something else (the prefill stream of the layers now on the
    /// CPU, the vision encoder, a larger batch), so further steps are taken without building until the plan is
    /// smaller. <paramref name="options"/> becomes what the plan was made with. Throws when nothing is left to give up:
    /// a build that asks for as much as the failed one would fail too.</summary>
    internal static T PlanBelow<T>(Func<Options, T> plan, Func<T, PlacementPlan> planOf, ref Options options, ModelConfig config)
    {
        while (true)
        {
            T report = plan(options);
            PlacementPlan p = planOf(report);
            if (options.BelowVram == 0 || p.GpuLayers == 0 || p.TotalBytes < options.BelowVram)
            {
                return report;
            }
            options = BackOff(p, options, config)?.Options ?? throw new OutOfVideoMemoryException(
                $"no plan takes less than the {options.BelowVram >> 20} MiB of video memory that failed");
        }
    }

    /// <summary>A build that ran out of video memory after planning <see cref="Plan"/> with <see cref="Options"/>
    /// (everything is released).</summary>
    private sealed class BuildOutOfMemoryException(PlacementPlan plan, Options options, OutOfVideoMemoryException inner)
        : Exception(inner.Message, inner)
    {
        public PlacementPlan Plan { get; } = plan;
        public Options Options { get; } = options;
    }

    /// <summary>Tests: the next builds (this many, in this async flow) fail with
    /// <see cref="OutOfVideoMemoryException"/> after planning, as if an allocation had failed.</summary>
    internal static readonly AsyncLocal<int> FailBuildsForTest = new();

    /// <summary>One GPU build: plan on the device, then the backends, the MoE state, the blocks, the wait for the
    /// uploads and the memory governor (<see cref="GpuBuild"/> holds what each step made). Everything made is released
    /// when a step fails; running out of video memory after planning becomes <see cref="BuildOutOfMemoryException"/>
    /// for <see cref="CreateGpu"/> to back off.</summary>
    private static Transformer? CreateGpuOnce(GgufFile file, ModelConfig config, Options options,
        out PlacementPlan placement, bool onlyIfFaster)
    {
        Action<string> log = options.Log ?? (_ => { });
        options = options with { Threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads };
        CancellationToken ct = options.Cancellation;
        ct.ThrowIfCancellationRequested();
        var build = new GpuBuild(file, config, new GpuDevice(options.DeviceOptions(config)), log);
        build.Device.UploadCancellation = ct; // every weight upload checks it, chunk by chunk
        PlacementPlan? planned = null;
        Options plannedWith = options;
        try
        {
            PlanReport report = PlanBelow(build.Plan, r => r.Plan, ref options, config);
            plannedWith = options;
            log($"GPU: {(options.BelowVram > 0 ? "retrying with " : "")}{report.Plan}");
            log($"GPU: {report.Hardware.DescribeVram()}");
            ct.ThrowIfCancellationRequested();
            placement = report.Plan;
            options = options.WithPlan(report.Options) with { MaxBatch = placement.MaxBatch };
            if (!GpuWanted(placement, onlyIfFaster, log))
            {
                build.Dispose();
                return null;
            }
            // Checked before any upload, so an unsupported layer or head fails fast instead of after loading.
            ModelManifest manifest = report.Inventory.Manifest!;
            manifest.CheckGpu(file, placement.GpuLayers, placement.HeadOnGpu);
            planned = placement;
            if (FailBuildsForTest.Value > 0)
            {
                FailBuildsForTest.Value--;
                throw new OutOfVideoMemoryException("allocation failure injected by a test");
            }
            build.CreateBackends(options, placement, report.Hardware.Kernels, report.Hardware.RamAvailable);
            build.CreateMoeState(placement, options.Debug);
            ArenaExpectation arena = build.ExpectArena(manifest, placement);
            GpuLayers layers = build.CreateBlocks(options, placement);
            ct.ThrowIfCancellationRequested();
            build.WaitForUploads(options, report, arena);
            Transformer model = build.Assemble(layers, options.MaxBatch, report.Hardware);
            model.SuperBatchTokens = PlacementSolver.SuperBatchRound(placement.SuperBatchTokens, options.MaxBatch);
            model.RouteAhead = options.Debug.RouteAhead;
            model.KvPlanned = build.PlannedKv(report, options.Sessions);
            if (model.SuperBatchTokens > 0)
            {
                log($"GPU: long prompts run layer by layer in super-batches of {model.SuperBatchTokens} tokens");
            }
            return model;
        }
        catch (Exception e)
        {
            build.Dispose();
            if (e is OutOfVideoMemoryException oom && planned is not null && !build.Device.IsLost)
            {
                throw new BuildOutOfMemoryException(planned, plannedWith, oom);
            }
            throw;
        }
    }

    /// <summary>Whether a GPU plan is built: it has GPU layers and (with <paramref name="onlyIfFaster"/>) Auto takes it
    /// (<see cref="PlacementPlan.AutoUsesGpu"/>: the cost model says it beats the CPU, or a dense model's cost model is
    /// uncalibrated).</summary>
    private static bool GpuWanted(PlacementPlan placement, bool onlyIfFaster, Action<string> log)
    {
        if (placement.GpuLayers == 0)
        {
            return false;
        }
        if (onlyIfFaster && !placement.AutoUsesGpu)
        {
            log($"GPU: estimated {placement.SpeedText} vs {placement.Shown.EstimatedCpuTokensPerSecond:F1} on the CPU{placement.ChoiceReason} " +
                $"({(placement.CostModel.Calibrated ? "calibrated" : "uncalibrated")} cost model); using the CPU");
            return false;
        }
        return true;
    }

    /// <summary>The weight-arena requests a GPU build makes, in the planner's order, and the bytes the arena's
    /// packed layout reserves for them.</summary>
    private readonly record struct ArenaExpectation(ulong[] Requests, ulong Packed);

    /// <summary>The blocks of a GPU build: every layer's attention and FFN, the output head and the MTP draft head.</summary>
    private sealed record GpuLayers(IAttentionBlock[] Attention, IBlockExecutor[] Ffn, IOutputHead Head, IMtpHead? Mtp,
        BlockBuild Blocks);

    /// <summary>Whether direct weight buffers are filled by unbuffered reads of the file rather than from the memory
    /// map: only when the free RAM (<paramref name="ramAvailable"/>, 0 unknown) is under twice the file
    /// (<paramref name="fileBytes"/>). Unbuffered reads keep the page cache from holding a second copy of the
    /// weights next to the GPU's, which matters when RAM is tight; but every load then reads at disk speed,
    /// where with RAM to spare a second load copies from the page cache at memory speed.</summary>
    internal static bool ReadsUnbuffered(ulong ramAvailable, long fileBytes) =>
        UnbufferedWeightsForTest.Value ?? (ramAvailable > 0 && fileBytes > 0 && ramAvailable < 2 * (ulong)fileBytes);

    /// <summary>Tests: overrides <see cref="ReadsUnbuffered"/> in this async flow (null: the RAM decides).</summary>
    internal static readonly AsyncLocal<bool?> UnbufferedWeightsForTest = new();

    /// <summary>What one GPU build made so far, step by step; <see cref="Dispose"/> releases it after a failed step
    /// (blocks, then the governor, the MoE state, the backends, the device last).</summary>
    private sealed class GpuBuild(GgufFile file, ModelConfig config, GpuDevice device, Action<string> log) : IDisposable
    {
        private readonly IModelArchitecture _arch = ModelArchitectures.Of(config);
        private readonly List<IDisposable> _blocks = new();
        private IDisposable? _hog;
        private GpuBackend? _gpu;
        private CpuBackend? _cpu;
        private GpuMoeShared? _moe;
        private GpuLayerStream? _stream;
        private Func<DmlAttention>? _createDml;
        private ExpertStore? _store;
        private MemoryGovernor? _governor;
        private GpuExpertCacheMemory? _cacheMemory;

        // (selector, reason): records that the selector's choice failed in this load (CreateBackends sets it).
        private Action<string, string>? _rejectKernel;

        // decode-readback=direct was asked for by key.
        private bool _directForced;

        public GpuDevice Device => device;

        private GpuBackend Gpu => _gpu ?? throw new InvalidOperationException("the GPU backend is not built yet");

        private CpuBackend Cpu => _cpu ?? throw new InvalidOperationException("the CPU backend is not built yet");

        /// <summary>Holds the VRAM hog (a simulated smaller card; once, <see cref="PlanBelow"/> may plan again), then plans
        /// on the device.</summary>
        public PlanReport Plan(Options options)
        {
            if (options.Debug.VramHog > 0)
            {
                _hog ??= device.HoldVideoMemory((ulong)options.Debug.VramHog);
            }
            PlanReport report = ModelBuilder.Plan(file, options, device);
            if (report.Hardware.Kernels.Unusable is { } why)
            {
                throw new InvalidOperationException($"the GPU failed the calibration's correctness check: {why}");
            }
            if (report.Hardware.Kernels.Warning is { } warning)
            {
                log($"warning: the GPU failed the calibration's correctness check ({warning}); loading anyway because kernel= is set");
            }
            return report;
        }

        /// <summary>The GPU backend (which takes over the hog) with the load's kernel paths
        /// (<see cref="Selection.KernelChoices.ToPaths"/>), its DirectML attention, and the CPU backend.
        /// <paramref name="ramAvailable"/>: the free RAM of the plan (0: unknown), which decides how direct weight
        /// buffers are filled (<see cref="ReadsUnbuffered"/>).</summary>
        public void CreateBackends(Options options, PlacementPlan placement, Selection.KernelChoices kernels,
            ulong ramAvailable = 0)
        {
            DebugOptions po = options.Debug;
            // DirectML attention only where the plan reserved it.
            KernelPaths paths = placement.WithAttention(kernels.ToPaths(device, po, placement.CostModel));
            bool sparseGrouped = true;
            if (config.Kv != KvFormats.F16)
            {
                // The selectors checked the attention kernels over fp16 rows only.
                (paths, sparseGrouped) = Selection.KvRowCheck.Choose(device, paths.WithKv(config.Kv), config, options.CalibrationDirectory, log);
            }
            _gpu = new GpuBackend(device, config, options.MaxBatch, _arch.GpuScratch(config), _hog, paths: paths,
                gpuExperts: placement.ExpertsOnGpu)
            {
                Attention = po.Attention,
                WindowReserve = placement.WindowReserve,
                // Fewer layers per submission where one would read too long (a slow GPU): SubmissionLimits.
                DecodeLayersPerSubmit = po.GpuLayersPerSubmit ?? SubmissionLimits.LayersPerSubmit(device.Defaults.LayersPerSubmit,
                    placement.GpuLayers > 0 ? (double)placement.VramReadPerToken / placement.GpuLayers : 0, placement.CostModel,
                    device.Caps.Software),
            };
            // Read once, here: CpuProfiler.Enabled must be set before the load.
            _gpu.Kernels.SparseGroupAttention = sparseGrouped;
            _gpu.Kernels.Profile = CpuProfiler.Enabled && po.Profile == ProfileMode.All;
            if (device.QueueProfiler is { } queue)
            {
                queue.TimestampError = placement.CostModel.TimestampError;
            }
            if (_gpu.Kernels.Profile && !placement.CostModel.SingleDispatchTimestamps)
            {
                log($"warning: single-dispatch timestamp regions read {placement.CostModel.TimestampError * 100:F0}% off on " +
                    "this driver (calibration); per-kernel times are unreliable, compare sections over many steps");
            }
            _directForced = kernels.Choices.Any(c => c is { Selector: Selection.DecodeReadbackSelector.SelectorId,
                Candidate: Selection.DecodeReadbackSelector.Direct, Source: Selection.ChoiceSource.Forced });
            string? directory = options.CalibrationDirectory;
            // A measured choice that fails in a load is rejected for this adapter, so the next load does not take it; a
            // forced one is the user's to change.
            _rejectKernel = (id, reason) =>
            {
                if (kernels.Choices.FirstOrDefault(c => c.Selector == id) is { } choice &&
                    choice.Source != Selection.ChoiceSource.Forced)
                {
                    Selection.KernelStore.RecordLoadFailure(Selection.KernelStore.KeyFor(device), directory, id,
                        choice.Candidate, reason);
                }
            };
            if (paths.UsesDmlGemm)
            {
                // Before the uploads: Q4_0 matrices are stored planar where DirectML runs their GEMMs.
                var dml = new DmlGemm(device, log);
                // The next load takes the own path, and stores Q4_0 as Q8_0 again.
                Action<string, string> reject = _rejectKernel;
                dml.Failed = (format, reason) => reject(format == DmlWeightFormat.Uint4Block32
                    ? Selection.DmlGemmSelector.Q4Id : Selection.DmlGemmSelector.DenseId, reason);
                _gpu.Kernels.DmlGemm = dml;
            }
            _gpu.Kernels.Log = log;
            log($"GPU: {device.Caps.Describe()}; GEMM tiles for {paths.ComputeUnits} compute units (" +
                (po.GpuComputeUnits is not null ? "gpu-compute-units" : device.ComputeUnitsSource switch
                {
                    ComputeUnitsSource.Row => "adapter table",
                    ComputeUnitsSource.Lanes => "from the lane counts",
                    _ => "fallback",
                }) + ")");
            log("GPU: kernel paths: " + (kernels.Choices.Count == 0 ? "built-in"
                : string.Join("; ", kernels.Choices.Select(c => $"{c.Selector} {c.Candidate} ({c.SourceText})"))));
            _hog = null; // owned by the backend now
            if (_gpu.DirectWeights)
            {
                bool unbuffered = ReadsUnbuffered(ramAvailable, file.FileLength);
                _gpu.WeightReader = unbuffered ? OpenWeightReader(file, log) : null;
                log($"GPU: weights in {_gpu.WeightKind} system memory, filled in place " + (_gpu.WeightReader switch
                {
                    { Unbuffered: true } => "by unbuffered reads of the file (too little RAM to keep it cached)",
                    not null => "by reads of the file",
                    null when unbuffered => "from the memory map",
                    null => "from the memory map (RAM enough to keep the file cached)",
                }));
            }
            if (options.Lora is { } lora)
            {
                _gpu.Lora = new GpuLoraSet(device, lora);
            }
            if (placement.DmlAttention)
            {
                DmlAttentionOptions dml = options.AttentionOptions(config,
                    placement.GpuLayers + (placement.MtpOnGpu ? 1 : 0), placement);
                _createDml = () => new DmlAttention(device, config.HeadCount, config.HeadCountKv, config.HeadDim, dml);
                _gpu.Kernels.DmlAttention = _createDml();
            }
            log($"GPU: prefill attention: {placement.DmlAttentionText}");
            if (config.SlidingLayers is not null)
            {
                _gpu.Kernels.PrepareWindowedAttention(config.HeadCount, config.HeadCountKv, config.HeadDim);
            }
            // The pool of a GPU build runs beside the GPU's own threads: pinning it measured slower prefill and no faster
            // decode (CpuTuning.PinCores).
            _cpu = new CpuBackend(config, options.Threads, po.Cpu with { PinCores = false }, po.Attention)
            {
                Lora = options.Lora,
                RouteTrace = options.RouteTrace,
                WindowReserve = placement.WindowReserve,
            };
        }

        /// <summary>A reader of the model's files for direct weight buffers (<see cref="GpuBackend.WeightReader"/>), or
        /// null when it cannot be opened (the weights are then copied from the memory map).</summary>
        private static Storage.ExpertFileReader? OpenWeightReader(GgufFile file, Action<string> log)
        {
            if (!file.HasData)
            {
                return null;
            }
            try
            {
                return new Storage.ExpertFileReader(file.Shards.Select(s => s.Path).ToArray(), log: log);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                log($"GPU: cannot open the model file for unbuffered weight reads ({e.Message}); copying from the memory map");
                return null;
            }
        }

        /// <summary>A MoE model's host expert arena (when the plan reads the experts through one) and its GPU MoE
        /// state (expert cache or resident experts, as planned).</summary>
        public void CreateMoeState(PlacementPlan placement, DebugOptions po)
        {
            if (!config.IsMoe)
            {
                return;
            }
            if (placement.ExpertSource == ExpertSource.Arena)
            {
                _store = CreateStore(file, config, placement, po, Cpu, log);
            }
            _moe = new GpuMoeShared(Gpu, Cpu, file, new GpuMoeOptions
            {
                Mode = placement.ExpertMode,
                CacheSlots = placement.ExpertSlots,
                PrefillCacheSlots = placement.PrefillExpertSlots,
                DecodeMissPolicy = po.DecodeMissPolicy,
                PrefillMissPolicy = po.PrefillMissPolicy,
                PrefillPassExperts = po.PrefillPassExperts,
                UploadThreads = po.UploadThreads,
                VerifyMissPolicy = po.VerifyMissPolicy,
                DecodeBound = po.DecodeBound,
                CpuPolicyUploadsPerLayer = po.DecodeUploads,
                DecodeUploadsStop = po.DecodeUploadsStop,
                AdmitHalfLife = po.DecodeAdmitHalfLife,
                AdmitPromptWeight = po.DecodeAdmitPromptWeight,
                CopyQueue = po.ExpertCopyQueue ?? AdapterDefaults.CopyQueueFor(Gpu.Device.AdapterName, Gpu.Device.AdapterId,
                    Gpu.Device.Caps),
                DecodeCopyQueue = po.DecodeCopyQueue,
                PerLayerCache = po.ExpertPerLayer,
                MaxPageBytes = placement.ExpertPageSlots > 0
                    ? Math.Min(new GpuMoeOptions().MaxPageBytes,
                        (ulong)placement.ExpertPageSlots * placement.ExpertSlotBytes + placement.ExpertSlotBytes - 1)
                    : new GpuMoeOptions().MaxPageBytes,
            }, placement.GpuLayers, _store, _store?.RouterInput ?? _arch.CreateRouterInput(file, config));
            if (_moe.Direct is not null)
            {
                log("GPU: decode's shader writes the routing for the CPU into system memory (decode-readback direct)");
                _moe.DirectStopped = reason =>
                {
                    log($"warning: decode-readback direct failed, so decode copies the routing back from here on: {reason}; " +
                        "the batch was read again, its output is right");
                    _rejectKernel?.Invoke(Selection.DecodeReadbackSelector.SelectorId, reason);
                };
            }
            else if (_moe.DirectRefused is { } refused)
            {
                log($"GPU: decode-readback direct does not work here, so decode copies the routing back: {refused.Reason}");
                if (refused.Adapter)
                {
                    _rejectKernel?.Invoke(Selection.DecodeReadbackSelector.SelectorId, refused.Reason);
                }
            }
            else if (_directForced && !_moe.Options.MapsDecode)
            {
                log("GPU: decode-readback=direct has no effect here: only decode over an expert cache that leaves its " +
                    $"misses to the CPU maps the routing on the GPU (experts: {placement.ExpertMode}, decode-miss=" +
                    $"{(po.DecodeMissPolicy == ExpertMissPolicy.Cpu ? "cpu" : "upload")}, decode-bound=" +
                    $"{(po.DecodeBound == DecodeBound.Off ? "off" : "on")})");
            }
        }

        /// <summary>Creates the weight arena's buffers for the planner's request list (<see cref="GpuArena.Reserve"/>:
        /// packed in buffers of at most 64 MiB, the largest created first, before any other buffer of the model), the
        /// layout the plan counted (<see cref="GpuArena.Committed"/>).</summary>
        public ArenaExpectation ExpectArena(ModelManifest manifest, PlacementPlan placement)
        {
            ulong[] requests = manifest.ArenaRequests(placement.GpuLayers, placement.HeadOnGpu)
                .Concat(placement.MtpOnGpu ? manifest.Mtp!.ArenaRequests : []).ToArray();
            Gpu.Weights.Reserve(requests);
            return new ArenaExpectation(requests, GpuArena.Packed(requests));
        }

        /// <summary>The prefill stream of the CPU layers (when planned), every layer's blocks (uploading the GPU
        /// layers' weights), the output head and the MTP draft head.</summary>
        public GpuLayers CreateBlocks(Options options, PlacementPlan placement)
        {
            int n = placement.GpuLayers;
            if (placement.StreamBytes > 0)
            {
                _stream = TryCreateStream(Gpu, Cpu, file, placement, options.ContextSize, log);
            }
            var b = new BlockBuild { File = file, Config = config, Cpu = Cpu, Gpu = Gpu, Moe = _moe, Store = _store };
            (IAttentionBlock[] attn, IBlockExecutor[] ffn) = CreateLayers(_arch, b, n, _blocks, options.Progress,
                options.Cancellation);
            if (_stream is not null)
            {
                for (int i = n; i < config.LayerCount; i++)
                {
                    attn[i] = new StreamedAttnBlock(attn[i], _stream);
                    ffn[i] = new StreamedFfnBlock(ffn[i], _stream);
                }
            }
            IOutputHead head = _arch.CreateHead(b, placement.HeadOnGpu);
            _blocks.Add(head);
            IMtpHead? mtp = CreateMtp(_arch, b, head, options, placement, log);
            if (mtp is not null)
            {
                _blocks.Add(mtp);
            }
            return new GpuLayers(attn, ffn, head, mtp, b);
        }

        /// <summary>Waits for the weight uploads (so their errors surface here, before the first forward), then starts
        /// the memory governor with the expert cache and the arena as what it may shrink, and logs what was uploaded
        /// against the plan.</summary>
        public void WaitForUploads(Options options, PlanReport report, ArenaExpectation arena)
        {
            DebugOptions po = options.Debug;
            PlacementPlan placement = report.Plan;
            GpuBackend gpu = Gpu;
            options.Progress?.Report(LoadStage.Uploading, LoadReporter.LayersEnd, "Uploading the weights");
            device.Flush("load");
            gpu.CloseWeightReader();
            (ulong usage, ulong budget, _) = device.VideoMemory();
            var policy = new MemoryPolicy
            {
                Enabled = po.MemoryGovernor,
                Rebuild = po.MemoryRebuild,
                RamReserve = (ulong)po.RamReserve,
                PhysicalFreeFloor = Math.Min(report.Hardware.VramMargin, 512UL << 20),
            };
            _governor = new MemoryGovernor(MemoryProbeForTest.Value?.Invoke(device) ?? new WindowsMemoryProbe(device, kmt: po.Kmt),
                MemoryPolicyForTest.Value?.Invoke(policy) ?? policy, log);
            // When the expert cache lends the KV its VRAM, the two share the plan's KV at the start, its spare and the
            // cache: a KV layer that grows past it takes cache pages back, and the cache grows back only within it.
            // Without a loan the plan holds the full KV free and only the DXGI budget applies.
            if (placement.KvLendsToCache && _moe?.Cache is { } cache)
            {
                // The MTP layer's KV grows like the trunk's but the plan reserved all of it (MtpKvBytes): it counts
                // here, so its growth does not take cache pages the plan left the cache.
                gpu.KvShareBytes = placement.KvBytes + placement.KvSpareBytes + placement.ExpertVramBytes + placement.MtpKvBytes;
                gpu.KvShareOthers = () => cache.Bytes;
                _governor.VramFits = gpu.KvShareFits;
            }
            MemorySnapshot loaded = _governor.Status().Snapshot;
            log($"GPU: uploaded {gpu.Weights.AllocatedBytes >> 20} MiB of weights (arena {gpu.Weights.ReservedBytes >> 20} " +
                $"MiB; scratch {gpu.Scratch.AllocatedBytes >> 20} MiB)" +
                (gpu.Lora is { } lora ? $" + {lora.AllocatedBytes / (1024.0 * 1024):F1} MiB of LoRA pairs" : "") +
                (placement.ExpertVramBytes > 0 ? $" + {placement.ExpertVramBytes >> 20} MiB for experts" : "") +
                $"; video memory {usage >> 20}/{budget >> 20} MiB budget" +
                (loaded.PhysicalFree is { } free ? $", {free >> 20} MiB physically free" : ""));
            CheckPlacedInVram(report, options, loaded);
            if (_moe?.Cache is not null)
            {
                _cacheMemory = new GpuExpertCacheMemory(_moe, PlacementSolver.MinSlots(config),
                    placement.CostModel.VramBandwidth, log, placement.CostModel.SingleDispatchTimestamps ? 1
                        : ResidencyProbe.UntrustedDispatchesPerRegion);
                _governor.Register(_cacheMemory);
                // A stale or wrong free figure shows here: pages Windows placed in system memory are dropped before
                // the first token.
                if (_governor.Verify("after load") > 0)
                {
                    log($"warning: {_cacheMemory.Units - _cacheMemory.LiveUnits} expert-cache pages were placed in " +
                        "system memory and were dropped");
                }
            }
            if (_store is not null)
            {
                _governor.Register(new ExpertArenaMemory(_store, ExpertStore.MinSlots(config)));
            }
            // Shrink level 3: what goes before GPU layers do when buffers the cache cannot cover stay demoted.
            if (_createDml is not null && gpu.Kernels.DmlAttention is { Enabled: true, AllocatedBytes: > 0 })
            {
                _governor.Register(new ReservationMemory("DirectML attention",
                    new DmlAttentionReservation(gpu.Kernels, _createDml)));
            }
            if (_stream is not null)
            {
                _governor.Register(new ReservationMemory("prefill stream", _stream));
            }
            foreach (string warning in GpuModel.LoadWarnings(gpu.Weights.Requests, arena.Requests,
                         gpu.Weights.ReservedBytes, arena.Packed, usage, budget))
            {
                log("warning: " + warning);
            }
        }

        /// <summary>Whether KV fits what the plan holds free for it (<see cref="Transformer.KvPlanned"/>); null when the
        /// caches grow on demand (<see cref="PlacementPlan.KvHeldFromStart"/>). Sessions past the planned ones grow on demand.</summary>
        public Func<ulong, bool>? PlannedKv(PlanReport report, int sessions)
        {
            PlacementPlan placement = report.Plan;
            if (!placement.KvHeldFromStart)
            {
                return null;
            }
            GpuBackend gpu = Gpu;
            ulong planned = placement.MtpKvBytes;
            for (int i = 0; i < placement.GpuLayers; i++)
            {
                planned += report.Inventory.SessionBytes(i, placement.ContextSize) * (ulong)Math.Max(1, sessions);
            }
            return bytes => gpu.KvHeldBytes + bytes <= planned;
        }

        /// <summary>The model, which owns everything built from here on.</summary>
        public Transformer Assemble(GpuLayers layers, int maxBatch, HardwareInfo hardware)
        {
            device.UploadCancellation = default; // the load is done: later uploads are the model's own
            return new Transformer(config, _arch.CreateEmbedding(layers.Blocks), layers.Attention, layers.Ffn, layers.Head, maxBatch, Owned())
            {
                ExpertStats = _moe?.Stats ?? _store?.Stats,
                Memory = _governor,
                KvReclaim = _governor is null ? null : new KvMemory(_governor, Gpu),
                Mtp = layers.Mtp,
                Hardware = hardware,
            };
        }

        /// <summary>What the model owns besides its blocks, in disposal order: the governor, the MoE state, the CPU
        /// backend, the GPU backend (device last).</summary>
        private IDisposable[] Owned()
        {
            var owned = new List<IDisposable> { _governor! };
            if (_cacheMemory is not null)
            {
                owned.Add(_cacheMemory);
            }
            if (_stream is not null)
            {
                owned.Add(_stream);
            }
            if (_moe is not null)
            {
                owned.Add(_moe);
            }
            if (_store is not null)
            {
                owned.Add(_store); // after the MoE state: background uploads release their arena holds first
            }
            owned.Add(Cpu);
            owned.Add(Gpu);
            return owned.ToArray();
        }

        /// <summary>Releases everything made so far: the blocks, then the rest in <see cref="Owned"/>'s order; without
        /// a GPU backend, the hog and the device itself.</summary>
        public void Dispose()
        {
            foreach (IDisposable d in _blocks)
            {
                d.Dispose();
            }
            _governor?.Dispose();
            _cacheMemory?.Dispose();
            _stream?.Dispose();
            _moe?.Dispose();
            _store?.Dispose();
            _cpu?.Dispose();
            if (_gpu is not null)
            {
                _gpu.Dispose();
            }
            else
            {
                _hog?.Dispose();
                device.Dispose();
            }
        }
    }

    /// <summary>Tests: the memory governor of a GPU build reads this probe instead of the machine (in this async
    /// flow), so a test can script demotion.</summary>
    internal static readonly AsyncLocal<Func<GpuDevice, IMemoryProbe>?> MemoryProbeForTest = new();

    /// <summary>Tests: changes the memory policy of a GPU build (in this async flow), e.g. a long
    /// <see cref="MemoryPolicy.IdleAfter"/> so the idle check does not act between scripted steps.</summary>
    internal static readonly AsyncLocal<Func<MemoryPolicy, MemoryPolicy>?> MemoryPolicyForTest = new();

    /// <summary>Tests: the prefill stream's construction fails (in this async flow).</summary>
    internal static readonly AsyncLocal<bool> FailStreamForTest = new();

    /// <summary>The prefill stream of a plan's CPU layers, or null (with one warning) when it cannot be built: the
    /// stream is an optimization, so its failure (out of memory, no layer it can stream) leaves the CPU layers
    /// prefilling on the CPU instead of failing the load. Device loss still propagates.</summary>
    private static GpuLayerStream? TryCreateStream(GpuBackend gpu, CpuBackend cpu, GgufFile file, PlacementPlan placement,
        int contextSize, Action<string> log)
    {
        int n = placement.GpuLayers;
        try
        {
            if (FailStreamForTest.Value)
            {
                throw new OutOfVideoMemoryException("prefill stream disabled by a test");
            }
            return new GpuLayerStream(gpu, cpu.Pool, file, Enumerable.Range(n, gpu.Config.LayerCount - n), contextSize)
            {
                Cost = placement.StreamCost,
                Log = log,
            };
        }
        catch (Exception e) when (e is not DeviceRemovedException and not OperationCanceledException && !gpu.Device.IsLost)
        {
            log($"warning: prefill stream disabled ({e.GetType().Name}: {e.Message}); the CPU layers prefill on the CPU");
            return null;
        }
    }

    /// <summary>Builds every block on the CPU. <paramref name="createStore"/>: builds the host expert arena of a MoE
    /// model (null = experts from the mmap). <paramref name="tuning"/>, <paramref name="attention"/>: the backend's
    /// switches (null: the defaults).</summary>
    public static Transformer CreateCpu(GgufFile file, ModelConfig config, int threads, int maxBatch,
        Func<CpuBackend, ExpertStore?>? createStore = null, CpuTuning? tuning = null, AttentionTuning? attention = null,
        SpeculativeOptions? speculative = null, Action<string>? log = null, MemoryPolicy? memory = null,
        Adapters.LoraSet? lora = null)
        => CreateCpu(file, config, threads, maxBatch, createStore, tuning, attention, speculative, log, memory, progress: null,
            ct: default, lora, routeTrace: null);

    private static Transformer CreateCpu(GgufFile file, ModelConfig config, int threads, int maxBatch,
        Func<CpuBackend, ExpertStore?>? createStore, CpuTuning? tuning, AttentionTuning? attention,
        SpeculativeOptions? speculative, Action<string>? log, MemoryPolicy? memory, LoadReporter? progress,
        CancellationToken ct, Adapters.LoraSet? lora, RouteTraceWriter? routeTrace,
        int windowReserve = KvWindow.DefaultReserve)
    {
        IModelArchitecture arch = ModelArchitectures.Of(config);
        var backend = new CpuBackend(config, threads, tuning, attention)
        {
            Lora = lora,
            RouteTrace = routeTrace,
            WindowReserve = windowReserve,
        };
        ExpertStore? store = null;
        var built = new List<IDisposable>();
        try
        {
            ct.ThrowIfCancellationRequested();
            store = config.IsMoe ? createStore?.Invoke(backend) : null;
            var b = new BlockBuild { File = file, Config = config, Cpu = backend, Store = store };
            (IAttentionBlock[] attn, IBlockExecutor[] ffn) = CreateLayers(arch, b, 0, built, progress, ct);
            IOutputHead head = arch.CreateHead(b, onGpu: false);
            built.Add(head);
            var mtpOptions = new Options { MaxBatch = maxBatch, Speculative = speculative ?? new() };
            IMtpHead? mtp = CreateMtp(arch, b, head, mtpOptions, null, log ?? (_ => { }));
            if (mtp is not null)
            {
                built.Add(mtp);
            }
            // RAM only: the host expert arena is the one item a CPU model can shrink.
            var governor = new MemoryGovernor(new WindowsMemoryProbe(null), memory ?? new MemoryPolicy(), log ?? (_ => { }));
            if (store is not null)
            {
                governor.Register(new ExpertArenaMemory(store, ExpertStore.MinSlots(config)));
            }
            IDisposable[] owned = store is not null ? [governor, store, backend] : [governor, backend];
            return new Transformer(config, arch.CreateEmbedding(b), attn, ffn, head, maxBatch, owned)
            {
                ExpertStats = store?.Stats,
                Memory = governor,
                Mtp = mtp,
            };
        }
        catch
        {
            foreach (IDisposable d in built)
            {
                d.Dispose();
            }
            store?.Dispose();
            backend.Dispose();
            throw;
        }
    }

    /// <summary>Every layer's attention and FFN block from <paramref name="arch"/>: layers below
    /// <paramref name="gpuLayers"/> on the GPU, the rest on the CPU. Each block is added to <paramref name="built"/>
    /// as it is created, so the caller can dispose them when a later one fails or <paramref name="ct"/> cancels.</summary>
    private static (IAttentionBlock[] Attention, IBlockExecutor[] Ffn) CreateLayers(IModelArchitecture arch,
        BlockBuild b, int gpuLayers, List<IDisposable> built, LoadReporter? progress, CancellationToken ct)
    {
        int layers = b.Config.LayerCount;
        var attn = new IAttentionBlock[layers];
        var ffn = new IBlockExecutor[layers];
        for (int i = 0; i < layers; i++)
        {
            ct.ThrowIfCancellationRequested();
            bool onGpu = i < gpuLayers;
            attn[i] = arch.CreateAttention(b, i, onGpu);
            built.Add(attn[i]);
            ffn[i] = arch.CreateFfn(b, i, onGpu);
            built.Add(ffn[i]);
            progress?.Layer(i + 1, layers);
        }
        return (attn, ffn);
    }

    /// <summary>Builds every block on the CPU, with the host expert arena when the CPU-only plan picks it.</summary>
    internal static Transformer CreateCpu(GgufFile file, ModelConfig config, Options options)
    {
        Action<string> log = options.Log ?? (_ => { });
        // What the plan of a sliding-window model says of its cache: the rows kept and the batch they have room for.
        PlacementPlan? windowed = config.SlidingLayers is null ? null : PlanCpu(file, options).Plan;
        return CreateCpu(file, config, options.Threads, windowed?.MaxBatch ?? options.MaxBatch, cpu =>
        {
            if (options.Debug.ExpertSource == ExpertSource.Mmap)
            {
                return null;
            }
            PlacementPlan plan = PlanCpu(file, options).Plan;
            return plan.ExpertSource == ExpertSource.Arena
                ? CreateStore(file, config, plan, options.Debug, cpu, log)
                : null;
        }, options.Debug.Cpu, options.Debug.Attention, options.Speculation, log, new MemoryPolicy
        {
            Enabled = options.Debug.MemoryGovernor,
            RamReserve = (ulong)options.Debug.RamReserve,
        }, options.Progress, options.Cancellation, options.Lora, options.RouteTrace,
            windowed?.WindowReserve ?? KvWindow.DefaultReserve);
    }

    /// <summary>The MTP draft head when the build wants it (<see cref="WantsMtp"/>) and the plan does not leave it out
    /// (<see cref="PlacementPlan.NoMtp"/>): the MTP layer on the GPU when the
    /// plan put it there (<see cref="PlacementPlan.MtpOnGpu"/>), else on the CPU; the projection over the trunk head's
    /// matrix where the head runs. A head that cannot be built (an unsupported weight) is a warning, not a failed load:
    /// generation decodes plainly. Running out of video memory is the caller's (a GPU build backs off).</summary>
    private static IMtpHead? CreateMtp(IModelArchitecture arch, BlockBuild b, IOutputHead head, Options options,
        PlacementPlan? placement, Action<string> log)
    {
        ModelConfig config = b.Config;
        GpuBackend? gpu = b.Gpu;
        if (!WantsMtp(arch, config, options.Speculation, gpu is not null))
        {
            return null;
        }
        if (placement is { NoMtp: true })
        {
            log($"GPU: no MTP draft head, speculative decoding is off: {placement.MtpNote} (--speculative on loads it on the CPU)");
            return null;
        }
        bool onGpu = gpu is not null && placement is { MtpOnGpu: true } && head is GpuOutputHead;
        if (gpu is not null && !onGpu && placement?.MtpNote is { } note)
        {
            log($"GPU: the MTP draft head runs on the CPU: {note}");
        }
        int rows = DraftVocabulary(arch, options.Speculative);
        IDraftProjection? projection = null;
        try
        {
            if (head is GpuOutputHead g && gpu is not null)
            {
                try
                {
                    projection = new GpuDraftProjection(gpu, g, rows);
                }
                catch (OutOfVideoMemoryException) when (!onGpu)
                {
                    log("warning: no VRAM for the MTP draft projection; it runs on the CPU");
                }
            }
            projection ??= new CpuDraftProjection(b.Cpu, b.File, rows);
            IMtpHead? mtp = arch.CreateMtp(b, projection, options.MaxBatch, onGpu);
            if (mtp is null)
            {
                projection.Dispose();
            }
            return mtp;
        }
        catch (Exception e) when (UnsupportedModelException.Describes(e))
        {
            projection?.Dispose();
            log($"warning: the MTP draft head is not supported ({e.Message}); speculative decoding is off");
            return null;
        }
        catch
        {
            projection?.Dispose();
            throw;
        }
    }

    /// <summary>The host expert arena of a plan whose expert source is the arena, its lookahead predicting with the
    /// architecture's router input.</summary>
    internal static ExpertStore CreateStore(GgufFile file, ModelConfig config, PlacementPlan plan, DebugOptions debug,
        CpuBackend cpu, Action<string> log)
    {
        PrefetchMode prefetch = debug.Prefetch;
        var store = new ExpertStore(file, config, new ExpertStoreOptions
        {
            Slots = plan.ArenaSlots,
            Prefetch = prefetch,
            // Uncalibrated: unknown (0), so auto prefetch stays off with a note instead of judging a default rate.
            SsdBandwidth = plan.CostModel.SsdCalibrated ? plan.CostModel.SsdRandomBandwidth : 0,
            Log = log,
        }, cpu: cpu, routerInput: ModelArchitectures.Of(config).CreateRouterInput(file, config));
        log($"experts: host arena of {store.Arena.Slots} slots ({store.Arena.Bytes >> 20} MiB) for " +
            $"{plan.HostExpertBytes >> 20} MiB of experts, {(store.Reader.Unbuffered ? "unbuffered" : "buffered")} reads, " +
            $"{store.Reader.QueueDepth} in flight, prefetch {prefetch.ToString().ToLowerInvariant()}");
        foreach (string note in plan.Notes)
        {
            log("note: " + note);
        }
        return store;
    }
}
