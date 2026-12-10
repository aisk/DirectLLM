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
/// Planning has one path (<see cref="Plan(GgufFile, Options)"/>), used by loading and by <see cref="Engine.Plan"/>
/// (<c>dllm plan</c>), so the printed plan is the one loading builds.</summary>
public static class ModelBuilder
{
    /// <summary>Options of one build, resolved from <see cref="EngineOptions"/> (<see cref="From"/>).</summary>
    internal sealed record Options
    {
        public TuningOptions Tuning { get; init; } = new();

        /// <summary>The vision encoder's host memory (<see cref="ModelInventory.VisionBytes"/>).</summary>
        public ulong VisionBytes { get; init; }

        /// <summary>The vision encoder's VRAM on the GPU (<see cref="ModelInventory.VisionVramBytes"/>).</summary>
        public ulong VisionVramBytes { get; init; }

        /// <summary>The inventory of <paramref name="file"/> with what these options add to it.</summary>
        public ModelInventory Inventory(GgufFile file) =>
            ModelInventory.FromGguf(file) with { VisionBytes = VisionBytes, VisionVramBytes = VisionVramBytes };

        /// <summary>DXGI adapter index; -1 = first hardware adapter.</summary>
        public int AdapterIndex { get; init; } = -1;

        /// <summary>Sessions the plan reserves KV for.</summary>
        public int Sessions { get; init; } = 1;

        /// <summary>VRAM the plan may use at most (0 = no limit).</summary>
        public ulong VramLimit { get; init; }

        /// <summary>RAM the plan may count on for host-read weights (0 = no limit).</summary>
        public ulong RamLimit { get; init; }

        /// <summary><paramref name="hw"/> with the limits of these options.</summary>
        public HardwareInfo Limit(HardwareInfo hw) => hw with { VramLimit = VramLimit, RamLimit = RamLimit };

        /// <summary>KV capacity per session (clamped to the model). With <see cref="AutoContext"/>: the largest
        /// context the plan may choose.</summary>
        public int ContextSize { get; init; } = 4096;

        /// <summary>The plan chooses the context (<see cref="Runtime.ContextSize.Auto"/>), at most
        /// <see cref="ContextSize"/>.</summary>
        public bool AutoContext { get; init; }

        /// <summary>How the context was chosen (null = as given).</summary>
        public string? ContextNote { get; init; }

        /// <summary>These options with the context fixed at <paramref name="tokens"/>.</summary>
        public Options WithContext(int tokens, string? note) =>
            this with { ContextSize = tokens, AutoContext = false, ContextNote = note };

        public int MaxBatch { get; init; } = 256;

        /// <summary>The GPU plan chooses <see cref="MaxBatch"/> (<see cref="PlacementSolver.ChooseBatch"/>); CPU
        /// builds keep <see cref="TuningOptions.DefaultPrefillBatch"/>.</summary>
        public bool AutoBatch { get; init; }

        /// <summary>CPU threads; 0 = physical cores.</summary>
        public int Threads { get; init; }

        public Action<string>? Log { get; init; }

        /// <summary>The load's progress (layers built, the upload wait).</summary>
        public LoadReporter? Progress { get; init; }

        /// <summary>Speculative decoding: whether the MTP draft head is built.</summary>
        public SpeculativeOptions Speculative { get; init; } = new();

        /// <summary>Whether the plan may put the MTP draft head on the GPU (<see cref="PlanOptions.Mtp"/>); a build
        /// that ran out of video memory gives it up first (<see cref="BackOff"/>).</summary>
        public bool GpuMtp { get; init; } = true;

        /// <summary>The device options of a GPU build or plan: DirectML (optional, so a machine without it still
        /// runs) unless DirectML attention is off, with descriptors for its binding sets.</summary>
        public GpuDeviceOptions DeviceOptions(ModelConfig config) => new()
        {
            AdapterIndex = AdapterIndex,
            FramesInFlight = Tuning.GpuFrames,
            FrameSpinMicroseconds = Tuning.GpuFrameSpinMicroseconds,
            EnableDirectML = Tuning.DmlAttention != DmlAttentionMode.Off,
            DirectMLOptional = true,
            DmlDescriptorCapacity = Tuning.DmlAttention != DmlAttentionMode.Off
                ? AttentionOptions(config, config.LayerCount, null).DescriptorCapacity
                : 4096,
        };

        /// <summary>DirectML attention settings for <paramref name="gpuLayers"/> GPU layers (a binding set per layer,
        /// query offset of a batch and planned session).</summary>
        public DmlAttentionOptions AttentionOptions(ModelConfig config, int gpuLayers, PlacementPlan? plan)
        {
            int rowCap = plan is { DmlAttention: true } ? plan.DmlAttentionRows : DmlAttention.MaxRows;
            int batch = plan?.MaxBatch ?? (AutoBatch ? PlacementSolver.BatchCandidates[0] : MaxBatch);
            int offsets = DmlAttention.QueryOffsetsPerShape(batch, rowCap, ContextSize);
            return new DmlAttentionOptions
            {
                MinKeys = plan?.DmlAttentionMinKeys ?? Tuning.DmlAttentionMinKeys ?? AdapterDefaults.Fallback.DmlAttentionMinKeys,
                RowCap = rowCap,
                MaxBytes = plan is { DmlAttention: true } ? plan.DmlAttentionBytes : ulong.MaxValue,
                KeyCapacity = PlacementSolver.DmlKeyCapacity(config, ContextSize),
                BindingSets = Math.Max(8, offsets * Math.Max(1, gpuLayers) * Math.Max(1, Sessions)),
                Log = Log,
            };
        }

        /// <summary>The solver's inputs for a plan with GPU layers.</summary>
        public PlanOptions PlanOptions => new()
        {
            Tuning = Tuning, ContextSize = ContextSize, ContextNote = ContextNote, MaxBatch = MaxBatch, Sessions = Sessions,
        };

        /// <summary>The solver's inputs for a CPU-only model: only the host expert tier is planned.</summary>
        public PlanOptions CpuPlanOptions => new()
        {
            Tuning = new TuningOptions
            {
                GpuLayers = 0,
                ExpertSource = Tuning.ExpertSource,
                ExpertArena = Tuning.ExpertArena,
            },
            ContextSize = ContextSize,
            ContextNote = ContextNote,
            MaxBatch = MaxBatch,
            Sessions = Sessions,
        };

        /// <summary>The engine's mapping: the context request (a count clamped to [16, the model's trained length]
        /// with a warning, max = the trained length, auto = chosen by the plan up to
        /// <see cref="Runtime.ContextSize.AutoCeiling"/>), threads and the prefill batch resolved.</summary>
        public static Options From(EngineOptions options, ModelConfig config, Action<string>? log)
        {
            int trained = Math.Max(16, config.ContextLength);
            Runtime.ContextSize request = options.Context;
            int context;
            string? note = null;
            if (request.IsAuto)
            {
                context = Math.Min(trained, Runtime.ContextSize.AutoCeiling);
            }
            else if (request.IsMax)
            {
                context = trained;
                note = "max: the model's trained length";
            }
            else
            {
                context = Math.Clamp(request.Value!.Value, 16, trained);
                if (request.Value > trained)
                {
                    note = $"{request.Value} asked, more than the model's trained {trained}";
                    log?.Invoke($"warning: context {request.Value} is longer than the model's trained {trained} tokens; using {trained}");
                }
            }
            return Build(options, context, note, log) with { AutoContext = request.IsAuto };
        }

        private static Options Build(EngineOptions options, int context, string? note, Action<string>? log) => new()
        {
            ContextSize = context,
            ContextNote = note,
            Tuning = options.Tuning,
            AdapterIndex = options.AdapterIndex ?? -1,
            Sessions = options.Sessions,
            VramLimit = (ulong)Math.Max(0, options.VramLimit ?? 0),
            RamLimit = (ulong)Math.Max(0, options.RamLimit ?? 0),
            MaxBatch = options.Tuning.PrefillBatch ?? TuningOptions.DefaultPrefillBatch,
            AutoBatch = options.Tuning.PrefillBatch is null,
            Threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads,
            Log = log,
            Speculative = options.Speculative,
        };
    }

    /// <summary>The backend <paramref name="requested"/> resolves to: Auto is the GPU when a hardware adapter is
    /// present and <paramref name="gpuLayers"/> is not 0. True when GPU layers are built (and planned).</summary>
    public static bool UsesGpu(ComputeDevice requested, int? gpuLayers)
    {
        ComputeDevice backend = requested;
        if (backend == ComputeDevice.Auto)
        {
            backend = gpuLayers == 0 || !GpuDevice.IsHardwareAvailable() ? ComputeDevice.Cpu : ComputeDevice.Gpu;
        }
        return backend == ComputeDevice.Gpu && gpuLayers != 0;
    }

    /// <summary>Probes and plans without loading weights, the way a build with these options would: on the GPU (a
    /// device of the configured adapter, after the VRAM hog) when <paramref name="gpu"/>, else the CPU-only plan. The
    /// plan is solved when <see cref="PlanReport.Plan"/> is read.</summary>
    internal static PlanReport Plan(GgufFile file, Options options, bool gpu)
    {
        if (!gpu)
        {
            return PlanCpu(file, options);
        }
        TuningOptions po = options.Tuning;
        using var device = new GpuDevice(options.DeviceOptions(ModelArchitectures.ReadConfig(file)));
        using IDisposable? hog = po.VramHog > 0 ? device.HoldVideoMemory((ulong)po.VramHog) : null;
        return Plan(file, options, device);
    }

    /// <summary>Probes <paramref name="device"/> (after any hog it holds) for the GPU placement.</summary>
    internal static PlanReport Plan(GgufFile file, Options options, GpuDevice device)
    {
        int threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
        var inventory = options.Inventory(file);
        HardwareInfo hw = HardwareInfo.Probe(device, threads, file.Path, options.Tuning.Kmt);
        if (ProbeForTest.Value is { } fix)
        {
            hw = fix(hw);
        }
        hw = options.Limit(hw);
        // DirectML attention is probed per context: its reservation grows with the keys.
        var probed = new Dictionary<int, HardwareInfo>();
        HardwareInfo At(int context) => options.Tuning.DmlAttention == DmlAttentionMode.Off ? hw
            : probed.TryGetValue(context, out HardwareInfo? h) ? h
            : probed[context] = hw.WithDmlAttention(device, inventory.Config, context);
        return PlanGpu(inventory, options, At);
    }

    /// <summary>The GPU plan of <paramref name="inventory"/> on the hardware <paramref name="at"/> gives for a context
    /// size: the MTP choice, then the context and batch when the options leave them to the plan.</summary>
    private static PlanReport PlanGpu(ModelInventory inventory, Options options, Func<int, HardwareInfo> at)
    {
        PlanOptions o = options.PlanOptions with
        {
            Mtp = options.GpuMtp && options.Tuning.GpuMtp && WantsMtp(ModelArchitectures.Of(inventory.Config), inventory.Config, options.Speculative, gpu: true),
            Speculation = PlannedSpeculation(inventory.Config, options.Speculative, gpu: true),
        };
        if (options.AutoContext)
        {
            (int context, string note) = PlacementSolver.ChooseContext(inventory, at, o, options.ContextSize);
            o = o with { ContextSize = context, ContextNote = note };
        }
        if (options.AutoBatch)
        {
            o = o with { MaxBatch = PlacementSolver.ChooseBatch(inventory, at(o.ContextSize), o) };
        }
        return new PlanReport(inventory, at(o.ContextSize), o);
    }

    /// <summary>The plan on <paramref name="hw"/> as given (no probe, no device; DirectML attention unprobed): the GPU
    /// plan when <paramref name="gpu"/> and the hardware has a GPU, else the CPU-only plan.</summary>
    internal static PlanReport PlanOn(GgufFile file, Options options, HardwareInfo hw, bool gpu)
    {
        var inventory = options.Inventory(file);
        hw = options.Limit(hw);
        return gpu && hw.GpuAvailable ? PlanGpu(inventory, options, _ => hw) : PlanCpu(inventory, options, hw);
    }

    /// <summary>Tests: replaces what the GPU probe read (in this async flow), so a plan and a load that probe at
    /// different moments see the same memory figures whatever other processes allocate in between.</summary>
    internal static readonly AsyncLocal<Func<HardwareInfo, HardwareInfo>?> ProbeForTest = new();

    /// <summary>The CPU-only plan (no device): where the host copy of the experts lives.</summary>
    internal static PlanReport PlanCpu(GgufFile file, Options options)
    {
        HardwareInfo hw = options.Limit(HardwareInfo.Probe(null, options.Threads, file.Path));
        return PlanCpu(options.Inventory(file), options, hw);
    }

    private static PlanReport PlanCpu(ModelInventory inventory, Options options, HardwareInfo hw)
    {
        PlanOptions o = options.CpuPlanOptions with
        {
            Speculation = PlannedSpeculation(inventory.Config, options.Speculative, gpu: false),
        };
        if (options.AutoContext)
        {
            (int context, string note) = PlacementSolver.ChooseContext(inventory, _ => hw, o, options.ContextSize);
            o = o with { ContextSize = context, ContextNote = note };
        }
        return new PlanReport(inventory, hw, o);
    }

    /// <summary><paramref name="options"/> with the context of the CPU-only plan when the plan chooses it.</summary>
    internal static Options ResolveCpuContext(GgufFile file, Options options)
    {
        if (!options.AutoContext)
        {
            return options;
        }
        PlanOptions o = PlanCpu(file, options).Options;
        return options.WithContext(o.ContextSize, o.ContextNote);
    }

    /// <summary>Builds attempted after the first one ran out of video memory (<see cref="BackOff"/>).</summary>
    public const int MaxLoadRetries = 8;

    /// <summary>Plans and builds with GPU layers. Returns null when the plan puts nothing on the GPU or (with
    /// <paramref name="onlyIfFaster"/>) when the cost model says the CPU is faster; the device is released then.
    ///
    /// An allocation that fails for lack of video memory while building (another program took memory after the
    /// probe, or the free figure was stale) is a size hint, not a fatal error: everything is released, and the build
    /// is planned again with one step less (<see cref="BackOff"/>: an expert-cache page, then DirectML attention, then
    /// GPU layers), up to <see cref="MaxLoadRetries"/> times.</summary>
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
                current = current.WithContext(e.Plan.ContextSize, e.Plan.ContextNote);
                (Options Options, string What)? next = retry < MaxLoadRetries ? BackOff(e.Plan, current, config) : null;
                if (next is null)
                {
                    ExceptionDispatchInfo.Throw(e.InnerException!);
                }
                log($"warning: out of video memory while loading ({e.InnerException!.Message}); retrying with " +
                    next.Value.What);
                current = next.Value.Options;
            }
        }
    }

    /// <summary>The next smaller build after <paramref name="plan"/> ran out of video memory, and what it gives up;
    /// null when nothing is left to give up. Order (cheapest loss first): one expert-cache page (experts on the CPU
    /// below <see cref="PlacementSolver.MinSlots"/>; resident experts become a cache a page smaller), then the GPU MTP
    /// draft head, then DirectML attention, then an eighth of the GPU layers (at least one).</summary>
    internal static (Options Options, string What)? BackOff(PlacementPlan plan, Options options, ModelConfig config)
    {
        TuningOptions po = options.Tuning;
        if (plan.GpuLayers > 0 && plan.ExpertMode is ExpertMode.Cache or ExpertMode.Resident && plan.ExpertSlotBytes > 0)
        {
            int perPage = (int)Math.Max(1, new GpuMoeOptions().MaxPageBytes / plan.ExpertSlotBytes);
            int slots = plan.ExpertMode == ExpertMode.Cache ? plan.ExpertSlots : plan.GpuLayers * config.ExpertCount;
            int fewer = slots - perPage;
            return fewer >= PlacementSolver.MinSlots(config)
                ? (options with { Tuning = po with { ExpertMode = null, MaxExpertSlots = fewer } },
                    $"{fewer} expert slots")
                : (options with { Tuning = po with { ExpertMode = ExpertMode.Cpu, MaxExpertSlots = 0 } },
                    "the experts on the CPU");
        }
        if (plan.MtpOnGpu)
        {
            return (options with { GpuMtp = false }, "the MTP draft head off the GPU");
        }
        if (plan.DmlAttention)
        {
            return (options with { Tuning = po with { DmlAttention = DmlAttentionMode.Off } }, "DirectML attention off");
        }
        if (plan.GpuLayers > 1)
        {
            int layers = Math.Min(plan.GpuLayers - 1, plan.GpuLayers * 7 / 8);
            return (options with { Tuning = po with { GpuLayers = layers } }, $"{layers} GPU layers");
        }
        return null;
    }

    /// <summary>A build that ran out of video memory after planning <see cref="Plan"/> (everything is released).</summary>
    private sealed class BuildOutOfMemoryException(PlacementPlan plan, OutOfVideoMemoryException inner)
        : Exception(inner.Message, inner)
    {
        public PlacementPlan Plan { get; } = plan;
    }

    /// <summary>Tests: the next builds (this many, in this async flow) fail with
    /// <see cref="OutOfVideoMemoryException"/> after planning, as if an allocation had failed.</summary>
    internal static readonly AsyncLocal<int> FailBuildsForTest = new();

    private static Transformer? CreateGpuOnce(GgufFile file, ModelConfig config, Options options,
        out PlacementPlan placement, bool onlyIfFaster)
    {
        Action<string> log = options.Log ?? (_ => { });
        int threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
        TuningOptions po = options.Tuning;
        IModelArchitecture arch = ModelArchitectures.Of(config);
        var device = new GpuDevice(options.DeviceOptions(config));
        IDisposable? hog = null;
        GpuBackend? gpu = null;
        CpuBackend? cpu = null;
        GpuMoeShared? moe = null;
        GpuLayerStream? stream = null;
        ExpertStore? store = null;
        MemoryGovernor? governor = null;
        GpuExpertCacheMemory? cacheMemory = null;
        PlacementPlan? planned = null;
        var built = new List<IDisposable>();
        try
        {
            if (po.VramHog > 0)
            {
                hog = device.HoldVideoMemory((ulong)po.VramHog);
            }
            PlanReport report = Plan(file, options with { Threads = threads }, device);
            ModelInventory inventory = report.Inventory;
            placement = report.Plan;
            options = options.WithContext(placement.ContextSize, placement.ContextNote) with { MaxBatch = placement.MaxBatch };
            log($"GPU: {placement}");
            log($"GPU: {report.Hardware.DescribeVram()}");
            if (placement.GpuLayers == 0 || (onlyIfFaster && !placement.GpuBeatsCpu))
            {
                if (placement.GpuLayers > 0)
                {
                    log($"GPU: estimated {placement.EstimatedTokensPerSecond:F1} tok/s vs {placement.EstimatedCpuTokensPerSecond:F1} on the CPU; using the CPU");
                }
                hog?.Dispose();
                hog = null;
                device.Dispose();
                return null;
            }
            // Checked before any upload, so an unsupported layer or head fails fast instead of after loading.
            ModelManifest manifest = inventory.Manifest!;
            manifest.CheckGpu(file, placement.GpuLayers, placement.HeadOnGpu);
            planned = placement;
            if (FailBuildsForTest.Value > 0)
            {
                FailBuildsForTest.Value--;
                throw new OutOfVideoMemoryException("allocation failure injected by a test");
            }

            gpu = new GpuBackend(device, config, options.MaxBatch, arch.GpuScratch(config), hog)
            {
                Attention = po.Attention,
                DecodeLayersPerSubmit = po.GpuLayersPerSubmit ?? device.Defaults.LayersPerSubmit,
                FuseHyperConnections = po.HcFused,
            };
            gpu.Kernels.Profile = CpuProfiler.Enabled && po.Profile == ProfileMode.All;
            gpu.Kernels.ComputeUnits = po.GpuComputeUnits ?? device.Defaults.ComputeUnits;
            hog = null; // owned by the backend now
            if (placement.DmlAttention)
            {
                gpu.Kernels.DmlAttention = new DmlAttention(device, config.HeadCount, config.HeadCountKv,
                    config.HeadDim, options.AttentionOptions(config, placement.GpuLayers + (placement.MtpOnGpu ? 1 : 0),
                        placement));
            }
            if (po.DmlAttention != DmlAttentionMode.Off)
            {
                log($"GPU: prefill attention: {placement.DmlAttentionText}");
            }
            cpu = new CpuBackend(config, threads, options.Tuning.Cpu, options.Tuning.Attention);
            int n = placement.GpuLayers;
            if (config.IsMoe && placement.ExpertSource == ExpertSource.Arena)
            {
                store = CreateStore(file, config, placement, po, cpu, log);
            }
            if (config.IsMoe)
            {
                moe = new GpuMoeShared(gpu, cpu, file, new GpuMoeOptions
                {
                    Mode = placement.ExpertMode,
                    CacheSlots = placement.ExpertSlots,
                    PrefillCacheSlots = placement.PrefillExpertSlots,
                    DecodeMissPolicy = po.DecodeMissPolicy,
                    PrefillMissPolicy = po.PrefillMissPolicy,
                    VerifyMissPolicy = po.VerifyMissPolicy,
                    PerLayerCache = po.ExpertPerLayer,
                }, n, store, store?.RouterInput ?? arch.CreateRouterInput(file, config));
            }
            // Same request list as the planner's arena simulation, so chunks are sized the way it assumed.
            ulong[] requestList = manifest.ArenaRequests(n, placement.HeadOnGpu)
                .Concat(placement.MtpOnGpu ? manifest.Mtp!.ArenaRequests : []).ToArray();
            gpu.Weights.ExpectedBytes = requestList.Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));
            ulong plannedArena = GpuArena.Simulate(requestList);

            if (placement.StreamBytes > 0)
            {
                stream = TryCreateStream(gpu, cpu, file, placement, options.ContextSize, log);
            }
            var b = new BlockBuild { File = file, Config = config, Cpu = cpu, Gpu = gpu, Moe = moe, Store = store };
            (IAttentionBlock[] attn, IBlockExecutor[] ffn) = CreateLayers(arch, b, n, built, options.Progress);
            if (stream is not null)
            {
                for (int i = n; i < config.LayerCount; i++)
                {
                    attn[i] = new StreamedAttnBlock(attn[i], stream);
                    ffn[i] = new StreamedFfnBlock(ffn[i], stream);
                }
            }
            IOutputHead head = arch.CreateHead(b, placement.HeadOnGpu);
            built.Add(head);
            IMtpHead? mtp = CreateMtp(arch, b, head, options, placement, log);
            if (mtp is not null)
            {
                built.Add(mtp);
            }
            // Wait for the weight uploads before the first forward (and to surface errors here).
            options.Progress?.Report(LoadStage.Uploading, LoadReporter.LayersEnd, "Uploading the weights");
            device.Flush("load");
            (ulong usage, ulong budget, _) = device.VideoMemory();
            governor = new MemoryGovernor(MemoryProbeForTest.Value?.Invoke(device) ?? new WindowsMemoryProbe(device, kmt: po.Kmt), new MemoryPolicy
            {
                Enabled = po.MemoryGovernor,
                Rebuild = po.MemoryRebuild,
                RamReserve = (ulong)po.RamReserve,
                PhysicalFreeFloor = Math.Min(report.Hardware.VramMargin, 512UL << 20),
            }, log);
            MemorySnapshot loaded = governor.Status().Snapshot;
            log($"GPU: uploaded {gpu.Weights.AllocatedBytes >> 20} MiB of weights (arena {gpu.Weights.ReservedBytes >> 20} " +
                $"MiB, planned {plannedArena >> 20} MiB; scratch {gpu.Scratch.AllocatedBytes >> 20} MiB)" +
                (placement.ExpertVramBytes > 0 ? $" + {placement.ExpertVramBytes >> 20} MiB for experts" : "") +
                $"; video memory {usage >> 20}/{budget >> 20} MiB budget" +
                (loaded.PhysicalFree is { } free ? $", {free >> 20} MiB physically free" : ""));
            if (moe?.Cache is not null)
            {
                cacheMemory = new GpuExpertCacheMemory(moe, PlacementSolver.MinSlots(config),
                    placement.CostModel.VramBandwidth, log);
                governor.Register(cacheMemory);
                // A stale or wrong free figure shows here: pages Windows placed in system memory are dropped before
                // the first token.
                if (governor.Verify("after load") > 0)
                {
                    log($"warning: {cacheMemory.Units - cacheMemory.LiveUnits} expert-cache pages were placed in " +
                        "system memory and were dropped");
                }
            }
            if (store is not null)
            {
                governor.Register(new ExpertArenaMemory(store, ExpertStore.MinSlots(config)));
            }
            foreach (string warning in GpuModel.LoadWarnings(gpu.Weights.Requests, requestList,
                         gpu.Weights.ReservedBytes, plannedArena, usage, budget))
            {
                log("warning: " + warning);
            }
            // Disposal order: blocks (by the Transformer), then the MoE state, the CPU backend, the GPU backend (device last).
            var owned = new List<IDisposable> { governor };
            if (cacheMemory is not null)
            {
                owned.Add(cacheMemory);
            }
            if (stream is not null)
            {
                owned.Add(stream);
            }
            if (moe is not null)
            {
                owned.Add(moe);
            }
            if (store is not null)
            {
                owned.Add(store); // after the MoE state: background uploads release their arena holds first
            }
            owned.Add(cpu);
            owned.Add(gpu);
            return new Transformer(config, arch.CreateEmbedding(b), attn, ffn, head, options.MaxBatch, owned.ToArray())
            {
                ExpertStats = moe?.Stats ?? store?.Stats,
                Memory = governor,
                Mtp = mtp,
                Hardware = report.Hardware,
            };
        }
        catch (Exception e)
        {
            foreach (IDisposable d in built)
            {
                d.Dispose();
            }
            governor?.Dispose();
            cacheMemory?.Dispose();
            stream?.Dispose();
            moe?.Dispose();
            store?.Dispose();
            cpu?.Dispose();
            if (gpu is not null)
            {
                gpu.Dispose();
            }
            else
            {
                hog?.Dispose();
                device.Dispose();
            }
            if (e is OutOfVideoMemoryException oom && planned is not null && !device.IsLost)
            {
                throw new BuildOutOfMemoryException(planned, oom);
            }
            throw;
        }
    }

    /// <summary>Tests: the memory governor of a GPU build reads this probe instead of the machine (in this async
    /// flow), so a test can script demotion.</summary>
    internal static readonly AsyncLocal<Func<GpuDevice, IMemoryProbe>?> MemoryProbeForTest = new();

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
        catch (Exception e) when (e is not DeviceRemovedException && !gpu.Device.IsLost)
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
        SpeculativeOptions? speculative = null, Action<string>? log = null, MemoryPolicy? memory = null)
        => CreateCpu(file, config, threads, maxBatch, createStore, tuning, attention, speculative, log, memory, progress: null);

    private static Transformer CreateCpu(GgufFile file, ModelConfig config, int threads, int maxBatch,
        Func<CpuBackend, ExpertStore?>? createStore, CpuTuning? tuning, AttentionTuning? attention,
        SpeculativeOptions? speculative, Action<string>? log, MemoryPolicy? memory, LoadReporter? progress)
    {
        IModelArchitecture arch = ModelArchitectures.Of(config);
        var backend = new CpuBackend(config, threads, tuning, attention);
        ExpertStore? store = null;
        var built = new List<IDisposable>();
        try
        {
            store = config.IsMoe ? createStore?.Invoke(backend) : null;
            var b = new BlockBuild { File = file, Config = config, Cpu = backend, Store = store };
            (IAttentionBlock[] attn, IBlockExecutor[] ffn) = CreateLayers(arch, b, 0, built, progress);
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
    /// as it is created, so the caller can dispose them when a later one fails.</summary>
    private static (IAttentionBlock[] Attention, IBlockExecutor[] Ffn) CreateLayers(IModelArchitecture arch,
        BlockBuild b, int gpuLayers, List<IDisposable> built, LoadReporter? progress)
    {
        int layers = b.Config.LayerCount;
        var attn = new IAttentionBlock[layers];
        var ffn = new IBlockExecutor[layers];
        for (int i = 0; i < layers; i++)
        {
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
        return CreateCpu(file, config, options.Threads, options.MaxBatch, cpu =>
        {
            if (options.Tuning.ExpertSource == ExpertSource.Mmap)
            {
                return null;
            }
            PlacementPlan plan = PlanCpu(file, options).Plan;
            return plan.ExpertSource == ExpertSource.Arena
                ? CreateStore(file, config, plan, options.Tuning, cpu, log)
                : null;
        }, options.Tuning.Cpu, options.Tuning.Attention, options.Speculative, log, new MemoryPolicy
        {
            Enabled = options.Tuning.MemoryGovernor,
            RamReserve = (ulong)options.Tuning.RamReserve,
        }, options.Progress);
    }

    /// <summary>Whether a build with <paramref name="options"/> loads the MTP draft head: the model has an MTP layer,
    /// and the mode is on, or auto for a family that speculates by default.</summary>
    public static bool WantsMtp(IModelArchitecture arch, ModelConfig config, SpeculativeOptions options, bool gpu) =>
        config.NextnLayers > 0 && options.Mode switch
        {
            SpeculativeMode.On => true,
            SpeculativeMode.Auto => arch.SpeculatesByDefault(gpu),
            _ => false,
        };

    /// <summary>How a build with <paramref name="options"/> speculates, for the plan's speculative estimate: its mode
    /// when it loads the draft head (<see cref="WantsMtp"/>) with one draft per step, the depth the estimate is fitted
    /// for (deeper drafts measured slower everywhere); else null.</summary>
    internal static SpeculativeMode? PlannedSpeculation(ModelConfig config, SpeculativeOptions options, bool gpu)
    {
        IModelArchitecture arch = ModelArchitectures.Of(config);
        if (!WantsMtp(arch, config, options, gpu))
        {
            return null;
        }
        int depth = options.Depth > 0 ? options.Depth : arch.DefaultSpeculativeDepth;
        return depth == 1 ? options.Mode : null;
    }

    /// <summary>The draft vocabulary of <paramref name="options"/> (0: the family's default, -1: all).</summary>
    public static int DraftVocabulary(IModelArchitecture arch, SpeculativeOptions options) =>
        options.DraftVocabulary switch
        {
            < 0 => 0,
            0 => arch.DraftVocabulary,
            int rows => rows,
        };

    /// <summary>The MTP draft head when the build wants it (<see cref="WantsMtp"/>): the MTP layer on the GPU when the
    /// plan put it there (<see cref="PlacementPlan.MtpOnGpu"/>), else on the CPU; the projection over the trunk head's
    /// matrix where the head runs. A head that cannot be built (an unsupported weight) is a warning, not a failed load:
    /// generation decodes plainly. Running out of video memory is the caller's (a GPU build backs off).</summary>
    private static IMtpHead? CreateMtp(IModelArchitecture arch, BlockBuild b, IOutputHead head, Options options,
        PlacementPlan? placement, Action<string> log)
    {
        ModelConfig config = b.Config;
        GpuBackend? gpu = b.Gpu;
        if (!WantsMtp(arch, config, options.Speculative, gpu is not null))
        {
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
        catch (Exception e) when (e is NotSupportedException or InvalidDataException or KeyNotFoundException)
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
    internal static ExpertStore CreateStore(GgufFile file, ModelConfig config, PlacementPlan plan, TuningOptions tuning,
        CpuBackend cpu, Action<string> log)
    {
        PrefetchMode prefetch = tuning.Prefetch;
        var store = new ExpertStore(file, config, new ExpertStoreOptions
        {
            Slots = plan.ArenaSlots,
            Prefetch = prefetch,
            Unbuffered = tuning.ExpertIoUnbuffered,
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
