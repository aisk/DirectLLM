using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

// ModelBuilder: the options of one build and the backend they resolve to.
internal static partial class ModelBuilder
{
    /// <summary>Options of one build, resolved from <see cref="EngineOptions"/> (<see cref="From"/>).</summary>
    internal sealed record Options
    {
        public DebugOptions Debug { get; init; } = new();

        /// <summary>The vision encoder's host memory (<see cref="ModelInventory.VisionBytes"/>).</summary>
        public ulong VisionBytes { get; init; }

        /// <summary>The vision encoder's VRAM on the GPU (<see cref="ModelInventory.VisionVramBytes"/>).</summary>
        public ulong VisionVramBytes { get; init; }

        /// <summary>The formats of the KV cache's rows (<see cref="ModelConfig.Kv"/> of the engine's config).</summary>
        public KvFormats Kv { get; init; } = KvFormats.F16;

        /// <summary>The LoRA adapters the model is built with (null: none); the engine owns them.</summary>
        public Adapters.LoraSet? Lora { get; init; }

        /// <summary>The routing trace the MoE layers write (debug key route-trace; null: none); the engine owns it.</summary>
        public RouteTraceWriter? RouteTrace { get; init; }

        /// <summary>The inventory of <paramref name="file"/> with what these options add to it.</summary>
        public ModelInventory Inventory(GgufFile file, bool q4Planar = false) =>
            ModelInventory.FromGguf(file, q4Planar, Debug.DmlGemmOutputs, Kv) with
            {
                VisionBytes = VisionBytes,
                VisionVramBytes = VisionVramBytes,
                LoraBytes = Lora?.HostBytes ?? 0,
                LoraVramBytes = GpuLoraSet.PlanBytes(Lora),
            };

        /// <summary>DXGI adapter index; -1 = first hardware adapter.</summary>
        public int AdapterIndex { get; init; } = -1;

        /// <summary>Sessions the plan reserves KV for.</summary>
        public int Sessions { get; init; } = 1;

        /// <summary>The prefix cache's RAM budget: null = auto, 0 = off (<see cref="EngineOptions.PrefixCacheBytes"/>
        /// and the debug key prefix-cache).</summary>
        public long? PrefixCacheBytes { get; init; }

        /// <summary>At a rebuild, the budget of parked conversations of the load (<see cref="Runtime.PlanOptions.PrefixCacheAtLoad"/>).</summary>
        public ulong? PrefixCacheAtLoad { get; init; }

        /// <summary>At a rebuild, the host bytes of parked conversations and of the sessions' copies, which the probe
        /// counts as free RAM (<see cref="HardwareInfo.Probe"/>); null at the load.</summary>
        public ulong? RebuildHeld { get; init; }

        /// <summary>Conversations come before expert speed (<see cref="EngineOptions.KvFirst"/>).</summary>
        public bool KvFirst { get; init; } = true;

        /// <summary>VRAM the plan may use at most (0 = no limit).</summary>
        public ulong VramLimit { get; init; }

        /// <summary>A build that needs this much video memory failed: its retry must plan less (<see cref="PlanBelow"/>;
        /// 0 = the first build).</summary>
        public ulong BelowVram { get; init; }

        /// <summary>RAM the plan may count on for host-read weights (0 = no limit).</summary>
        public ulong RamLimit { get; init; }

        /// <summary><paramref name="hw"/> with the limits of these options.</summary>
        public HardwareInfo Limit(HardwareInfo hw) => hw with
        {
            VramLimit = VramLimit, RamLimit = RamLimit, BudgetShare = Debug.VramBudgetShare ?? hw.BudgetShare,
        };

        /// <summary>KV capacity per session (clamped to the model). With <see cref="AutoContext"/>: the largest
        /// context the plan may choose.</summary>
        public int ContextSize { get; init; } = 4096;

        /// <summary>The plan chooses the context (<see cref="Runtime.ContextSize.Auto"/>), at most
        /// <see cref="ContextSize"/>.</summary>
        public bool AutoContext { get; init; }

        /// <summary>With <see cref="AutoContext"/>: told, once the context is chosen, the warning that little free memory made
        /// it short (<see cref="ShortContext"/>), or null. Loading sets it.</summary>
        public Action<string?>? OnContextChosen { get; init; }

        /// <summary>With <see cref="OnContextChosen"/>: asked when the context came out short, whether memory has come back
        /// meanwhile, so that the plan is made again.</summary>
        public Func<bool>? MemoryCameBack { get; init; }

        /// <summary>With <see cref="AutoContext"/>: the agent target of <c>auto:N</c>
        /// (<see cref="PlacementSolver.ChooseAgentContext"/>); null for plain auto.</summary>
        public int? AutoTarget { get; init; }

        /// <summary>With <see cref="AutoTarget"/>: the longest a full context past
        /// <see cref="Runtime.ContextSize.AgentTarget"/> may take to be read from nothing; null without that limit.</summary>
        public double? AutoReadSeconds { get; init; }

        /// <summary>The request is <see cref="Runtime.ContextSize.Agents"/>; kept when the context is fixed.</summary>
        public bool AgentsGoal { get; init; }

        /// <summary>How the context was chosen (null = as given).</summary>
        public string? ContextNote { get; init; }

        /// <summary>What an <c>auto:N</c> plan chose for agents (target, fit, what it paid), kept when the context is
        /// fixed so every later plan of the build reports it.</summary>
        public int? AgentTarget { get; init; }
        public AgentFit? AgentFit { get; init; }
        public AgentCost? AgentCost { get; init; }

        /// <summary>These options with what <paramref name="plan"/> chose: its context, the agent goal's outcome,
        /// and the lever an <c>auto:N</c> plan gave up up front (the MTP head), so the build is the plan that was
        /// chosen.</summary>
        public Options WithPlan(PlanOptions plan, bool gpu = true)
        {
            Options o = WithContext(plan.ContextSize, plan.ContextNote) with
            {
                AgentTarget = plan.AgentTarget ?? AgentTarget,
                AgentFit = plan.AgentFit ?? AgentFit,
                AgentCost = plan.AgentCost ?? AgentCost,
            };
            if (gpu && plan.AgentTarget is not null && !plan.Mtp && GpuMtp)
            {
                o = o with { GpuMtp = false };
            }
            return o;
        }

        /// <summary><see cref="WithPlan(PlanOptions, bool)"/> from a solved plan: an agent plan without the MTP head
        /// keeps it off.</summary>
        public Options WithPlan(PlacementPlan plan) => WithPlan(new PlanOptions
        {
            ContextSize = plan.ContextSize,
            ContextNote = plan.ContextNote,
            AgentTarget = plan.AgentTarget,
            AgentFit = plan.AgentFit,
            AgentCost = plan.AgentCost,
            Mtp = plan.MtpOnGpu || plan.NoMtp, // left out by its own rule, not given up for the context
        }, plan.GpuLayers > 0);

        /// <summary>These options with the context fixed at <paramref name="tokens"/>.</summary>
        public Options WithContext(int tokens, string? note) =>
            this with { ContextSize = tokens, AutoContext = false, AutoTarget = null, AutoReadSeconds = null, ContextNote = note };

        public int MaxBatch { get; init; } = 256;

        /// <summary>The GPU plan chooses <see cref="MaxBatch"/> (<see cref="PlacementSolver.ChooseBatch"/>); CPU
        /// builds keep <see cref="DebugOptions.DefaultPrefillBatch"/>.</summary>
        public bool AutoBatch { get; init; }

        /// <summary>CPU threads; 0 = physical cores.</summary>
        public int Threads { get; init; }

        public Action<string>? Log { get; init; }

        /// <summary>The load's progress (layers built, the upload wait).</summary>
        public LoadReporter? Progress { get; init; }

        /// <summary>Cancels the build: checked before each layer, by the device before each upload chunk, and between
        /// the steps of a build. A cancelled build releases what it made and throws
        /// <see cref="OperationCanceledException"/>. Loading sets it; rebuilds after loading leave it unset.</summary>
        public CancellationToken Cancellation { get; init; }

        /// <summary>Speculative decoding: whether the MTP draft head is built.</summary>
        public SpeculativeOptions Speculative { get; init; } = new();

        /// <summary>Whether the plan may put the MTP draft head on the GPU (<see cref="PlanOptions.Mtp"/>); a build
        /// that ran out of video memory gives it up first (<see cref="BackOff"/>).</summary>
        public bool GpuMtp { get; init; } = true;

        /// <summary>Why the engine was built, at its load or in a rebuild, without the draft head it wanted
        /// (<see cref="PlacementPlan.NoMtp"/>): its later builds, whatever moves where, load none either. Null: it has one,
        /// wants none, or is not loaded yet.</summary>
        public string? NoMtpNote { get; init; }

        /// <summary><see cref="Speculative"/>, off after a build without the draft head.</summary>
        public SpeculativeOptions Speculation =>
            NoMtpNote is null ? Speculative : Speculative with { Mode = SpeculativeMode.Off };

        /// <summary>Where the device caches compiled shaders (<see cref="EngineOptions.CacheDirectory"/>); null:
        /// the process's (<see cref="CachePaths.Default"/>).</summary>
        public string? ShaderCacheDirectory { get; init; }

        /// <summary>Where the plan reads the hardware calibration (<see cref="EngineOptions.CacheDirectory"/>); null:
        /// the process's (<see cref="CachePaths.Default"/>).</summary>
        public string? CalibrationDirectory { get; init; }

        /// <summary>The largest shader-visible CBV/SRV/UAV heap of resource binding tiers 1 and 2.</summary>
        private const int MaxShaderVisibleDescriptors = 1_000_000;

        /// <summary>The device options of a GPU build or plan: DirectML (optional, so a machine without it still
        /// runs) unless the own attention kernels are forced (<see cref="MayUseDmlAttention"/>) and no <c>kernel=</c>
        /// key forces a DirectML GEMM, with descriptors for the binding sets of DirectML attention. The DirectML GEMMs'
        /// are added once the kernel paths resolved (<see cref="DmlDescriptors"/>).</summary>
        public GpuDeviceOptions DeviceOptions(ModelConfig config)
        {
            bool gemm = Debug.Kernels.Any(k => k.Selector is Selection.DmlGemmSelector.DenseId or Selection.DmlGemmSelector.Q4Id &&
                                                k.Candidate != Selection.DmlGemmSelector.Own);
            return new GpuDeviceOptions
            {
                AdapterIndex = AdapterIndex,
                ShaderCacheDirectory = ShaderCacheDirectory,
                FramesInFlight = Debug.GpuFrames,
                FrameSpinMicroseconds = Debug.GpuFrameSpinMicroseconds,
                QueueTimestamps = CpuProfiler.Enabled && Debug.Profile == ProfileMode.Queue,
                EnableDirectML = MayUseDmlAttention || gemm,
                DirectMLOptional = true,
                DmlDescriptorCapacity = AttentionDescriptors(config),
            };
        }

        /// <summary>The DirectML descriptors of a load whose kernel paths resolved to <paramref name="paths"/>
        /// (<see cref="GpuDevice.ReserveDmlDescriptors"/>, before the plan probes the free VRAM): those of
        /// <see cref="DeviceOptions"/>, plus the DirectML GEMMs' (<see cref="Gpu.DmlGemm.DescriptorCapacity"/>) where a
        /// GEMM path chose DirectML. 64K descriptors are 2-4 MiB of VRAM (64 bytes each on the RX 6800), which the
        /// expert cache would otherwise hold, so only there. At most the shader-visible heap size every binding tier
        /// allows.</summary>
        public int DmlDescriptors(ModelConfig config, KernelPaths paths)
        {
            int capacity = AttentionDescriptors(config);
            return paths.UsesDmlGemm
                ? capacity + Math.Min(MaxShaderVisibleDescriptors - capacity, Gpu.DmlGemm.DescriptorCapacity)
                : capacity;
        }

        /// <summary>The descriptors DirectML attention's binding sets need where it may run, else the default heap.</summary>
        private int AttentionDescriptors(ModelConfig config) =>
            MayUseDmlAttention ? AttentionOptions(config, config.LayerCount, null).DescriptorCapacity : 4096;

        /// <summary>Whether the attn-prefill kernel path may choose DirectML attention: unless <c>kernel=default</c> or
        /// a <c>kernel=attn-prefill:own</c> key keeps the own kernels (the choice resolves after the device exists,
        /// which creates DirectML and its attention descriptors).</summary>
        private bool MayUseDmlAttention =>
            Debug.Kernels.LastOrDefault(k => k.Selector == Selection.AttnPrefillSelector.SelectorId) is { } forced
                ? forced.Candidate != Selection.AttnPrefillSelector.Own
                : !Debug.KernelDefaults;

        /// <summary>DirectML attention settings for <paramref name="gpuLayers"/> GPU layers (a binding set per layer,
        /// query offset of a batch and planned session).</summary>
        public DmlAttentionOptions AttentionOptions(ModelConfig config, int gpuLayers, PlacementPlan? plan)
        {
            int rowCap = plan is { DmlAttention: true } ? plan.DmlAttentionRows : DmlAttention.MaxRows;
            int batch = plan?.MaxBatch ?? (AutoBatch ? PlacementSolver.BatchCandidates[0] : MaxBatch);
            int offsets = DmlAttention.QueryOffsetsPerShape(batch, rowCap, ContextSize);
            return new DmlAttentionOptions
            {
                MinKeys = plan?.DmlAttentionMinKeys ?? Debug.DmlAttentionMinKeys ?? AdapterDefaults.Fallback.DmlAttentionMinKeys,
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
            Debug = Debug, ContextSize = ContextSize, ContextNote = ContextNote, MaxBatch = MaxBatch, Sessions = Sessions,
            PrefixCacheBytes = PrefixCacheBytes, PrefixCacheAtLoad = PrefixCacheAtLoad,
            KvFirst = KvFirst, AgentTarget = AgentTarget, AgentsGoal = AgentsGoal, AgentFit = AgentFit, AgentCost = AgentCost,
        };

        /// <summary>The solver's inputs for a CPU-only model: only the host expert tier is planned.</summary>
        public PlanOptions CpuPlanOptions => new()
        {
            Debug = new DebugOptions
            {
                GpuLayers = 0,
                ExpertSource = Debug.ExpertSource,
                ExpertArena = Debug.ExpertArena,
            },
            ContextSize = ContextSize,
            ContextNote = ContextNote,
            MaxBatch = MaxBatch,
            Sessions = Sessions,
            PrefixCacheBytes = PrefixCacheBytes,
            PrefixCacheAtLoad = PrefixCacheAtLoad,
            KvFirst = KvFirst,
            AgentTarget = AgentTarget,
            AgentsGoal = AgentsGoal,
            AgentFit = AgentFit,
            AgentCost = AgentCost,
        };

        /// <summary>The engine's mapping: the context request (a count clamped to [16, the model's trained length]
        /// with a warning, max = the trained length, auto = chosen by the plan up to
        /// <see cref="Runtime.ContextSize.AutoCeiling"/>, for agents with conversations first up to
        /// <see cref="Runtime.ContextSize.AgentCeiling"/>), threads and the prefill batch resolved.</summary>
        public static Options From(EngineOptions options, ModelConfig config, Action<string>? log)
        {
            int trained = Math.Max(16, config.ContextLength);
            Runtime.ContextSize request = options.Context;
            int context;
            string? note = null;
            if (request.IsAuto)
            {
                context = Math.Min(trained, options.KvFirst && !request.IsPlainAuto
                    ? Runtime.ContextSize.AgentCeiling : Runtime.ContextSize.AutoCeiling);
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
            return Build(options, context, note, log) with
            {
                AutoContext = request.IsAuto,
                AutoTarget = !request.IsAgents ? request.Target
                    : options.KvFirst ? Runtime.ContextSize.AgentCeiling : Runtime.ContextSize.AgentTarget,
                AgentsGoal = request.IsAgents,
                AutoReadSeconds = request.IsAgents && options.KvFirst ? Runtime.ContextSize.AgentReadSeconds : null,
                Kv = config.Kv,
            };
        }

        private static Options Build(EngineOptions options, int context, string? note, Action<string>? log) => new()
        {
            ContextSize = context,
            ContextNote = note,
            Debug = options.Debug,
            AdapterIndex = options.AdapterIndex ?? -1,
            Sessions = options.Sessions,
            PrefixCacheBytes = options.Debug.PrefixCache ? options.PrefixCacheBytes is { } b ? Math.Max(0, b) : null : 0,
            KvFirst = options.KvFirst,
            VramLimit = (ulong)Math.Max(0, options.VramLimit ?? 0),
            RamLimit = (ulong)Math.Max(0, options.RamLimit ?? 0),
            MaxBatch = options.Debug.PrefillBatch ?? DebugOptions.DefaultPrefillBatch,
            AutoBatch = options.Debug.PrefillBatch is null,
            Threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads,
            Log = log,
            Speculative = options.Speculative,
            ShaderCacheDirectory = options.ShaderCacheDirectory,
            CalibrationDirectory = options.CalibrationDirectory,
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
}
