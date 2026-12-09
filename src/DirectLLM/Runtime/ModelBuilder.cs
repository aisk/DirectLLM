using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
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
    public sealed record Options
    {
        public PlacementOptions Placement { get; init; } = new();

        /// <summary>KV capacity per session (clamped to the model).</summary>
        public int ContextSize { get; init; } = 4096;

        public int MaxBatch { get; init; } = 256;

        /// <summary>CPU threads; 0 = physical cores.</summary>
        public int Threads { get; init; }

        public Action<string>? Log { get; init; }

        /// <summary><paramref name="placement"/> with the DLLM_DML_ATTENTION override (mode "auto" / "on" / "off",
        /// and a minimum key count when it was a number) applied.</summary>
        public static PlacementOptions WithEnvironment(PlacementOptions placement, (string? Mode, int MinKeys) env) =>
            env.Mode is null
                ? placement
                : placement with
                {
                    DmlAttention = Enum.Parse<DmlAttentionMode>(env.Mode, ignoreCase: true),
                    DmlAttentionMinKeys = env.MinKeys > 0 ? env.MinKeys : placement.DmlAttentionMinKeys,
                };

        /// <summary><paramref name="placement"/> with the DLLM_PREFILL_STREAM_MIN_TOKENS override (when &gt; 0).</summary>
        public static PlacementOptions WithStreamEnvironment(PlacementOptions placement, int minTokens) =>
            minTokens > 0 ? placement with { PrefillStreamMinTokens = minTokens } : placement;

        /// <summary>The device options of a GPU build or plan: DirectML (optional, so a machine without it still
        /// runs) unless DirectML attention is off, with descriptors for its binding sets.</summary>
        public GpuDeviceOptions DeviceOptions(ModelConfig config) => new()
        {
            AdapterIndex = Placement.AdapterIndex,
            EnableDirectML = Placement.DmlAttention != DmlAttentionMode.Off,
            DirectMLOptional = true,
            DmlDescriptorCapacity = Placement.DmlAttention != DmlAttentionMode.Off
                ? AttentionOptions(config, config.LayerCount, null).DescriptorCapacity
                : 4096,
        };

        /// <summary>DirectML attention settings for <paramref name="gpuLayers"/> GPU layers (a binding set per layer,
        /// query offset of a batch and planned session).</summary>
        public DmlAttentionOptions AttentionOptions(ModelConfig config, int gpuLayers, PlacementPlan? plan)
        {
            int rowCap = plan is { DmlAttention: true } ? plan.DmlAttentionRows : DmlAttention.MaxRows;
            int offsets = DmlAttention.QueryOffsetsPerShape(MaxBatch, rowCap, ContextSize);
            return new DmlAttentionOptions
            {
                MinKeys = Placement.DmlAttentionMinKeys,
                RowCap = rowCap,
                MaxBytes = plan is { DmlAttention: true } ? plan.DmlAttentionBytes : ulong.MaxValue,
                KeyCapacity = ContextSize,
                BindingSets = Math.Max(8, offsets * Math.Max(1, gpuLayers) * Math.Max(1, Placement.Sessions)),
                Log = Log,
            };
        }

        /// <summary>The solver's inputs for a plan with GPU layers.</summary>
        public PlanOptions PlanOptions => new() { Placement = Placement, ContextSize = ContextSize, MaxBatch = MaxBatch };

        /// <summary>The solver's inputs for a CPU-only model: only the host expert tier is planned.</summary>
        public PlanOptions CpuPlanOptions => new()
        {
            Placement = new PlacementOptions
            {
                GpuLayers = 0,
                ExpertSource = Placement.ExpertSource,
                RamBudget = Placement.RamBudget,
            },
            ContextSize = ContextSize,
            MaxBatch = MaxBatch,
        };

        /// <summary>The engine's mapping: context clamped to [16, the model's training context], threads resolved,
        /// DLLM_DML_ATTENTION applied over the DirectML attention options.</summary>
        public static Options From(EngineOptions options, ModelConfig config, Action<string>? log) => new()
        {
            Placement = WithStreamEnvironment(WithEnvironment(options.Placement, EnvKnobs.DmlAttention),
                EnvKnobs.PrefillStreamMinTokens),
            ContextSize = Math.Clamp(options.ContextSize, 16, config.ContextLength),
            MaxBatch = options.BatchSize,
            Threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads,
            Log = log,
        };
    }

    /// <summary>The backend <paramref name="requested"/> resolves to: Auto is the GPU when a hardware adapter is
    /// present and <paramref name="gpuLayers"/> is not 0. True when GPU layers are built (and planned).</summary>
    public static bool UsesGpu(ComputeBackend requested, int gpuLayers)
    {
        ComputeBackend backend = requested;
        if (backend == ComputeBackend.Auto)
        {
            backend = gpuLayers == 0 || !GpuDevice.IsHardwareAvailable() ? ComputeBackend.Cpu : ComputeBackend.Gpu;
        }
        return backend == ComputeBackend.Gpu && gpuLayers != 0;
    }

    /// <summary>Probes and plans without loading weights, the way a build with these options would: on the GPU (a
    /// device of the configured adapter, after the VRAM hog) when <paramref name="gpu"/>, else the CPU-only plan. The
    /// plan is solved when <see cref="PlanReport.Plan"/> is read.</summary>
    public static PlanReport Plan(GgufFile file, Options options, bool gpu)
    {
        if (!gpu)
        {
            return PlanCpu(file, options);
        }
        PlacementOptions po = options.Placement;
        using var device = new GpuDevice(options.DeviceOptions(ModelArchitectures.ReadConfig(file)));
        using IDisposable? hog = po.VramHog > 0 ? device.HoldVideoMemory((ulong)po.VramHog) : null;
        return Plan(file, options, device);
    }

    /// <summary>Probes <paramref name="device"/> (after any hog it holds) for the GPU placement.</summary>
    public static PlanReport Plan(GgufFile file, Options options, GpuDevice device)
    {
        int threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
        var inventory = ModelInventory.FromGguf(file);
        HardwareInfo hw = HardwareInfo.Probe(device, threads, file.Path);
        if (options.Placement.DmlAttention != DmlAttentionMode.Off)
        {
            hw = hw.WithDmlAttention(device, inventory.Config, options.ContextSize);
        }
        return new PlanReport(inventory, hw, options.PlanOptions);
    }

    /// <summary>The CPU-only plan (no device): where the host copy of the experts lives.</summary>
    public static PlanReport PlanCpu(GgufFile file, Options options)
    {
        var inventory = ModelInventory.FromGguf(file);
        HardwareInfo hw = HardwareInfo.Probe(null, options.Threads, file.Path);
        return new PlanReport(inventory, hw, options.CpuPlanOptions);
    }

    /// <summary>Plans and builds with GPU layers. Returns null when the plan puts nothing on the GPU or (with
    /// <paramref name="onlyIfFaster"/>) when the cost model says the CPU is faster; the device is released then.</summary>
    public static Transformer? CreateGpu(GgufFile file, ModelConfig config, Options options, out PlacementPlan placement,
        bool onlyIfFaster = false)
    {
        Action<string> log = options.Log ?? (_ => { });
        int threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
        PlacementOptions po = options.Placement;
        var device = new GpuDevice(options.DeviceOptions(config));
        IDisposable? hog = null;
        GpuBackend? gpu = null;
        CpuBackend? cpu = null;
        GpuMoeShared? moe = null;
        GpuLayerStream? stream = null;
        ExpertStore? store = null;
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
            log($"GPU: {placement}");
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
            GpuModel.CheckSupported(file, config, placement.GpuLayers, placement.HeadOnGpu);

            gpu = new GpuBackend(device, config, options.MaxBatch, hog);
            hog = null; // owned by the backend now
            if (placement.DmlAttention)
            {
                gpu.Kernels.DmlAttention = new DmlAttention(device, config.HeadCount, config.HeadCountKv,
                    config.HeadDim, options.AttentionOptions(config, placement.GpuLayers, placement));
            }
            if (po.DmlAttention != DmlAttentionMode.Off)
            {
                log($"GPU: prefill attention: {placement.DmlAttentionText}");
            }
            cpu = new CpuBackend(config, threads);
            int n = placement.GpuLayers;
            if (config.IsMoe && placement.ExpertSource == ExpertSource.Arena)
            {
                store = CreateStore(file, config, placement, po.Prefetch, cpu, log);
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
                }, n, store);
            }
            // Same request list as the planner's arena simulation, so chunks are sized the way it assumed.
            IEnumerable<ulong> requests = inventory.LayerArenaRequests!.Take(n).SelectMany(r => r);
            if (placement.HeadOnGpu)
            {
                requests = requests.Concat(inventory.HeadArenaRequests!);
            }
            ulong[] requestList = requests.ToArray();
            gpu.Weights.ExpectedBytes = requestList.Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));
            ulong plannedArena = GpuArena.Simulate(requestList);

            if (placement.StreamBytes > 0)
            {
                stream = TryCreateStream(gpu, cpu, file, placement, options.ContextSize, log);
            }
            var attn = new IAttentionBlock[config.LayerCount];
            var ffn = new IBlockExecutor[config.LayerCount];
            for (int i = 0; i < config.LayerCount; i++)
            {
                bool onGpu = i < n;
                if (config.IsQwen4)
                {
                    attn[i] = onGpu ? GpuQwen4Blocks.CreateAttention(gpu, file, i) : Qwen4Blocks.CreateAttention(cpu, file, i);
                    built.Add(attn[i]);
                    ffn[i] = onGpu ? GpuQwen4Blocks.CreateFfn(gpu, moe!, file, i) : Qwen4Blocks.CreateFfn(cpu, file, i, store);
                    built.Add(ffn[i]);
                    continue;
                }
                attn[i] = (config.IsHybrid, onGpu) switch
                {
                    (true, true) => GpuQwen35Blocks.Create(gpu, file, i),
                    (true, false) => Qwen35Blocks.CreateCpu(cpu, file, i),
                    (false, true) => new GpuAttnBlock(gpu, file, i),
                    _ => new CpuAttnBlock(cpu, file, i),
                };
                built.Add(attn[i]);
                ffn[i] = (config.IsMoe, onGpu) switch
                {
                    (true, true) when config.HasSharedExpert =>
                        new GpuSharedExpertBlock(gpu, file, i, new GpuMoeBlock(gpu, moe!, file, i)),
                    (true, false) when config.HasSharedExpert =>
                        new CpuSharedExpertBlock(cpu, file, i, new CpuMoeBlock(cpu, file, i, store)),
                    (true, true) => new GpuMoeBlock(gpu, moe!, file, i),
                    (true, false) => new CpuMoeBlock(cpu, file, i, store),
                    (false, true) => new GpuFfnBlock(gpu, file, i),
                    _ => new CpuFfnBlock(cpu, file, i),
                };
                built.Add(ffn[i]);
                if (!onGpu && stream is not null)
                {
                    attn[i] = new StreamedAttnBlock(attn[i], stream);
                    ffn[i] = new StreamedFfnBlock(ffn[i], stream);
                }
            }
            IOutputHead head = (config.IsQwen4, placement.HeadOnGpu) switch
            {
                (true, true) => new GpuQwen4Head(gpu, file),
                (true, false) => new CpuQwen4Head(cpu, file),
                (false, true) => new GpuOutputHead(gpu, file),
                _ => new CpuOutputHead(cpu, file),
            };
            built.Add(head);
            // Wait for the weight uploads before the first forward (and to surface errors here).
            device.Flush("load");
            (ulong usage, ulong budget, _) = device.VideoMemory();
            log($"GPU: uploaded {gpu.Weights.AllocatedBytes >> 20} MiB of weights" +
                (placement.ExpertVramBytes > 0 ? $" + {placement.ExpertVramBytes >> 20} MiB for experts" : "") +
                $"; video memory {usage >> 20}/{budget >> 20} MiB");
            foreach (string warning in GpuModel.LoadWarnings(gpu.Weights.ReservedBytes, plannedArena, usage, budget))
            {
                log("warning: " + warning);
            }
            // Disposal order: blocks (by the Transformer), then the MoE state, the CPU backend, the GPU backend (device last).
            var owned = new List<IDisposable>();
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
            IEmbedding embedding = config.IsQwen4 ? new CpuQwen4Embedding(file, config) : new CpuEmbedding(file);
            return new Transformer(config, embedding, attn, ffn, head, options.MaxBatch, owned.ToArray())
            {
                ExpertStats = moe?.Stats ?? store?.Stats,
            };
        }
        catch
        {
            foreach (IDisposable d in built)
            {
                d.Dispose();
            }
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
            throw;
        }
    }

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
    /// model (null = experts from the mmap).</summary>
    public static Transformer CreateCpu(GgufFile file, ModelConfig config, int threads, int maxBatch,
        Func<CpuBackend, ExpertStore?>? createStore = null)
    {
        if (config.IsQwen4)
        {
            return CreateQwen4Cpu(file, config, threads, maxBatch, createStore);
        }
        var backend = new CpuBackend(config, threads);
        ExpertStore? store = null;
        var built = new List<IDisposable>();
        try
        {
            store = config.IsMoe ? createStore?.Invoke(backend) : null;
            var attn = new IAttentionBlock[config.LayerCount];
            var ffn = new IBlockExecutor[config.LayerCount];
            for (int i = 0; i < config.LayerCount; i++)
            {
                attn[i] = config.IsHybrid ? Qwen35Blocks.CreateCpu(backend, file, i) : new CpuAttnBlock(backend, file, i);
                built.Add(attn[i]);
                ffn[i] = !config.IsMoe ? new CpuFfnBlock(backend, file, i)
                    : config.HasSharedExpert
                        ? new CpuSharedExpertBlock(backend, file, i, new CpuMoeBlock(backend, file, i, store))
                        : new CpuMoeBlock(backend, file, i, store);
                built.Add(ffn[i]);
            }
            IDisposable[] owned = store is not null ? [store, backend] : [backend];
            return new Transformer(config, new CpuEmbedding(file), attn, ffn, new CpuOutputHead(backend, file), maxBatch,
                owned)
            {
                ExpertStats = store?.Stats,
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

    /// <summary>Qwen4 (qwen4exp) on the CPU: hyper-connection blocks, experts from the host expert arena when
    /// <paramref name="createStore"/> builds one (else the mmap), the n-gram table read from the mmap.</summary>
    private static Transformer CreateQwen4Cpu(GgufFile file, ModelConfig config, int threads, int maxBatch,
        Func<CpuBackend, ExpertStore?>? createStore)
    {
        var backend = new CpuBackend(config, threads);
        ExpertStore? store = null;
        var built = new List<IDisposable>();
        try
        {
            store = createStore?.Invoke(backend);
            var attn = new IAttentionBlock[config.LayerCount];
            var ffn = new IBlockExecutor[config.LayerCount];
            for (int i = 0; i < config.LayerCount; i++)
            {
                attn[i] = Qwen4Blocks.CreateAttention(backend, file, i);
                built.Add(attn[i]);
                ffn[i] = Qwen4Blocks.CreateFfn(backend, file, i, store);
                built.Add(ffn[i]);
            }
            IDisposable[] owned = store is not null ? [store, backend] : [backend];
            return new Transformer(config, new CpuQwen4Embedding(file, config), attn, ffn, new CpuQwen4Head(backend, file),
                maxBatch, owned)
            {
                ExpertStats = store?.Stats,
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

    /// <summary>Builds every block on the CPU, with the host expert arena when the CPU-only plan picks it.</summary>
    public static Transformer CreateCpu(GgufFile file, ModelConfig config, Options options)
    {
        Action<string> log = options.Log ?? (_ => { });
        return CreateCpu(file, config, options.Threads, options.MaxBatch, cpu =>
        {
            if (options.Placement.ExpertSource == ExpertSource.Mmap)
            {
                return null;
            }
            PlacementPlan plan = PlanCpu(file, options).Plan;
            return plan.ExpertSource == ExpertSource.Arena
                ? CreateStore(file, config, plan, options.Placement.Prefetch, cpu, log)
                : null;
        });
    }

    /// <summary>The host expert arena of a plan whose expert source is the arena.</summary>
    public static ExpertStore CreateStore(GgufFile file, ModelConfig config, PlacementPlan plan, PrefetchMode prefetch,
        CpuBackend cpu, Action<string> log)
    {
        var store = new ExpertStore(file, config, new ExpertStoreOptions
        {
            Slots = plan.ArenaSlots,
            Prefetch = prefetch,
            // Uncalibrated: unknown (0), so auto prefetch stays off with a note instead of judging a default rate.
            SsdBandwidth = plan.CostModel.SsdCalibrated ? plan.CostModel.SsdRandomBandwidth : 0,
            Log = log,
        }, cpu: cpu);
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
