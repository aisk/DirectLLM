using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;

namespace DirectLLM.Gpu;

/// <summary>Builds a <see cref="Transformer"/> from a <see cref="PlacementPlan"/>: a GPU prefix of layers and a CPU
/// suffix (static placement, device-owned KV). Weights for GPU layers are uploaded once into VRAM arenas; MoE layers
/// on the GPU keep their routed experts resident, in a slot cache, or on the CPU, as planned.</summary>
public static class GpuModel
{
    /// <summary>Fraction of the free VRAM budget the planner may use.</summary>
    public const double BudgetFraction = PlacementSolver.BudgetFraction;

    /// <summary>Free VRAM the planner always leaves (see <see cref="HardwareInfo.UsableVram"/>).</summary>
    public const ulong ReserveBytes = PlacementSolver.ReserveBytes;

    public sealed record Options
    {
        /// <summary>Layers on the GPU; -1 = all (reduced automatically when they do not fit).</summary>
        public int GpuLayers { get; init; } = -1;

        public int AdapterIndex { get; init; } = -1;

        /// <summary>VRAM to occupy before planning, to simulate a smaller card.</summary>
        public long VramHog { get; init; }

        public int MaxBatch { get; init; } = 256;

        public int ContextSize { get; init; } = 4096;

        public int Threads { get; init; }

        /// <summary>Force the expert mode of GPU MoE layers (null = planner).</summary>
        public ExpertMode? ExpertMode { get; init; }

        /// <summary>Cap on expert cache slots (0 = as many as fit).</summary>
        public int MaxExpertSlots { get; init; }

        public ExpertMissPolicy DecodeMissPolicy { get; init; } = ExpertMissPolicy.Cpu;

        public ExpertMissPolicy PrefillMissPolicy { get; init; } = ExpertMissPolicy.Upload;

        public Action<string>? Log { get; init; }

        /// <summary>Sessions whose KV caches the plan reserves VRAM for.</summary>
        public int Sessions { get; init; } = 1;

        /// <summary>Host copy of the routed experts (see <see cref="PlanOptions.ExpertSource"/>).</summary>
        public ExpertSource ExpertSource { get; init; } = ExpertSource.Auto;

        /// <summary>Host RAM for the expert arena (0 = automatic).</summary>
        public long RamBudget { get; init; }

        public PrefetchMode Prefetch { get; init; } = PrefetchMode.Auto;

        public PlanOptions PlanOptions => new()
        {
            ExpertSource = ExpertSource,
            RamBudget = RamBudget,
            Sessions = Sessions,
            GpuLayers = GpuLayers,
            ContextSize = ContextSize,
            MaxBatch = MaxBatch,
            ExpertMode = ExpertMode,
            MaxExpertSlots = MaxExpertSlots,
            DecodeMissPolicy = DecodeMissPolicy,
        };
    }

    /// <summary>Probes the device (after the hog), plans, and returns the plan without loading weights.</summary>
    public static PlacementPlan Plan(GgufFile file, Options options, GpuDevice device) =>
        PlacementSolver.Solve(ModelInventory.FromGguf(file), HardwareInfo.Probe(device, options.Threads, file.Path),
            options.PlanOptions);

    /// <summary>Plans and builds. Returns null when the plan puts nothing on the GPU or (with
    /// <paramref name="onlyIfFaster"/>) when the cost model says the CPU is faster; the device is released then.</summary>
    public static Transformer? Create(GgufFile file, ModelConfig config, Options options, out PlacementPlan placement,
        bool onlyIfFaster = false)
    {
        Action<string> log = options.Log ?? (_ => { });
        int threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
        var device = new GpuDevice(new GpuDeviceOptions { AdapterIndex = options.AdapterIndex });
        IDisposable? hog = null;
        GpuBackend? gpu = null;
        CpuBackend? cpu = null;
        GpuMoeShared? moe = null;
        ExpertStore? store = null;
        var built = new List<IDisposable>();
        try
        {
            if (options.VramHog > 0)
            {
                hog = device.HoldVideoMemory((ulong)options.VramHog);
            }
            var inventory = ModelInventory.FromGguf(file);
            placement = PlacementSolver.Solve(inventory, HardwareInfo.Probe(device, threads, file.Path),
                options.PlanOptions);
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
            for (int i = 0; i < placement.GpuLayers; i++)
            {
                CheckLayerTypes(file, config, i);
            }
            if (placement.HeadOnGpu)
            {
                // Checked before any upload, so an unsupported head fails fast instead of after loading every layer.
                GgufTensor headTensor = file.FindTensor("output.weight") ?? file.GetTensor("token_embd.weight");
                GpuWeight.CheckSupported(headTensor, config.EmbeddingLength);
                if (headTensor.Ne(1) < config.VocabSize)
                {
                    throw new InvalidDataException(
                        $"{headTensor.Name} has {headTensor.Ne(1)} rows, vocabulary has {config.VocabSize}");
                }
            }

            gpu = new GpuBackend(device, config, options.MaxBatch, hog);
            hog = null; // owned by the backend now
            cpu = new CpuBackend(config, threads);
            int n = placement.GpuLayers;
            if (config.IsMoe && placement.ExpertSource == ExpertSource.Arena)
            {
                store = CreateStore(file, config, placement, options.Prefetch, cpu, log);
            }
            if (config.IsMoe)
            {
                moe = new GpuMoeShared(gpu, cpu, file, new GpuMoeOptions
                {
                    Mode = placement.ExpertMode,
                    CacheSlots = placement.ExpertSlots,
                    DecodeMissPolicy = options.DecodeMissPolicy,
                    PrefillMissPolicy = options.PrefillMissPolicy,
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

            var attn = new IAttentionBlock[config.LayerCount];
            var ffn = new IBlockExecutor[config.LayerCount];
            for (int i = 0; i < config.LayerCount; i++)
            {
                bool onGpu = i < n;
                attn[i] = onGpu ? new GpuAttnBlock(gpu, file, i) : new CpuAttnBlock(cpu, file, i);
                built.Add(attn[i]);
                ffn[i] = (config.IsMoe, onGpu) switch
                {
                    (true, true) => new GpuMoeBlock(gpu, moe!, file, i),
                    (true, false) => new CpuMoeBlock(cpu, file, i, store),
                    (false, true) => new GpuFfnBlock(gpu, file, i),
                    _ => new CpuFfnBlock(cpu, file, i),
                };
                built.Add(ffn[i]);
            }
            IOutputHead head = placement.HeadOnGpu ? new GpuOutputHead(gpu, file) : new CpuOutputHead(cpu, file);
            built.Add(head);
            // Wait for the weight uploads before the first forward (and to surface errors here).
            device.Flush("load");
            (ulong usage, ulong budget, _) = device.VideoMemory();
            log($"GPU: uploaded {gpu.Weights.AllocatedBytes >> 20} MiB of weights" +
                (placement.ExpertVramBytes > 0 ? $" + {placement.ExpertVramBytes >> 20} MiB for experts" : "") +
                $"; video memory {usage >> 20}/{budget >> 20} MiB");
            foreach (string warning in LoadWarnings(gpu.Weights.ReservedBytes, plannedArena, usage, budget))
            {
                log("warning: " + warning);
            }
            // Disposal order: blocks (by the Transformer), then the MoE state, the CPU backend, the GPU backend (device last).
            var owned = new List<IDisposable>();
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
            return new Transformer(config, new CpuEmbedding(file), attn, ffn, head, options.MaxBatch, owned.ToArray())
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

    /// <summary>Checks after loading: the weight arena against the plan's simulation, and video memory usage against
    /// the budget (over budget, Windows demotes resources to system memory: a silent performance cliff).</summary>
    internal static IEnumerable<string> LoadWarnings(ulong arenaReserved, ulong arenaPlanned, ulong usage, ulong budget)
    {
        if (arenaReserved > arenaPlanned)
        {
            yield return $"the weight arena reserved {arenaReserved >> 20} MiB, the plan assumed {arenaPlanned >> 20} MiB";
        }
        if (budget > 0 && usage > budget)
        {
            yield return $"video memory usage {usage >> 20} MiB exceeds the budget of {budget >> 20} MiB; Windows " +
                         "may move resources to system memory (slow). Use fewer --gpu-layers or a smaller context";
        }
    }

    private static void CheckLayerTypes(GgufFile file, ModelConfig config, int layer)
    {
        string p = $"blk.{layer}.";
        var names = new List<string> { "attn_q", "attn_k", "attn_v", "attn_output" };
        names.AddRange(config.IsMoe ? ["ffn_gate_inp"] : ["ffn_gate", "ffn_up", "ffn_down"]);
        foreach (string n in names)
        {
            GgufTensor t = file.GetTensor(p + n + ".weight");
            GpuWeight.CheckSupported(t, checked((int)t.Ne(0)));
        }
    }
}
