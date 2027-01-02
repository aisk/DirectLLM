using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

// ModelBuilder: planning (the one path loading and dllm plan share) and the speculation choices it plans for.
internal static partial class ModelBuilder
{
    /// <summary>Probes and plans without loading weights, the way a build with these options would: on the GPU (a
    /// device of the configured adapter, after the VRAM hog) when <paramref name="gpu"/>, else the CPU-only plan. The
    /// plan is solved when <see cref="PlanReport.Plan"/> is read.</summary>
    internal static PlanReport Plan(GgufFile file, Options options, bool gpu)
    {
        if (!gpu)
        {
            return PlanCpu(file, options);
        }
        DebugOptions po = options.Debug;
        using var device = new GpuDevice(options.DeviceOptions(ModelArchitectures.ReadConfig(file)));
        using IDisposable? hog = po.VramHog > 0 ? device.HoldVideoMemory((ulong)po.VramHog) : null;
        return Plan(file, options, device);
    }

    /// <summary>Probes <paramref name="device"/> (after any hog it holds) for the GPU placement.</summary>
    internal static PlanReport Plan(GgufFile file, Options options, GpuDevice device) =>
        WithReturnedMemory(options, () => PlanOnDevice(file, options, device));

    /// <summary><paramref name="plan"/>, which probes; once more when the context is short and memory has come back since
    /// (<see cref="Options.MemoryCameBack"/>). Then tells the load about the context.</summary>
    private static PlanReport WithReturnedMemory(Options options, Func<PlanReport> plan)
    {
        PlanReport report = plan();
        if (options is not { AutoContext: true, OnContextChosen: { } told })
        {
            return report;
        }
        if (report.ShortContext is not null && options.MemoryCameBack?.Invoke() == true)
        {
            report = plan();
        }
        told(report.ShortContext);
        return report;
    }

    private static PlanReport PlanOnDevice(GgufFile file, Options options, GpuDevice device)
    {
        int threads = options.Threads > 0 ? options.Threads : CpuThreadPool.DefaultThreads;
        Selection.KernelChoices kernels = ResolveKernels(device, options);
        // Q4_0 matrices are sized as the load stores them: planar where DirectML runs their GEMMs.
        var inventory = options.Inventory(file, kernels.Paths.Q4Planar && device.HasDml);
        if (device.HasDml)
        {
            // The DirectML GEMMs' descriptors where a GEMM path chose DirectML, before the probe counts the free VRAM.
            device.ReserveDmlDescriptors(options.DmlDescriptors(inventory.Config, kernels.Paths));
        }
        HardwareInfo hw = HardwareInfo.Probe(device, threads, file.Path, options.Debug.Kmt, options.CalibrationDirectory,
            options.RebuildHeld);
        hw = hw with
        {
            // The prefill GEMM rate and the decode readback of the paths this load runs.
            Kernels = kernels,
            Cost = hw.Cost with
            {
                GpuGemmPathScale = kernels.GemmPathScale, ReadbackSavedSeconds = kernels.ReadbackSavedSeconds,
            },
            DmlGemmBytes = device.HasDml ? DmlGemmBytes(inventory.Config, kernels) : 0,
        };
        if (ProbeForTest.Value is { } fix)
        {
            hw = fix(hw);
        }
        hw = options.Limit(hw);
        // DirectML attention, where the attn-prefill kernel path chose it, is probed per context: its reservation
        // grows with the keys.
        var probed = new Dictionary<int, HardwareInfo>();
        HardwareInfo At(int context) => hw.Kernels.Paths.PrefillAttention != PrefillAttentionPath.Dml ||
            inventory.Config.Kv != Model.KvFormats.F16 ? hw
            : probed.TryGetValue(context, out HardwareInfo? h) ? h
            : probed[context] = hw.WithDmlAttention(device, inventory.Config, context);
        return PlanGpu(inventory, options, At);
    }

    /// <summary>VRAM the DirectML GEMMs of a load reserve (<see cref="Gpu.DmlGemm.EstimateBytes"/>) for the largest
    /// matrix of a layer (the FFN's, or the attention's), 0 when no GEMM path chose DirectML.</summary>
    internal static ulong DmlGemmBytes(ModelConfig c, Selection.KernelChoices kernels)
    {
        if (!kernels.Paths.UsesDmlGemm)
        {
            return 0;
        }
        int width = Math.Max(Math.Max(c.EmbeddingLength, c.QDim), c.FeedForwardLength);
        long elements = (long)Math.Max(c.EmbeddingLength, c.QDim) * Math.Max(c.FeedForwardLength, c.QDim);
        return Gpu.DmlGemm.EstimateBytes(width, elements, kernels.Paths.Q4Planar);
    }

    /// <summary>The kernel paths of a load on <paramref name="device"/>: the debug keys, then the adapter's cached
    /// kernel calibration, the <see cref="AdapterDefaults"/> row and the priors (<see cref="Selection.KernelChoices.Resolve"/>).</summary>
    internal static Selection.KernelChoices ResolveKernels(GpuDevice device, Options options) =>
        Selection.KernelChoices.Resolve(device.Caps, device.AdapterName, device.AdapterId, options.Debug,
            Selection.KernelStore.Read(Selection.KernelStore.KeyFor(device), options.CalibrationDirectory),
            Selection.KernelSelectors.StampsOf(device));

    /// <summary>The GPU plan of <paramref name="inventory"/> on the hardware <paramref name="at"/> gives for a context
    /// size: the MTP choice, then the context and batch when the options leave them to the plan. Where
    /// <see cref="PlanOptions.MtpOnGpuOnly"/> holds, those two are chosen without the draft head, which then joins that plan
    /// (<see cref="PlacementSolver.WithDraftHead"/>); beside a trunk with CPU layers, and where that gives the longer context,
    /// they are chosen with it.</summary>
    private static PlanReport PlanGpu(ModelInventory inventory, Options options, Func<int, HardwareInfo> at)
    {
        bool wanted = WantsMtp(ModelArchitectures.Of(inventory.Config), inventory.Config, options.Speculation, gpu: true);
        PlanOptions o = options.PlanOptions with
        {
            Mtp = options.GpuMtp && options.Debug.GpuMtp && wanted,
            MtpOnGpuOnly = wanted && options.Debug.GpuMtp && options.Speculation.Mode == SpeculativeMode.Auto,
            NoMtpNote = options.NoMtpNote,
            Speculation = PlannedSpeculation(inventory.Config, options.Speculation, gpu: true),
        };
        PlanOptions ContextAndBatch(Func<int, HardwareInfo> on, PlanOptions o)
        {
            if (options.AutoContext && options.AutoTarget is null && options.AutoBatch)
            {
                // Both left to the plan: the context and the batch weighed together on the reference turn.
                (int context, int batch, string note) = PlacementSolver.ChooseContextAndBatch(inventory, on, o, options.ContextSize);
                return o with { ContextSize = context, ContextNote = note, MaxBatch = batch };
            }
            PlanOptions chosen = ChooseContext(inventory, options, on, o);
            return options.AutoBatch
                ? chosen with { MaxBatch = PlacementSolver.ChooseBatch(inventory, on(chosen.ContextSize), chosen) }
                : chosen;
        }
        PlanOptions Choose(Func<int, HardwareInfo> on)
        {
            PlanOptions planned = ContextAndBatch(on, o);
            if (o.MtpOnGpuOnly)
            {
                PlanOptions off = ContextAndBatch(on, o with { Mtp = false, MtpOnGpuOnly = false, Speculation = null });
                // The rules of a context measure it against the plan at the floor, which is slower with the head: planned with
                // it a longer context can pass them all, and the longer context wins.
                if (planned.ContextSize <= off.ContextSize && PlacementSolver.WithDraftHead(inventory, on(off.ContextSize), off, o,
                        options.AutoContext ? options.AutoReadSeconds : null) is { } joined)
                {
                    return joined;
                }
            }
            return planned;
        }
        PlanOptions chosen = Choose(at);
        string? shortContext = WhyShort(options, at, chosen.ContextSize, on => Choose(on).ContextSize);
        return new PlanReport(inventory, at(chosen.ContextSize), chosen) { ShortContext = shortContext };
    }

    /// <summary>For a load that asks (<see cref="Options.OnContextChosen"/>): the warning that little free memory made its
    /// automatic context <paramref name="context"/> short. <paramref name="choose"/>: the context chosen on other
    /// hardware.</summary>
    private static string? WhyShort(Options options, Func<int, HardwareInfo> at, int context, Func<Func<int, HardwareInfo>, int> choose) =>
        options is { AutoContext: true, OnContextChosen: not null }
            ? ShortContext.Warning(at(context), context, Math.Min(options.AutoTarget ?? options.ContextSize, options.ContextSize),
                on => choose(ctx => on(at(ctx))))
            : null;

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
    internal static PlanReport PlanCpu(GgufFile file, Options options) => WithReturnedMemory(options, () =>
    {
        HardwareInfo hw = options.Limit(HardwareInfo.Probe(null, options.Threads, file.Path, calibrationDirectory: options.CalibrationDirectory,
            rebuildHeld: options.RebuildHeld));
        return PlanCpu(options.Inventory(file), options, hw);
    });

    internal static PlanReport PlanCpu(ModelInventory inventory, Options options, HardwareInfo hw)
    {
        options = options with { AutoBatch = false }; // a CPU build keeps its batch
        PlanOptions o = options.CpuPlanOptions with
        {
            Speculation = PlannedSpeculation(inventory.Config, options.Speculation, gpu: false),
        };
        PlanOptions chosen = ChooseContext(inventory, options, _ => hw, o);
        return new PlanReport(inventory, hw, chosen)
        {
            ShortContext = WhyShort(options, _ => hw, chosen.ContextSize, on => ChooseContext(inventory, options, on, o).ContextSize),
        };
    }

    /// <summary><paramref name="o"/> with the context the plan chooses when the options leave it to the plan: plain
    /// auto (<see cref="PlacementSolver.ChooseContext"/>) or <c>auto:N</c> (<see cref="PlacementSolver.ChooseAgentContext"/>,
    /// which may also turn off what it gave up).</summary>
    private static PlanOptions ChooseContext(ModelInventory inventory, Options options, Func<int, HardwareInfo> at,
        PlanOptions o)
    {
        if (!options.AutoContext)
        {
            return o;
        }
        if (options.AutoTarget is { } target)
        {
            return PlacementSolver.ChooseAgentContext(inventory, at, o, options.ContextSize, target, options.AutoReadSeconds, options.AutoBatch);
        }
        (int context, string note) = PlacementSolver.ChooseContext(inventory, at, o, options.ContextSize);
        return o with { ContextSize = context, ContextNote = note };
    }

    /// <summary><paramref name="options"/> with the context of the CPU-only plan when the plan chooses it.</summary>
    internal static Options ResolveCpuContext(GgufFile file, Options options)
    {
        if (!options.AutoContext)
        {
            return options;
        }
        return options.WithPlan(PlanCpu(file, options).Options, gpu: false);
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
}
