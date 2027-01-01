using DirectLLM.Gpu;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Runtime;

/// <summary>What the planner knows about the machine.</summary>
internal sealed record HardwareInfo
{
    public string Adapter { get; init; } = "none";

    /// <summary>PCI id of the adapter (<see cref="GpuDevice.AdapterId"/>), for <see cref="AdapterDefaults"/>.</summary>
    public string? AdapterId { get; init; }

    /// <summary>What the adapter reports about itself (<see cref="GpuDevice.Caps"/>); null without a GPU.</summary>
    public DeviceCaps? Caps { get; init; }

    /// <summary>The kernel paths a load on this device uses (<see cref="Selection.KernelChoices.Resolve"/>);
    /// <see cref="Selection.KernelChoices.None"/> without a GPU.</summary>
    public Selection.KernelChoices Kernels { get; init; } = Selection.KernelChoices.None;

    /// <summary>The adapter's hardware-dependent defaults.</summary>
    public AdapterValues Defaults => AdapterDefaults.For(GpuAvailable ? Adapter : null, AdapterId);
    public bool GpuAvailable { get; init; }

    /// <summary>The adapter has a unified memory architecture (integrated GPU, <see cref="GpuDevice.IsUma"/>).</summary>
    public bool Uma { get; init; }

    /// <summary>DXGI local budget and current usage (0 when unknown).</summary>
    public ulong VramBudget { get; init; }
    public ulong VramUsage { get; init; }
    public ulong DedicatedVram { get; init; }

    /// <summary>Dedicated memory in use on the adapter by all processes (PDH <c>GPU Adapter Memory</c>; null =
    /// unknown). The DXGI budget does not subtract what other processes hold (docs/design-memory.md, "DXGI does not
    /// report demotion").</summary>
    public ulong? AdapterDedicatedUsed { get; init; }

    /// <summary>Bytes of this process's high-priority buffers in system memory when the hardware was probed (D3DKMT;
    /// null = not readable). A load compares its own figure with it (<see cref="ModelBuilder.CheckPlacedInVram"/>).</summary>
    public ulong? DemotedCritical { get; init; }

    /// <summary>The share of the free DXGI budget the plan may use (debug key vram-budget-share); null = by
    /// what can be read (<see cref="EffectiveBudgetShare"/>).</summary>
    public double? BudgetShare { get; init; }

    /// <summary>The share in effect: <see cref="BudgetShare"/>, else
    /// <see cref="PlacementSolver.BudgetFractionWithPhysical"/> where the physically free VRAM and the demoted bytes are
    /// both known, else <see cref="PlacementSolver.BudgetFraction"/>.</summary>
    public double EffectiveBudgetShare => BudgetShare ?? (PhysicalFree is not null && DemotedCritical is not null
        ? PlacementSolver.BudgetFractionWithPhysical
        : PlacementSolver.BudgetFraction);

    /// <summary>VRAM DirectLLM may use at most (0 = no limit): <c>--vram-limit</c>.</summary>
    public ulong VramLimit { get; init; }

    /// <summary>VRAM left to other programs below the physically free figure (null = <see cref="DefaultVramMargin"/>):
    /// the planned <c>--vram-reserve</c>.</summary>
    public ulong? VramReserve { get; init; }

    public ulong RamAvailable { get; init; }
    public ulong RamTotal { get; init; }

    /// <summary>RAM the plan may count on for host-read weights (0 = no limit): <c>--ram-limit</c>.</summary>
    public ulong RamLimit { get; init; }

    /// <summary>One line: free and total RAM, and the limit when one is set.</summary>
    public string DescribeRam()
    {
        static string G(ulong b) => $"{b / (double)(1UL << 30):F2} GiB";
        return $"RAM {G(RamAvailable)} free of {G(RamTotal)}" + (RamLimit > 0 ? $"; weights limited to {G(RamLimit)}" : "");
    }

    /// <summary>Inputs of the decode cost model: measured (<see cref="CostCalibration"/>) or the defaults.</summary>
    public CostModel Cost { get; init; } = CostModel.Default;

    /// <summary>Why DirectML prefill attention cannot run on this device (null = it can). Unknown hardware (the
    /// default) cannot; <see cref="WithDmlAttention"/> probes it.</summary>
    public string? DmlAttentionUnsupported { get; init; } = "not probed";

    /// <summary>Execution temporary + persistent bytes DirectML reported for the largest attention pass of each row
    /// cap, keyed by (rows, keys); missing shapes use <see cref="DmlAttention.EstimateTemporaryBytes"/>.</summary>
    public IReadOnlyDictionary<(int Rows, int Keys), ulong>? DmlAttentionBytes { get; init; }

    /// <summary>This info with DirectML attention probed on <paramref name="device"/> for <paramref name="c"/>'s
    /// heads: support (feature level 6.3, a probe graph compiles) and the bytes DirectML reports for the largest pass
    /// of every row cap the planner may pick at <paramref name="contextSize"/> keys. Compiling allocates nothing and takes about a millisecond per shape.
    /// Only a load whose kernel paths chose DirectML attention (selector <c>attn-prefill</c>) probes.</summary>
    public HardwareInfo WithDmlAttention(GpuDevice? device, Model.ModelConfig c, int contextSize)
    {
        if (device is null)
        {
            return this with { DmlAttentionUnsupported = "no GPU" };
        }
        string? why = DmlAttention.Unsupported(device, c.HeadCount, c.HeadCountKv, c.HeadDim);
        if (why is not null)
        {
            return this with { DmlAttentionUnsupported = why };
        }
        var bytes = new Dictionary<(int, int), ulong>();
        int capacity = PlacementSolver.DmlKeyCapacity(c, contextSize);
        int keys = DmlAttention.KeyBucket(capacity, capacity);
        foreach (int rows in PlacementSolver.DmlRowLadder)
        {
            if (DmlAttention.MeasureBytes(device, c.HeadCount, c.HeadCountKv, c.HeadDim, rows, keys) is { } b)
            {
                bytes[(rows, keys)] = b;
            }
        }
        return this with { DmlAttentionUnsupported = null, DmlAttentionBytes = bytes };
    }

    /// <summary>VRAM the DirectML GEMMs take (<see cref="DmlGemm"/>: output scratch and graph temporaries), when a
    /// <c>dml-gemm</c> kernel path chose DirectML; 0 otherwise. Taken off <see cref="UsableVram"/>.</summary>
    public ulong DmlGemmBytes { get; init; }

    /// <summary>The bound on VRAM that DXGI's budget gives: min(<see cref="EffectiveBudgetShare"/> of the free budget,
    /// free - 512 MiB). Filling the budget makes Windows demote resources to system memory (measured: 6 vs 10 tok/s), a cliff
    /// rather than an error.</summary>
    public ulong BudgetBound
    {
        get
        {
            ulong free = VramBudget > 0 ? (VramBudget > VramUsage ? VramBudget - VramUsage : 0) : DedicatedVram;
            return Math.Min((ulong)(free * EffectiveBudgetShare),
                free > PlacementSolver.ReserveBytes ? free - PlacementSolver.ReserveBytes : 0);
        }
    }

    /// <summary>Dedicated memory no process holds (null = unknown, or a UMA adapter whose "dedicated" memory is not
    /// what it allocates from).</summary>
    public ulong? PhysicalFree => AdapterDedicatedUsed is { } used && DedicatedVram > 0 && !Uma
        ? DedicatedVram - Math.Min(used, DedicatedVram)
        : null;

    /// <summary>VRAM free now: physically, or by DXGI's budget where that is not known.</summary>
    public ulong FreeVram => PhysicalFree ?? (VramBudget > VramUsage ? VramBudget - VramUsage : 0);

    /// <summary>RAM that a PC of <paramref name="total"/> bytes has free with few programs open, on the careful side: 60%, and
    /// all but 6 GiB for Windows where that is less (9.6 of 16 GiB, 19.2 of 32, 2 of 8).</summary>
    public static ulong IdleRam(ulong total) => Math.Min((ulong)(total * 0.6), total > 6UL << 30 ? total - (6UL << 30) : 0);

    /// <summary>This machine with the memory free that it has when idle, at least: <see cref="IdleRam"/>
    /// (<paramref name="ram"/>), and the VRAM but for 1 GiB and what this process holds (<paramref name="vram"/>).</summary>
    public HardwareInfo Idle(bool ram, bool vram)
    {
        HardwareInfo hw = ram && RamAvailable > 0 ? this with { RamAvailable = Math.Max(RamAvailable, IdleRam(RamTotal)) } : this;
        if (!vram || !GpuAvailable || Uma || DedicatedVram <= 1UL << 30)
        {
            return hw;
        }
        return hw with
        {
            VramBudget = VramBudget > 0 ? Math.Max(VramBudget, DedicatedVram - (1UL << 30)) : 0,
            AdapterDedicatedUsed = AdapterDedicatedUsed is { } used ? Math.Min(used, (1UL << 30) + VramUsage) : null,
        };
    }

    /// <summary>The margin kept below the physically free VRAM: max(512 MiB, 5% of the card). It covers what other
    /// programs allocate between two governor checks (a browser tab, DWM resizing its surfaces: hundreds of MiB), not
    /// a steady state: the governor corrects mistakes at run time (docs/design-memory.md, "Initial sizing"), so a large
    /// fixed reserve would only cost speed on every run. Strata keeps 15% of the free memory and ds4 8 GiB because
    /// they never adapt after load; llama.cpp's --fit keeps 1 GiB per device. 5% of a 16 GB card is 819 MiB.</summary>
    public static ulong DefaultVramMargin(ulong dedicated) => Math.Max(512UL << 20, dedicated / 20);

    /// <summary>The margin in effect: <see cref="VramReserve"/> or <see cref="DefaultVramMargin"/>.</summary>
    public ulong VramMargin => VramReserve ?? DefaultVramMargin(DedicatedVram);

    /// <summary>The bound the physically free VRAM gives (null = unknown): free - <see cref="VramMargin"/>.</summary>
    public ulong? PhysicalBound => PhysicalFree is { } free ? (free > VramMargin ? free - VramMargin : 0) : null;

    /// <summary>VRAM the planner may fill: the smallest of <see cref="BudgetBound"/>, <see cref="PhysicalBound"/> and
    /// <see cref="VramLimit"/> (minus what this process already uses); <see cref="VramBoundBy"/> names it.</summary>
    public ulong UsableVram => Bounds().Min(b => b.Bytes) is var usable && usable > DmlGemmBytes ? usable - DmlGemmBytes : 0;

    /// <summary>Which bound limits <see cref="UsableVram"/>.</summary>
    public VramBound VramBoundBy => Bounds().MinBy(b => b.Bytes).Bound;

    private IEnumerable<(VramBound Bound, ulong Bytes)> Bounds()
    {
        yield return (VramBound.Budget, BudgetBound);
        if (PhysicalBound is { } p)
        {
            yield return (VramBound.PhysicalFree, p);
        }
        if (VramLimit > 0)
        {
            yield return (VramBound.Limit, VramLimit > VramUsage ? VramLimit - VramUsage : 0);
        }
    }

    /// <summary>One line: budget, physically free and the bound the plan uses.</summary>
    public string DescribeVram()
    {
        static string G(ulong b) => $"{b / (double)(1UL << 30):F2} GiB";
        string physical = PhysicalFree is { } free
            ? $", physically free {G(free)} (all processes use {G(AdapterDedicatedUsed!.Value)} of {G(DedicatedVram)})"
            : ", physically free unknown";
        string bound = VramBoundBy switch
        {
            VramBound.PhysicalFree => $"physically free - {VramMargin >> 20} MiB margin",
            VramBound.Limit => $"the VRAM limit of {VramLimit / (double)(1UL << 30):F2} GiB",
            _ => "the DXGI budget",
        };
        string dml = DmlGemmBytes > 0 ? $" after {DmlGemmBytes >> 20} MiB for DirectML GEMMs" : "";
        return $"VRAM budget {G(VramBudget)} (used {G(VramUsage)}){physical}; usable {G(UsableVram)}{dml}, bound by {bound}";
    }

    /// <summary>Tests: replaces the RAM reading of <see cref="Probe"/> (in this async flow).</summary>
    internal static readonly AsyncLocal<Func<SystemMemory.Info>?> RamForTest = new();

    /// <summary>Probes RAM, and VRAM through <paramref name="device"/> (after any hog it holds), and loads the cached
    /// calibration for this device and <paramref name="threads"/> CPU threads (0 = default), if any, with the SSD
    /// rates of the volume holding <paramref name="modelPath"/> (when measured there), from
    /// <paramref name="calibrationDirectory"/> (null: the process's, <see cref="CachePaths.Default"/>).
    /// <paramref name="rebuildHeld"/>: a rebuild, with the bytes of parked conversations and of the sessions' copies the
    /// engine holds; the free RAM then counts them and the model's mapped pages
    /// (<see cref="SystemMemory.Info.AvailableForRebuild"/>).</summary>
    public static HardwareInfo Probe(GpuDevice? device, int threads = 0, string? modelPath = null, bool kmt = true,
        string? calibrationDirectory = null, ulong? rebuildHeld = null)
    {
        SystemMemory.Info ram = RamForTest.Value?.Invoke() ?? SystemMemory.Query();
        (ulong avail, ulong total) = (rebuildHeld is { } held ? ram.AvailableForRebuild(held) : ram.Available, ram.Total);
        CostModel cost = CostCalibration.WithSsdOf(
            CostCalibration.LoadOrDefault(device, threads > 0 ? threads : Cpu.CpuThreadPool.DefaultThreads,
                calibrationDirectory), modelPath, calibrationDirectory);
        if (device is null)
        {
            return new HardwareInfo { RamAvailable = avail, RamTotal = total, Cost = cost };
        }
        (ulong usage, ulong budget, _) = device.VideoMemory();
        MemorySnapshot memory;
        using (var probe = new WindowsMemoryProbe(device, background: false, kmt))
        {
            memory = probe.Sample();
        }
        return new HardwareInfo
        {
            Adapter = device.AdapterName,
            AdapterId = device.AdapterId,
            Caps = device.Caps,
            GpuAvailable = true,
            Uma = device.IsUma,
            VramBudget = budget,
            VramUsage = usage,
            DedicatedVram = device.DedicatedVideoMemory,
            AdapterDedicatedUsed = memory.AdapterDedicatedUsed,
            DemotedCritical = memory.KmtDemotedCritical,
            RamAvailable = avail,
            RamTotal = total,
            Cost = cost,
        };
    }
}

/// <summary>What limits the planner's VRAM (<see cref="HardwareInfo.VramBoundBy"/>).</summary>
internal enum VramBound
{
    /// <summary>DXGI's budget for this process (<see cref="HardwareInfo.BudgetBound"/>).</summary>
    Budget,

    /// <summary>The adapter's physically free memory minus the margin (<see cref="HardwareInfo.PhysicalBound"/>).</summary>
    PhysicalFree,

    /// <summary>A user limit (<see cref="HardwareInfo.VramLimit"/>).</summary>
    Limit,
}
