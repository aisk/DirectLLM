using System.Runtime.InteropServices;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime;

/// <summary>What the planner knows about the machine.</summary>
public sealed record HardwareInfo
{
    public string Adapter { get; init; } = "none";
    public bool GpuAvailable { get; init; }

    /// <summary>The adapter has a unified memory architecture (integrated GPU, <see cref="GpuDevice.IsUma"/>).</summary>
    public bool Uma { get; init; }

    /// <summary>DXGI local budget and current usage (0 when unknown).</summary>
    public ulong VramBudget { get; init; }
    public ulong VramUsage { get; init; }
    public ulong DedicatedVram { get; init; }
    public ulong RamAvailable { get; init; }
    public ulong RamTotal { get; init; }

    /// <summary>Inputs of the decode cost model: measured (<see cref="HardwareCalibration"/>) or the defaults.</summary>
    public CostModel Cost { get; init; } = CostModel.Default;

    /// <summary>Why DirectML prefill attention cannot run on this device (null = it can). Unknown hardware (the
    /// default) cannot; <see cref="WithDmlAttention"/> probes it.</summary>
    public string? DmlAttentionUnsupported { get; init; } = "not probed";

    /// <summary>Execution temporary + persistent bytes DirectML reported for the largest attention pass of each row
    /// cap, keyed by (rows, keys); missing shapes use <see cref="DmlAttention.EstimateTemporaryBytes"/>.</summary>
    public IReadOnlyDictionary<(int Rows, int Keys), ulong>? DmlAttentionBytes { get; init; }

    /// <summary>This info with DirectML attention probed on <paramref name="device"/> for <paramref name="c"/>'s
    /// heads: support (feature level 6.3, a probe graph compiles) and the bytes DirectML reports for the largest pass
    /// of every row cap the planner may pick at <paramref name="contextSize"/> keys. Compiling allocates nothing
    /// and takes about a millisecond per shape.</summary>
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
        int keys = DmlAttention.KeyBucket(contextSize, contextSize);
        foreach (int rows in PlacementSolver.DmlRowLadder)
        {
            if (DmlAttention.MeasureBytes(device, c.HeadCount, c.HeadCountKv, c.HeadDim, rows, keys) is { } b)
            {
                bytes[(rows, keys)] = b;
            }
        }
        return this with { DmlAttentionUnsupported = null, DmlAttentionBytes = bytes };
    }

    /// <summary>VRAM the planner may fill: min(92% of the free budget, free - 512 MiB). Filling the budget makes
    /// Windows demote resources to system memory (measured: 6 vs 10 tok/s), a cliff rather than an error.</summary>
    public ulong UsableVram
    {
        get
        {
            ulong free = VramBudget > 0 ? (VramBudget > VramUsage ? VramBudget - VramUsage : 0) : DedicatedVram;
            return Math.Min((ulong)(free * PlacementSolver.BudgetFraction),
                free > PlacementSolver.ReserveBytes ? free - PlacementSolver.ReserveBytes : 0);
        }
    }

    /// <summary>Probes RAM, and VRAM through <paramref name="device"/> (after any hog it holds), and loads the cached
    /// calibration for this device and <paramref name="threads"/> CPU threads (0 = default), if any, with the SSD
    /// rates of the volume holding <paramref name="modelPath"/> (when measured there).</summary>
    public static HardwareInfo Probe(GpuDevice? device, int threads = 0, string? modelPath = null)
    {
        (ulong avail, ulong total) = Memory();
        CostModel cost = HardwareCalibration.WithSsdOf(
            HardwareCalibration.LoadOrDefault(device, threads > 0 ? threads : Cpu.CpuThreadPool.DefaultThreads), modelPath);
        if (device is null)
        {
            return new HardwareInfo { RamAvailable = avail, RamTotal = total, Cost = cost };
        }
        (ulong usage, ulong budget, _) = device.VideoMemory();
        return new HardwareInfo
        {
            Adapter = device.AdapterName,
            GpuAvailable = true,
            Uma = device.IsUma,
            VramBudget = budget,
            VramUsage = usage,
            DedicatedVram = device.DedicatedVideoMemory,
            RamAvailable = avail,
            RamTotal = total,
            Cost = cost,
        };
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatusEx
    {
        public uint Length;
        public uint MemoryLoad;
        public ulong TotalPhys;
        public ulong AvailPhys;
        public ulong TotalPageFile;
        public ulong AvailPageFile;
        public ulong TotalVirtual;
        public ulong AvailVirtual;
        public ulong AvailExtendedVirtual;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx status);

    private static (ulong Available, ulong Total) Memory()
    {
        var s = new MemoryStatusEx { Length = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        return OperatingSystem.IsWindows() && GlobalMemoryStatusEx(ref s) ? (s.AvailPhys, s.TotalPhys) : (0, 0);
    }
}
