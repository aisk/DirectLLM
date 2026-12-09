using System.Runtime.InteropServices;

namespace DirectLLM.Runtime.Memory;

/// <summary>RAM signals from kernel32: available physical memory, commit headroom and this process's working set.</summary>
public static class SystemMemory
{
    /// <summary>One reading. Zero when not on Windows or the call failed.</summary>
    public readonly record struct Info(ulong Available, ulong Total, ulong CommitAvailable, ulong CommitLimit,
        ulong WorkingSet, ulong PrivateBytes);

    public static Info Query()
    {
        if (!OperatingSystem.IsWindows())
        {
            return default;
        }
        var s = new MemoryStatusEx { Length = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        if (!GlobalMemoryStatusEx(ref s))
        {
            return default;
        }
        var c = new ProcessMemoryCounters { Size = (uint)Marshal.SizeOf<ProcessMemoryCounters>() };
        bool haveProcess = K32GetProcessMemoryInfo(GetCurrentProcess(), ref c, c.Size);
        return new Info(s.AvailPhys, s.TotalPhys, s.AvailPageFile, s.TotalPageFile,
            haveProcess ? (ulong)c.WorkingSetSize : 0, haveProcess ? (ulong)c.PrivateUsage : 0);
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

    [StructLayout(LayoutKind.Sequential)]
    private struct ProcessMemoryCounters
    {
        public uint Size;
        public uint PageFaultCount;
        public nuint PeakWorkingSetSize;
        public nuint WorkingSetSize;
        public nuint QuotaPeakPagedPoolUsage;
        public nuint QuotaPagedPoolUsage;
        public nuint QuotaPeakNonPagedPoolUsage;
        public nuint QuotaNonPagedPoolUsage;
        public nuint PagefileUsage;
        public nuint PeakPagefileUsage;
        public nuint PrivateUsage;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx status);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GetCurrentProcess();

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool K32GetProcessMemoryInfo(IntPtr process, ref ProcessMemoryCounters counters, uint size);
}
