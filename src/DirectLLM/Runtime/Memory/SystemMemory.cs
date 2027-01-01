using System.Runtime.InteropServices;

namespace DirectLLM.Runtime.Memory;

/// <summary>RAM signals from kernel32: available physical memory, commit headroom and this process's working set.</summary>
internal static class SystemMemory
{
    /// <summary>One reading. Zero when not on Windows or the call failed.</summary>
    public readonly record struct Info(ulong Available, ulong Total, ulong CommitAvailable, ulong CommitLimit,
        ulong WorkingSet, ulong PrivateBytes, ulong PrivateWorkingSet = 0)
    {
        /// <summary>The shared part of this process's working set: mostly the model file's mapped pages, clean pages
        /// the OS takes back first when RAM runs out (0 when the private working set is unknown).</summary>
        public ulong SharedWorkingSet => PrivateWorkingSet > 0 && WorkingSet > PrivateWorkingSet ? WorkingSet - PrivateWorkingSet : 0;

        /// <summary>The RAM a plan may count on when this process replaces its model: what is free, the mapped pages of
        /// the model file (<see cref="SharedWorkingSet"/>), and <paramref name="held"/> bytes of host copies the plan
        /// places itself or that are gone after the rebuild. The three do not overlap: free pages are in no working set,
        /// and the copies are private memory, counted only as far as they are in RAM. 0 when not known.</summary>
        public ulong AvailableForRebuild(ulong held) => Available == 0 && Total == 0 ? 0
            : Math.Min(Total, Available + SharedWorkingSet + (PrivateWorkingSet > 0 ? Math.Min(held, PrivateWorkingSet) : held));
    }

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
        if (!haveProcess)
        {
            // PROCESS_MEMORY_COUNTERS_EX2 needs Windows 10 1809; older systems take the shorter form.
            c.Size = (uint)Marshal.OffsetOf<ProcessMemoryCounters>(nameof(ProcessMemoryCounters.PrivateWorkingSetSize));
            haveProcess = K32GetProcessMemoryInfo(GetCurrentProcess(), ref c, c.Size);
            c.PrivateWorkingSetSize = 0;
        }
        return new Info(s.AvailPhys, s.TotalPhys, s.AvailPageFile, s.TotalPageFile,
            haveProcess ? (ulong)c.WorkingSetSize : 0, haveProcess ? (ulong)c.PrivateUsage : 0,
            haveProcess ? (ulong)c.PrivateWorkingSetSize : 0);
    }

    /// <summary>Page faults of this process so far, soft ones included (0: not known). The counter wraps.</summary>
    public static uint PageFaults()
    {
        if (!OperatingSystem.IsWindows())
        {
            return 0;
        }
        // Without the EX fields the structure is PROCESS_MEMORY_COUNTERS, which every Windows takes.
        var c = new ProcessMemoryCounters { Size = (uint)Marshal.OffsetOf<ProcessMemoryCounters>(nameof(ProcessMemoryCounters.PrivateUsage)) };
        return K32GetProcessMemoryInfo(GetCurrentProcess(), ref c, c.Size) ? c.PageFaultCount : 0;
    }

    /// <summary>A page to look up (<see cref="InWorkingSet"/>): PSAPI_WORKING_SET_EX_INFORMATION.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct PageQuery
    {
        /// <summary>Any address in the page.</summary>
        public nint Address;

        internal nuint Attributes;
    }

    /// <summary>How many of <paramref name="pages"/> are in this process's working set, so touching them takes no page
    /// fault; -1 when not known. Touches none of them.</summary>
    public static unsafe int InWorkingSet(Span<PageQuery> pages)
    {
        if (!OperatingSystem.IsWindows())
        {
            return -1;
        }
        fixed (PageQuery* p = pages)
        {
            if (!K32QueryWorkingSetEx(GetCurrentProcess(), p, (uint)(pages.Length * sizeof(PageQuery))))
            {
                return -1;
            }
        }
        int valid = 0;
        foreach (ref readonly PageQuery page in pages)
        {
            valid += (int)(page.Attributes & 1);
        }
        return valid;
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
        public nuint PrivateWorkingSetSize;
        public ulong SharedCommitUsage;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx status);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GetCurrentProcess();

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern unsafe bool K32QueryWorkingSetEx(IntPtr process, PageQuery* pages, uint size);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool K32GetProcessMemoryInfo(IntPtr process, ref ProcessMemoryCounters counters, uint size);
}
