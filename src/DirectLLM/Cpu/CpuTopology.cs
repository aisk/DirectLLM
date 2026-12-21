using System.Runtime.InteropServices;

namespace DirectLLM.Cpu;

/// <summary>Core and cache topology from the OS.</summary>
internal static unsafe class CpuTopology
{
    /// <summary>Physical cores of the highest efficiency class (the P-cores on hybrid CPUs, every core otherwise),
    /// or null when the OS does not report it.</summary>
    public static int? PerformanceCoreCount()
    {
        if (!OperatingSystem.IsWindows())
        {
            return null;
        }
        try
        {
            return CountWindows();
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>Size in bytes of the smallest last-level (L3, else L2) cache instance, or null when the OS does not
    /// report it.</summary>
    public static long? LastLevelCacheBytes()
    {
        if (!OperatingSystem.IsWindows())
        {
            return null;
        }
        try
        {
            return CacheWindows();
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>Processor packages (sockets) and physical cores, or null when the OS does not report them.</summary>
    public static (int Sockets, int Cores)? Layout()
    {
        if (!OperatingSystem.IsWindows())
        {
            return null;
        }
        try
        {
            int sockets = CountRecords(RelationProcessorPackage), cores = CountRecords(RelationProcessorCore);
            return sockets > 0 && cores > 0 ? (sockets, cores) : null;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>A physical core: its processor group and the mask of its logical processors (SMT siblings).</summary>
    public readonly record struct Core(ushort Group, ulong Mask);

    /// <summary>The physical cores of the highest efficiency class (the P-cores on hybrid CPUs, every core otherwise),
    /// in the OS's order; empty when the OS does not report them.</summary>
    public static IReadOnlyList<Core> Cores()
    {
        if (!OperatingSystem.IsWindows())
        {
            return [];
        }
        try
        {
            return CoresWindows();
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return [];
        }
    }

    private static List<Core> CoresWindows()
    {
        var cores = new List<(byte Class, Core Core)>();
        uint length = 0;
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, null, ref length) != 0
            || Marshal.GetLastPInvokeError() != ErrorInsufficientBuffer || length == 0)
        {
            return [];
        }
        byte[] buffer = new byte[length];
        fixed (byte* p = buffer)
        {
            if (GetLogicalProcessorInformationEx(RelationProcessorCore, p, ref length) == 0)
            {
                return [];
            }
            // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship (4), Size (4), then PROCESSOR_RELATIONSHIP:
            // Flags (1), EfficiencyClass (1), Reserved (20), GroupCount (2), then at offset 32 of the record the
            // GROUP_AFFINITY of the core's processors (one group): Mask (8), Group (2), Reserved (6).
            for (uint offset = 0; offset + 48 <= length;)
            {
                int relationship = *(int*)(p + offset);
                uint size = *(uint*)(p + offset + 4);
                if (size == 0)
                {
                    break;
                }
                ulong mask = *(ulong*)(p + offset + 32);
                if (relationship == RelationProcessorCore && mask != 0)
                {
                    cores.Add((p[offset + 9], new Core(*(ushort*)(p + offset + 40), mask)));
                }
                offset += size;
            }
        }
        if (cores.Count == 0)
        {
            return [];
        }
        byte best = cores.Max(c => c.Class);
        return cores.Where(c => c.Class == best).Select(c => c.Core).ToList();
    }

    private static int CountRecords(int relation)
    {
        uint length = 0;
        if (GetLogicalProcessorInformationEx(relation, null, ref length) != 0
            || Marshal.GetLastPInvokeError() != ErrorInsufficientBuffer || length == 0)
        {
            return 0;
        }
        byte[] buffer = new byte[length];
        fixed (byte* p = buffer)
        {
            if (GetLogicalProcessorInformationEx(relation, p, ref length) == 0)
            {
                return 0;
            }
            int count = 0;
            for (uint offset = 0; offset + 8 <= length;)
            {
                uint size = *(uint*)(p + offset + 4);
                if (size == 0)
                {
                    break;
                }
                count += *(int*)(p + offset) == relation ? 1 : 0;
                offset += size;
            }
            return count;
        }
    }

    private const int RelationProcessorCore = 0;
    private const int RelationCache = 2;
    private const int RelationProcessorPackage = 3;

    private static long? CacheWindows()
    {
        uint length = 0;
        if (GetLogicalProcessorInformationEx(RelationCache, null, ref length) != 0
            || Marshal.GetLastPInvokeError() != ErrorInsufficientBuffer || length == 0)
        {
            return null;
        }
        byte[] buffer = new byte[length];
        fixed (byte* p = buffer)
        {
            if (GetLogicalProcessorInformationEx(RelationCache, p, ref length) == 0)
            {
                return null;
            }
            // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship (4), Size (4), then CACHE_RELATIONSHIP:
            // Level (1), Associativity (1), LineSize (2), CacheSize (4), Type (4), ...
            int bestLevel = 0;
            long best = 0;
            for (uint offset = 0; offset + 16 <= length;)
            {
                int relationship = *(int*)(p + offset);
                uint size = *(uint*)(p + offset + 4);
                if (size == 0)
                {
                    break;
                }
                if (relationship == RelationCache)
                {
                    int level = p[offset + 8];
                    long bytes = *(uint*)(p + offset + 12);
                    if (level > bestLevel || (level == bestLevel && bytes < best))
                    {
                        bestLevel = level;
                        best = bytes;
                    }
                }
                offset += size;
            }
            return bestLevel >= 2 && best > 0 ? best : null;
        }
    }
    private const int ErrorInsufficientBuffer = 122;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern int GetLogicalProcessorInformationEx(int relationship, byte* buffer, ref uint length);

    private static int? CountWindows()
    {
        uint length = 0;
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, null, ref length) != 0
            || Marshal.GetLastPInvokeError() != ErrorInsufficientBuffer || length == 0)
        {
            return null;
        }
        byte[] buffer = new byte[length];
        fixed (byte* p = buffer)
        {
            if (GetLogicalProcessorInformationEx(RelationProcessorCore, p, ref length) == 0)
            {
                return null;
            }
            // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship (4), Size (4), then PROCESSOR_RELATIONSHIP:
            // Flags (1), EfficiencyClass (1), ... One record per physical core.
            var classes = new List<byte>();
            for (uint offset = 0; offset + 10 <= length;)
            {
                int relationship = *(int*)(p + offset);
                uint size = *(uint*)(p + offset + 4);
                if (size == 0)
                {
                    break;
                }
                if (relationship == RelationProcessorCore)
                {
                    classes.Add(p[offset + 9]);
                }
                offset += size;
            }
            if (classes.Count == 0)
            {
                return null;
            }
            byte best = classes.Max();
            return classes.Count(c => c == best);
        }
    }
}
