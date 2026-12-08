using System.Runtime.InteropServices;

namespace DirectLLM.Cpu;

/// <summary>Physical core topology from the OS.</summary>
public static unsafe class CpuTopology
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

    private const int RelationProcessorCore = 0;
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
