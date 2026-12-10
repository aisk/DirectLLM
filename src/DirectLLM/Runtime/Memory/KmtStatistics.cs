using System.Runtime.InteropServices;

namespace DirectLLM.Runtime.Memory;

/// <summary>This process's segment-group statistics from <c>D3DKMTQueryStatistics</c>
/// (D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP): budget, requested, usage and the bytes Windows demoted, by
/// allocation priority class. The function is documented as "reserved for system use", so the layout below is the
/// one of the Windows SDK header (10.0.28000.0, <c>shared/d3dkmthk.h</c>) and is trusted only after a runtime check.
///
/// Safety of the call: the request is a zeroed buffer larger than the header's C_ASSERT size (0x328 bytes on x64),
/// so the kernel cannot write past it whatever the layout; a wrong layout can only give wrong numbers or an error
/// status. <see cref="TryCreate"/> therefore checks the numbers: the local group's budget must match DXGI's budget
/// and its usage DXGI's usage (both come from the same video memory manager). Anything else disables the signal.
///
/// Layout (x64): Type u32 @0, AdapterLuid (u32 low, i32 high) @4, hProcess @16, QueryResult @24 (the
/// PROCESS_SEGMENT_GROUP_INFORMATION: Budget, Requested, Usage, Demoted[5], all u64), the query union @0x320 (the
/// segment group, D3DKMT_MEMORY_SEGMENT_GROUP: 0 local, 1 non-local).</summary>
internal sealed class KmtStatistics
{
    // sizeof(D3DKMT_QUERYSTATISTICS) is 0x328 on x64 (the header's C_ASSERT); the buffer is larger on purpose.
    private const int BufferSize = 0x1000;
    private const int QueryOffset = 0x320;
    private const int ResultOffset = 24;
    private const uint ProcessSegmentGroup = 9;

    /// <summary>Indices of <see cref="Group.DemotedByClass"/> (D3DKMT_QUERYSTATISTICS_ALLOCATION_PRIORITY_CLASS:
    /// minimum, low, normal, high, maximum).</summary>
    public const int HighClass = 3, MaximumClass = 4;

    /// <summary>One segment group of this process. <see cref="Demoted"/> is the sum over the priority classes.</summary>
    public readonly record struct Group(ulong Budget, ulong Requested, ulong Usage, ulong Demoted, ulong[] DemotedByClass);

    private readonly (uint Low, int High) _luid;
    private readonly IntPtr _process;

    private KmtStatistics((uint Low, int High) luid)
    {
        _luid = luid;
        _process = GetCurrentProcessHandle();
    }

    /// <summary>The statistics of adapter <paramref name="luid"/> when the call works and its local group agrees
    /// with DXGI's <paramref name="dxgiBudget"/> and <paramref name="dxgiUsage"/> (sampled just before); else null
    /// with the reason.</summary>
    public static KmtStatistics? TryCreate((uint Low, int High) luid, Func<(ulong Budget, ulong Usage)> dxgi,
        out string? why)
    {
        why = null;
        if (!OperatingSystem.IsWindows() || IntPtr.Size != 8)
        {
            why = "needs 64-bit Windows";
            return null;
        }
        var k = new KmtStatistics(luid);
        try
        {
            // Usage moves with other threads' allocations: sample DXGI on both sides and accept either.
            (ulong budget0, ulong usage0) = dxgi();
            Group? local = k.Query(local: true, out uint status);
            (ulong budget1, ulong usage1) = dxgi();
            if (local is not { } g)
            {
                why = $"D3DKMTQueryStatistics failed (status 0x{status:x8})";
                return null;
            }
            static bool Near(ulong a, ulong b) => (a > b ? a - b : b - a) <= Math.Max(64UL << 20, Math.Max(a, b) / 50);
            bool budgetOk = Near(g.Budget, budget0) || Near(g.Budget, budget1);
            bool usageOk = Near(g.Usage, usage0) || Near(g.Usage, usage1);
            if (g.Budget == 0 || !budgetOk || !usageOk || g.Demoted > g.Usage + (1UL << 30))
            {
                why = $"layout check failed: kernel budget {g.Budget >> 20} MiB, usage {g.Usage >> 20} MiB vs DXGI " +
                      $"{budget0 >> 20}/{usage0 >> 20} MiB";
                return null;
            }
            return k;
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            why = e.Message;
            return null;
        }
    }

    /// <summary>The local (VRAM) or non-local group, or null when the call failed.</summary>
    public Group? Query(bool local) => Query(local, out _);

    private unsafe Group? Query(bool local, out uint status)
    {
        byte* buffer = stackalloc byte[BufferSize];
        new Span<byte>(buffer, BufferSize).Clear();
        *(uint*)buffer = ProcessSegmentGroup;
        *(uint*)(buffer + 4) = _luid.Low;
        *(int*)(buffer + 8) = _luid.High;
        *(IntPtr*)(buffer + 16) = _process;
        *(uint*)(buffer + QueryOffset) = local ? 0u : 1u;
        status = D3DKMTQueryStatistics(buffer);
        if (status != 0)
        {
            return null;
        }
        ulong* r = (ulong*)(buffer + ResultOffset);
        var demoted = new ulong[5];
        ulong sum = 0;
        for (int i = 0; i < 5; i++)
        {
            demoted[i] = r[3 + i];
            sum += demoted[i];
        }
        return new Group(r[0], r[1], r[2], sum, demoted);
    }

    // A real handle (the pseudo-handle -1 is not accepted by every kernel query), kept open for the process's life.
    private static readonly System.Diagnostics.Process s_self = System.Diagnostics.Process.GetCurrentProcess();

    private static IntPtr GetCurrentProcessHandle() => s_self.Handle;

    [DllImport("gdi32.dll")]
    private static extern unsafe uint D3DKMTQueryStatistics(byte* statistics);
}
