using System.Runtime.InteropServices;

namespace DirectLLM.Runtime.Memory;

/// <summary>This process's segment-group statistics from <c>D3DKMTQueryStatistics</c>
/// (D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP): budget, requested, usage and the bytes Windows demoted, by
/// allocation priority class. The function is documented as "reserved for system use", so the layout below is the
/// one of the Windows SDK header (10.0.28000.0, <c>shared/d3dkmthk.h</c>) and is trusted only after a runtime check.
///
/// Safety of the call: the request is a zeroed buffer larger than the header's C_ASSERT size (0x328 bytes on x64),
/// so the kernel cannot write past it whatever the layout; a wrong layout can only give wrong numbers or an error
/// status. <see cref="Check"/> therefore tests the numbers against DXGI's (both come from the same video memory
/// manager) before the signal is used; the probe repeats the check for a while when it fails (<see cref="Verify"/>).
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

    /// <summary>Opens the statistics of adapter <paramref name="luid"/> when the call works; else null with the
    /// reason. The numbers are not trusted yet: <see cref="Verify"/> runs the layout check.</summary>
    public static KmtStatistics? TryOpen((uint Low, int High) luid, out string? why)
    {
        why = null;
        if (!OperatingSystem.IsWindows() || IntPtr.Size != 8)
        {
            why = "needs 64-bit Windows";
            return null;
        }
        try
        {
            var k = new KmtStatistics(luid);
            if (k.Query(local: true, out uint status) is null)
            {
                why = $"D3DKMTQueryStatistics failed (status 0x{status:x8})";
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

    /// <summary>The layout check against DXGI's local budget and usage, sampled on both sides of the kernel query
    /// (usage moves with other threads' allocations). True when the numbers agree; else false with the reason.</summary>
    public bool Verify(Func<(ulong Budget, ulong Usage)> dxgi, out string? why)
    {
        (ulong Budget, ulong Usage) before = dxgi();
        Group? local = Query(local: true, out uint status);
        (ulong Budget, ulong Usage) after = dxgi();
        if (local is not { } g)
        {
            why = $"D3DKMTQueryStatistics failed (status 0x{status:x8})";
            return false;
        }
        return Check(g, before, after, out why);
    }

    /// <summary>The layout check on one kernel record and the DXGI samples taken before and after it.
    ///
    /// The budget must match DXGI's (both come from the same video memory manager). The usage must match too, but
    /// DXGI keeps a demoted buffer charged to the local group while the kernel's <c>Usage</c> may not count it (with
    /// another program holding 4.4 GiB, kernel usage read 8942 MiB against DXGI's 9781 MiB right after Windows
    /// demoted part of a page), so DXGI's usage may lie anywhere from the kernel's usage to usage plus demoted.
    /// Demotion is not instant either: during a move the bytes can briefly count on both sides or on neither, which
    /// the tolerance covers. Each figure may match either DXGI sample (another thread may allocate between them),
    /// and the demoted bytes cannot exceed what DXGI charges the process.</summary>
    public static bool Check(Group g, (ulong Budget, ulong Usage) before, (ulong Budget, ulong Usage) after, out string? why)
    {
        why = null;
        ulong dxgiUsageMax = Math.Max(before.Usage, after.Usage);
        bool budgetOk = g.Budget != 0 && (Near(g.Budget, before.Budget) || Near(g.Budget, after.Budget));
        bool usageOk = Within(before.Usage, g.Usage, g.Usage + g.Demoted) || Within(after.Usage, g.Usage, g.Usage + g.Demoted);
        bool demotedOk = g.Demoted <= dxgiUsageMax + Tolerance(dxgiUsageMax);
        if (budgetOk && usageOk && demotedOk)
        {
            return true;
        }
        why = $"layout check failed: kernel budget {g.Budget >> 20} MiB, usage {g.Usage >> 20} MiB, demoted " +
              $"{g.Demoted >> 20} MiB vs DXGI budget {before.Budget >> 20}/{after.Budget >> 20} MiB, usage " +
              $"{before.Usage >> 20}/{after.Usage >> 20} MiB";
        return false;
    }

    // 64 MiB or 2%, whichever is larger: allocations of other threads between the samples, a buffer in transit.
    private static ulong Tolerance(ulong a) => Math.Max(64UL << 20, a / 50);

    private static bool Near(ulong a, ulong b) => (a > b ? a - b : b - a) <= Tolerance(Math.Max(a, b));

    /// <summary>Whether <paramref name="x"/> lies in [<paramref name="low"/>, <paramref name="high"/>] widened by
    /// the tolerance.</summary>
    private static bool Within(ulong x, ulong low, ulong high) =>
        x + Tolerance(Math.Max(x, low)) >= low && x <= high + Tolerance(Math.Max(x, high));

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

    /// <summary>One memory segment of the adapter, for all processes (D3DKMT_QUERYSTATISTICS_SEGMENT_INFORMATION):
    /// its commit limit, the bytes committed to it and the bytes resident in it, whether it is an aperture (system
    /// memory the GPU maps), and the bytes Windows evicted from it by priority class since boot.</summary>
    public readonly record struct Segment(int Id, ulong CommitLimit, ulong Committed, ulong Resident, bool Aperture,
        ulong[] EvictedByClass);

    /// <summary>Every segment of adapter <paramref name="luid"/> (D3DKMT_QUERYSTATISTICS_ADAPTER for the count, then
    /// D3DKMT_QUERYSTATISTICS_SEGMENT), or null when a query fails. Diagnostic only (<c>dllm dev memory</c>): the
    /// layout is the SDK header's (Windows SDK 10.0.28000.0) and is not checked beyond the call's status.</summary>
    public static unsafe List<Segment>? QuerySegments((uint Low, int High) luid)
    {
        if (!OperatingSystem.IsWindows() || IntPtr.Size != 8)
        {
            return null;
        }
        byte* buffer = stackalloc byte[BufferSize];
        new Span<byte>(buffer, BufferSize).Clear();
        *(uint*)buffer = 0; // D3DKMT_QUERYSTATISTICS_ADAPTER
        *(uint*)(buffer + 4) = luid.Low;
        *(int*)(buffer + 8) = luid.High;
        if (D3DKMTQueryStatistics(buffer) != 0)
        {
            return null;
        }
        uint count = *(uint*)(buffer + ResultOffset); // NbSegments
        var segments = new List<Segment>();
        for (uint id = 0; id < Math.Min(count, 32u); id++)
        {
            new Span<byte>(buffer, BufferSize).Clear();
            *(uint*)buffer = 3; // D3DKMT_QUERYSTATISTICS_SEGMENT
            *(uint*)(buffer + 4) = luid.Low;
            *(int*)(buffer + 8) = luid.High;
            *(uint*)(buffer + QueryOffset) = id;
            if (D3DKMTQueryStatistics(buffer) != 0)
            {
                return null;
            }
            // CommitLimit, BytesCommitted, BytesResident @0, 8, 16; Memory (TotalBytesEvicted u64, two u32) @24;
            // Aperture u32 @40; TotalBytesEvictedByPriority[5] @48.
            byte* r = buffer + ResultOffset;
            var evicted = new ulong[5];
            for (int i = 0; i < 5; i++)
            {
                evicted[i] = *(ulong*)(r + 48 + 8 * i);
            }
            segments.Add(new Segment((int)id, *(ulong*)r, *(ulong*)(r + 8), *(ulong*)(r + 16), *(uint*)(r + 40) != 0,
                evicted));
        }
        return segments;
    }

    /// <summary>The adapter's local (VRAM) or non-local memory by state, for all processes
    /// (D3DKMT_QUERYSTATISTICS_SEGMENT_GROUP_USAGE, WDDM 3.1): allocated, free, zeroed, modified and standby bytes;
    /// null when the query fails. Diagnostic only.</summary>
    public static unsafe ulong[]? QueryGroupUsage((uint Low, int High) luid, bool local)
    {
        if (!OperatingSystem.IsWindows() || IntPtr.Size != 8)
        {
            return null;
        }
        byte* buffer = stackalloc byte[BufferSize];
        new Span<byte>(buffer, BufferSize).Clear();
        *(uint*)buffer = 17; // D3DKMT_QUERYSTATISTICS_SEGMENT_GROUP_USAGE
        *(uint*)(buffer + 4) = luid.Low;
        *(int*)(buffer + 8) = luid.High;
        *(ushort*)(buffer + QueryOffset) = 0; // physical adapter 0
        *(ushort*)(buffer + QueryOffset + 2) = local ? (ushort)0 : (ushort)1;
        if (D3DKMTQueryStatistics(buffer) != 0)
        {
            return null;
        }
        ulong* r = (ulong*)(buffer + ResultOffset);
        return [r[0], r[1], r[2], r[3], r[4]];
    }

    // A real handle (the pseudo-handle -1 is not accepted by every kernel query), kept open for the process's life.
    private static readonly System.Diagnostics.Process s_self = System.Diagnostics.Process.GetCurrentProcess();

    private static IntPtr GetCurrentProcessHandle() => s_self.Handle;

    [DllImport("gdi32.dll")]
    private static extern unsafe uint D3DKMTQueryStatistics(byte* statistics);
}
