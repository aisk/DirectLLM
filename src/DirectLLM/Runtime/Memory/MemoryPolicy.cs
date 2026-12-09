namespace DirectLLM.Runtime.Memory;

/// <summary>When the governor samples and when a sample is worth a read probe. Pure: <see cref="Decide"/> is a
/// function of two snapshots and the time since the last probe, tested like the placement solver.
///
/// Measured on the RX 6800 (a second process taking 10 GiB while we held 8 x 1 GiB): D3DKMT's demoted bytes rose by
/// exactly the demoted page at the next sample, PDH's shared usage of our process one second later, and DXGI's budget
/// fell below our usage; DXGI's non-local usage did not move (it stays 0: demoted buffers remain charged to the local
/// group). The read probe then put that page at 13 GB/s and the others at 300-500 GB/s.</summary>
public sealed record MemoryPolicy
{
    /// <summary>How often a step boundary samples the signals (cheap: DXGI and D3DKMT are microseconds, PDH is read
    /// from the background collection).</summary>
    public TimeSpan SampleInterval { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>A probe runs at least this often while forwarding, whatever the signals say (a machine without PDH
    /// and D3DKMT has nothing else; about 10 ms per check).</summary>
    public TimeSpan VerifyInterval { get; init; } = TimeSpan.FromSeconds(30);

    /// <summary>A rise of D3DKMT's demoted bytes this large triggers a probe (well below a 1 GiB page; it reads
    /// exactly 0 when nothing is demoted).</summary>
    public ulong DemotedStep { get; init; } = 64UL << 20;

    /// <summary>A rise of our PDH shared usage this large triggers a probe. Our own host-visible buffers move it by
    /// a few MiB at most between steps.</summary>
    public ulong SharedStep { get; init; } = 256UL << 20;

    /// <summary>Physical free VRAM under this (the planner's margin, <see cref="HardwareInfo.VramMargin"/>) triggers a
    /// probe: the next allocation of any process will push something out.</summary>
    public ulong PhysicalFreeFloor { get; init; } = 512UL << 20;

    /// <summary>Whether the governor acts at all (DLLM_MEMORY_GOVERNOR); reporting works either way.</summary>
    public bool Enabled { get; init; } = EnvKnobs.MemoryGovernor;

    /// <summary>A probe and its reason, or none (null).</summary>
    public string? Decide(MemorySnapshot now, MemorySnapshot best, TimeSpan sinceVerify)
    {
        static string G(ulong b) => $"{b / (double)(1UL << 30):F1} GiB";
        if (now.KmtDemoted is { } d && best.KmtDemoted is { } d0 && d >= d0 + DemotedStep)
        {
            return $"D3DKMT reports {G(d)} demoted to system memory (+{G(d - d0)})";
        }
        if (now.ProcessShared is { } s && best.ProcessShared is { } s0 && s >= s0 + SharedStep)
        {
            return $"our shared GPU memory rose to {G(s)} (+{G(s - s0)})";
        }
        if (now.VramBudget > 0 && now.VramUsage > now.VramBudget && best.VramBudget >= best.VramUsage &&
            best.VramBudget > 0)
        {
            return $"DXGI usage {G(now.VramUsage)} exceeds the budget {G(now.VramBudget)}";
        }
        if (now.PhysicalFree is { } f && f < PhysicalFreeFloor && best.PhysicalFree is { } f0 && f0 >= PhysicalFreeFloor)
        {
            return $"physically free VRAM fell to {G(f)}";
        }
        return sinceVerify >= VerifyInterval ? "periodic check" : null;
    }

    /// <summary>The best state seen since the last probe, field by field (lowest demoted and shared bytes, highest
    /// budget headroom and physical free), so a fall and a later rise still count as a rise.</summary>
    public static MemorySnapshot Best(MemorySnapshot best, MemorySnapshot now) => best with
    {
        KmtDemoted = Min(best.KmtDemoted, now.KmtDemoted),
        ProcessShared = Min(best.ProcessShared, now.ProcessShared),
        VramBudget = Headroom(now) > Headroom(best) ? now.VramBudget : best.VramBudget,
        VramUsage = Headroom(now) > Headroom(best) ? now.VramUsage : best.VramUsage,
        AdapterDedicatedUsed = (now.PhysicalFree ?? 0) > (best.PhysicalFree ?? 0)
            ? now.AdapterDedicatedUsed
            : best.AdapterDedicatedUsed,
    };

    private static ulong? Min(ulong? a, ulong? b) => a is null ? b : b is null ? a : Math.Min(a.Value, b.Value);

    private static long Headroom(MemorySnapshot s) => (long)s.VramBudget - (long)s.VramUsage;
}
