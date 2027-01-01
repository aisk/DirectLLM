namespace DirectLLM.Runtime.Memory;

/// <summary>When the governor samples and when a sample is worth a read probe. Pure: <see cref="Decide"/> is a
/// function of two snapshots and the time since the last probe, tested like the placement solver.
///
/// Measured on the RX 6800 (a second process taking 10 GiB while we held 8 x 1 GiB): D3DKMT's demoted bytes rose by
/// exactly the demoted page at the next sample, PDH's shared usage of our process one second later, and DXGI's budget
/// fell below our usage; DXGI's non-local usage did not move (it stays 0: demoted buffers remain charged to the local
/// group). The read probe then put that page at 13 GB/s and the others at 300-500 GB/s.</summary>
internal sealed record MemoryPolicy
{
    /// <summary>How often a step boundary samples the signals (cheap: DXGI and D3DKMT are microseconds, PDH is read
    /// from the background collection).</summary>
    public TimeSpan SampleInterval { get; init; } = TimeSpan.FromSeconds(1);

    /// <summary>The engine idle this long (no foreground lease of the gate released, none held; see
    /// <see cref="EngineBackground"/>) has the governor sample and act under the gate on its own (an idle engine would
    /// otherwise keep pages Windows demoted, and never grow back, until the next request), and a pending layer rebuild
    /// act without waiting for the next turn.</summary>
    public TimeSpan IdleAfter { get; init; } = TimeSpan.FromSeconds(3);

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

    /// <summary>Whether the governor acts at all (debug key memory-governor); reporting works either way.</summary>
    public bool Enabled { get; init; } = true;

    /// <summary>Quiet period after a shrink before an item grows again (docs/design-memory.md, "How to grow back"); it
    /// doubles after a failed grow or a unit shrunk within <see cref="GrowSurvival"/> of being added, up to
    /// <see cref="MaxGrowQuiet"/>, and resets once a unit survives that long.</summary>
    public TimeSpan GrowQuiet { get; init; } = TimeSpan.FromSeconds(30);
    public TimeSpan MaxGrowQuiet { get; init; } = TimeSpan.FromMinutes(16);
    public TimeSpan GrowSurvival { get; init; } = TimeSpan.FromMinutes(5);

    /// <summary>Least time between two grows of one item: a page per check, and PDH's free figure (a second behind)
    /// sees the last page before the next one is added.</summary>
    public TimeSpan GrowInterval { get; init; } = TimeSpan.FromSeconds(3);

    /// <summary>Free VRAM a page needs on top of itself before it is added: shrinking triggers at zero margin, so
    /// the dead band between the two is this wide.</summary>
    public ulong GrowMargin { get; init; } = 1UL << 30;

    /// <summary>The quiet period after <paramref name="quiet"/> when a grow did not last.</summary>
    public TimeSpan Longer(TimeSpan quiet) => quiet * 2 < MaxGrowQuiet ? quiet * 2 : MaxGrowQuiet;

    /// <summary>Why an item of <paramref name="tier"/> may not grow by <paramref name="bytes"/> now (null = it may).
    /// VRAM: nothing of ours demoted, and physically free VRAM (else the DXGI budget headroom) at least the page
    /// plus <see cref="GrowMargin"/>.</summary>
    public string? GrowRefusal(MemoryTier tier, MemorySnapshot s, ulong bytes)
    {
        if (tier == MemoryTier.Vram)
        {
            if (s.KmtDemoted is > 0)
            {
                return "memory is demoted";
            }
            ulong? free = s.PhysicalFree ?? (s.VramBudget > 0 ? s.VramBudget - Math.Min(s.VramBudget, s.VramUsage) : null);
            if (free is not { } f)
            {
                return "free VRAM is unknown";
            }
            return f >= bytes + GrowMargin ? null : "not enough free VRAM";
        }
        if (s.RamTotal == 0)
        {
            return "free RAM is unknown";
        }
        if (s.RamAvailable < bytes + RamReserve + RamGrowMargin)
        {
            return "not enough free RAM";
        }
        return s.CommitAvailable > 0 && s.CommitAvailable < bytes + RamReserve + RamTargetMargin
            ? "not enough commit headroom"
            : null;
    }

    /// <summary>RAM the governor leaves to other programs (debug key ram-reserve): the RAM expert arena shrinks when
    /// available physical memory stays under it for two samples, or commit headroom falls under it (an arena commit
    /// fails on the commit limit, not on physical memory). It shrinks to <see cref="RamTargetMargin"/> above the
    /// reserve and grows again only with <see cref="RamGrowMargin"/> above it, the dead band between the two.</summary>
    public ulong RamReserve { get; init; } = 2UL << 30;

    /// <summary>A shrink restores this much on top of <see cref="RamReserve"/> (with the default reserve, the
    /// planner's 4 GiB host reserve, <c>PlacementSolver.HostReserveBytes</c>).</summary>
    public ulong RamTargetMargin { get; init; } = 2UL << 30;

    /// <summary>The arena grows only while this much stays available above <see cref="RamReserve"/> after the
    /// grow.</summary>
    public ulong RamGrowMargin { get; init; } = 4UL << 30;

    /// <summary>Whether available RAM is under the reserve (one low sample; <see cref="RamShrinkBytes"/> wants two).</summary>
    public bool RamLow(MemorySnapshot s) => s.RamTotal > 0 && s.RamAvailable < RamReserve;

    /// <summary>Whether RAM is so short that no memory may wait for a write to free it: under half of the reserve, physical or
    /// commit, or Windows signals low memory.</summary>
    public bool RamCritical(MemorySnapshot s) => s.RamLowNotified == true ||
        (s.RamTotal > 0 && s.RamAvailable < RamReserve / 2) || (s.CommitAvailable > 0 && s.CommitAvailable < RamReserve / 2);

    /// <summary>The RAM to release from the arena now (0 = none): when available RAM is under the reserve in this
    /// sample and the one before (<paramref name="lowBefore"/>), or Windows signals low memory
    /// (<see cref="MemorySnapshot.RamLowNotified"/>, at once: its threshold is far below the reserve), or commit
    /// headroom is under the reserve, enough to bring the smaller of the two back to the reserve plus
    /// <see cref="RamTargetMargin"/>.</summary>
    public ulong RamShrinkBytes(MemorySnapshot now, bool lowBefore)
    {
        bool ram = now.RamTotal > 0 && ((RamLow(now) && lowBefore) || now.RamLowNotified == true);
        bool commit = now.CommitAvailable > 0 && now.CommitAvailable < RamReserve;
        if (!ram && !commit)
        {
            return 0;
        }
        ulong target = RamReserve + RamTargetMargin;
        ulong a = ram ? target - Math.Min(target, now.RamAvailable) : 0;
        ulong c = commit ? target - Math.Min(target, now.CommitAvailable) : 0;
        return Math.Max(a, c);
    }

    /// <summary>Whether the engine may rebuild the model with fewer or more GPU layers when the expert cache cannot
    /// absorb VRAM pressure (debug key memory-rebuild; docs/design-memory.md, "Layer rebuild").</summary>
    public bool Rebuild { get; init; }

    /// <summary>High-priority bytes (dense weights, KV, scratch) in system memory that count a sample as one the cache
    /// cannot fix (<see cref="RebuildSignal"/>).</summary>
    public ulong RebuildCritical { get; init; } = 256UL << 20;

    /// <summary>Consecutive such samples (about a second apart) before a rebuild with fewer layers is requested.</summary>
    public int RebuildSamples { get; init; } = 3;

    /// <summary>Quiet period after a rebuild before one with more layers (a rebuild costs a reload, so it is ten
    /// times the cache's <see cref="GrowQuiet"/>). It doubles when a rebuild to fewer layers follows one to more
    /// within <see cref="GrowSurvival"/>, up to <see cref="MaxGrowQuiet"/>, and resets once more layers last that
    /// long.</summary>
    public TimeSpan RebuildQuiet { get; init; } = TimeSpan.FromMinutes(5);

    /// <summary>The dead band of a rebuild to more layers: a plan that leaves this much more VRAM free than the
    /// planner's margin must still place more on the GPU than the live model.</summary>
    public ulong RebuildMargin { get; init; } = 2UL << 30;

    /// <summary>Least time between two checks for more layers, and before a refused rebuild is asked again (each
    /// plans the model, a few milliseconds).</summary>
    public TimeSpan RebuildRetry { get; init; } = TimeSpan.FromSeconds(30);

    /// <summary>Why a sample counts toward a rebuild with fewer GPU layers (null = it does not): at least
    /// <see cref="RebuildCritical"/> of high-priority buffers demoted, or at least <see cref="DemotedStep"/> of
    /// cache-class memory demoted with no cache page left to drop (<paramref name="liveVramUnits"/>; a few MiB of
    /// small buffers below the high class is noise, not pressure).</summary>
    public string? RebuildSignal(MemorySnapshot s, int liveVramUnits)
    {
        static string G(ulong b) => $"{b / (double)(1UL << 30):F1} GiB";
        if (s.KmtDemotedCritical is { } c && c >= RebuildCritical)
        {
            return $"{G(c)} of dense weights and KV in system memory";
        }
        return s.KmtDemotedElastic is { } e && e >= DemotedStep && liveVramUnits == 0
            ? $"{G(s.KmtDemotedElastic.Value)} demoted with no expert-cache page left"
            : null;
    }

    /// <summary>Why a rebuild from <paramref name="live"/> to <paramref name="candidate"/> (the plan for the memory free
    /// now) should not happen (null = it should). Placements are compared by the VRAM of their layers and output head
    /// (<see cref="PlacementPlan.PlacedBytes"/>), as either may give way to the other. Fewer layers: the candidate must
    /// place less but at least one layer, and its decode estimate must beat <paramref name="measured"/> (the last reply's tok/s, null =
    /// unknown), so a slow but working model is not reloaded for one that ends the same. More layers:
    /// <paramref name="band"/>, the plan with <see cref="RebuildMargin"/> more left free, must place more
    /// (the dead band), nothing of ours may be demoted, and the estimate must beat the measured speed too.</summary>
    public string? RebuildRefusal(bool more, PlacementPlan live, PlacementPlan? candidate, PlacementPlan? band,
        double? measured, MemorySnapshot s)
    {
        if (candidate is null)
        {
            return "no GPU plan";
        }
        if (more)
        {
            if (s.KmtDemoted is > 0)
            {
                return "memory is demoted";
            }
            // The same placement may only keep more rows behind a sliding window: not worth a reload.
            if (band is null || band.PlacedBytes <= live.PlacedBytes ||
                (band.GpuLayers, band.HeadOnGpu) == (live.GpuLayers, live.HeadOnGpu))
            {
                return $"a plan leaving {RebuildMargin >> 30} GiB free has no more than {live.PlacedText}";
            }
        }
        else
        {
            if (candidate.PlacedBytes >= live.PlacedBytes)
            {
                return $"the plan for the free memory keeps {candidate.PlacedText}";
            }
            if (candidate.GpuLayers == 0)
            {
                return "the free memory holds no layer";
            }
        }
        return measured is { } m && candidate.EstimatedTokensPerSecond <= m
            ? $"its estimate {candidate.SpeedText} does not beat the measured {m:F1}"
            : null;
    }

    /// <summary>A probe and its reason, or none (null).</summary>
    public string? Decide(MemorySnapshot now, MemorySnapshot best, TimeSpan sinceVerify)
    {
        static string G(ulong b) => $"{b / (double)(1UL << 30):F1} GiB";
        // A best state without D3DKMT counts as 0 demoted: the signal can start after load (its layout check is
        // repeated while Windows moves buffers), and what it reports then is news.
        if (now.KmtDemoted is { } d && (best.KmtDemoted ?? 0) is var d0 && d >= d0 + DemotedStep)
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
