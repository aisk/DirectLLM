using DirectLLM.Runtime.Memory;

namespace DirectLLM.Gpu;

/// <summary>The VRAM expert cache as the memory governor's elastic item: its 1 GiB pages are the units. A page the
/// read probe finds in system memory is dropped (<see cref="GpuMoeShared.DropCachePage"/>); its experts fall back to
/// the CPU miss path or are uploaded into the remaining pages. Below <paramref name="minSlots"/> live slots the rest is
/// dropped too (a cache that small does not pay for its bookkeeping; <c>PlacementSolver.MinSlots</c>).</summary>
/// <param name="probeDispatches">Reads per timestamp region of the read probe (<see cref="ResidencyProbe"/>).</param>
internal sealed class GpuExpertCacheMemory(GpuMoeShared moe, int minSlots, double vramBandwidth, Action<string>? log = null,
    int probeDispatches = 1)
    : IElasticMemory, IDisposable
{
    private readonly GpuExpertCache _cache = moe.Cache ?? throw new ArgumentException("no expert cache", nameof(moe));
    private readonly ulong _maxBytes = moe.Cache.Bytes;
    private ResidencyProbe? _probe;

    private long _missesAtGrow = moe.Stats.Misses;

    public string Name => "expert cache";
    public MemoryTier Tier => MemoryTier.Vram;
    public ulong Bytes => _cache.Bytes;
    public ulong MaxBytes => _maxBytes;
    public int LiveUnits => _cache.LivePages;
    public int Units => _cache.PageCount;

    /// <summary>The page <see cref="Grow"/> adds next: the lowest dropped index (the highest residency priority of
    /// the dropped pages), or -1.</summary>
    private int NextPage
    {
        get
        {
            for (int i = 0; i < _cache.PageCount; i++)
            {
                if (_cache.PageBuffer(i) is null)
                {
                    return i;
                }
            }
            return -1;
        }
    }

    public ulong GrowBytes => NextPage is var i and >= 0 ? (ulong)_cache.PageSlots(i) * _cache.SlotBytes : 0;

    public bool WantsMore => moe.Stats.Misses != _missesAtGrow;

    /// <summary>A prefill-only cache (Cpu mode: decode runs every expert on the CPU) is shrink level 3: it goes
    /// whole before GPU layers do.</summary>
    public bool Optional => moe.Options.Mode == ExpertMode.Cpu;

    /// <summary>Allocates the next dropped page, then probes it: a page Windows placed in system memory is dropped
    /// again at once (it would be slower than the CPU path). Below the minimum slots, pages are added until the cache
    /// reaches it (or no dropped page is left), so the floor does not drop them again.</summary>
    public ElasticGrow Grow()
    {
        _missesAtGrow = moe.Stats.Misses;
        int first = NextPage;
        if (first < 0)
        {
            return ElasticGrow.Failed("no dropped page");
        }
        var added = new List<int>();
        ulong bytes = 0;
        do
        {
            int i = NextPage;
            ulong b = moe.AddCachePage(i);
            if (b == 0)
            {
                Release(added);
                return ElasticGrow.Failed("out of video memory");
            }
            added.Add(i);
            bytes += b;
            double bw = FakeBandwidth is { } fake ? fake(i)
                : (_probe ??= new ResidencyProbe(moe.Gpu.Device, probeDispatches)).MeasureReadBandwidth([(GpuBufferRange)_cache.PageBuffer(i)!])[0];
            if (bw < DemotedBelow)
            {
                Release(added);
                return ElasticGrow.Failed($"page {i} was placed in system memory ({bw / 1e9:F0} GB/s)");
            }
        }
        while (_cache.LiveSlots < minSlots && NextPage >= 0);
        return new ElasticGrow(first, added.Count, bytes);
    }

    /// <summary>Drops the pages a failed <see cref="Grow"/> added.</summary>
    private void Release(List<int> added)
    {
        foreach (int i in added)
        {
            moe.DropCachePage(i);
        }
    }

    /// <summary>Bandwidth below which a page counts as demoted (<see cref="ResidencyProbe.DemotedBelow"/>).</summary>
    public double DemotedBelow { get; } = ResidencyProbe.DemotedBelow(vramBandwidth);

    /// <summary>Tests: replaces the read probe (page index -> bandwidth in bytes/s); its verdict is trusted.</summary>
    internal Func<int, double>? FakeBandwidth { get; set; }

    public ElasticCheck DropDemoted(bool trustProbe)
    {
        long t0 = System.Diagnostics.Stopwatch.GetTimestamp();
        int[] live = Enumerable.Range(0, _cache.PageCount).Where(i => _cache.PageBuffer(i) is not null).ToArray();
        double[] bandwidth = new double[_cache.PageCount];
        Array.Fill(bandwidth, double.NaN);
        double[] measured;
        if (FakeBandwidth is { } fake)
        {
            measured = live.Select(fake).ToArray();
        }
        else
        {
            _probe ??= new ResidencyProbe(moe.Gpu.Device, probeDispatches);
            measured = _probe.MeasureReadBandwidth(live.Select(i => (GpuBufferRange)_cache.PageBuffer(i)!).ToList());
        }
        var demoted = new List<int>();
        for (int j = 0; j < live.Length; j++)
        {
            bandwidth[live[j]] = measured[j];
            if (measured[j] < DemotedBelow)
            {
                demoted.Add(live[j]);
            }
        }
        var released = new List<int>();
        ulong bytes = 0;
        if ((trustProbe || FakeBandwidth is not null) && demoted.Count > 0)
        {
            foreach (int i in demoted)
            {
                bytes += moe.DropCachePage(i);
                released.Add(i);
            }
            bytes += ApplyFloor(released);
        }
        return new ElasticCheck(bandwidth, released, bytes,
            System.Diagnostics.Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
    }

    public ulong Shrink(ulong bytes, string reason)
    {
        ulong released = 0;
        var pages = new List<int>();
        for (int i = _cache.PageCount - 1; i >= 0 && released < bytes; i--)
        {
            if (_cache.PageBuffer(i) is not null)
            {
                released += moe.DropCachePage(i);
                pages.Add(i);
            }
        }
        return released + ApplyFloor(pages);
    }

    /// <summary>Drops every page once fewer than the minimum slots are live; adds them to <paramref name="released"/>.</summary>
    private ulong ApplyFloor(List<int> released)
    {
        if (_cache.LivePages == 0 || _cache.LiveSlots >= minSlots)
        {
            return 0;
        }
        int left = _cache.LiveSlots;
        ulong bytes = 0;
        for (int i = 0; i < _cache.PageCount; i++)
        {
            if (_cache.PageBuffer(i) is not null)
            {
                bytes += moe.DropCachePage(i);
                released.Add(i);
            }
        }
        log?.Invoke($"memory: {left} expert slots are below the minimum of {minSlots}; the cache is off");
        return bytes;
    }

    public void Dispose() => _probe?.Dispose();
}
