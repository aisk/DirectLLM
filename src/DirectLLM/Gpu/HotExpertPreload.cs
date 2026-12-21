using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The hot-expert preload of one model's GPU MoE layers (<see cref="Runtime.EngineOptions.PreloadHotExperts"/>):
/// the experts the VRAM expert cache holds (<see cref="HotExperts"/>, the list the engine writes), and the uploads of
/// a list into the cache's free slots after the next load (<see cref="Step"/>, <see cref="Prefetch"/>), which the
/// engine's background scheduler drives while the engine is idle.
///
/// The uploads go through <see cref="GpuMoeShared.Uploader"/>'s background staging, from the mmap; their copies are
/// recorded by <see cref="GpuMoeShared.CommitUploads"/>, which asks this class which uploads are the preload's
/// (<see cref="Take"/>) and enters those into a free slot at the LRU end (<see cref="GpuMoeShared.AllocateColdSlot"/>),
/// never evicting what a forward pass used. A forward pass never waits for a preload upload in flight
/// (<see cref="WaitFor"/>). Used under the engine's gate, except <see cref="Prefetch"/>.</summary>
internal sealed unsafe class HotExpertPreload
{
    private readonly GpuMoeShared _moe;
    private readonly GgufFile _file;
    private readonly Func<int, int, bool> _notPreloading;

    // The uploads in flight, by layer * experts + expert (null before the first step).
    private bool[]? _preloading;
    private int _inFlight;
    private MmapExpertWeights[] _sources = [];

    public HotExpertPreload(GpuMoeShared moe, GgufFile file)
    {
        if (moe.Cache is null || moe.Uploader is null)
        {
            throw new ArgumentException("the hot-expert preload needs an expert cache and an uploader", nameof(moe));
        }
        _moe = moe;
        _file = file;
        _notPreloading = (layer, expert) => !IsPreloading(layer, expert);
    }

    /// <summary>Experts the preload has put into the cache, and their bytes.</summary>
    public int Experts { get; private set; }
    public long Bytes { get; private set; }

    /// <summary>Whether a preload upload is in flight (its copy not recorded yet).</summary>
    public bool InFlight => _inFlight > 0;

    /// <summary>For <see cref="ExpertUploader.TryTakeCompleted"/>: which in-flight uploads a waiting caller waits for
    /// (every one but the preload's, whose memcpy may still read the SSD). Null before the first step.</summary>
    public Func<int, int, bool>? WaitFor => _preloading is null ? null : _notPreloading;

    private bool IsPreloading(int layer, int expert) =>
        _preloading is { } p && p[layer * _moe.Gpu.Config.ExpertCount + expert];

    /// <summary>Whether the finished upload of (layer, expert) is the preload's; if so it is no longer in flight.</summary>
    public bool Take(int layer, int expert)
    {
        if (!IsPreloading(layer, expert))
        {
            return false;
        }
        _preloading![layer * _moe.Gpu.Config.ExpertCount + expert] = false;
        _inFlight--;
        return true;
    }

    /// <summary>A preload upload of <paramref name="bytes"/> was copied into the cache.</summary>
    public void Committed(ulong bytes)
    {
        Experts++;
        Bytes += (long)bytes;
    }

    /// <summary>After a failed copy: clears the marks of experts whose upload is no longer in flight, so nothing waits
    /// for them.</summary>
    public void Resync()
    {
        if (_preloading is null)
        {
            return;
        }
        int nExp = _moe.Gpu.Config.ExpertCount;
        _inFlight = 0;
        for (int key = 0; key < _preloading.Length; key++)
        {
            if (_preloading[key] && !_moe.Uploader!.AsyncPending(key / nExp, key % nExp))
            {
                _preloading[key] = false;
            }
            _inFlight += _preloading[key] ? 1 : 0;
        }
    }

    /// <summary>The experts the cache holds for the GPU layers, most recently used first. With per-layer partitions,
    /// whose recencies are not comparable, the layers take turns: every layer's most recent, then every layer's
    /// second, and so on.</summary>
    public List<HotExpert> HotExperts()
    {
        GpuExpertCache cache = _moe.Cache!;
        var hot = new List<HotExpert>();
        if (!cache.PerLayer)
        {
            ExpertSlotLru lru = cache.LruFor(0, out _, out _);
            foreach (int slot in lru.MruOrder())
            {
                (int layer, int expert) = cache.KeyOwner(0, lru.KeyAt(slot));
                hot.Add(new HotExpert(layer, expert));
            }
            return hot;
        }
        int layers = _moe.GpuLayers;
        var lists = new List<int>[layers];
        for (int l = 0; l < layers; l++)
        {
            ExpertSlotLru lru = cache.LruFor(l, out _, out _);
            lists[l] = lru.MruOrder().Select(lru.KeyAt).ToList();
        }
        for (int rank = 0; hot.Count < lists.Sum(x => x.Count); rank++)
        {
            for (int l = 0; l < layers; l++)
            {
                if (rank < lists[l].Count)
                {
                    hot.Add(new HotExpert(l, lists[l][rank]));
                }
            }
        }
        return hot;
    }

    /// <summary>One step, between forward passes (under the engine's gate): records the copies of the preload's
    /// finished uploads (into free slots at the LRU end), then starts background uploads
    /// (<see cref="ExpertUploader.TryBeginAsync"/>, from the mmap) for the next experts of <paramref name="experts"/>
    /// from <paramref name="next"/> on, skipping the ones cached already and those of a layer without a free slot,
    /// while a staging buffer is free. Returns false when the preload is over: every entry passed or no free slot
    /// left, and nothing in flight.</summary>
    public bool Step(IReadOnlyList<HotExpert> experts, ref int next)
    {
        GpuMoeShared moe = _moe;
        GpuExpertCache cache = moe.Cache!;
        ExpertUploader uploader = moe.Uploader!;
        ModelConfig c = moe.Gpu.Config;
        int gpuLayers = moe.GpuLayers;
        _preloading ??= new bool[c.LayerCount * c.ExpertCount];
        if (_sources.Length == 0)
        {
            _sources = Enumerable.Range(0, gpuLayers).Select(l => new MmapExpertWeights(_file, l,
                c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount)).ToArray();
        }
        moe.EnsureMapValid();
        if (moe.CommitUploads(wait: false) > 0)
        {
            moe.Gpu.Submit("expert preload");
        }
        if (!uploader.WaitForAsyncStaging())
        {
            moe.Gpu.Submit("expert preload");
            uploader.WaitForAsyncStaging();
        }
        bool anyFree = false;
        for (int l = 0; l < (cache.PerLayer ? gpuLayers : 1); l++)
        {
            anyFree |= cache.LruFor(l, out _, out _).Free > (cache.PerLayer ? 0 : _inFlight);
        }
        if (!anyFree)
        {
            next = experts.Count;
        }
        while (next < experts.Count && uploader.CanBeginAsync)
        {
            (int layer, int expert) = experts[next];
            if (layer >= gpuLayers || expert >= c.ExpertCount)
            {
                next++;
                continue;
            }
            ExpertSlotLru lru = cache.LruFor(layer, out _, out int keyBase);
            int free = lru.Free - (cache.PerLayer ? 0 : _inFlight);
            if (free <= 0 || lru.Find(keyBase + expert) >= 0 || IsPreloading(layer, expert) ||
                uploader.AsyncPending(layer, expert))
            {
                next++;
                continue;
            }
            if (!uploader.TryBeginAsync(layer, expert, _sources[layer].Get(expert)))
            {
                break;
            }
            _preloading[layer * c.ExpertCount + expert] = true;
            _inFlight++;
            next++;
        }
        return next < experts.Count || _inFlight > 0;
    }

    /// <summary>Asks the OS to read the pages of <paramref name="experts"/> [from, from + count) of the mapped file
    /// ahead of their memcpy (one <c>PrefetchVirtualMemory</c> call, best effort), so the preload reads the SSD in
    /// large requests instead of page faults. Call it after a <see cref="Step"/>, from any thread (outside the gate;
    /// the model must outlive the call).</summary>
    public void Prefetch(IReadOnlyList<HotExpert> experts, int from, int count)
    {
        MmapExpertWeights[] sources = _sources;
        GpuExpertCache cache = _moe.Cache!;
        var ranges = new MemoryRange[Math.Max(0, Math.Min(count, experts.Count - from)) * 3];
        int n = 0;
        for (int i = from; i < from + count && i < experts.Count; i++)
        {
            (int layer, int expert) = experts[i];
            if (layer >= sources.Length || expert >= sources[layer].ExpertCount)
            {
                continue;
            }
            // Cached already: Step skips it. (Read outside the gate: a stale answer only costs a prefetch.)
            if (cache.LruFor(layer, out _, out int keyBase).Find(keyBase + expert) >= 0)
            {
                continue;
            }
            ExpertWeights w = sources[layer].Get(expert);
            ranges[n++] = new MemoryRange { Address = (nint)w.Gate.Data, Bytes = (nuint)w.Gate.ByteSize };
            ranges[n++] = new MemoryRange { Address = (nint)w.Up.Data, Bytes = (nuint)w.Up.ByteSize };
            ranges[n++] = new MemoryRange { Address = (nint)w.Down.Data, Bytes = (nuint)w.Down.ByteSize };
        }
        if (n == 0 || !OperatingSystem.IsWindows())
        {
            return;
        }
        fixed (MemoryRange* r = ranges)
        {
            PrefetchVirtualMemory(-1, (nuint)n, r, 0); // a failure only means the memcpy faults the pages in
        }
    }

    [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
    private struct MemoryRange
    {
        public nint Address;
        public nuint Bytes;
    }

    [System.Runtime.InteropServices.DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool PrefetchVirtualMemory(nint process, nuint entries, MemoryRange* ranges, uint flags);
}
