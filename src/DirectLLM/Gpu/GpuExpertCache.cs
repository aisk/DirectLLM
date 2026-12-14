namespace DirectLLM.Gpu;

/// <summary>The VRAM expert slot cache: up to <see cref="ExpertPages.MaxPages"/> page buffers of fixed-size slots
/// shared by all MoE layers, with LRU bookkeeping (<see cref="ExpertSlotLru"/>).
///
/// Pages can be released one at a time (<see cref="DropPage"/>, the memory governor's shrink) and allocated again
/// (<see cref="AddPage"/>, its grow): their slots are
/// retired in the LRU, so no (layer, expert) maps to them again, and their kernel binding points at a small
/// placeholder no slot table refers to. The slot numbers of the other pages do not move.</summary>
internal sealed class GpuExpertCache : IDisposable
{
    private readonly GpuBuffer?[] _pages;
    private readonly GpuBuffer _placeholder;
    private readonly GpuDevice _device;

    public GpuExpertCache(GpuDevice device, int slots, ulong slotBytes, int layers, int nExp, ulong maxPageBytes,
        int partitions = 0)
    {
        if (slots <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(slots));
        }
        _device = device;
        SlotBytes = slotBytes;
        SlotsPerPage = (int)Math.Min(slots, (long)(maxPageBytes / slotBytes));
        int pages = (slots + SlotsPerPage - 1) / SlotsPerPage;
        if (SlotsPerPage <= 0 || pages > ExpertPages.MaxPages)
        {
            throw new ArgumentException($"{slots} slots of {slotBytes} bytes need more than {ExpertPages.MaxPages} pages");
        }
        _pages = new GpuBuffer?[pages];
        _placeholder = device.CreateBuffer(256, GpuBufferKind.Device, "expert-cache-dropped");
        try
        {
            for (int i = 0; i < pages; i++)
            {
                int n = Math.Min(SlotsPerPage, slots - i * SlotsPerPage);
                _pages[i] = device.CreateBuffer((ulong)n * slotBytes, GpuBufferKind.Device, $"expert-cache-{i}");
                device.SetResidencyPriority(_pages[i]!, GpuDevice.ElasticPriority(i));
            }
        }
        catch
        {
            Dispose();
            throw;
        }
        if (partitions > slots)
        {
            throw new ArgumentException($"{slots} slots cannot be split into {partitions} per-layer partitions",
                nameof(partitions));
        }
        if (partitions > 0)
        {
            // One LRU per layer over its share of the slots: no layer can evict another's experts.
            _lru = new ExpertSlotLru[partitions];
            _slotBase = new int[partitions + 1];
            for (int i = 0; i < partitions; i++)
            {
                int n = slots / partitions + (i < slots % partitions ? 1 : 0);
                _slotBase[i + 1] = _slotBase[i] + n;
                _lru[i] = new ExpertSlotLru(n, nExp);
            }
            _nExp = 0;
        }
        else
        {
            _lru = [new ExpertSlotLru(slots, layers * nExp)];
            _slotBase = [0, slots];
            _nExp = nExp;
        }
        Slots = slots;
        Pages = BindPages();
    }

    private ExpertPages BindPages() =>
        new(_pages.Select(page => (GpuBufferRange)(page ?? _placeholder)).ToArray(), SlotBytes, SlotsPerPage);

    private readonly ExpertSlotLru[] _lru;
    private readonly int[] _slotBase;
    private readonly int _nExp;

    /// <summary>Whether each layer has its own LRU over a fixed share of the slots.</summary>
    public bool PerLayer => _nExp == 0;

    /// <summary>The LRU that manages <paramref name="layer"/>'s experts: its keys are keyBase + expert, its slots
    /// local indices (add slotBase for <see cref="SlotRange"/>).</summary>
    public ExpertSlotLru LruFor(int layer, out int slotBase, out int keyBase)
    {
        if (PerLayer)
        {
            slotBase = _slotBase[layer];
            keyBase = 0;
            return _lru[layer];
        }
        slotBase = 0;
        keyBase = layer * _nExp;
        return _lru[0];
    }

    /// <summary>The (layer, expert) of an LRU key of <paramref name="layer"/>'s LRU (see <see cref="LruFor"/>).</summary>
    public (int Layer, int Expert) KeyOwner(int layer, int key) => PerLayer ? (layer, key) : (key / _nExp, key % _nExp);

    /// <summary>The kernels' page bindings; rebuilt when a page is dropped (read it per batch).</summary>
    public ExpertPages Pages { get; private set; }
    public ulong SlotBytes { get; }
    public int SlotsPerPage { get; }

    /// <summary>Slots the cache was built with (dropped pages included).</summary>
    public int Slots { get; }

    /// <summary>Bytes of the live pages.</summary>
    public ulong Bytes => (ulong)_pages.Sum(p => (long)(p?.Size ?? 0));

    /// <summary>Pages the cache was built with.</summary>
    public int PageCount => _pages.Length;

    /// <summary>Pages not dropped.</summary>
    public int LivePages => _pages.Count(p => p is not null);

    /// <summary>Slots of the live pages.</summary>
    public int LiveSlots => Enumerable.Range(0, _pages.Length).Where(i => _pages[i] is not null).Sum(PageSlots);

    /// <summary>Slots of page <paramref name="i"/>.</summary>
    public int PageSlots(int i) => Math.Min(SlotsPerPage, Slots - i * SlotsPerPage);

    /// <summary>The buffer of page <paramref name="i"/>, or null when it was dropped.</summary>
    public GpuBuffer? PageBuffer(int i) => _pages[i];

    /// <summary>Releases page <paramref name="i"/>: retires its slots (each cached expert is reported to
    /// <paramref name="forget"/> as (layer, expert), so the caller can mark it uncached in the GPU slot map), rebinds
    /// the page to the placeholder and disposes the buffer (released once the GPU work recorded so far is done).
    /// Call between batches. Returns the bytes released (0 when the page was dropped already).</summary>
    public ulong DropPage(int i, Action<int, int> forget)
    {
        GpuBuffer? page = _pages[i];
        if (page is null)
        {
            return 0;
        }
        int first = i * SlotsPerPage;
        for (int g = first; g < first + PageSlots(i); g++)
        {
            int part = PerLayer ? Array.FindLastIndex(_slotBase, b => b <= g) : 0;
            int key = _lru[part].Retire(g - _slotBase[part]);
            if (key >= 0)
            {
                (int layer, int expert) = KeyOwner(part, key);
                forget(layer, expert);
            }
        }
        _pages[i] = null;
        Pages = BindPages();
        ulong bytes = page.Size;
        page.Dispose();
        return bytes;
    }

    /// <summary>Allocates dropped page <paramref name="i"/> again (the memory governor's grow): a new buffer at the
    /// page's residency priority, its slots restored as free in the LRU, the binding pointed back at it. Returns the
    /// bytes added: 0 when the page is live, or when the allocation failed for lack of video memory (the cache is
    /// unchanged). Call between batches.</summary>
    public ulong AddPage(int i)
    {
        if (_pages[i] is not null)
        {
            return 0;
        }
        GpuBuffer page;
        try
        {
            page = _device.CreateBuffer((ulong)PageSlots(i) * SlotBytes, GpuBufferKind.Device, $"expert-cache-{i}");
        }
        catch (OutOfVideoMemoryException)
        {
            return 0;
        }
        _device.SetResidencyPriority(page, GpuDevice.ElasticPriority(i));
        _pages[i] = page;
        int first = i * SlotsPerPage;
        // Restored from the last slot down, so the free stacks hand them out in slot order.
        for (int g = first + PageSlots(i) - 1; g >= first; g--)
        {
            int part = PerLayer ? Array.FindLastIndex(_slotBase, b => b <= g) : 0;
            _lru[part].Restore(g - _slotBase[part]);
        }
        Pages = BindPages();
        return page.Size;
    }

    /// <summary>Forgets every cached expert (e.g. after recorded uploads were discarded): all slots become free.</summary>
    public void Reset()
    {
        foreach (ExpertSlotLru lru in _lru)
        {
            for (int key = 0; key < lru.KeyCount; key++)
            {
                lru.Invalidate(key);
            }
        }
    }

    public GpuBufferRange SlotRange(int slot) =>
        (_pages[slot / SlotsPerPage] ?? throw new InvalidOperationException($"expert slot {slot} was dropped"))
        .Slice((ulong)(slot % SlotsPerPage) * SlotBytes, SlotBytes);

    public void Dispose()
    {
        foreach (GpuBuffer? p in _pages)
        {
            p?.Dispose();
        }
        _placeholder.Dispose();
    }
}
