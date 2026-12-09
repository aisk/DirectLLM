namespace DirectLLM.Gpu;

/// <summary>The VRAM expert slot cache: up to <see cref="ExpertPages.MaxPages"/> page buffers of fixed-size slots
/// shared by all MoE layers, with LRU bookkeeping (<see cref="ExpertSlotLru"/>).</summary>
public sealed class GpuExpertCache : IDisposable
{
    private readonly GpuBuffer[] _pages;

    public GpuExpertCache(GpuDevice device, int slots, ulong slotBytes, int layers, int nExp, ulong maxPageBytes,
        int partitions = 0)
    {
        if (slots <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(slots));
        }
        SlotBytes = slotBytes;
        SlotsPerPage = (int)Math.Min(slots, (long)(maxPageBytes / slotBytes));
        int pages = (slots + SlotsPerPage - 1) / SlotsPerPage;
        if (SlotsPerPage <= 0 || pages > ExpertPages.MaxPages)
        {
            throw new ArgumentException($"{slots} slots of {slotBytes} bytes need more than {ExpertPages.MaxPages} pages");
        }
        _pages = new GpuBuffer[pages];
        try
        {
            for (int i = 0; i < pages; i++)
            {
                int n = Math.Min(SlotsPerPage, slots - i * SlotsPerPage);
                _pages[i] = device.CreateBuffer((ulong)n * slotBytes, GpuBufferKind.Device, $"expert-cache-{i}");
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
        Pages = new ExpertPages(_pages[0], _pages[Math.Min(1, pages - 1)], _pages[Math.Min(2, pages - 1)],
            _pages[Math.Min(3, pages - 1)], slotBytes, SlotsPerPage);
    }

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

    public ExpertPages Pages { get; }
    public ulong SlotBytes { get; }
    public int SlotsPerPage { get; }
    public int Slots { get; }
    public ulong Bytes => (ulong)_pages.Sum(p => (long)p.Size);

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
        _pages[slot / SlotsPerPage].Slice((ulong)(slot % SlotsPerPage) * SlotBytes, SlotBytes);

    public void Dispose()
    {
        foreach (GpuBuffer? p in _pages)
        {
            p?.Dispose();
        }
    }
}
