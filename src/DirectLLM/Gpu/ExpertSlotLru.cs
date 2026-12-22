namespace DirectLLM.Gpu;

/// <summary>Slot bookkeeping of the VRAM expert cache: which (layer, expert) key occupies which slot, an O(1)
/// intrusive LRU list over the used slots, a stack of free slots, and per-batch pinning. Device independent (unit
/// tested on its own).
///
/// Protocol per MoE layer batch: <see cref="BeginBatch"/> unpins everything; <see cref="TryHit"/> every selected
/// expert first (hits are pinned and become most recently used); then <see cref="Allocate"/> a slot for each miss,
/// which takes a free slot or evicts the least recently used unpinned one, and pins it. Pinned slots are never
/// evicted within the batch, so the hits a batch relies on stay valid while its misses are uploaded. Pinned slots
/// always sit at the MRU end, so eviction takes the tail in O(1).</summary>
internal sealed class ExpertSlotLru
{
    private readonly int[] _slotOfKey;
    private readonly int[] _keyOfSlot;
    private readonly int[] _prev;
    private readonly int[] _next;
    private readonly long[] _pinnedIn;
    private readonly int[] _free;
    private readonly bool[] _retired;
    private readonly List<int> _scanned = new();
    private int _freeCount;
    private int _head = -1; // most recently used
    private int _tail = -1; // least recently used
    private long _batch = 1;

    public ExpertSlotLru(int slots, int keys)
    {
        if (slots <= 0 || keys <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(slots), $"{slots} slots, {keys} keys");
        }
        Capacity = slots;
        _slotOfKey = new int[keys];
        Array.Fill(_slotOfKey, -1);
        _keyOfSlot = new int[slots];
        Array.Fill(_keyOfSlot, -1);
        _prev = new int[slots];
        _next = new int[slots];
        _pinnedIn = new long[slots];
        _free = new int[slots];
        _retired = new bool[slots];
        // Free slots are handed out in slot order.
        for (int s = 0; s < slots; s++)
        {
            _free[s] = slots - 1 - s;
        }
        _freeCount = slots;
    }

    public int Capacity { get; }

    public int KeyCount => _slotOfKey.Length;

    /// <summary>Slots pinned in the current batch.</summary>
    public int Pinned { get; private set; }

    /// <summary>Slots that hold a key.</summary>
    public int Used => Capacity - _freeCount - Retired;

    /// <summary>Slots taken out of use by <see cref="Retire"/> (their memory was released).</summary>
    public int Retired { get; private set; }

    public bool IsRetired(int slot) => _retired[slot];

    /// <summary>Takes <paramref name="slot"/> out of use for good (its page was released): the key it held, if any,
    /// is forgotten and returned (-1 when the slot was free), and <see cref="Allocate"/> never hands the slot out
    /// again. Called between batches; a pinned slot is unpinned.</summary>
    public int Retire(int slot)
    {
        if (_retired[slot])
        {
            return -1;
        }
        int key = _keyOfSlot[slot];
        if (key >= 0)
        {
            Invalidate(key); // the slot goes to the free stack first
        }
        // Remove it from the free stack (order of the others kept).
        int at = Array.LastIndexOf(_free, slot, _freeCount - 1, _freeCount);
        Array.Copy(_free, at + 1, _free, at, _freeCount - at - 1);
        _freeCount--;
        _scanned.Remove(slot);
        _retired[slot] = true;
        Retired++;
        return key;
    }

    /// <summary>Puts a retired <paramref name="slot"/> back in use (its page was allocated again): it becomes free and
    /// is handed out before the other free slots. No effect on a slot in use.</summary>
    public void Restore(int slot)
    {
        if (!_retired[slot])
        {
            return;
        }
        _retired[slot] = false;
        Retired--;
        _free[_freeCount++] = slot;
    }

    public long Hits { get; private set; }
    public long Misses { get; private set; }
    public long Evictions { get; private set; }

    /// <summary>Starts a batch: unpins every slot. Slots filled by a scan allocation in the previous batch move to the
    /// LRU end (see <see cref="Allocate"/>).</summary>
    public void BeginBatch()
    {
        foreach (int s in _scanned)
        {
            if (_keyOfSlot[s] >= 0 && s != _tail)
            {
                Unlink(s);
                PushBack(s);
            }
        }
        _scanned.Clear();
        _batch++;
        Pinned = 0;
    }

    /// <summary>The slot holding <paramref name="key"/>, or -1 (no side effects).</summary>
    public int Find(int key) => _slotOfKey[key];

    public bool IsPinned(int slot) => _pinnedIn[slot] == _batch;

    /// <summary>If <paramref name="key"/> is cached: pins its slot, marks it most recently used, counts a hit.</summary>
    public bool TryHit(int key, out int slot)
    {
        slot = _slotOfKey[key];
        if (slot < 0)
        {
            return false;
        }
        Hits++;
        Pin(slot);
        Unlink(slot);
        PushFront(slot);
        return true;
    }

    /// <summary>Takes a slot for a missing <paramref name="key"/>: a free slot, else the least recently used
    /// unpinned one (its key is returned in <paramref name="evictedKey"/>, -1 if it was free). The slot is pinned and
    /// most recently used. Returns -1 when every slot is pinned (the caller must handle the key another way).
    ///
    /// <paramref name="scan"/> (prefill): the new entry is demoted to the LRU end once its batch is over, so it is
    /// the next victim unless it is hit again. A prefill sweeps every expert of every layer in order; with more
    /// experts than slots, plain LRU evicts exactly the experts the next batch needs first (0% hits), while
    /// demoting scan inserts keeps the older entries resident and streams the rest through a few slots.</summary>
    public int Allocate(int key, out int evictedKey, bool scan = false)
    {
        if (_slotOfKey[key] >= 0)
        {
            throw new InvalidOperationException($"key {key} is already cached in slot {_slotOfKey[key]}");
        }
        evictedKey = -1;
        int slot;
        if (_freeCount > 0)
        {
            slot = _free[--_freeCount];
        }
        else
        {
            slot = _tail;
            if (slot < 0 || IsPinned(slot))
            {
                return -1; // everything pinned: pinned slots are always at the MRU end
            }
            evictedKey = _keyOfSlot[slot];
            _slotOfKey[evictedKey] = -1;
            Evictions++;
            Unlink(slot);
        }
        Misses++;
        _keyOfSlot[slot] = key;
        _slotOfKey[key] = slot;
        Pin(slot);
        PushFront(slot);
        if (scan)
        {
            _scanned.Add(slot);
        }
        return slot;
    }

    /// <summary>Takes a free slot for a missing <paramref name="key"/> at the least recently used end, evicting nothing
    /// and pinning nothing (the hot-expert preload: experts added while the engine is idle, most recent first, so
    /// each is older than the ones before it and than anything a forward pass touched). Returns -1 when no slot is
    /// free or the key is cached already. Counts no miss.</summary>
    public int AllocateCold(int key)
    {
        if (_slotOfKey[key] >= 0 || _freeCount == 0)
        {
            return -1;
        }
        int slot = _free[--_freeCount];
        _keyOfSlot[slot] = key;
        _slotOfKey[key] = slot;
        PushBack(slot);
        return slot;
    }

    /// <summary>The key <see cref="Allocate"/> would evict now: -1 when a slot is free, -2 when every used slot is
    /// pinned.</summary>
    public int Victim()
    {
        if (_freeCount > 0)
        {
            return -1;
        }
        return _tail < 0 || IsPinned(_tail) ? -2 : _keyOfSlot[_tail];
    }

    /// <summary>Slots that are free (not used and not retired).</summary>
    public int Free => _freeCount;

    /// <summary>The key held by <paramref name="slot"/>, or -1.</summary>
    public int KeyAt(int slot) => _keyOfSlot[slot];

    /// <summary>Used slots from most to least recently used.</summary>
    public IEnumerable<int> MruOrder()
    {
        for (int s = _head; s >= 0; s = _next[s])
        {
            yield return s;
        }
    }

    /// <summary>Forgets <paramref name="key"/> (e.g. its upload failed): its slot becomes free.</summary>
    public void Invalidate(int key)
    {
        int slot = _slotOfKey[key];
        if (slot < 0)
        {
            return;
        }
        _slotOfKey[key] = -1;
        _keyOfSlot[slot] = -1;
        if (IsPinned(slot))
        {
            _pinnedIn[slot] = 0;
            Pinned--;
        }
        Unlink(slot);
        _free[_freeCount++] = slot;
    }

    /// <summary>Used slots from least to most recently used (for tests and diagnostics).</summary>
    public IEnumerable<int> LruOrder()
    {
        for (int s = _tail; s >= 0; s = _prev[s])
        {
            yield return s;
        }
    }

    private void Pin(int slot)
    {
        if (!IsPinned(slot))
        {
            _pinnedIn[slot] = _batch;
            Pinned++;
        }
    }

    private void Unlink(int s)
    {
        int p = _prev[s], n = _next[s];
        if (p >= 0)
        {
            _next[p] = n;
        }
        else
        {
            _head = n;
        }
        if (n >= 0)
        {
            _prev[n] = p;
        }
        else
        {
            _tail = p;
        }
        _prev[s] = _next[s] = -1;
    }

    private void PushFront(int s)
    {
        _prev[s] = -1;
        _next[s] = _head;
        if (_head >= 0)
        {
            _prev[_head] = s;
        }
        _head = s;
        if (_tail < 0)
        {
            _tail = s;
        }
    }

    private void PushBack(int s)
    {
        _next[s] = -1;
        _prev[s] = _tail;
        if (_tail >= 0)
        {
            _next[_tail] = s;
        }
        _tail = s;
        if (_head < 0)
        {
            _head = s;
        }
    }
}
