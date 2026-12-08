namespace DirectLLM.Gpu;

/// <summary>Slot bookkeeping of the VRAM expert cache: which (layer, expert) key occupies which slot, an O(1)
/// intrusive LRU list over the slots, and per-batch pinning. Device independent (unit tested on its own).
///
/// Protocol per MoE layer batch: <see cref="BeginBatch"/> unpins everything; <see cref="TryHit"/> every selected
/// expert first (hits are pinned and become most recently used); then <see cref="Allocate"/> a slot for each miss,
/// which evicts the least recently used unpinned slot (free slots first) and pins the new one. Pinned slots are
/// never evicted within the batch, so the hits a batch relies on stay valid while its misses are uploaded.
/// Pinned slots always sit at the MRU end, so eviction takes the tail in O(1).</summary>
public sealed class ExpertSlotLru
{
    private readonly int[] _slotOfKey;
    private readonly int[] _keyOfSlot;
    private readonly int[] _prev;
    private readonly int[] _next;
    private readonly long[] _pinnedIn;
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
        // Free slots form the list in slot order, slot 0 at the LRU end (used first).
        for (int s = slots - 1; s >= 0; s--)
        {
            PushFront(s);
        }
    }

    public int Capacity { get; }

    public int KeyCount => _slotOfKey.Length;

    /// <summary>Slots pinned in the current batch.</summary>
    public int Pinned { get; private set; }

    /// <summary>Slots that hold a key.</summary>
    public int Used { get; private set; }

    public long Hits { get; private set; }
    public long Misses { get; private set; }
    public long Evictions { get; private set; }

    /// <summary>Starts a batch: unpins every slot.</summary>
    public void BeginBatch()
    {
        _batch++;
        Pinned = 0;
    }

    /// <summary>The slot holding <paramref name="key"/>, or -1 (no side effects).</summary>
    public int Find(int key) => _slotOfKey[key];

    public int KeyOf(int slot) => _keyOfSlot[slot];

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
        Touch(slot);
        return true;
    }

    /// <summary>Takes a slot for a missing <paramref name="key"/>: a free slot, else the least recently used
    /// unpinned one (its key is returned in <paramref name="evictedKey"/>, -1 if it was free). The slot is pinned and
    /// most recently used. Returns -1 when every slot is pinned (the caller must handle the key another way).</summary>
    public int Allocate(int key, out int evictedKey)
    {
        if (_slotOfKey[key] >= 0)
        {
            throw new InvalidOperationException($"key {key} is already cached in slot {_slotOfKey[key]}");
        }
        evictedKey = -1;
        int slot = _tail;
        if (slot < 0 || IsPinned(slot))
        {
            return -1; // everything pinned: pinned slots are always at the MRU end
        }
        Misses++;
        evictedKey = _keyOfSlot[slot];
        if (evictedKey >= 0)
        {
            _slotOfKey[evictedKey] = -1;
            Evictions++;
        }
        else
        {
            Used++;
        }
        _keyOfSlot[slot] = key;
        _slotOfKey[key] = slot;
        Touch(slot);
        return slot;
    }

    /// <summary>Forgets <paramref name="key"/> (e.g. its upload failed): the slot becomes free and least recently used.</summary>
    public void Invalidate(int key)
    {
        int slot = _slotOfKey[key];
        if (slot < 0)
        {
            return;
        }
        _slotOfKey[key] = -1;
        _keyOfSlot[slot] = -1;
        Used--;
        if (IsPinned(slot))
        {
            _pinnedIn[slot] = 0;
            Pinned--;
        }
        Unlink(slot);
        PushBack(slot);
    }

    /// <summary>Slots from least to most recently used (for tests and diagnostics).</summary>
    public IEnumerable<int> LruOrder()
    {
        for (int s = _tail; s >= 0; s = _prev[s])
        {
            yield return s;
        }
    }

    private void Touch(int slot)
    {
        if (!IsPinned(slot))
        {
            _pinnedIn[slot] = _batch;
            Pinned++;
        }
        if (slot != _head)
        {
            Unlink(slot);
            PushFront(slot);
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
