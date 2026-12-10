using System.Runtime.InteropServices;

namespace DirectLLM.Storage;

/// <summary>The host RAM tier of the routed experts: one committed allocation of fixed-size slots, each holding one
/// expert (any key, e.g. layer * n_expert + expert), with slot bookkeeping:
/// <list type="bullet">
/// <item>Reserve / publish: a slot being filled is mapped to its key (so nobody reads the same expert twice) but is
/// not ready; <see cref="TryPin"/> reports it as loading and the caller waits for the read. Partially read slots are
/// never handed out as ready. <see cref="Abort"/> drops a failed fill; a failed fill someone pinned meanwhile is
/// orphaned and freed when its last pin goes, unless a pinner fills and publishes it first.</item>
/// <item>Pinning: a pin count per slot; pinned and loading slots are never evicted.</item>
/// <item>O(1) LRU: an intrusive list over the slots that are ready and unpinned (the only eviction candidates), plus a
/// free stack. Eviction takes the tail.</item>
/// <item>Advisory reservations (prefetch) only take a free slot or an LRU tail whose last use is older than the
/// stamp given, so a prefetch never evicts what the current step uses or just loaded on demand.</item>
/// </list>
/// Thread safe (one lock): reader threads publish while the forward thread pins.</summary>
public sealed unsafe class HostExpertArena : IDisposable
{
    private enum State : byte
    {
        Free,
        Loading,
        Ready,
    }

    private readonly object _sync = new();
    private readonly int[] _slotOfKey;
    private readonly int[] _keyOfSlot;
    private readonly int[] _pins;
    private readonly State[] _state;
    private readonly long[] _lastUse;
    private readonly bool[] _scan;
    private readonly bool[] _orphan;
    private readonly int[] _prev, _next;
    private readonly int[] _free;
    private int _freeCount;
    private int _head = -1, _tail = -1;
    private byte* _memory;

    public HostExpertArena(int slots, long slotBytes, int keys)
    {
        if (slots <= 0 || slotBytes <= 0 || keys <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(slots), $"{slots} slots of {slotBytes} bytes, {keys} keys");
        }
        Slots = slots;
        SlotBytes = (slotBytes + 63) / 64 * 64;
        _slotOfKey = new int[keys];
        Array.Fill(_slotOfKey, -1);
        _keyOfSlot = new int[slots];
        Array.Fill(_keyOfSlot, -1);
        _pins = new int[slots];
        _state = new State[slots];
        _lastUse = new long[slots];
        _scan = new bool[slots];
        _orphan = new bool[slots];
        _prev = new int[slots];
        _next = new int[slots];
        Array.Fill(_prev, -1);
        Array.Fill(_next, -1);
        _free = new int[slots];
        for (int s = 0; s < slots; s++)
        {
            _free[s] = slots - 1 - s; // handed out in slot order
        }
        _freeCount = slots;
        nuint bytes = (nuint)(SlotBytes * slots);
        _memory = (byte*)VirtualAlloc(null, bytes, MemCommit | MemReserve, PageReadWrite);
        if (_memory == null)
        {
            throw new OutOfMemoryException(
                $"cannot commit {bytes >> 20} MiB for the expert arena (error {Marshal.GetLastWin32Error()}); " +
                "use a smaller --ram-limit or expert-arena");
        }
    }

    public int Slots { get; }

    /// <summary>Slot stride (64-byte aligned).</summary>
    public long SlotBytes { get; }

    public long Bytes => SlotBytes * Slots;

    public int KeyCount => _slotOfKey.Length;

    public byte* Slot(int slot)
    {
        if ((uint)slot >= (uint)Slots)
        {
            throw new ArgumentOutOfRangeException(nameof(slot));
        }
        ObjectDisposedException.ThrowIf(_memory == null, this);
        return _memory + slot * SlotBytes;
    }

    /// <summary>Slots holding or loading a key.</summary>
    public int Used
    {
        get
        {
            lock (_sync)
            {
                return Slots - _freeCount;
            }
        }
    }

    public long Evictions { get; private set; }

    /// <summary>Pins the slot of <paramref name="key"/> if it is cached or loading; <paramref name="ready"/> tells
    /// which. The use is stamped with <paramref name="stamp"/>.</summary>
    public bool TryPin(int key, long stamp, out int slot, out bool ready)
    {
        lock (_sync)
        {
            slot = _slotOfKey[key];
            if (slot < 0)
            {
                ready = false;
                return false;
            }
            PinLocked(slot);
            _lastUse[slot] = Math.Max(_lastUse[slot], stamp);
            ready = _state[slot] == State.Ready;
            return true;
        }
    }

    /// <summary>The slot of <paramref name="key"/> (cached or loading), or -1. No side effects.</summary>
    public int Find(int key)
    {
        lock (_sync)
        {
            return _slotOfKey[key];
        }
    }

    public bool IsReady(int slot)
    {
        lock (_sync)
        {
            return _state[slot] == State.Ready;
        }
    }

    public int PinCount(int slot)
    {
        lock (_sync)
        {
            return _pins[slot];
        }
    }

    /// <summary>Reserves a slot for a missing <paramref name="key"/> (state loading): a free slot, else the least
    /// recently used ready and unpinned one (evicted). Demand reservations are pinned once; advisory ones are not, and
    /// only evict an entry last used before <paramref name="protectFrom"/>. Both are stamped with
    /// <paramref name="stamp"/>, so an unused prefetch is protected from later prefetches like a recent use. Returns -1
    /// when no slot can be taken.
    /// <paramref name="scan"/>: once unpinned the entry goes to the LRU end (it is the next victim), so a prefill
    /// sweep over every expert streams through a few slots instead of flushing the arena.</summary>
    public int Reserve(int key, long stamp, bool advisory = false, long protectFrom = long.MaxValue, bool scan = false)
    {
        lock (_sync)
        {
            if (_slotOfKey[key] >= 0)
            {
                throw new InvalidOperationException($"key {key} is already in slot {_slotOfKey[key]}");
            }
            int slot;
            if (_freeCount > 0)
            {
                slot = _free[--_freeCount];
            }
            else
            {
                slot = _tail;
                if (slot < 0 || (advisory && _lastUse[slot] >= protectFrom))
                {
                    return -1;
                }
                Unlink(slot);
                _slotOfKey[_keyOfSlot[slot]] = -1;
                Evictions++;
            }
            _keyOfSlot[slot] = key;
            _slotOfKey[key] = slot;
            _state[slot] = State.Loading;
            _pins[slot] = advisory ? 0 : 1;
            _lastUse[slot] = stamp;
            _scan[slot] = scan;
            _orphan[slot] = false;
            return slot;
        }
    }

    /// <summary>Marks a loading slot ready. Unpinned, it becomes the most recently used eviction candidate (the
    /// least recently used for a scan entry).</summary>
    public void Publish(int slot)
    {
        lock (_sync)
        {
            if (_state[slot] != State.Loading)
            {
                throw new InvalidOperationException($"slot {slot} is not loading");
            }
            _state[slot] = State.Ready;
            _orphan[slot] = false;
            if (_pins[slot] == 0)
            {
                Release(slot);
            }
        }
    }

    /// <summary>Drops a loading slot whose fill failed. Returns false when someone pinned it meanwhile: the slot stays
    /// reserved (orphaned) for that pinner to fill and publish, and is freed when its last pin is released without
    /// that. <paramref name="force"/> drops it regardless of pins (the caller owns every pin).</summary>
    public bool Abort(int slot, bool force = false)
    {
        lock (_sync)
        {
            if (_state[slot] != State.Loading)
            {
                throw new InvalidOperationException($"slot {slot} is not loading");
            }
            if (_pins[slot] > 0 && !force)
            {
                _orphan[slot] = true;
                return false;
            }
            FreeLocked(slot);
            return true;
        }
    }

    private void FreeLocked(int slot)
    {
        _slotOfKey[_keyOfSlot[slot]] = -1;
        _keyOfSlot[slot] = -1;
        _state[slot] = State.Free;
        _pins[slot] = 0;
        _orphan[slot] = false;
        _free[_freeCount++] = slot;
    }

    /// <summary>Slots in the loading state (reads in flight or orphaned fills; diagnostics).</summary>
    public int Loading
    {
        get
        {
            lock (_sync)
            {
                int n = 0;
                foreach (State st in _state)
                {
                    n += st == State.Loading ? 1 : 0;
                }
                return n;
            }
        }
    }

    /// <summary>Total pins held (diagnostics, tests).</summary>
    public int TotalPins
    {
        get
        {
            lock (_sync)
            {
                int n = 0;
                foreach (int p in _pins)
                {
                    n += p;
                }
                return n;
            }
        }
    }

    public void Unpin(int slot)
    {
        lock (_sync)
        {
            if (_pins[slot] <= 0)
            {
                throw new InvalidOperationException($"slot {slot} is not pinned");
            }
            if (--_pins[slot] == 0)
            {
                if (_state[slot] == State.Ready)
                {
                    Release(slot);
                }
                else if (_orphan[slot])
                {
                    FreeLocked(slot); // its fill failed and nobody filled it again
                }
            }
        }
    }

    /// <summary>Forgets every ready, unpinned entry (tests, diagnostics).</summary>
    public void Clear()
    {
        lock (_sync)
        {
            while (_tail >= 0)
            {
                int s = _tail;
                Unlink(s);
                _slotOfKey[_keyOfSlot[s]] = -1;
                _keyOfSlot[s] = -1;
                _state[s] = State.Free;
                _free[_freeCount++] = s;
            }
        }
    }

    /// <summary>Eviction candidates from least to most recently used.</summary>
    public int[] LruOrder()
    {
        lock (_sync)
        {
            var order = new List<int>();
            for (int s = _tail; s >= 0; s = _prev[s])
            {
                order.Add(s);
            }
            return order.ToArray();
        }
    }

    private void PinLocked(int slot)
    {
        if (_pins[slot]++ == 0 && _state[slot] == State.Ready)
        {
            Unlink(slot);
        }
    }

    private void Release(int slot)
    {
        if (_scan[slot])
        {
            _scan[slot] = false;
            PushBack(slot);
        }
        else
        {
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

    public void Dispose()
    {
        if (_memory != null)
        {
            VirtualFree(_memory, 0, MemRelease);
            _memory = null;
        }
    }

    private const uint MemCommit = 0x1000, MemReserve = 0x2000, MemRelease = 0x8000, PageReadWrite = 0x04;

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern void* VirtualAlloc(void* address, nuint size, uint type, uint protect);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool VirtualFree(void* address, nuint size, uint type);
}
