namespace DirectLLM.Gpu;

/// <summary>What a use of an expert key is, for the policies that weigh uses (<see cref="IExpertSlotPolicy"/>).</summary>
internal enum SlotUse
{
    /// <summary>A decode or verify row used the expert.</summary>
    Decode,

    /// <summary>A prompt batch under <see cref="GpuMoeOptions.ScanMinTokens"/> tokens used it.</summary>
    Prefill,

    /// <summary>A prompt batch of at least <see cref="GpuMoeOptions.ScanMinTokens"/> tokens used it (a scan).</summary>
    Scan,

    /// <summary>A background upload entered the cache (the use was counted at the miss).</summary>
    Commit,
}

/// <summary>An eviction (and admission) policy of the VRAM expert cache behind the surface of
/// <see cref="ExpertSlotLru"/>, the one the engine's protocol calls (<see cref="GpuMoeBody"/>,
/// <see cref="GpuMoeShared.CommitUploads"/>): per batch <see cref="BeginBatch"/>, a hit or a miss per distinct expert,
/// then slots for the misses that are uploaded. <c>dllm dev expert-sim</c> replays routing traces through these.</summary>
internal interface IExpertSlotPolicy
{
    int Capacity { get; }
    int KeyCount { get; }
    int Retired { get; }
    int Pinned { get; }
    int Free { get; }

    void BeginBatch();

    int Find(int key);

    /// <summary>A cached key: pinned and counted as used (<see cref="ExpertSlotLru.TryHit"/>). A key that is not
    /// cached returns false, and the frequency policies count the use.</summary>
    bool TryHit(int key, SlotUse use);

    /// <summary>A slot for an uncached key, evicting the policy's victim (<see cref="ExpertSlotLru.Allocate"/>).
    /// Returns -1 when every slot is pinned.</summary>
    int Allocate(int key, SlotUse use);

    /// <summary>A free slot without eviction at the cold end (<see cref="ExpertSlotLru.AllocateCold"/>).</summary>
    int AllocateCold(int key);

    /// <summary>The key <see cref="Allocate"/> would evict now: -1 with a free slot, -2 when nothing is evictable.</summary>
    int Victim();

    /// <summary>Whether a background upload of the uncached <paramref name="key"/> should start (the policy's own
    /// admission; the recency policies admit everything).</summary>
    bool Admit(int key);

    /// <summary>The next time <paramref name="key"/> is used (an oracle; only Belady reads it).</summary>
    void Future(int key, long next);

    /// <summary>A batch of <paramref name="tokens"/> rows of <paramref name="layer"/> is over: the clock of the
    /// decaying policies.</summary>
    void Advance(int layer, int tokens, SlotUse use);

    void Invalidate(int key);

    int Retire(int slot);

    void Restore(int slot);
}

/// <summary>Today's policy, exactly: the engine's <see cref="ExpertSlotLru"/> (LRU, pinned hits, scan inserts demoted).</summary>
internal sealed class LruSlotPolicy(int slots, int keys) : IExpertSlotPolicy
{
    private readonly ExpertSlotLru _lru = new(slots, keys);

    public int Capacity => _lru.Capacity;
    public int KeyCount => _lru.KeyCount;
    public int Retired => _lru.Retired;
    public int Pinned => _lru.Pinned;
    public int Free => _lru.Free;
    public void BeginBatch() => _lru.BeginBatch();
    public int Find(int key) => _lru.Find(key);
    public bool TryHit(int key, SlotUse use) => _lru.TryHit(key, out _);

    public int Allocate(int key, SlotUse use) => _lru.Allocate(key, out _, use == SlotUse.Scan);
    public int AllocateCold(int key) => _lru.AllocateCold(key);

    public int Victim()
    {
        if (_lru.Free > 0)
        {
            return -1;
        }
        foreach (int s in _lru.LruOrder())
        {
            return _lru.IsPinned(s) ? -2 : _lru.KeyAt(s);
        }
        return -2;
    }

    public bool Admit(int key) => true;

    public void Future(int key, long next)
    {
    }

    public void Advance(int layer, int tokens, SlotUse use)
    {
    }

    public void Invalidate(int key) => _lru.Invalidate(key);
    public int Retire(int slot) => _lru.Retire(slot);
    public void Restore(int slot) => _lru.Restore(slot);
}

/// <summary>How <see cref="ScoredSlotPolicy"/> picks its victim.</summary>
internal enum SlotScore
{
    /// <summary>Least recently used (as <see cref="ExpertSlotLru"/>; optionally without promoting scan hits).</summary>
    Lru,

    /// <summary>llama.cpp's ClassLRU: CRF (uses decayed with a half-life, kept across evictions), class
    /// floor(log2 CRF) of at most 7, victim the largest age / 2^class.</summary>
    Crf,

    /// <summary>ds4's hotness: the lowest decayed use count, ties by age.</summary>
    Hot,

    /// <summary>Belady's MIN: the key used again last; admits a miss only before the victim's next use.</summary>
    Belady,
}

/// <summary>The simulated policies (<see cref="SlotScore"/>) over the same slot bookkeeping as
/// <see cref="ExpertSlotLru"/> (free slots in slot order, pins, retired slots), with an O(slots) victim search.</summary>
internal sealed class ScoredSlotPolicy : IExpertSlotPolicy
{
    private const int Classes = 8;
    private readonly SlotScore _score;
    private readonly double _halfLife;
    private readonly double _prefillWeight;
    private readonly bool _promoteScanHits;
    private readonly int _experts;
    private readonly int _layer;
    private readonly int[] _slotOfKey;
    private readonly int[] _keyOfSlot;
    private readonly long[] _stamp;
    private readonly long[] _pinnedIn;
    private readonly int[] _free;
    private readonly bool[] _retired;
    private readonly List<int> _scanned = new();
    private readonly double[] _crf;
    private readonly double[] _lastUse;
    private readonly long[] _next;
    private readonly double[] _clock;
    private int _freeCount;
    private long _front, _back, _batch = 1;

    /// <summary><paramref name="halfLife"/>: tokens in which a use count halves (Crf, Hot);
    /// <paramref name="prefillWeight"/>: what a prompt token's use counts against a decode token's (0: prompts neither
    /// count nor advance the clock); <paramref name="promoteScanHits"/>: Lru promotes the hits of scan batches (today)
    /// or leaves their order; <paramref name="experts"/>: experts per layer of a global key space (key / experts =
    /// layer), 0 for one layer's partition (<paramref name="layer"/>).</summary>
    public ScoredSlotPolicy(int slots, int keys, SlotScore score, double halfLife = 128, double prefillWeight = 0,
        bool promoteScanHits = true, int experts = 0, int layer = 0)
    {
        if (slots <= 0 || keys <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(slots), $"{slots} slots, {keys} keys");
        }
        _score = score;
        _halfLife = halfLife;
        _prefillWeight = prefillWeight;
        _promoteScanHits = promoteScanHits;
        _experts = experts;
        _layer = layer;
        Capacity = slots;
        _slotOfKey = new int[keys];
        Array.Fill(_slotOfKey, -1);
        _keyOfSlot = new int[slots];
        Array.Fill(_keyOfSlot, -1);
        _stamp = new long[slots];
        _pinnedIn = new long[slots];
        _free = new int[slots];
        _retired = new bool[slots];
        for (int s = 0; s < slots; s++)
        {
            _free[s] = slots - 1 - s;
        }
        _freeCount = slots;
        _crf = new double[keys];
        _lastUse = new double[keys];
        _next = new long[keys];
        Array.Fill(_next, long.MaxValue);
        _clock = new double[experts > 0 ? (keys + experts - 1) / experts : layer + 1];
    }

    public int Capacity { get; }
    public int KeyCount => _slotOfKey.Length;
    public int Retired { get; private set; }
    public int Pinned { get; private set; }
    public int Free => _freeCount;

    public void BeginBatch()
    {
        // Scan inserts go to the cold end, in order (ExpertSlotLru.BeginBatch).
        foreach (int s in _scanned)
        {
            if (_keyOfSlot[s] >= 0)
            {
                _stamp[s] = --_back;
            }
        }
        _scanned.Clear();
        _batch++;
        Pinned = 0;
    }

    public int Find(int key) => _slotOfKey[key];

    public bool TryHit(int key, SlotUse use)
    {
        int slot = _slotOfKey[key];
        if (slot < 0)
        {
            Use(key, use);
            return false;
        }
        Pin(slot);
        bool promote = _score switch
        {
            SlotScore.Lru => _promoteScanHits || use != SlotUse.Scan,
            _ => Weight(use) > 0,
        };
        if (promote)
        {
            _stamp[slot] = ++_front;
        }
        Use(key, use);
        return true;
    }

    public int Allocate(int key, SlotUse use)
    {
        if (_slotOfKey[key] >= 0)
        {
            throw new InvalidOperationException($"key {key} is already cached in slot {_slotOfKey[key]}");
        }
        int slot;
        if (_freeCount > 0)
        {
            slot = _free[--_freeCount];
        }
        else
        {
            slot = VictimSlot();
            if (slot < 0)
            {
                return -1;
            }
            _slotOfKey[_keyOfSlot[slot]] = -1;
        }
        _keyOfSlot[slot] = key;
        _slotOfKey[key] = slot;
        Pin(slot);
        _stamp[slot] = ++_front;
        if (use == SlotUse.Scan && _score == SlotScore.Lru)
        {
            _scanned.Add(slot);
        }
        return slot;
    }

    public int AllocateCold(int key)
    {
        if (_slotOfKey[key] >= 0 || _freeCount == 0)
        {
            return -1;
        }
        int slot = _free[--_freeCount];
        _keyOfSlot[slot] = key;
        _slotOfKey[key] = slot;
        _stamp[slot] = --_back;
        return slot;
    }

    public int Victim()
    {
        if (_freeCount > 0)
        {
            return -1;
        }
        int s = VictimSlot();
        return s < 0 ? -2 : _keyOfSlot[s];
    }

    public bool Admit(int key)
    {
        if (_score != SlotScore.Belady)
        {
            return true;
        }
        int victim = Victim();
        return victim == -1 || (victim >= 0 && _next[key] < _next[victim]);
    }

    public void Future(int key, long next) => _next[key] = next;

    public void Advance(int layer, int tokens, SlotUse use)
    {
        double w = Weight(use);
        if (w > 0)
        {
            _clock[layer] += tokens * w;
        }
    }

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
        _free[_freeCount++] = slot;
    }

    public int Retire(int slot)
    {
        if (_retired[slot])
        {
            return -1;
        }
        int key = _keyOfSlot[slot];
        if (key >= 0)
        {
            Invalidate(key);
        }
        int at = Array.LastIndexOf(_free, slot, _freeCount - 1, _freeCount);
        Array.Copy(_free, at + 1, _free, at, _freeCount - at - 1);
        _freeCount--;
        _scanned.Remove(slot);
        _retired[slot] = true;
        Retired++;
        return key;
    }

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

    /// <summary>The decayed use count of <paramref name="key"/> now (for admission and tests).</summary>
    public double Count(int key) => _crf[key] * Math.Pow(2, -(Clock(LayerOf(key)) - _lastUse[key]) / _halfLife);

    private bool IsPinned(int slot) => _pinnedIn[slot] == _batch;

    private void Pin(int slot)
    {
        if (!IsPinned(slot))
        {
            _pinnedIn[slot] = _batch;
            Pinned++;
        }
    }

    private double Weight(SlotUse use) => use switch
    {
        SlotUse.Decode => 1,
        SlotUse.Commit => 0,
        _ => _prefillWeight,
    };

    private int LayerOf(int key) => _experts > 0 ? key / _experts : _layer;

    private double Clock(int layer) => _clock[layer];

    private void Use(int key, SlotUse use)
    {
        double w = Weight(use);
        if (w <= 0 || _score is SlotScore.Lru or SlotScore.Belady)
        {
            return;
        }
        _crf[key] = Count(key) + w;
        _lastUse[key] = Clock(LayerOf(key));
    }

    private int VictimSlot()
    {
        int best = -1;
        double bestScore = double.NegativeInfinity;
        for (int s = 0; s < Capacity; s++)
        {
            int key = _keyOfSlot[s];
            if (key < 0 || IsPinned(s))
            {
                continue;
            }
            // Larger is evicted first; ties go to the older stamp.
            double score = _score switch
            {
                SlotScore.Lru => 0,
                SlotScore.Crf => (Clock(LayerOf(key)) - _lastUse[key]) / Math.Pow(2, Class(_crf[key])),
                SlotScore.Hot => -Count(key),
                _ => _next[key],
            };
            if (best < 0 || score > bestScore || (score == bestScore && _stamp[s] < _stamp[best]))
            {
                best = s;
                bestScore = score;
            }
        }
        return best;
    }

    private static int Class(double crf) => crf < 2 ? 0 : Math.Min(Classes - 1, (int)Math.Log2(crf));
}
