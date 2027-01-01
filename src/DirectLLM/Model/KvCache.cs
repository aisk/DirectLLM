namespace DirectLLM.Model;

/// <summary>The KV cache of one session: one <see cref="IKvLayer"/> per layer, each created by (and living on the device of)
/// that layer's attention block, and the token log. <see cref="Length"/> counts valid positions; a sliding-window layer may
/// hold only the last of them (<see cref="KvWindow"/>).
///
/// The token log is the one record of which token sits at each position: <see cref="Tokens"/> is the session's
/// history, and blocks that look back at earlier tokens (Qwen4's n-gram embedding) read <see cref="History"/>
/// instead of keeping ids of their own. It is truncated, cleared and advanced with <see cref="Length"/>, so it
/// follows every rewind without a copy per checkpoint.</summary>
internal sealed class KvCache : IDisposable
{
    private readonly IKvLayer[] _layers;
    private readonly int[] _log;

    public int Capacity { get; }

    /// <summary>Number of valid positions [0, Length). Advanced by the forward pass; use <see cref="Truncate"/> or
    /// <see cref="Clear"/> to drop positions.</summary>
    public int Length { get; private set; }

    /// <summary>The token ids at positions [0, <see cref="Length"/>), a live view.</summary>
    public IReadOnlyList<int> Tokens { get; }

    /// <summary>The token ids before position <paramref name="pos"/>: valid positions, or staged ones of the running
    /// forward pass (<see cref="Stage"/>).</summary>
    public ReadOnlySpan<int> History(int pos) => _log.AsSpan(0, pos);

    /// <summary>Writes the ids of the next forward batch at [Length, Length + n): staged, not yet valid; they join the
    /// log when <see cref="Advance"/> marks their positions valid. Returns the staged ids.</summary>
    internal ReadOnlyMemory<int> Stage(ReadOnlySpan<int> tokens)
    {
        if (Length + tokens.Length > Capacity)
        {
            throw new ArgumentOutOfRangeException(nameof(tokens), $"{Length} + {tokens.Length} exceeds the capacity {Capacity}");
        }
        MakeRoom(tokens.Length);
        Reserve(Length + tokens.Length);
        tokens.CopyTo(_log.AsSpan(Length));
        return _log.AsMemory(Length, tokens.Length);
    }

    /// <summary>The largest batch every layer always has room for (<see cref="IKvLayer.MaxBatch"/>).</summary>
    public int MaxBatch => _layers.Length == 0 ? int.MaxValue : _layers.Min(l => l.MaxBatch);

    /// <summary>The first position every layer holds: above 0 once a sliding-window layer dropped rows.</summary>
    public int Origin => _layers.Length == 0 ? 0 : _layers.Max(l => l.Origin);

    /// <summary>Lets the sliding-window layers drop rows for the next <paramref name="n"/> positions. What they moved is
    /// submitted at once, also when a later layer fails: a pass whose work cannot be submitted discards it, and the rows of
    /// a layer whose origin moved would be lost with it.</summary>
    private void MakeRoom(int n)
    {
        int moved = 0;
        try
        {
            for (; moved < _layers.Length; moved++)
            {
                _layers[moved].MakeRoom(Length, n);
            }
        }
        finally
        {
            for (int i = 0; i < Math.Min(moved + 1, _layers.Length); i++)
            {
                _layers[i].CommitRoom();
            }
        }
    }

    /// <summary>Marks <paramref name="n"/> more positions valid (after a forward batch wrote them), with the ids
    /// <see cref="Stage"/> wrote for them.</summary>
    internal void Advance(int n)
    {
        if (n < 0 || Length + n > Capacity)
        {
            throw new ArgumentOutOfRangeException(nameof(n), $"{Length} + {n} exceeds the capacity {Capacity}");
        }
        Length += n;
    }

    // M-RoPE state, allocated when a position first differs from its slot (an image): per slot the (t, h, w)
    // rotary positions, the position the text after it takes, and its media key (0 for text).
    private int[]? _rope;
    private int[]? _next;
    private ulong[]? _keys;

    /// <summary>The rotary position the next text token takes: <see cref="Length"/> until an image, which spans
    /// fewer positions than tokens (M-RoPE).</summary>
    public int NextPosition => Length == 0 || _next is null ? Length : _next[Length - 1];

    /// <summary>True when some cached position differs from its slot (the cache holds an image).</summary>
    public bool HasMedia => _rope is not null;

    /// <summary>The media key of valid or staged slot <paramref name="slot"/>: 0 for text.</summary>
    public ulong MediaKey(int slot) => _keys is null ? 0 : _keys[slot];

    /// <summary>The (t, h, w) rotary position of valid or staged slot <paramref name="slot"/>.</summary>
    public (int T, int H, int W) RopePosition(int slot) =>
        _rope is null ? (slot, slot, slot) : (_rope[slot * 3], _rope[slot * 3 + 1], _rope[slot * 3 + 2]);

    /// <summary>Stages the rotary positions of the next <paramref name="n"/> slots [Length, Length + n), whose
    /// tokens are sequence indexes [<paramref name="index"/>, index + n) of a prompt with <paramref name="media"/>
    /// (null: text). Text continues from <see cref="NextPosition"/>; image token k of a span at position P sits at
    /// (P, P + k / width, P + k % width) and the text after the span at P + max(width, height) (Qwen2-VL M-RoPE, as
    /// llama.cpp's mtmd). Returns the (t, h, w) of each staged slot, or empty while every position equals its slot.</summary>
    internal ReadOnlyMemory<int> StagePositions(int n, PromptMedia? media, int index)
    {
        if (Length + n > Capacity)
        {
            throw new ArgumentOutOfRangeException(nameof(n), $"{Length} + {n} exceeds the capacity {Capacity}");
        }
        if (_rope is null)
        {
            if (media is null || !media.Spans.Any(s => s.Start < index + n && s.End > index))
            {
                return ReadOnlyMemory<int>.Empty;
            }
            _rope = new int[Capacity * 3];
            _next = new int[Capacity];
            _keys = new ulong[Capacity];
            for (int s = 0; s < Length; s++)
            {
                _rope[s * 3] = _rope[s * 3 + 1] = _rope[s * 3 + 2] = s;
                _next[s] = s + 1;
            }
        }
        int cur = NextPosition;
        for (int i = 0; i < n; i++)
        {
            int slot = Length + i;
            MediaSpan? span = media?.At(index + i);
            if (span is null)
            {
                _rope[slot * 3] = _rope[slot * 3 + 1] = _rope[slot * 3 + 2] = cur;
                _keys![slot] = 0;
                _next![slot] = ++cur;
                continue;
            }
            int k = index + i - span.Start;
            // The span's base position: the current one at its first token, else that of its first slot (staged in
            // this batch or cached by an earlier one).
            int p = k == 0 || slot - k < 0 ? cur : _rope[(slot - k) * 3];
            _rope[slot * 3] = p;
            _rope[slot * 3 + 1] = p + k / span.GridWidth;
            _rope[slot * 3 + 2] = p + k % span.GridWidth;
            _keys![slot] = span.Key;
            _next![slot] = cur = p + span.PositionCount;
        }
        return _rope.AsMemory(Length * 3, n * 3);
    }

    /// <summary>Forgets every position without touching the layers: their device was lost, and the cache is replaced
    /// before the next forward pass.</summary>
    internal void Forget() => Length = 0;

    /// <param name="attention">One attention block per cache layer, for layers <paramref name="firstLayer"/> and on.</param>
    /// <param name="firstLayer">Layer number of the first block: 0 for the trunk, n_layer for a cache of the MTP
    /// layers after it, whose blocks index the cache by their own layer numbers.</param>
    public KvCache(IReadOnlyList<IAttentionBlock> attention, int capacity, int firstLayer = 0)
    {
        Capacity = capacity;
        FirstLayer = firstLayer;
        _log = new int[capacity];
        Tokens = new TokenView(this);
        _layers = new IKvLayer[attention.Count];
        try
        {
            for (int i = 0; i < attention.Count; i++)
            {
                _layers[i] = attention[i].CreateKvLayer(capacity);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>The cache layer of block layer <paramref name="layer"/> (<see cref="FirstLayer"/> and on).</summary>
    public IKvLayer this[int layer] => _layers[layer - FirstLayer];

    /// <summary>Layer number of the first cache layer: 0 for the trunk, n_layer for a cache of the MTP layers.</summary>
    public int FirstLayer { get; }

    public int LayerCount => _layers.Length;

    /// <summary>Positions a growable layer (the GPU's KV) is created with: a short chat fits without growing, and the
    /// planner sizes the expert cache for it (docs/design.md, Context).</summary>
    public const int InitialPositions = 4096;

    /// <summary>Positions a growable layer starts with and grows by: <see cref="InitialPositions"/>, or
    /// <see cref="StepForTest"/> when set (a test that grows a small context several times).</summary>
    internal static int Step => StepForTest > 0 ? StepForTest : InitialPositions;

    /// <summary>Per thread, so tests running in parallel on other threads keep the real step (the DirectML attention
    /// pads keys up to the allocated positions, so a smaller step changes its rounding).</summary>
    [ThreadStatic]
    private static int _stepForTest;

    internal static int StepForTest { get => _stepForTest; set => _stepForTest = value; }

    /// <summary>Where a growing cache gets VRAM from and gives it back to (the memory governor's elastic items, through
    /// the engine); null: a growth that does not fit fails.</summary>
    public IKvReclaim? Reclaim { get; set; }

    /// <summary>Positions every layer holds now (<see cref="IKvLayer.Allocated"/>); <see cref="Capacity"/> once grown.</summary>
    public int Allocated => _layers.Length == 0 ? Capacity : _layers.Min(l => l.Allocated);

    /// <summary>Bytes the layers hold now.</summary>
    public long AllocatedBytes => _layers.Sum(l => l?.Bytes ?? 0);

    /// <summary>Grows every layer that holds fewer than <paramref name="positions"/> positions (at most
    /// <see cref="Capacity"/>), by at least an eighth and in steps of <see cref="InitialPositions"/>, so a decode
    /// grows it every few thousand tokens. A growth that does not fit asks <see cref="Reclaim"/> for VRAM (expert-cache
    /// pages) and tries again, then tries the exact size; when nothing is left it throws
    /// <see cref="Runtime.ContextOverflowException"/> and the cache keeps its positions and what it holds.</summary>
    public void Reserve(int positions)
    {
        positions = Math.Min(positions, Capacity);
        foreach (IKvLayer l in _layers)
        {
            if (l.Allocated >= positions)
            {
                continue;
            }
            if (_loaded > 0)
            {
                // A resize copies Length rows, of which there are none yet.
                throw new InvalidOperationException($"{_loaded} loaded positions are not adopted yet: reserve before loading");
            }
            int step = Math.Max(positions, l.Allocated + l.Allocated / 8);
            int target = Math.Min(Capacity, (step + Step - 1) / Step * Step);
            while (true)
            {
                try
                {
                    l.Resize(target, Length);
                    break;
                }
                catch (Gpu.OutOfVideoMemoryException e)
                {
                    ulong need = (ulong)l.BytesAt(target);
                    if (Reclaim?.Reclaim(need, $"KV cache growing to {target} positions") > 0)
                    {
                        continue;
                    }
                    if (target > positions)
                    {
                        target = positions;
                        continue;
                    }
                    throw new Runtime.ContextOverflowException(
                        $"The KV cache cannot grow past {Allocated} tokens ({positions} needed): no video memory is " +
                        $"left for it ({e.Message}). Start a new conversation, or load the model with a smaller " +
                        "--context.");
                }
            }
        }
    }

    private bool _held;

    /// <summary>Grows a new cache to its whole <see cref="Capacity"/> when the plan set that VRAM aside
    /// (<paramref name="planned"/>, given the bytes missing), and keeps it for the cache's life: a growth later could be
    /// refused because other programs took VRAM meanwhile. When it does not fit now the layers go back to
    /// where they started and grow as the context fills.</summary>
    internal void HoldCapacity(Func<ulong, bool> planned)
    {
        long missing = _layers.Sum(l => l.BytesAt(Capacity) - l.Bytes);
        if (_held || Length > 0 || missing <= 0 || !planned((ulong)missing))
        {
            return;
        }
        int[] start = _layers.Select(l => l.Allocated).ToArray();
        try
        {
            foreach (IKvLayer l in _layers)
            {
                l.Resize(Capacity, 0);
            }
            _held = true;
        }
        catch (Gpu.OutOfVideoMemoryException)
        {
            // Back to the start by hand: ShrinkToFit leaves small growths and reports to an expert cache that lent nothing.
            for (int i = 0; i < _layers.Length; i++)
            {
                try
                {
                    _layers[i].Resize(start[i], 0);
                }
                catch (Exception e) when (e is Gpu.OutOfVideoMemoryException or Gpu.DeviceRemovedException)
                {
                    break; // it keeps the larger storage
                }
            }
        }
    }

    /// <summary>After a truncation to a much shorter length (a new conversation in the same session): layers that
    /// hold more than twice what the length needs give the rest back, and <see cref="Reclaim"/> returns it to the
    /// expert cache, so short chats after a long one decode at the short-chat speed again. A cache that holds its capacity
    /// (<see cref="HoldCapacity"/>) keeps it: nothing else uses that VRAM.</summary>
    private void ShrinkToFit()
    {
        if (_held)
        {
            return;
        }
        int target = Math.Min(Capacity,
            (Math.Max(Length, Step) + Step - 1) / Step * Step);
        long before = AllocatedBytes;
        bool resized = false;
        foreach (IKvLayer l in _layers)
        {
            if (l.Bytes >= 2 * l.BytesAt(target))
            {
                try
                {
                    l.Resize(target, Length);
                    resized = true;
                }
                catch (Exception e) when (e is Gpu.OutOfVideoMemoryException or Gpu.DeviceRemovedException)
                {
                    // Keep the larger storage: shrinking only gives memory back (a lost device is seen by the next
                    // forward pass).
                    break;
                }
            }
        }
        if (resized && before > AllocatedBytes)
        {
            Reclaim?.Returned((ulong)(before - AllocatedBytes));
        }
    }

    public long Bytes => _layers.Sum(l => l?.Bytes ?? 0);

    /// <summary>About the host bytes <see cref="Save"/> takes with <paramref name="length"/> positions: the KV rows of
    /// that many positions, and per recurrent layer its live state and checkpoints.</summary>
    public long SaveBytes(int length) => _layers.Sum(l => l.IsRecurrent
        ? l.Bytes * (1 + CheckpointRing<object>.MaxCheckpoints) / CheckpointRing<object>.StateCopies
        : l.SaveBytes(length));

    /// <summary>What a new cache of this shape and capacity takes: VRAM when created and with <paramref name="positions"/>
    /// positions, and for the layers in host memory the commit of their whole capacity and the bytes written by that
    /// many positions.</summary>
    public NewCacheBytes SizeOfNew(int positions)
    {
        positions = Math.Min(Capacity, (Math.Max(1, positions) + Step - 1) / Step * Step);
        ulong start = 0, grown = 0, commit = 0, host = 0;
        foreach (IKvLayer l in _layers)
        {
            if (l.Device == "gpu")
            {
                start += (ulong)l.BytesAt(Math.Min(Capacity, l.Origin + Math.Min(Capacity, Step)));
                grown += (ulong)l.BytesAt(Math.Min(Capacity, l.Origin + positions));
            }
            else
            {
                commit += (ulong)l.Bytes;
                host += l.IsRecurrent ? (ulong)l.Bytes : (ulong)(l.Bytes * (double)positions / Capacity);
            }
        }
        return new NewCacheBytes(start, grown, commit, host);
    }

    /// <summary>Bytes the layers in VRAM hold.</summary>
    public ulong VramBytes => (ulong)_layers.Sum(l => l.Device == "gpu" ? l.Bytes : 0);

    /// <summary>True when some layer keeps a recurrent state (see <see cref="Truncate"/>).</summary>
    public bool IsRecurrent => _layers.Any(l => l?.IsRecurrent == true);

    /// <summary>False when some layer can no longer return to <see cref="Length"/> (a recurrent state whose update
    /// was discarded on the GPU): <see cref="Truncate"/> to <see cref="Length"/> settles on an earlier length.</summary>
    public bool HoldsLength => _layers.All(l => l.RestorableLength(Length) == Length);

    /// <summary>Drops positions from <paramref name="length"/> on. A recurrent layer (Qwen3.5's Gated DeltaNet) can
    /// only return to positions it holds a state for, so the cache may keep fewer: <see cref="Length"/> afterwards is
    /// the longest length not above <paramref name="length"/> that every layer can restore (callers re-evaluate the
    /// tokens from there). So can a sliding-window layer that dropped the rows a shorter length needs. Truncating to the current length also rolls recurrent layers back to it after a forward
    /// pass that failed part-way (it may have advanced some of them past <see cref="Length"/>).</summary>
    public void Truncate(int length)
    {
        Length = SettledLength(length);
        foreach (IKvLayer l in _layers)
        {
            l.Truncate(Length);
        }
        ShrinkToFit();
    }

    /// <summary>The length <see cref="Truncate"/>(<paramref name="length"/>) would keep: the longest length not above
    /// it (and not above <see cref="Length"/>) that every layer can restore.</summary>
    public int SettledLength(int length)
    {
        int target = Math.Clamp(length, 0, Length);
        while (true)
        {
            int settled = target;
            foreach (IKvLayer l in _layers)
            {
                settled = Math.Min(settled, Math.Clamp(l.RestorableLength(target), 0, target));
            }
            if (settled == target)
            {
                return target;
            }
            target = settled; // 0 is always restorable, so this ends
        }
    }

    /// <summary>True between <see cref="BeginSpeculation"/> and <see cref="EndSpeculation"/>.</summary>
    public bool Speculating { get; private set; }

    /// <summary>Starts speculative decoding at the current length: until <see cref="EndSpeculation"/>, every recurrent
    /// layer keeps its state after each of the newest <see cref="CheckpointRing{TBuffer}.SpeculationSlots"/> tokens
    /// (also after each row of a batch), so <see cref="Truncate"/> can drop up to that many rejected draft tokens
    /// without re-evaluating the accepted ones. KV layers need nothing: they truncate anywhere.</summary>
    public void BeginSpeculation()
    {
        if (Speculating)
        {
            throw new InvalidOperationException("The cache is already speculating");
        }
        Speculating = true;
        foreach (IKvLayer l in _layers)
        {
            l.BeginSpeculation(Length);
        }
    }

    /// <summary>Ends speculative decoding; the recurrent layers drop the states they kept for it.</summary>
    public void EndSpeculation()
    {
        if (!Speculating)
        {
            return;
        }
        Speculating = false;
        foreach (IKvLayer l in _layers)
        {
            l.EndSpeculation();
        }
    }

    /// <summary>Copies the cache to the host (<see cref="KvCacheState"/>), for <see cref="Restore"/> into a cache of the
    /// same model built on other devices. Recurrent layers are first rolled back to <see cref="Length"/> (as after a
    /// failed pass), so every layer holds exactly the valid positions. GPU layers read back submitted work only: the
    /// caller submits the open list first.</summary>
    public KvCacheState Save()
    {
        Truncate(Length);
        return new KvCacheState
        {
            Length = Length,
            Capacity = Capacity,
            FirstLayer = FirstLayer,
            Log = _log.AsSpan(0, Length).ToArray(),
            Rope = (int[]?)_rope?.Clone(),
            Next = (int[]?)_next?.Clone(),
            Keys = (ulong[]?)_keys?.Clone(),
            Speculating = Speculating,
            Layers = _layers.Select(l => l.Save(Length)).ToArray(),
        };
    }

    /// <summary>Makes this (new, empty) cache hold <paramref name="state"/>: the token log, the M-RoPE positions and
    /// every layer's state, whatever device each layer was on when it was saved and is on now, and whatever context the
    /// state was saved with as long as its positions fit this one. A state without M-RoPE positions (one assembled
    /// from disk) gets them from <paramref name="media"/>, the prompt it is a prefix of (null: text only). GPU layers
    /// upload: the caller submits the open list first (a new recurrent layer records the zeroing of its state there).</summary>
    public void Restore(KvCacheState state, PromptMedia? media = null)
    {
        if (state.Length > Capacity || state.FirstLayer != FirstLayer || state.Layers.Length != _layers.Length)
        {
            throw new InvalidOperationException(
                $"A cache of {state.Layers.Length} layers from {state.FirstLayer}, {state.Length} positions does not " +
                $"fit one of {_layers.Length} layers from {FirstLayer}, {Capacity} positions");
        }
        BeginLoad(state.Length);
        for (int i = 0; i < _layers.Length; i++)
        {
            _layers[i].Load(state.Layers[i]);
        }
        state.Log.AsSpan(0, state.Length).CopyTo(_log);
        _rope = Resized(state.Rope, 3 * state.Length, 3 * Capacity);
        _next = Resized(state.Next, state.Length, Capacity);
        _keys = Resized(state.Keys, state.Length, Capacity);
        Speculating = state.Speculating;
        if (state.Rope is null && media is not null)
        {
            // Positions [0, Length) staged from the prompt, which holds the same tokens and images there.
            StagePositions(state.Length, media, 0);
        }
        Length = state.Length;
    }

    /// <summary>Forgets every position and makes room for <paramref name="positions"/>, which <see cref="LoadRows"/> and
    /// <see cref="Adopt"/> bring. Until then a recurrent layer still holds its old state: when they do not get there, the
    /// caller clears the cache.</summary>
    public void BeginLoad(int positions)
    {
        // Not Clear(): a GPU layer would record the zeroing of its state in the open list, before which no upload may
        // run, and the expert cache would grow into what Reserve takes again.
        (Length, _loaded, Speculating) = (0, 0, false);
        (_rope, _next, _keys) = (null, null, null);
        foreach (IKvLayer l in _layers.Where(l => l.Origin > 0))
        {
            l.Truncate(0);
        }
        Reserve(positions);
    }

    private static T[]? Resized<T>(T[]? source, int count, int capacity)
    {
        if (source is null)
        {
            return null;
        }
        var result = new T[capacity];
        source.AsSpan(0, Math.Min(count, source.Length)).CopyTo(result);
        return result;
    }

    /// <summary>What each layer saves per position, in layer order.</summary>
    public KvRowLayout[] Layouts => _layers.Select(l => l.Layout).ToArray();

    /// <summary>Every recurrent layer's live state at <see cref="Length"/> (null for the other layers): an anchor
    /// (docs/design-prefix-cache.md, "Anchors"). The layers must hold <see cref="Length"/>
    /// (<see cref="HoldsLength"/>); GPU layers read back submitted work, so the caller submits the open list first.</summary>
    public float[]?[] SaveRecurrent() => _layers.Select(l => l.IsRecurrent ? l.SaveRecurrent(Length) : null).ToArray();

    /// <summary>The rows of positions [0, <paramref name="length"/>) (at most <see cref="Length"/>) of the layers that
    /// have rows, without the recurrent states (their layers save an empty state of that length; an anchor supplies
    /// them): the head of a prompt for the disk tier. GPU layers read back submitted work.</summary>
    public KvCacheState SavePrefix(int length)
    {
        length = Math.Clamp(length, 0, Length);
        return new KvCacheState
        {
            Length = length,
            Capacity = Capacity,
            FirstLayer = FirstLayer,
            Log = _log.AsSpan(0, length).ToArray(),
            Rope = _rope is null ? null : _rope.AsSpan(0, 3 * length).ToArray(),
            Next = _next is null ? null : _next.AsSpan(0, length).ToArray(),
            Keys = _keys is null ? null : _keys.AsSpan(0, length).ToArray(),
            Layers = SaveRows(0, length),
        };
    }

    /// <summary>Per layer the rows of positions [<paramref name="first"/>, <paramref name="end"/>), at most up to
    /// <see cref="Length"/> (<see cref="IKvLayer.SaveRows"/>): a long cache read a range at a time. With
    /// <paramref name="reuse"/> (the last range, which is lost) ranges of one size take the same host memory. GPU layers
    /// read back submitted work: the caller submits the open list first.</summary>
    public KvLayerState[] SaveRows(int first, int end, KvLayerState[]? reuse = null)
    {
        if (first < 0 || end < first || end > Length)
        {
            throw new ArgumentOutOfRangeException(nameof(end), $"rows [{first}, {end}) of {Length} positions");
        }
        return _layers.Select((l, i) => l.SaveRows(first, end, reuse?[i])).ToArray();
    }

    /// <summary>The end of the rows <see cref="LoadRows"/> wrote that <see cref="Adopt"/> has not made positions yet.</summary>
    private int _loaded;

    /// <summary>Writes a range <see cref="SaveRows"/> copied from a cache of the same layers into this empty one, after the
    /// ranges before it. <see cref="BeginLoad"/> has made room for it (the cache cannot grow between the first range and
    /// <see cref="Adopt"/>). The rows count once <see cref="Adopt"/> says how many there are; when a range fails, those
    /// before it are forgotten too. GPU layers upload: the caller submits the open list first.</summary>
    public void LoadRows(IReadOnlyList<KvLayerState> rows)
    {
        CheckEmpty(rows.Count);
        int loaded = _loaded;
        _loaded = 0;
        for (int i = 0; i < _layers.Length; i++)
        {
            _layers[i].LoadRows(rows[i]);
        }
        _loaded = rows.Count == 0 ? loaded : Math.Max(loaded, rows.Max(r => r.Length));
    }

    /// <summary>Makes this empty cache hold the positions [0, log.Length), whose rows <see cref="LoadRows"/> has written:
    /// their token ids, per recurrent layer its state there (<paramref name="recurrent"/>, null without such layers) and the
    /// M-RoPE positions from <paramref name="media"/>, the prompt they are a prefix of (null: text only). When it fails
    /// the cache is cleared. GPU layers upload: the caller submits the open list first.</summary>
    public void Adopt(ReadOnlySpan<int> log, IReadOnlyList<float[]?>? recurrent, PromptMedia? media = null)
    {
        CheckEmpty(recurrent?.Count ?? _layers.Length);
        try
        {
            if (log.Length > Allocated)
            {
                throw new ArgumentOutOfRangeException(nameof(log), $"{log.Length} positions, room for {Allocated}");
            }
            int rows = log.Length;
            if (_layers.Any(l => !l.IsRecurrent && l.RestorableLength(rows) != rows))
            {
                throw new InvalidOperationException($"a sliding-window layer dropped rows that {log.Length} positions need");
            }
            for (int i = 0; i < _layers.Length; i++)
            {
                if (_layers[i].IsRecurrent)
                {
                    LoadRecurrent(i, log.Length, recurrent);
                }
            }
            log.CopyTo(_log);
            (_rope, _next, _keys) = (null, null, null);
            StagePositions(log.Length, media, 0);
            Length = log.Length;
            _loaded = 0;
        }
        catch (Exception e) when (e is not Gpu.DeviceRemovedException)
        {
            Clear(); // the recurrent layers before the failed one hold a state of log.Length tokens
            throw;
        }
    }

    private void CheckEmpty(int layers)
    {
        if (Length > 0 || layers != _layers.Length)
        {
            throw new InvalidOperationException(
                $"Rows of {layers} layers for a cache of {_layers.Length} layers that holds {Length} positions");
        }
    }

    private void LoadRecurrent(int layer, int length, IReadOnlyList<float[]?>? recurrent)
    {
        float[] state = recurrent?[layer] ??
            throw new ArgumentException($"no state for recurrent layer {layer}", nameof(recurrent));
        _layers[layer].Load(new KvLayerState { Length = length, State = state });
    }

    /// <summary>Drops positions from <paramref name="length"/> on (at most <see cref="Length"/>) and puts the recurrent
    /// layers in <paramref name="recurrent"/> (per layer its state at <paramref name="length"/>, null for the other
    /// layers), whatever positions they hold: an anchor taken on this prefix resumes the cache there. Attention
    /// layers keep their rows below <paramref name="length"/>. GPU layers upload: the caller submits the open list
    /// first.</summary>
    public void Truncate(int length, IReadOnlyList<float[]?> recurrent)
    {
        if (length > Length || recurrent.Count != _layers.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(length), $"{length} of {Length} positions, {recurrent.Count} states");
        }
        for (int i = 0; i < _layers.Length; i++)
        {
            IKvLayer l = _layers[i];
            if (l.IsRecurrent)
            {
                LoadRecurrent(i, length, recurrent);
            }
            else
            {
                l.Truncate(length);
            }
        }
        Length = length;
    }

    public void Clear()
    {
        Length = 0;
        _loaded = 0;
        _rope = null;
        _next = null;
        _keys = null;
        foreach (IKvLayer l in _layers)
        {
            l.Clear();
        }
        ShrinkToFit();
    }

    private bool _disposed;

    /// <summary>Releases every layer; a second call does nothing (a rebuild releases a session's cache before the
    /// session replaces it).</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        foreach (IKvLayer l in _layers)
        {
            l?.Dispose();
        }
    }

    private sealed class TokenView(KvCache kv) : IReadOnlyList<int>
    {
        public int Count => kv.Length;

        public int this[int index] => (uint)index < (uint)kv.Length
            ? kv._log[index]
            : throw new ArgumentOutOfRangeException(nameof(index));

        public IEnumerator<int> GetEnumerator()
        {
            for (int i = 0; i < kv.Length; i++)
            {
                yield return kv._log[i];
            }
        }

        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
}

/// <summary>Bytes of a new cache (<see cref="KvCache.SizeOfNew"/>).</summary>
internal readonly record struct NewCacheBytes(ulong VramStart, ulong Vram, ulong HostCommit, ulong Host)
{
    public static NewCacheBytes operator +(NewCacheBytes a, NewCacheBytes b) =>
        new(a.VramStart + b.VramStart, a.Vram + b.Vram, a.HostCommit + b.HostCommit, a.Host + b.Host);
}

/// <summary>The VRAM a growing <see cref="KvCache"/> borrows from the elastic memory (the expert cache) and returns.</summary>
internal interface IKvReclaim
{
    /// <summary>Frees at least <paramref name="bytes"/> of elastic VRAM (or all there is); returns the bytes freed, 0
    /// when nothing is left.</summary>
    ulong Reclaim(ulong bytes, string reason);

    /// <summary>The cache gave back <paramref name="bytes"/>: the elastic memory may grow into them again.</summary>
    void Returned(ulong bytes);
}
