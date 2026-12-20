namespace DirectLLM.Model;

/// <summary>The snapshots of one recurrent state layer, shared by the CPU (<see cref="Cpu.DeltaNetStateLayer"/>) and
/// GPU (<see cref="Gpu.GpuDeltaNetStateLayer"/>) layers, which supply the buffers and do the copies. Two kinds:
/// <list type="bullet">
/// <item>Checkpoints: up to <see cref="MaxCheckpoints"/> positions, taken after prompt batches. A checkpoint at a
/// position replaces one at the same position; past the limit the oldest position goes.</item>
/// <item>Speculation slots: up to <see cref="SpeculationSlots"/> positions, the state after each of the newest tokens
/// evaluated while the cache speculates (<see cref="KvCache.BeginSpeculation"/>), so rejected draft tokens are rolled
/// back by restoring a slot instead of re-evaluating the accepted ones. Dropped when speculation ends.</item>
/// </list>
/// Each entry carries a tag for the owner (the GPU layer's submission epoch, to forget snapshots whose copy was
/// discarded). Buffers are allocated through the owner's factory (the GPU layer allocates all of them up front, the
/// CPU one on first use) and kept for reuse until the owner disposes <see cref="Buffers"/>.</summary>
internal sealed class CheckpointRing<TBuffer> where TBuffer : class
{
    /// <summary>Prompt checkpoints kept per layer; the oldest positions are dropped first.</summary>
    public const int MaxCheckpoints = 4;

    /// <summary>Speculation slots per layer: a draft of this many tokens is verified in one batch of
    /// SpeculationSlots + 1 rows and any prefix of it can be accepted without replay: the MTP depths 1 to 3
    /// (<see cref="Runtime.SpeculativeOptions.MaxDepth"/>).</summary>
    public const int SpeculationSlots = 3;

    /// <summary>Copies of the state per layer the planner counts: the live state, the checkpoints and the speculation
    /// slots.</summary>
    public const int StateCopies = 1 + MaxCheckpoints + SpeculationSlots;

    private readonly List<Entry> _checkpoints = new();
    private readonly List<Entry> _speculative = new();
    private readonly Stack<TBuffer> _spare = new();
    private readonly List<TBuffer> _buffers = new();
    private readonly Func<TBuffer> _allocate;

    private readonly record struct Entry(int Position, TBuffer Buffer, ulong Tag);

    /// <param name="allocate">Creates one snapshot buffer.</param>
    /// <param name="preallocate">Buffers to create now (the GPU layer: every one it may need).</param>
    public CheckpointRing(Func<TBuffer> allocate, int preallocate = 0)
    {
        _allocate = allocate;
        for (int i = 0; i < preallocate; i++)
        {
            TBuffer b = allocate();
            _buffers.Add(b);
            _spare.Push(b);
        }
    }

    /// <summary>Every buffer allocated so far, in use or spare (the owner disposes them).</summary>
    public IReadOnlyList<TBuffer> Buffers => _buffers;

    /// <summary>Positions of the checkpoints, ascending.</summary>
    public IReadOnlyList<int> CheckpointPositions => _checkpoints.Select(c => c.Position).ToArray();

    /// <summary>Positions of the speculation slots, ascending.</summary>
    public IReadOnlyList<int> SpeculationPositions => _speculative.Select(c => c.Position).ToArray();

    /// <summary>The buffer to snapshot the state at <paramref name="position"/> into as a checkpoint: the one already
    /// at that position, a spare, a new one, or the oldest checkpoint's other than the newest one at or before
    /// <paramref name="keep"/> (a super-batch's start, which a failed super-batch returns to; 0: none).</summary>
    public TBuffer TakeCheckpoint(int position, ulong tag = 0, int keep = 0) =>
        Take(_checkpoints, MaxCheckpoints, position, tag, keep);

    /// <summary>The buffer to snapshot the state at <paramref name="position"/> into as a speculation slot (same policy
    /// as <see cref="TakeCheckpoint"/> over the slots).</summary>
    public TBuffer TakeSpeculation(int position, ulong tag = 0) =>
        Take(_speculative, SpeculationSlots, position, tag);

    private TBuffer Take(List<Entry> list, int max, int position, ulong tag, int keep = 0)
    {
        TBuffer buffer;
        int at = list.FindIndex(c => c.Position == position);
        if (at >= 0)
        {
            buffer = list[at].Buffer;
            list.RemoveAt(at);
        }
        else if (list.Count >= max)
        {
            // The oldest position, passing over the one to keep: the newest at or before keep (a super-batch that
            // starts after decode steps, which take no checkpoint, rolls back to the prompt's last one).
            int kept = keep > 0 ? list.FindLastIndex(c => c.Position <= keep) : -1;
            int victim = kept == 0 && list.Count > 1 ? 1 : 0;
            buffer = list[victim].Buffer;
            list.RemoveAt(victim);
        }
        else if (_spare.Count > 0)
        {
            buffer = _spare.Pop();
        }
        else
        {
            buffer = _allocate();
            _buffers.Add(buffer);
        }
        list.Add(new Entry(position, buffer, tag));
        list.Sort((a, b) => a.Position.CompareTo(b.Position));
        return buffer;
    }

    /// <summary>True when a speculation slot holds <paramref name="position"/>.</summary>
    public bool HasSpeculation(int position) => _speculative.Exists(c => c.Position == position);

    /// <summary>The snapshot at <paramref name="position"/> (a speculation slot first, then a checkpoint), or null.</summary>
    public TBuffer? Find(int position)
    {
        int at = _speculative.FindIndex(c => c.Position == position);
        if (at >= 0)
        {
            return _speculative[at].Buffer;
        }
        at = _checkpoints.FindIndex(c => c.Position == position);
        return at >= 0 ? _checkpoints[at].Buffer : null;
    }

    /// <summary>The newest snapshot position not above <paramref name="length"/>, or 0.</summary>
    public int Restorable(int length)
    {
        int best = 0;
        foreach (Entry e in _checkpoints.Concat(_speculative))
        {
            if (e.Position <= length && e.Position > best)
            {
                best = e.Position;
            }
        }
        return best;
    }

    /// <summary>Drops the snapshots past <paramref name="length"/> (their tokens are gone).</summary>
    public void DropAfter(int length) => Drop(e => e.Position > length);

    /// <summary>Drops the speculation slots (speculation ended).</summary>
    public void DropSpeculation()
    {
        foreach (Entry e in _speculative)
        {
            _spare.Push(e.Buffer);
        }
        _speculative.Clear();
    }

    /// <summary>Drops the snapshots taken with <paramref name="tag"/>.</summary>
    public void DropTagged(ulong tag) => Drop(e => e.Tag == tag);

    /// <summary>Drops every snapshot.</summary>
    public void Clear() => Drop(_ => true);

    private void Drop(Predicate<Entry> match)
    {
        foreach (List<Entry> list in new[] { _checkpoints, _speculative })
        {
            for (int i = list.Count - 1; i >= 0; i--)
            {
                if (match(list[i]))
                {
                    _spare.Push(list[i].Buffer);
                    list.RemoveAt(i);
                }
            }
        }
    }

    /// <summary>Forgets every buffer (after the owner disposed them).</summary>
    public void Reset()
    {
        _checkpoints.Clear();
        _speculative.Clear();
        _spare.Clear();
        _buffers.Clear();
    }
}
