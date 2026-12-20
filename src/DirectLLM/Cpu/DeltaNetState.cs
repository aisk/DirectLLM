using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>The recurrent state of one Gated DeltaNet layer of one session, in host memory: the conv history
/// [(kernel - 1) x channels] and the delta state [value heads x d x d] (row j of a head = S[:, j]), fp32, plus its
/// snapshots (<see cref="CheckpointRing{TBuffer}"/>: up to <see cref="MaxCheckpoints"/> prompt checkpoints and the
/// speculation slots).
///
/// Unlike a KV cache, the state cannot drop tokens: it holds exactly the first <see cref="Position"/> tokens. It can
/// return to 0 and to its snapshots. The block takes a checkpoint at the end of every prompt batch (see
/// <see cref="Runtime.Session"/> for the split that puts one just before the end of a prompt); decode steps take
/// none. While the cache speculates (<see cref="KvCache.BeginSpeculation"/>), the layer keeps its state after each of
/// the newest <see cref="CheckpointRing{TBuffer}.SpeculationSlots"/> tokens, also inside a batch (the block writes
/// each part of the state into <see cref="StepSlot"/> as it passes the row), so rejected draft tokens roll back
/// without replay. <see cref="KvCache.Truncate"/> asks every layer for a length it can restore
/// (<see cref="RestorableLength"/>) and re-evaluation starts there (llama.cpp's server does the same with its context
/// checkpoints).</summary>
internal sealed unsafe class DeltaNetStateLayer : IKvLayer
{
    /// <summary>Prompt checkpoints kept per layer; the oldest positions are dropped first.</summary>
    public const int MaxCheckpoints = CheckpointRing<NativeBuffer>.MaxCheckpoints;

    private readonly NativeBuffer _live;
    private readonly CheckpointRing<NativeBuffer> _ring;
    private readonly long _bytes;
    private int _speculationBase;
    private int _openedAt = -1;

    public int Capacity { get; }
    public string Device => "cpu";
    public bool IsRecurrent => true;
    public long ConvFloats { get; }
    public long StateFloats { get; }

    /// <summary>Tokens the state has consumed.</summary>
    public int Position { get; private set; }

    /// <summary>The live state and the snapshot buffers allocated so far (on first use, then reused).</summary>
    public long Bytes => _bytes * (1 + _ring.Buffers.Count);

    /// <summary>Positions of the checkpoints, ascending.</summary>
    public IReadOnlyList<int> CheckpointPositions => _ring.CheckpointPositions;

    /// <summary>Positions of the speculation slots, ascending.</summary>
    public IReadOnlyList<int> SpeculationPositions => _ring.SpeculationPositions;

    /// <summary>Between <see cref="BeginSpeculation"/> and <see cref="EndSpeculation"/>.</summary>
    public bool Speculating { get; private set; }

    /// <summary><paramref name="extraFloats"/>: more recurrent state of the same layer kept (and checkpointed) with
    /// it, zeroed on reset: Qwen4's n-gram conv history (<see cref="Extra"/>).</summary>
    public DeltaNetStateLayer(int capacity, LinearAttentionConfig config, long extraFloats = 0)
    {
        ExtraFloats = extraFloats;
        Capacity = capacity;
        ConvFloats = config.ConvStateFloats;
        StateFloats = config.StateFloats;
        _bytes = (ConvFloats + StateFloats + extraFloats) * sizeof(float);
        _live = new NativeBuffer(_bytes);
        _live.Clear();
        long bytes = _bytes;
        _ring = new CheckpointRing<NativeBuffer>(() => new NativeBuffer(bytes));
    }

    /// <summary>The conv history (first) of the live state.</summary>
    public float* Conv => _live.Floats;

    /// <summary>The delta state of the live state, head after head.</summary>
    public float* State => _live.Floats + ConvFloats;

    /// <summary>Floats of <see cref="Extra"/>.</summary>
    public long ExtraFloats { get; }

    /// <summary>The extra state after the delta state (see the constructor).</summary>
    public float* Extra => _live.Floats + ConvFloats + StateFloats;

    /// <summary>Called by each part of the layer before it updates the state for a batch of <paramref name="n"/>
    /// tokens: while speculating, the live state a previous speculative step left behind becomes a speculation slot
    /// first when the batch's own rows do not fill the slots (single-token verify steps), so the step can be rolled
    /// back to it. Idempotent within a batch.</summary>
    public void OpenBatch(int n)
    {
        if (n - 1 >= CheckpointRing<NativeBuffer>.SpeculationSlots)
        {
            return; // the rows of the batch fill every slot
        }
        if (_openedAt == Position)
        {
            return; // another part of the layer opened this batch (its row slots may have evicted this one)
        }
        _openedAt = Position;
        if (Speculating && Position > _speculationBase && !_ring.HasSpeculation(Position))
        {
            NativeBuffer slot = _ring.TakeSpeculation(Position);
            Buffer.MemoryCopy(_live.Pointer, slot.Pointer, _bytes, _bytes);
        }
    }

    /// <summary>The speculation slot for the state after row <paramref name="row"/> of the running batch of
    /// <paramref name="n"/> tokens (position Position + row + 1), or null when that row is not kept: not speculating,
    /// the last row (that is the live state) or a row older than the slots hold. The parts of the layer each write
    /// their part of the state into it (conv history, delta state, extra state; layout as the live state) when they
    /// pass the row.</summary>
    public float* StepSlot(int row, int n)
    {
        if (!Speculating || row >= n - 1 || row < n - 1 - CheckpointRing<NativeBuffer>.SpeculationSlots)
        {
            return null;
        }
        return _ring.TakeSpeculation(Position + row + 1).Floats;
    }

    /// <summary>Offset in floats of the delta state in a slot (<see cref="StepSlot"/>).</summary>
    public long StateOffset => ConvFloats;

    /// <summary>Offset in floats of the extra state in a slot (<see cref="StepSlot"/>).</summary>
    public long ExtraOffset => ConvFloats + StateFloats;

    /// <summary>Called by the block after it consumed <paramref name="n"/> tokens. <paramref name="keep"/>: a
    /// checkpoint position the new one must not evict (<see cref="BlockContext.KeepCheckpoint"/>).</summary>
    public void Advance(int n, bool checkpoint, int keep = 0)
    {
        Position += n;
        if (checkpoint)
        {
            Checkpoint(keep);
        }
    }

    /// <summary>Snapshots the live state at <see cref="Position"/> (replacing one at the same position; never the one
    /// at <paramref name="keep"/>).</summary>
    public void Checkpoint(int keep = 0)
    {
        NativeBuffer buffer = _ring.TakeCheckpoint(Position, keep: keep);
        Buffer.MemoryCopy(_live.Pointer, buffer.Pointer, _bytes, _bytes);
    }

    public void BeginSpeculation(int position)
    {
        Speculating = true;
        _speculationBase = position;
    }

    public void EndSpeculation()
    {
        Speculating = false;
        _ring.DropSpeculation();
    }

    public int RestorableLength(int length) => Position <= length ? Position : _ring.Restorable(length);

    public void Truncate(int length)
    {
        if (length != Position)
        {
            if (length == 0)
            {
                _live.Clear();
            }
            else
            {
                NativeBuffer snapshot = _ring.Find(length) ?? throw new InvalidOperationException(
                    $"Recurrent state at {Position} has no checkpoint at {length} (use KvCache.Truncate)");
                Buffer.MemoryCopy(snapshot.Pointer, _live.Pointer, _bytes, _bytes);
            }
            Position = length;
        }
        _openedAt = -1;
        // Snapshots past the new end belong to tokens that are gone.
        _ring.DropAfter(length);
    }

    public KvRowLayout Layout => new(KvLayerKind.Recurrent, StateFloats: _bytes / sizeof(float));

    public float[]? SaveRecurrent(int length)
    {
        if (length != Position)
        {
            throw new InvalidOperationException($"Recurrent state at {Position} read as {length} (truncate first)");
        }
        return new ReadOnlySpan<float>(_live.Floats, (int)(_bytes / sizeof(float))).ToArray();
    }

    public KvLayerState Save(int length)
    {
        if (length != Position)
        {
            throw new InvalidOperationException($"Recurrent state at {Position} saved as {length} (truncate first)");
        }
        long floats = _bytes / sizeof(float);
        float[] Copy(NativeBuffer b) => new ReadOnlySpan<float>(b.Floats, (int)floats).ToArray();
        return new KvLayerState
        {
            Length = Position,
            State = Copy(_live),
            Checkpoints = _ring.CheckpointPositions.Select(p => (p, Copy(_ring.Find(p)!))).ToArray(),
            SpeculationSlots = _ring.SpeculationPositions.Select(p => (p, Copy(_ring.Find(p)!))).ToArray(),
            Speculating = Speculating,
            SpeculationBase = _speculationBase,
        };
    }

    public void Load(KvLayerState state)
    {
        long floats = _bytes / sizeof(float);
        if (state.State is not { } live)
        {
            throw new InvalidOperationException("Not the state of a recurrent layer");
        }
        KvLayerState.Check("recurrent state", live.Length, floats);
        Clear();
        live.CopyTo(new Span<float>(_live.Floats, (int)floats));
        foreach ((int p, float[] s) in state.Checkpoints)
        {
            KvLayerState.Check("checkpoint", s.Length, floats);
            s.CopyTo(new Span<float>(_ring.TakeCheckpoint(p).Floats, (int)floats));
        }
        Speculating = state.Speculating;
        _speculationBase = state.SpeculationBase;
        foreach ((int p, float[] s) in state.SpeculationSlots)
        {
            KvLayerState.Check("speculation slot", s.Length, floats);
            s.CopyTo(new Span<float>(_ring.TakeSpeculation(p).Floats, (int)floats));
        }
        Position = state.Length;
    }

    public void Clear()
    {
        _live.Clear();
        Position = 0;
        _openedAt = -1;
        FreeSnapshots();
    }

    private void FreeSnapshots()
    {
        foreach (NativeBuffer b in _ring.Buffers)
        {
            b.Dispose();
        }
        _ring.Reset();
    }

    public void Dispose()
    {
        _live.Dispose();
        FreeSnapshots();
    }
}
