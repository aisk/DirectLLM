using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The recurrent state of one Gated DeltaNet layer of one session in VRAM: conv history then delta state
/// (layouts as <see cref="DeltaNetStateLayer"/>), fp32, plus its snapshots (<see cref="CheckpointRing{TBuffer}"/>:
/// the prompt checkpoints and the speculation slots). Same semantics as the CPU layer: it holds exactly the first
/// <see cref="Position"/> tokens and can return to 0, to its position and to its snapshots. Snapshots and restores
/// are GPU copies recorded in order with the forward passes (a restore between two passes runs before the next one).
///
/// The snapshot buffers are allocated with the layer (the planner reserves them, and the layer takes their bytes like
/// the rows of a KV layer, <see cref="GpuBackend.TakeKv"/>), so taking a snapshot never allocates VRAM. Recorded work that is discarded instead of submitted
/// (<see cref="GpuDevice.WorkDiscarded"/>) never ran: snapshots recorded in that list are dropped, and if the live
/// state was written in it, the layer can only return to an older snapshot or 0 (<see cref="RestorableLength"/>);
/// the session truncates to such a length before its next forward pass.</summary>
internal sealed class GpuDeltaNetStateLayer : IKvLayer
{
    private readonly GpuBackend _b;
    private readonly GpuBuffer _live;
    private readonly CheckpointRing<GpuBuffer> _ring;
    private readonly ulong _bytes;
    private readonly ulong _convBytes;
    private readonly ulong _stateBytes;
    private readonly int _layer;
    private ulong _liveEpoch;
    private bool _liveLost;
    private int _speculationBase;

    public int Capacity { get; }
    public string Device => "gpu";
    public bool IsRecurrent => true;

    /// <summary>Tokens the state has consumed.</summary>
    public int Position { get; private set; }

    /// <summary>The live state and every snapshot buffer (allocated up front).</summary>
    public long Bytes => (long)_bytes * CheckpointRing<GpuBuffer>.StateCopies;

    /// <summary>Positions of the checkpoints, ascending.</summary>
    public IReadOnlyList<int> CheckpointPositions => _ring.CheckpointPositions;

    /// <summary>Positions of the speculation slots, ascending.</summary>
    public IReadOnlyList<int> SpeculationPositions => _ring.SpeculationPositions;

    /// <summary>Between <see cref="BeginSpeculation"/> and <see cref="EndSpeculation"/>.</summary>
    public bool Speculating { get; private set; }

    /// <summary>True after discarded work wrote the live state: it no longer holds <see cref="Position"/> tokens.</summary>
    public bool LiveStateLost => _liveLost;

    /// <summary>Bytes of one copy of the state (conv history + delta state, then <paramref name="extraFloats"/>).</summary>
    public static ulong BytesFor(LinearAttentionConfig c, long extraFloats = 0) =>
        (ulong)(c.ConvStateFloats + c.StateFloats + extraFloats) * 4;

    /// <summary>VRAM of one layer: the live state, the checkpoints and the speculation slots
    /// (<see cref="CheckpointRing{TBuffer}.StateCopies"/>).</summary>
    public static ulong TotalBytesFor(LinearAttentionConfig c, long extraFloats = 0) =>
        BytesFor(c, extraFloats) * CheckpointRing<GpuBuffer>.StateCopies;

    /// <param name="extraFloats">More recurrent state of the same layer in VRAM after the delta state (Qwen4's
    /// n-gram conv history, <see cref="Extra"/>), zeroed on reset and checkpointed with it.</param>
    public GpuDeltaNetStateLayer(GpuBackend backend, int layer, int capacity, LinearAttentionConfig config,
        long extraFloats = 0)
    {
        _b = backend;
        _layer = layer;
        Capacity = capacity;
        _convBytes = (ulong)config.ConvStateFloats * 4;
        _stateBytes = (ulong)config.StateFloats * 4;
        _bytes = BytesFor(config, extraFloats);
        backend.TakeKv((ulong)Bytes);
        var owned = new List<GpuBuffer>();
        try
        {
            _live = backend.Device.CreateBuffer(_bytes, GpuBufferKind.Device, $"gdn.{layer}.state");
            owned.Add(_live);
            ulong bytes = _bytes;
            _ring = new CheckpointRing<GpuBuffer>(() =>
            {
                GpuBuffer b = backend.Device.CreateBuffer(bytes, GpuBufferKind.Device, $"gdn.{layer}.checkpoint");
                owned.Add(b);
                return b;
            }, CheckpointRing<GpuBuffer>.StateCopies - 1);
            backend.Kernels.Zero(_live.Slice(0, _live.Size));
        }
        catch
        {
            foreach (GpuBuffer b in owned)
            {
                b.Dispose();
            }
            backend.GiveKv((ulong)Bytes);
            throw;
        }
        TouchLive();
        backend.PendingWorkDiscarded += OnWorkDiscarded;
    }

    /// <summary>The live state is written by work recorded in the open list.</summary>
    private void TouchLive() => _liveEpoch = _b.Device.OpenEpoch;

    private void OnWorkDiscarded()
    {
        ulong epoch = _b.Device.DiscardedEpoch;
        _ring.DropTagged(epoch);
        if (_liveEpoch == epoch)
        {
            _liveLost = true;
        }
    }

    /// <summary>The conv history of the live state.</summary>
    public GpuBufferRange Conv => _live.Slice(0, _convBytes);

    /// <summary>The delta state of the live state.</summary>
    public GpuBufferRange State => _live.Slice(_convBytes, _stateBytes);

    /// <summary>The extra state after the delta state (see the constructor).</summary>
    public GpuBufferRange Extra => _live.Slice(_convBytes + _stateBytes, _bytes - _convBytes - _stateBytes);

    /// <summary>Called by the block before it records work on the live state. A live state lost with discarded work
    /// is restored first when that is possible at <see cref="Position"/> (0 or a snapshot there, e.g. a discarded
    /// restore); otherwise the cache had to be truncated (<see cref="KvCache.HoldsLength"/> is false). While
    /// speculating, the live state a previous speculative step left behind becomes a speculation slot first when the
    /// <paramref name="n"/> rows of the batch do not fill the slots themselves (single-token verify steps).</summary>
    public void BeginUpdate(int n = 1)
    {
        if (_liveLost)
        {
            if (Position != 0 && _ring.Find(Position) is null)
            {
                throw new InvalidOperationException(
                    $"Layer {_layer}: the recurrent state was lost with discarded GPU work (truncate the cache first)");
            }
            Truncate(Position); // restores a lost state
        }
        if (Speculating && n - 1 < CheckpointRing<GpuBuffer>.SpeculationSlots && Position > _speculationBase &&
            !_ring.HasSpeculation(Position))
        {
            GpuBuffer slot = _ring.TakeSpeculation(Position, _b.Device.OpenEpoch);
            _b.Device.Copy(slot.Slice(0, _bytes), _live.Slice(0, _bytes));
        }
        TouchLive();
    }

    /// <summary>The rows of a batch of <paramref name="n"/> tokens after which the state is kept in a speculation
    /// slot (ascending; empty unless speculating): every row but the last (that is the live state), at most as many
    /// as there are slots.</summary>
    public int[] SpeculationRows(int n)
    {
        if (!Speculating || n < 2)
        {
            return [];
        }
        int first = Math.Max(0, n - 1 - CheckpointRing<GpuBuffer>.SpeculationSlots);
        return Enumerable.Range(first, n - 1 - first).ToArray();
    }

    /// <summary>The speculation slot for the state after row <paramref name="row"/> of the running batch (one of
    /// <see cref="SpeculationRows"/>; position Position + row + 1). Each part of the layer copies its part of the
    /// state into it as it passes the row: <see cref="SlotConv"/>, <see cref="SlotState"/>, <see cref="SlotExtra"/>.</summary>
    public GpuBuffer StepSlot(int row) => _ring.TakeSpeculation(Position + row + 1, _b.Device.OpenEpoch);

    public GpuBufferRange SlotConv(GpuBuffer slot) => slot.Slice(0, _convBytes);

    public GpuBufferRange SlotState(GpuBuffer slot) => slot.Slice(_convBytes, _stateBytes);

    public GpuBufferRange SlotExtra(GpuBuffer slot) =>
        slot.Slice(_convBytes + _stateBytes, _bytes - _convBytes - _stateBytes);

    /// <summary>Called by the block after it recorded <paramref name="n"/> tokens. <paramref name="keep"/>: a
    /// checkpoint position the new one must not evict (<see cref="BlockContext.KeepCheckpoint"/>).</summary>
    public void Advance(int n, bool checkpoint, int keep = 0)
    {
        TouchLive();
        Position += n;
        if (checkpoint)
        {
            Checkpoint(keep);
        }
    }

    /// <summary>Records a snapshot of the live state at <see cref="Position"/> (replacing one at the same position;
    /// never the one at <paramref name="keep"/>).</summary>
    public void Checkpoint(int keep = 0)
    {
        GpuBuffer buffer = _ring.TakeCheckpoint(Position, _b.Device.OpenEpoch, keep);
        _b.Device.Copy(buffer.Slice(0, _bytes), _live.Slice(0, _bytes));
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

    public int RestorableLength(int length) =>
        Position <= length && !_liveLost ? Position : _ring.Restorable(Math.Min(length, Position));

    public void Truncate(int length)
    {
        if (length != Position || _liveLost)
        {
            if (length == 0)
            {
                _b.Kernels.Zero(_live.Slice(0, _live.Size));
            }
            else
            {
                GpuBuffer snapshot = _ring.Find(length) ?? throw new InvalidOperationException(
                    $"Recurrent state at {Position} has no checkpoint at {length} (use KvCache.Truncate)");
                _b.Device.Copy(_live.Slice(0, _bytes), snapshot.Slice(0, _bytes));
            }
            Position = length;
            _liveLost = false;
            TouchLive();
        }
        _ring.DropAfter(length);
    }

    public KvRowLayout Layout => new(KvLayerKind.Recurrent, StateFloats: (long)(_bytes / 4));

    public float[]? SaveRecurrent(int length)
    {
        if (length != Position || _liveLost)
        {
            throw new InvalidOperationException($"Recurrent state at {Position} read as {length} (truncate first)");
        }
        return _b.Device.Readback<float>(_live, (int)(_bytes / 4));
    }

    public KvLayerState Save(int length)
    {
        if (length != Position || _liveLost)
        {
            throw new InvalidOperationException($"Recurrent state at {Position} saved as {length} (truncate first)");
        }
        int floats = (int)(_bytes / 4);
        float[] Copy(GpuBuffer b) => _b.Device.Readback<float>(b, floats);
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
        long floats = (long)(_bytes / 4);
        if (state.State is not { } live)
        {
            throw new InvalidOperationException("Not the state of a recurrent layer");
        }
        KvLayerState.Check("recurrent state", live.Length, floats);
        _ring.Clear();
        // Tag 0: the uploads run now, so no discarded list can take them back.
        _b.Device.Upload<float>(_live, live);
        foreach ((int p, float[] s) in state.Checkpoints)
        {
            KvLayerState.Check("checkpoint", s.Length, floats);
            _b.Device.Upload<float>(_ring.TakeCheckpoint(p, 0), s);
        }
        Speculating = state.Speculating;
        _speculationBase = state.SpeculationBase;
        foreach ((int p, float[] s) in state.SpeculationSlots)
        {
            KvLayerState.Check("speculation slot", s.Length, floats);
            _b.Device.Upload<float>(_ring.TakeSpeculation(p, 0), s);
        }
        Position = state.Length;
        _liveLost = false;
        _liveEpoch = 0;
    }

    public void Clear()
    {
        if (!_b.Device.IsLost)
        {
            _b.Kernels.Zero(_live.Slice(0, _live.Size));
            TouchLive();
        }
        Position = 0;
        _liveLost = false;
        _ring.Clear();
    }

    public void Dispose()
    {
        _b.PendingWorkDiscarded -= OnWorkDiscarded;
        _live.Dispose();
        foreach (GpuBuffer b in _ring.Buffers)
        {
            b.Dispose();
        }
        _ring.Reset();
        _b.GiveKv((ulong)Bytes);
    }
}
