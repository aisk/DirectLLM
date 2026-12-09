using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The recurrent state of one Gated DeltaNet layer of one session in VRAM: conv history then delta state
/// (layouts as <see cref="DeltaNetStateLayer"/>), fp32, plus up to <see cref="DeltaNetStateLayer.MaxCheckpoints"/>
/// snapshots. Same semantics as the CPU layer: it holds exactly the first <see cref="Position"/> tokens and can return
/// to 0, to its position and to its checkpoints. Snapshots and restores are GPU copies recorded in order with the
/// forward passes (a restore between two passes runs before the next one).
///
/// The checkpoint buffers are allocated with the layer (the planner reserves them, and the KV budget check covers
/// them), so taking a checkpoint never allocates VRAM. Recorded work that is discarded instead of submitted
/// (<see cref="GpuDevice.WorkDiscarded"/>) never ran: snapshots recorded in that list are dropped, and if the live
/// state was written in it, the layer can only return to an older checkpoint or 0 (<see cref="RestorableLength"/>);
/// the session truncates to such a length before its next forward pass.</summary>
public sealed class GpuDeltaNetStateLayer : IKvLayer
{
    private readonly GpuBackend _b;
    private readonly GpuBuffer _live;
    private readonly List<(int Position, GpuBuffer Data, ulong Epoch, int[] Host)> _checkpoints = new();
    private readonly Stack<GpuBuffer> _spare = new();
    private readonly List<GpuBuffer> _owned = new();
    private readonly ulong _bytes;
    private readonly ulong _convBytes;
    private readonly ulong _stateBytes;
    private readonly int _layer;
    private readonly int[] _host;
    private ulong _liveEpoch;
    private bool _liveLost;

    public int Capacity { get; }
    public string Device => "gpu";
    public bool IsRecurrent => true;

    /// <summary>Tokens the state has consumed.</summary>
    public int Position { get; private set; }

    /// <summary>The live state and every checkpoint buffer (allocated up front).</summary>
    public long Bytes => (long)_bytes * (1 + DeltaNetStateLayer.MaxCheckpoints);

    /// <summary>Positions of the checkpoints, ascending.</summary>
    public IReadOnlyList<int> CheckpointPositions => _checkpoints.Select(c => c.Position).ToArray();

    /// <summary>True after discarded work wrote the live state: it no longer holds <see cref="Position"/> tokens.</summary>
    public bool LiveStateLost => _liveLost;

    /// <summary>Bytes of one copy of the state (conv history + delta state, then <paramref name="extraFloats"/>).</summary>
    public static ulong BytesFor(LinearAttentionConfig c, long extraFloats = 0) =>
        (ulong)(c.ConvStateFloats + c.StateFloats + extraFloats) * 4;

    /// <summary>VRAM of one layer: the live state and <see cref="DeltaNetStateLayer.MaxCheckpoints"/> snapshots.</summary>
    public static ulong TotalBytesFor(LinearAttentionConfig c, long extraFloats = 0) =>
        BytesFor(c, extraFloats) * (1 + DeltaNetStateLayer.MaxCheckpoints);

    /// <param name="extraFloats">More recurrent state of the same layer in VRAM after the delta state (Qwen4's
    /// n-gram conv history, <see cref="Extra"/>), zeroed on reset and checkpointed with it.</param>
    /// <param name="hostInts">Host-side state checkpointed with it (Qwen4's last token ids, <see cref="Host"/>).</param>
    public GpuDeltaNetStateLayer(GpuBackend backend, int layer, int capacity, LinearAttentionConfig config,
        long extraFloats = 0, int hostInts = 0)
    {
        _b = backend;
        _layer = layer;
        Capacity = capacity;
        _convBytes = (ulong)config.ConvStateFloats * 4;
        _stateBytes = (ulong)config.StateFloats * 4;
        _host = new int[hostInts];
        _bytes = BytesFor(config, extraFloats);
        try
        {
            _live = Own(backend.Device.CreateBuffer(_bytes, GpuBufferKind.Device, $"gdn.{layer}.state"));
            for (int i = 0; i < DeltaNetStateLayer.MaxCheckpoints; i++)
            {
                _spare.Push(Own(backend.Device.CreateBuffer(_bytes, GpuBufferKind.Device, $"gdn.{layer}.checkpoint")));
            }
            backend.Kernels.Zero(_live.Slice(0, _live.Size));
        }
        catch
        {
            foreach (GpuBuffer b in _owned)
            {
                b.Dispose();
            }
            throw;
        }
        TouchLive();
        backend.PendingWorkDiscarded += OnWorkDiscarded;
    }

    private GpuBuffer Own(GpuBuffer b)
    {
        _owned.Add(b);
        return b;
    }

    /// <summary>The live state is written by work recorded in the open list.</summary>
    private void TouchLive() => _liveEpoch = _b.Device.OpenEpoch;

    private void OnWorkDiscarded()
    {
        ulong epoch = _b.Device.DiscardedEpoch;
        for (int i = _checkpoints.Count - 1; i >= 0; i--)
        {
            if (_checkpoints[i].Epoch == epoch)
            {
                _spare.Push(_checkpoints[i].Data);
                _checkpoints.RemoveAt(i);
            }
        }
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

    /// <summary>The host-side state of the live state (see the constructor), zeroed on reset; restored with the
    /// checkpoints.</summary>
    public Span<int> Host => _host;

    /// <summary>Called by the block before it records work on the live state. A live state lost with discarded work
    /// is restored first when that is possible at <see cref="Position"/> (0 or a checkpoint there, e.g. a discarded
    /// restore); otherwise the cache had to be truncated (<see cref="KvCache.HoldsLength"/> is false).</summary>
    public void BeginUpdate()
    {
        if (_liveLost)
        {
            if (Position != 0 && !_checkpoints.Exists(c => c.Position == Position))
            {
                throw new InvalidOperationException(
                    $"Layer {_layer}: the recurrent state was lost with discarded GPU work (truncate the cache first)");
            }
            Truncate(Position); // restores a lost state
        }
        TouchLive();
    }

    /// <summary>Called by the block after it recorded <paramref name="n"/> tokens.</summary>
    public void Advance(int n, bool checkpoint)
    {
        TouchLive();
        Position += n;
        if (checkpoint)
        {
            Checkpoint();
        }
    }

    /// <summary>Records a snapshot of the live state at <see cref="Position"/> (replacing one at the same position).</summary>
    public void Checkpoint()
    {
        GpuBuffer buffer;
        int at = _checkpoints.FindIndex(c => c.Position == Position);
        if (at >= 0)
        {
            buffer = _checkpoints[at].Data;
            _checkpoints.RemoveAt(at);
        }
        else if (_spare.Count > 0)
        {
            buffer = _spare.Pop();
        }
        else
        {
            buffer = _checkpoints[0].Data; // the oldest position
            _checkpoints.RemoveAt(0);
        }
        _b.Device.Copy(buffer.Slice(0, _bytes), _live.Slice(0, _bytes));
        _checkpoints.Add((Position, buffer, _b.Device.OpenEpoch, (int[])_host.Clone()));
        _checkpoints.Sort((a, b) => a.Position.CompareTo(b.Position));
    }

    public int RestorableLength(int length)
    {
        if (Position <= length && !_liveLost)
        {
            return Position;
        }
        for (int i = _checkpoints.Count - 1; i >= 0; i--)
        {
            if (_checkpoints[i].Position <= length)
            {
                return _checkpoints[i].Position;
            }
        }
        return 0;
    }

    public void Truncate(int length)
    {
        if (length != Position || _liveLost)
        {
            if (length == 0)
            {
                _b.Kernels.Zero(_live.Slice(0, _live.Size));
                Array.Clear(_host);
            }
            else
            {
                int at = _checkpoints.FindIndex(c => c.Position == length);
                if (at < 0)
                {
                    throw new InvalidOperationException(
                        $"Recurrent state at {Position} has no checkpoint at {length} (use KvCache.Truncate)");
                }
                _b.Device.Copy(_live.Slice(0, _bytes), _checkpoints[at].Data.Slice(0, _bytes));
                _checkpoints[at].Host.CopyTo(_host, 0);
            }
            Position = length;
            _liveLost = false;
            TouchLive();
        }
        for (int i = _checkpoints.Count - 1; i >= 0; i--)
        {
            if (_checkpoints[i].Position > length)
            {
                _spare.Push(_checkpoints[i].Data);
                _checkpoints.RemoveAt(i);
            }
        }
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
        Array.Clear(_host);
        foreach ((_, GpuBuffer data, _, _) in _checkpoints)
        {
            _spare.Push(data);
        }
        _checkpoints.Clear();
    }

    public void Dispose()
    {
        _b.PendingWorkDiscarded -= OnWorkDiscarded;
        foreach (GpuBuffer b in _owned)
        {
            b.Dispose();
        }
        _owned.Clear();
        _checkpoints.Clear();
        _spare.Clear();
    }
}
