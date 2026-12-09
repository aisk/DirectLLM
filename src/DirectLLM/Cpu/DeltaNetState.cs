using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>The recurrent state of one Gated DeltaNet layer of one session, in host memory: the conv history
/// [(kernel - 1) x channels] and the delta state [value heads x d x d] (row j of a head = S[:, j]), fp32, plus up to
/// <see cref="MaxCheckpoints"/> snapshots.
///
/// Unlike a KV cache, the state cannot drop tokens: it holds exactly the first <see cref="Position"/> tokens. It can
/// return to 0 and to its checkpoints, which the block takes at the end of every multi-token batch (prefill chunks;
/// see <see cref="Runtime.Session"/> for the split that puts one just before the end of a prompt); decode steps take
/// none. <see cref="KvCache.Truncate"/> asks every layer for a length it can restore
/// (<see cref="RestorableLength"/>) and re-evaluation starts there (llama.cpp's server does the same with its context
/// checkpoints).</summary>
public sealed unsafe class DeltaNetStateLayer : IKvLayer
{
    /// <summary>Snapshots kept per layer; the oldest positions are dropped first.</summary>
    public const int MaxCheckpoints = 4;

    private readonly NativeBuffer _live;
    private readonly List<(int Position, NativeBuffer Data)> _checkpoints = new();
    private readonly long _bytes;

    public int Capacity { get; }
    public string Device => "cpu";
    public bool IsRecurrent => true;
    public long ConvFloats { get; }
    public long StateFloats { get; }

    /// <summary>Tokens the state has consumed.</summary>
    public int Position { get; private set; }

    public long Bytes => _bytes * (1 + _checkpoints.Count);

    /// <summary>Positions of the checkpoints, ascending.</summary>
    public IReadOnlyList<int> CheckpointPositions => _checkpoints.Select(c => c.Position).ToArray();

    /// <summary><paramref name="extraFloats"/>: more recurrent state of the same layer kept (and checkpointed) with
    /// it, zeroed on reset: Qwen4's n-gram embedding history (<see cref="Extra"/>).</summary>
    public DeltaNetStateLayer(int capacity, LinearAttentionConfig config, long extraFloats = 0)
    {
        ExtraFloats = extraFloats;
        Capacity = capacity;
        ConvFloats = config.ConvStateFloats;
        StateFloats = config.StateFloats;
        _bytes = (ConvFloats + StateFloats + extraFloats) * sizeof(float);
        _live = new NativeBuffer(_bytes);
        _live.Clear();
    }

    /// <summary>The conv history (first) of the live state.</summary>
    public float* Conv => _live.Floats;

    /// <summary>The delta state of the live state, head after head.</summary>
    public float* State => _live.Floats + ConvFloats;

    /// <summary>Floats of <see cref="Extra"/>.</summary>
    public long ExtraFloats { get; }

    /// <summary>The extra state after the delta state (see the constructor).</summary>
    public float* Extra => _live.Floats + ConvFloats + StateFloats;

    /// <summary>Called by the block after it consumed <paramref name="n"/> tokens.</summary>
    public void Advance(int n, bool checkpoint)
    {
        Position += n;
        if (checkpoint)
        {
            Checkpoint();
        }
    }

    /// <summary>Snapshots the live state at <see cref="Position"/> (replacing one at the same position).</summary>
    public void Checkpoint()
    {
        NativeBuffer? buffer = null;
        int at = _checkpoints.FindIndex(c => c.Position == Position);
        if (at >= 0)
        {
            buffer = _checkpoints[at].Data;
            _checkpoints.RemoveAt(at);
        }
        else if (_checkpoints.Count >= MaxCheckpoints)
        {
            buffer = _checkpoints[0].Data; // the oldest position
            _checkpoints.RemoveAt(0);
        }
        buffer ??= new NativeBuffer(_bytes);
        Buffer.MemoryCopy(_live.Pointer, buffer.Pointer, _bytes, _bytes);
        _checkpoints.Add((Position, buffer));
        _checkpoints.Sort((a, b) => a.Position.CompareTo(b.Position));
    }

    public int RestorableLength(int length)
    {
        if (Position <= length)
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
        if (length != Position)
        {
            if (length == 0)
            {
                _live.Clear();
            }
            else
            {
                int at = _checkpoints.FindIndex(c => c.Position == length);
                if (at < 0)
                {
                    throw new InvalidOperationException(
                        $"Recurrent state at {Position} has no checkpoint at {length} (use KvCache.Truncate)");
                }
                Buffer.MemoryCopy(_checkpoints[at].Data.Pointer, _live.Pointer, _bytes, _bytes);
            }
            Position = length;
        }
        // Checkpoints past the new end belong to tokens that are gone.
        for (int i = _checkpoints.Count - 1; i >= 0; i--)
        {
            if (_checkpoints[i].Position > length)
            {
                _checkpoints[i].Data.Dispose();
                _checkpoints.RemoveAt(i);
            }
        }
    }

    public void Clear()
    {
        _live.Clear();
        Position = 0;
        foreach ((_, NativeBuffer data) in _checkpoints)
        {
            data.Dispose();
        }
        _checkpoints.Clear();
    }

    public void Dispose()
    {
        _live.Dispose();
        foreach ((_, NativeBuffer data) in _checkpoints)
        {
            data.Dispose();
        }
        _checkpoints.Clear();
    }
}
