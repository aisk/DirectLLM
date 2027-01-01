namespace DirectLLM.Model;

/// <summary>One cache layer's session state in host memory, in a form both devices read and write: what
/// <see cref="IKvLayer.Save"/> copies out of a layer and <see cref="IKvLayer.Load"/> copies into a new layer of the
/// same shape on either device (a layer rebuild moves layers between the GPU and the CPU mid-session,
/// docs/design-memory.md, "Layer rebuild"). The CPU and GPU layers of each kind share their layouts, so the copy is
/// byte for byte; only the QSA indexer keys change type (fp16 here, as in VRAM; the CPU keeps them as fp32 holding
/// fp16 values).</summary>
internal sealed class KvLayerState
{
    /// <summary>Valid positions: rows of K and V, or the tokens a recurrent state has consumed.</summary>
    public required int Length { get; init; }

    /// <summary>The position of the first row of K and V: above 0 when a sliding-window layer dropped older ones
    /// (<see cref="KvWindow"/>).</summary>
    public int Start { get; init; }

    /// <summary>The shortest length above 0 the rows can be cut to: with dropped rows, one whose next token's window is
    /// there.</summary>
    public int MinLength { get; init; }

    /// <summary>K and V rows [Length - Start] in the cache's format (<see cref="ModelConfig.Kv"/>; null for a recurrent layer).</summary>
    public byte[]? K { get; init; }
    public byte[]? V { get; init; }

    /// <summary>QSA indexer keys, fp16: raw [Length x dim] and pooled [pools x dim] (null elsewhere). The last pool
    /// has started but is not complete: its row is zero, and the batch that completes it writes it. All zero in a
    /// layer without indexer weights.</summary>
    public ushort[]? IndexRaw { get; init; }
    public ushort[]? IndexPooled { get; init; }

    /// <summary>A recurrent layer's live state (conv history, delta state, extra state; fp32).</summary>
    public float[]? State { get; init; }

    /// <summary>A recurrent layer's prompt checkpoints and speculation slots: position and state, ascending.</summary>
    public IReadOnlyList<(int Position, float[] State)> Checkpoints { get; init; } = [];
    public IReadOnlyList<(int Position, float[] State)> SpeculationSlots { get; init; } = [];

    /// <summary>Whether the layer kept speculation slots, and from which position.</summary>
    public bool Speculating { get; init; }
    public int SpeculationBase { get; init; }

    /// <summary>Host bytes of this state.</summary>
    public long Bytes =>
        (K?.LongLength ?? 0) + (V?.LongLength ?? 0) + 2L * ((IndexRaw?.LongLength ?? 0) + (IndexPooled?.LongLength ?? 0)) +
        4L * ((State?.LongLength ?? 0) + Checkpoints.Sum(c => (long)c.State.Length) +
              SpeculationSlots.Sum(c => (long)c.State.Length));

    /// <summary>Throws unless <paramref name="actual"/> elements arrived where <paramref name="expected"/> fit.</summary>
    internal static void Check(string what, long actual, long expected)
    {
        if (actual != expected)
        {
            throw new InvalidOperationException($"{what}: the saved state has {actual} elements, the layer {expected}");
        }
    }
}

/// <summary>A session's KV cache in host memory (<see cref="KvCache.Save"/>): the token log, the M-RoPE positions and
/// media keys, the speculation flag and every layer's <see cref="KvLayerState"/>.</summary>
internal sealed class KvCacheState
{
    public required int Length { get; init; }
    public required int Capacity { get; init; }
    public required int FirstLayer { get; init; }
    public required int[] Log { get; init; }
    public int[]? Rope { get; init; }
    public int[]? Next { get; init; }
    public ulong[]? Keys { get; init; }
    public bool Speculating { get; init; }
    public required KvLayerState[] Layers { get; init; }

    /// <summary>Host bytes of the layer states.</summary>
    public long Bytes => Layers.Sum(l => l.Bytes);
}
