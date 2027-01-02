using DirectLLM.Model;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>A session's state in host memory (<see cref="Session.Park"/>): the KV cache with its token log, M-RoPE
/// positions, media keys, recurrent states and their checkpoints, and the MTP draft head's cache. Immutable once
/// made, and readable from any thread while the store may evict it (managed arrays); the same layout is read by
/// either device, so it can be restored into a cache on the GPU, the CPU or a mix (a layer rebuild,
/// docs/design-memory.md, "Layer rebuild"; the prefix cache, docs/design-prefix-cache.md).</summary>
internal sealed class SessionSnapshot
{
    private PrefixBlock[]? _blocks;

    /// <summary>The shortest length above 0 every layer can be cut to (<see cref="KvLayerState.MinLength"/>).</summary>
    private readonly int _minLength;

    public SessionSnapshot(KvCacheState main, KvCacheState? draft, int promptLength = 0,
        IReadOnlyList<PrefixAnchor>? anchors = null, KvRowLayout[]? layouts = null)
    {
        Main = main;
        Draft = draft;
        WholePromptLength = promptLength;
        PromptLength = Math.Min(promptLength, main.Length);
        Bytes = main.Bytes + (draft?.Bytes ?? 0) + 4L * main.Log.Length + 4L * (main.Rope?.Length ?? 0) +
                4L * (main.Next?.Length ?? 0) + 8L * (main.Keys?.Length ?? 0);
        Anchors = anchors?.Where(a => a.Position > 0 && a.Position <= main.Length).OrderBy(a => a.Position).ToArray() ?? [];
        Layouts = layouts;
        RestorePoints = RestorePointsOf(main);
        _minLength = main.Layers.Length == 0 ? 0 : main.Layers.Max(l => l.MinLength);
    }

    /// <summary>The state's prefixes by chained hash (<see cref="PrefixBlocks"/>, with <see cref="Chain"/>): every 256
    /// tokens, at its restore points, its prompt end and its length, each marked restorable or not. Prefix-granular
    /// names: a shorter prefix of a longer entry stays addressable on its own.</summary>
    public PrefixBlock[] Blocks => _blocks ??= PrefixBlocks.Of(Main.Log.AsSpan(0, Main.Length),
        Main.Keys is null ? null : MediaKey, [.. RestorePoints ?? [], .. Anchors.Select(a => a.Position), PromptLength,
            Main.Length], p => SettledLength(p) == p, Chain);

    /// <summary>The chain <see cref="Blocks"/> is hashed with (the store's, set when it is parked).</summary>
    public PrefixChain Chain { get; internal set; } = PrefixChain.Process;

    /// <summary>What the state can only be restored into; set by the store it is parked in.</summary>
    public SnapshotIdentity? Identity { get; internal set; }

    /// <summary>The session's KV cache.</summary>
    public KvCacheState Main { get; }

    /// <summary>The MTP draft head's cache, or null without one.</summary>
    public KvCacheState? Draft { get; }

    /// <summary>Anchors on this state's prefix (positions above 0 up to its length, ascending): restore points beside
    /// the recurrent checkpoints. Shared with the store's anchor set; a released one is no longer a restore point.</summary>
    public IReadOnlyList<PrefixAnchor> Anchors { get; }

    /// <summary>Per cache layer what it saves per position (null when made without them, in tests).</summary>
    public KvRowLayout[]? Layouts { get; }

    /// <summary>The draft head's per-layer layouts (null without one).</summary>
    public KvRowLayout[]? DraftLayouts { get; init; }

    /// <summary>Whether the state came from a request with <c>cache_prompt: false</c>: never written to disk.</summary>
    public bool NoDisk { get; set; }

    /// <summary>The conversation left the live cache before, and whether a request then returned to it (T6).</summary>
    public bool Displaced { get; init; }
    public bool Returned { get; init; }

    /// <summary>Positions in the cache.</summary>
    public int Length => Main.Length;

    /// <summary>The token ids at positions [0, <see cref="Length"/>).</summary>
    public ReadOnlySpan<int> Tokens => Main.Log.AsSpan(0, Main.Length);

    /// <summary>Host bytes the snapshot holds (its anchors are counted by the store's anchor set).</summary>
    public long Bytes { get; }

    /// <summary>The prompt length of the request that last ran on the state (at most <see cref="Length"/>): what a
    /// continuation of its conversation shares, as tokens after it are the reply, which the next prompt re-renders.</summary>
    public int PromptLength { get; }

    /// <summary>The same when the prefill ended before (it was cancelled): beyond <see cref="Length"/>. 0: unknown.</summary>
    public int WholePromptLength { get; }

    /// <summary>The positions above 0 every recurrent layer can resume at from its own state (its live position and its
    /// checkpoints), ascending; null for a model without recurrent layers, which resumes at any position. Anchors add
    /// more (<see cref="SettledLength"/>).</summary>
    public int[]? RestorePoints { get; }

    /// <summary>The media key of <paramref name="slot"/> (0 for text).</summary>
    public ulong MediaKey(int slot) => Main.Keys is { } keys ? keys[slot] : 0;

    /// <summary>The longest length not above <paramref name="length"/> the state can resume at: a checkpoint, its live
    /// position, or a live anchor; 0 below what sliding-window layers kept rows for.</summary>
    public int SettledLength(int length)
    {
        length = Math.Clamp(length, 0, Length);
        if (length < _minLength)
        {
            return 0;
        }
        if (RestorePoints is not { } points)
        {
            return length;
        }
        int best = 0;
        foreach (int p in points)
        {
            if (p <= length && p > best)
            {
                best = p;
            }
        }
        return Math.Max(best, AnchorAt(length)?.Position ?? 0);
    }

    /// <summary>Where the next prompt of the conversation likely resumes: the checkpoint before the generation prompt.</summary>
    public int ResumeLength => SettledLength(ResumeTarget(PromptLength, Length));

    /// <summary>Where the next prompt of a conversation of <paramref name="length"/> tokens likely leaves it: before the end of
    /// the generation prompt of its last request (<paramref name="promptLength"/>, 0: unknown). The state may have to resume
    /// before that.</summary>
    public static int ResumeTarget(int promptLength, int length) =>
        promptLength > 0 ? Math.Clamp(promptLength - Session.RecurrentCheckpointTail, 0, length) : length;

    /// <summary>Whether every layer has its rows from position 0 on, as the disk tier's blocks need.</summary>
    public bool FromStart => Main.Layers.All(l => l.Start == 0);

    /// <summary>The live anchor at the highest position not above <paramref name="length"/>, or null.</summary>
    public PrefixAnchor? AnchorAt(int length)
    {
        PrefixAnchor? best = null;
        foreach (PrefixAnchor a in Anchors)
        {
            if (a.Position <= length && a.IsAlive && (best is null || a.Position > best.Position))
            {
                best = a;
            }
        }
        return best;
    }

    /// <summary>The recurrent states of every layer at <paramref name="position"/> from the state's own checkpoints or
    /// live position (null entries for layers without one); null when some recurrent layer has none there.</summary>
    public float[]?[]? StatesAt(int position)
    {
        var states = new float[]?[Main.Layers.Length];
        for (int i = 0; i < states.Length; i++)
        {
            KvLayerState l = Main.Layers[i];
            if (l.State is null)
            {
                continue;
            }
            states[i] = l.Length == position ? l.State
                : l.Checkpoints.FirstOrDefault(c => c.Position == position).State;
            if (states[i] is null)
            {
                return null;
            }
        }
        return states;
    }

    private static int[]? RestorePointsOf(KvCacheState state)
    {
        HashSet<int>? common = null;
        foreach (KvLayerState layer in state.Layers)
        {
            if (layer.State is null)
            {
                continue;
            }
            var points = new HashSet<int>(layer.Checkpoints.Select(c => c.Position)) { layer.Length };
            if (common is null)
            {
                common = points;
            }
            else
            {
                common.IntersectWith(points);
            }
        }
        return common?.Where(p => p > 0 && p <= state.Length).Order().ToArray();
    }
}
