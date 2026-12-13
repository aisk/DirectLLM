using DirectLLM.Model;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>A session's state in host memory (<see cref="Session.Park"/>): the KV cache with its token log, M-RoPE
/// positions, media keys, recurrent states and their checkpoints, and the MTP draft head's cache. Immutable once
/// made; the same layout is read by either device, so it can be restored into a cache on the GPU, the CPU or a mix
/// (a layer rebuild, docs/design-memory.md 5; the prefix cache, docs/design-prefix-cache.md).</summary>
internal sealed class SessionSnapshot
{
    public SessionSnapshot(KvCacheState main, KvCacheState? draft, int promptLength = 0)
    {
        Main = main;
        Draft = draft;
        PromptLength = Math.Min(promptLength, main.Length);
        Bytes = main.Bytes + (draft?.Bytes ?? 0) + 4L * main.Log.Length + 4L * (main.Rope?.Length ?? 0) +
                4L * (main.Next?.Length ?? 0) + 8L * (main.Keys?.Length ?? 0);
        RestorePoints = RestorePointsOf(main);
        Blocks = PrefixBlocks.Of(main.Log.AsSpan(0, main.Length), main.Keys is null ? null : MediaKey,
            [.. RestorePoints ?? [], PromptLength, main.Length], p => SettledLength(p) == p);
    }

    /// <summary>The state's prefixes by chained hash (<see cref="PrefixBlocks"/>): every 256 tokens, at its restore
    /// points, its prompt end and its length, each marked restorable or not. Prefix-granular names for a disk tier:
    /// a shorter prefix of a longer entry stays addressable on its own.</summary>
    public PrefixBlock[] Blocks { get; }

    /// <summary>What the state can only be restored into; set by the store it is parked in.</summary>
    public SnapshotIdentity? Identity { get; internal set; }

    /// <summary>The session's KV cache.</summary>
    public KvCacheState Main { get; }

    /// <summary>The MTP draft head's cache, or null without one.</summary>
    public KvCacheState? Draft { get; }

    /// <summary>Positions in the cache.</summary>
    public int Length => Main.Length;

    /// <summary>The token ids at positions [0, <see cref="Length"/>).</summary>
    public ReadOnlySpan<int> Tokens => Main.Log;

    /// <summary>Host bytes the snapshot holds.</summary>
    public long Bytes { get; }

    /// <summary>The prompt length of the request that last ran on the state (at most <see cref="Length"/>): what a
    /// continuation of its conversation shares, as tokens after it are the reply, which the next prompt re-renders.</summary>
    public int PromptLength { get; }

    /// <summary>The positions above 0 every recurrent layer can resume at (its live position and its checkpoints),
    /// ascending; null for a model without recurrent layers, which resumes at any position.</summary>
    public int[]? RestorePoints { get; }

    /// <summary>The media key of <paramref name="slot"/> (0 for text).</summary>
    public ulong MediaKey(int slot) => Main.Keys is { } keys ? keys[slot] : 0;

    /// <summary>The longest length not above <paramref name="length"/> the state can resume at.</summary>
    public int SettledLength(int length)
    {
        length = Math.Clamp(length, 0, Length);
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
        return best;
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
