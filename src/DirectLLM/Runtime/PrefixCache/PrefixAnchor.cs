namespace DirectLLM.Runtime.PrefixCache;

/// <summary>Why an anchor was taken where it was (docs/design-prefix-cache-tiers.md 4.3).</summary>
internal enum AnchorKind
{
    /// <summary>A template mark: the end of the system block, or of the last message before the final user turn.</summary>
    Mark,

    /// <summary>The grid: every <see cref="PrefixAnchor.GridTokens"/> tokens.</summary>
    Grid,

    /// <summary>A position a lookup found KV for but no anchor near (the next prefill through it takes one).</summary>
    Wanted,

    /// <summary>A recurrent checkpoint of a parked conversation (its prompt end), written with it to disk.</summary>
    Tail,
}

/// <summary>An anchor (docs/design-prefix-cache-tiers.md 4.3): a host copy of every recurrent layer's state at one
/// position of a prefix, named by the chain hash there. A hybrid model's prefix [0, p) is restorable when the KV rows
/// before p and an anchor at p are at hand: the rows from the live cache, a parked entry or the disk, the anchor from
/// the RAM tier's anchor set or the disk. Immutable but releasable: <see cref="Release"/> drops the states (the store
/// evicted it) and every holder sees <see cref="IsAlive"/> false.</summary>
internal sealed class PrefixAnchor(int position, UInt128 hash, float[]?[] states, AnchorKind kind)
{
    /// <summary>Tokens between grid anchors: half of it is the expected prefill after a divergence between marks.</summary>
    public const int GridTokens = 4096;

    /// <summary>No anchor below this position: a prefill from 0 to it costs about as little as the anchor's upload and
    /// bookkeeping, and short prompts keep their single prefill batch.</summary>
    public const int MinPosition = 1024;

    /// <summary>Anchors kept on the live conversation; grid anchors go first, keeping the spacing even.</summary>
    public const int MaxSessionAnchors = 8;

    private float[]?[]? _states = states;

    public int Position { get; } = position;

    public UInt128 Hash { get; } = hash;

    public AnchorKind Kind { get; } = kind;

    /// <summary>Per cache layer its state (null for a layer without one); null once released.</summary>
    public float[]?[]? States => Volatile.Read(ref _states);

    public bool IsAlive => States is not null;

    /// <summary>Host bytes of the states.</summary>
    public long Bytes { get; } = states.Sum(s => 4L * (s?.Length ?? 0));

    /// <summary>Uses in the RAM tier (a resume at it), for its score.</summary>
    public UseCount Uses { get; set; }

    /// <summary>When it was taken.</summary>
    public DateTimeOffset Created { get; init; }

    /// <summary>Whether the disk tier holds it (so the RAM tier loses little when it goes).</summary>
    public bool OnDisk { get; set; }

    /// <summary>Drops the states; the anchor stays as a name.</summary>
    public void Release() => Volatile.Write(ref _states, null);
}

/// <summary>The template marks of a prompt (R6): the position after each end-of-turn tag of the chat template (its
/// stop tags, such as <c>&lt;|im_end|&gt;</c>), found by scanning the token ids. Message contents cannot contain the
/// tag as a token (the template's data is never parsed as tags), so every such token ends a turn. A raw prompt without
/// the tags has none.</summary>
internal static class TemplateMarks
{
    public static int[] Find(ReadOnlySpan<int> tokens, IReadOnlySet<int> turnEnds)
    {
        if (turnEnds.Count == 0)
        {
            return [];
        }
        var marks = new List<int>();
        for (int i = 0; i < tokens.Length; i++)
        {
            if (turnEnds.Contains(tokens[i]))
            {
                marks.Add(i + 1);
            }
        }
        return [.. marks];
    }

    /// <summary>The marks an anchor is taken at: the end of the first turn (the system block, which holds the tools)
    /// and of the last turn before the final one (the last message before the final user turn).</summary>
    public static IEnumerable<int> AnchorMarks(int[] marks)
    {
        if (marks.Length > 0)
        {
            yield return marks[0];
        }
        if (marks.Length > 2)
        {
            yield return marks[^2];
        }
    }
}
