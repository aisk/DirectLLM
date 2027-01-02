namespace DirectLLM.Runtime.PrefixCache;

/// <summary>The conversations that memory no longer keeps, by hash only: a prompt that goes on with one tells that it was
/// needed (<see cref="ContinuesGone"/>), or what its eviction cost (<see cref="WasEvicted"/>). Used under the engine
/// gate.</summary>
internal sealed class LeftConversations
{
    private readonly Queue<(UInt128 Hash, int Length)> _evicted = new();
    private readonly Queue<(UInt128 Hash, int Resume)> _gone = new();

    /// <summary>The chain the names are hashed with (<see cref="PrefixStore.Chain"/>).</summary>
    public PrefixChain Chain { get; set; } = PrefixChain.Process;

    /// <summary>Tokens compared to tell an evicted conversation's prompt (<see cref="WasEvicted"/>).</summary>
    public const int EvictedPrefix = PrefixChain.BlockTokens;

    /// <summary>Evicted conversations remembered for <see cref="WasEvicted"/>.</summary>
    private const int EvictedKept = 16;

    /// <summary>Conversations remembered for <see cref="ContinuesGone"/>: more than the sub-agents between two turns.</summary>
    private const int GoneKept = 64;

    /// <summary>Remembers a parked state that the budget or RAM pressure evicted.</summary>
    public void RememberEvicted(SessionSnapshot s)
    {
        if (s.Length < EvictedPrefix)
        {
            return;
        }
        Func<int, ulong>? key = s.Main.Keys is null ? null : s.MediaKey;
        _evicted.Enqueue((Chain.At(s.Tokens[..EvictedPrefix], key, [EvictedPrefix])[0], s.Length));
        while (_evicted.Count > EvictedKept)
        {
            _evicted.Dequeue();
        }
        RememberGone(s.Tokens, key, s.ResumeLength, s.WholePromptLength);
    }

    /// <summary>Whether a conversation evicted from the store had the same first block as <paramref name="prompt"/>
    /// (named by the chain hash at <see cref="EvictedPrefix"/>), so the request lost a prefix it would have
    /// matched; its length, else 0.</summary>
    public int WasEvicted(IReadOnlyList<int> prompt, Func<int, ulong>? mediaKey = null)
    {
        if (prompt.Count < EvictedPrefix || _evicted.Count == 0)
        {
            return 0;
        }
        int[] head = prompt.Take(EvictedPrefix).ToArray();
        UInt128 hash = Chain.At(head, mediaKey, [EvictedPrefix])[0];
        foreach ((UInt128 h, int length) in _evicted)
        {
            if (h == hash)
            {
                return length;
            }
        }
        return 0;
    }

    /// <summary>Whether a prompt of <paramref name="length"/> tokens with the chain hashes <paramref name="hashAt"/> goes on
    /// with an evicted or dropped conversation from where its next turn resumes (<see cref="RememberGone"/>), past the
    /// <paramref name="kept"/> tokens that are still there.</summary>
    public bool ContinuesGone(int kept, int length, Func<int, UInt128> hashAt) =>
        _gone.Any(e => e.Resume > kept && e.Resume <= length && hashAt(e.Resume) == e.Hash);

    /// <summary>Remembers a conversation that is kept nowhere in memory any more by the hash at <paramref name="resume"/>, where
    /// its next turn resumes (<see cref="SessionSnapshot.ResumeLength"/>). Not when that is before the end of its prompt of
    /// <paramref name="prompt"/> tokens (0: unknown): the prefill was cancelled, and what there is of it may be a system prompt
    /// that every sub-agent shares.</summary>
    public void RememberGone(ReadOnlySpan<int> tokens, Func<int, ulong>? mediaKey, int resume, int prompt)
    {
        if (resume <= 0 || resume < (prompt > 0 ? prompt : tokens.Length) - 2 * Session.RecurrentCheckpointTail)
        {
            return;
        }
        _gone.Enqueue((Chain.At(tokens, mediaKey, [resume])[0], resume));
        while (_gone.Count > GoneKept)
        {
            _gone.Dequeue();
        }
    }
}
