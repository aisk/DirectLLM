using System.Diagnostics;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime.Constraints;

/// <summary>Constrains one generation to a <see cref="Grammar"/>, token by token: <see cref="Allows"/> tests one
/// token (its bytes walked through the grammar), <see cref="Mask"/> sets every other token's logit to -infinity (one
/// walk of the <see cref="TokenTrie"/>, cached per grammar state). End-of-generation tokens are allowed only where the
/// grammar's sentence is complete; control tokens never (except one <see cref="ExtraToken"/>).
///
/// The constraint applies only while <see cref="Active"/>: the generation turns it off inside a think block, so the
/// reasoning is free and only the answer follows the grammar.</summary>
internal sealed class TokenConstraint
{
    private const int MaskCacheSize = 128;

    private readonly GrammarMatcher _m;
    private readonly TokenTrie _trie;
    private readonly BpeTokenizer _tok;
    private readonly Dictionary<int, ulong[]> _masks = new();
    private int _state;

    // Statistics.
    private long _maskTicks, _checkTicks;

    public TokenConstraint(Grammar grammar, BpeTokenizer tokenizer)
    {
        _m = new GrammarMatcher(grammar);
        _tok = tokenizer;
        _trie = TokenTrie.For(tokenizer);
        _state = _m.Initial;
    }

    /// <summary>Whether the constraint applies to the next token.</summary>
    public bool Active { get; set; } = true;

    /// <summary>A token allowed besides the grammar's (e.g. &lt;think&gt; as the first token of a reply that may
    /// think first), or -1.</summary>
    public int ExtraToken { get; set; } = -1;

    /// <summary>The grammar state (for tests).</summary>
    internal int State => _state;

    /// <summary>Advances the grammar by raw bytes (for tests); false if it refuses them.</summary>
    internal bool AdvanceBytes(ReadOnlySpan<byte> bytes)
    {
        int next = _m.Next(_state, bytes);
        if (next < 0)
        {
            return false;
        }
        _state = next;
        return true;
    }

    /// <summary>True once the answer so far is a whole sentence of the grammar.</summary>
    public bool IsComplete => _m.IsAccepting(_state);

    /// <summary>Full masks computed (cache misses), token checks, and the time spent in each.</summary>
    public int MasksComputed { get; private set; }
    public int MasksCached { get; private set; }
    public int Checks { get; private set; }
    public TimeSpan MaskTime => Stopwatch.GetElapsedTime(0, _maskTicks);
    public TimeSpan CheckTime => Stopwatch.GetElapsedTime(0, _checkTicks);

    /// <summary>True if <paramref name="token"/> may come next.</summary>
    public bool Allows(int token)
    {
        if (!Active || token == ExtraToken)
        {
            return true;
        }
        long t0 = Stopwatch.GetTimestamp();
        Checks++;
        bool ok = _tok.IsEog(token) ? _m.IsAccepting(_state) : (uint)token < (uint)_trie.VocabSize && _trie.Bytes[token].Length > 0 && _m.Next(_state, _trie.Bytes[token]) >= 0;
        _checkTicks += Stopwatch.GetTimestamp() - t0;
        return ok;
    }

    /// <summary>Records the token that was chosen (call for every generated token while <see cref="Active"/>).</summary>
    public void Accept(int token)
    {
        if (!Active || token == ExtraToken || _tok.IsEog(token))
        {
            return;
        }
        int next = (uint)token < (uint)_trie.VocabSize ? _m.Next(_state, _trie.Bytes[token]) : -1;
        if (next < 0)
        {
            throw new InvalidOperationException($"Token {token} does not follow the grammar");
        }
        _state = next;
    }

    /// <summary>Sets the logits of the tokens that may not come next to -infinity.</summary>
    public void Mask(Span<float> logits)
    {
        if (!Active)
        {
            return;
        }
        long t0 = Stopwatch.GetTimestamp();
        bool extra = ExtraToken >= 0 && ExtraToken < logits.Length;
        float extraLogit = extra ? logits[ExtraToken] : 0;
        if (!_masks.TryGetValue(_state, out ulong[]? bits))
        {
            if (_masks.Count >= MaskCacheSize)
            {
                _masks.Clear();
            }
            bits = ComputeMask(_state);
            _masks[_state] = bits;
            MasksComputed++;
        }
        else
        {
            MasksCached++;
        }
        int n = Math.Min(logits.Length, _trie.VocabSize);
        for (int w = 0; w * 64 < n; w++)
        {
            ulong word = bits[w];
            if (word == ulong.MaxValue)
            {
                continue;
            }
            int end = Math.Min(n, w * 64 + 64);
            for (int i = w * 64; i < end; i++)
            {
                if ((word & (1UL << (i & 63))) == 0)
                {
                    logits[i] = float.NegativeInfinity;
                }
            }
        }
        for (int i = n; i < logits.Length; i++)
        {
            logits[i] = float.NegativeInfinity;
        }
        if (extra)
        {
            logits[ExtraToken] = extraLogit;
        }
        _maskTicks += Stopwatch.GetTimestamp() - t0;
    }

    private int[] _walkNodes = new int[256], _walkStates = new int[256];

    /// <summary>The allowed tokens of <paramref name="state"/> as a bit set: a depth-first walk of the token trie that
    /// follows the grammar and stops at the first byte it refuses. A subtree whose bytes all lead the grammar back to
    /// the state it is in (plain text inside a JSON string) is allowed whole, without walking it.</summary>
    internal ulong[] ComputeMask(int state)
    {
        var bits = new ulong[(_trie.VocabSize + 63) / 64];
        if (_m.IsAccepting(state))
        {
            foreach (int eog in _tok.EogIds)
            {
                if ((uint)eog < (uint)_trie.VocabSize)
                {
                    bits[eog >> 6] |= 1UL << (eog & 63);
                }
            }
        }
        int[] childStart = _trie.ChildStart;
        byte[] childByte = _trie.ChildByte;
        int[] childNode = _trie.ChildNode;
        int[] firstToken = _trie.FirstToken;
        int[] nextToken = _trie.NextToken;
        int[] subtreeBytes = _trie.SubtreeBytes;
        ulong[] byteSets = _trie.ByteSets;
        int[] tokens = _trie.SubtreeTokens;
        int sp = 0;
        _walkNodes[sp] = 0;
        _walkStates[sp++] = state;
        while (sp > 0)
        {
            sp--;
            int node = _walkNodes[sp], st = _walkStates[sp];
            int[] next = _m.Transitions(st);
            for (int c = childStart[node], end = childStart[node + 1]; c < end; c++)
            {
                byte b = childByte[c];
                int ns = next[b];
                if (ns == 0)
                {
                    ns = _m.CanTake(st, b) ? _m.Next(st, b) + 1 : 0;
                    if (ns == 0)
                    {
                        next[b] = -1;
                    }
                }
                if (ns <= 0)
                {
                    continue;
                }
                ns--;
                int child = childNode[c];
                if (childStart[child + 1] == childStart[child])
                {
                    for (int t = firstToken[child]; t >= 0; t = nextToken[t])
                    {
                        bits[t >> 6] |= 1UL << (t & 63);
                    }
                    continue;
                }
                int set = subtreeBytes[child] * 4;
                ulong[] loop = _m.SelfLoops(ns);
                if ((byteSets[set] & ~loop[0]) == 0 && (byteSets[set + 1] & ~loop[1]) == 0 &&
                    (byteSets[set + 2] & ~loop[2]) == 0 && (byteSets[set + 3] & ~loop[3]) == 0)
                {
                    for (int i = _trie.TokenLo[child], hi = _trie.TokenHi[child]; i < hi; i++)
                    {
                        int t = tokens[i];
                        bits[t >> 6] |= 1UL << (t & 63);
                    }
                    continue;
                }
                for (int t = firstToken[child]; t >= 0; t = nextToken[t])
                {
                    bits[t >> 6] |= 1UL << (t & 63);
                }
                if (sp == _walkNodes.Length)
                {
                    Array.Resize(ref _walkNodes, sp * 2);
                    Array.Resize(ref _walkStates, sp * 2);
                }
                _walkNodes[sp] = child;
                _walkStates[sp++] = ns;
            }
        }
        return bits;
    }
}
