using System.Runtime.CompilerServices;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime.Constraints;

/// <summary>The byte strings of a vocabulary's text tokens in a trie, so a grammar mask is one walk that shares
/// every common prefix and drops a whole subtree at the first byte the grammar refuses. Built once per tokenizer
/// (<see cref="For"/>). Only normal and byte tokens are in it; control, user-defined and unused tokens never match a
/// grammar.</summary>
internal sealed class TokenTrie
{
    private static readonly ConditionalWeakTable<BpeTokenizer, TokenTrie> Cache = new();

    // Node n's children are the entries [ChildStart[n], ChildStart[n + 1]) of ChildByte / ChildNode, sorted by byte.
    internal readonly int[] ChildStart;
    internal readonly byte[] ChildByte;
    internal readonly int[] ChildNode;

    // The tokens ending at node n: FirstToken[n], then NextToken[t] until -1.
    internal readonly int[] FirstToken;
    internal readonly int[] NextToken;

    /// <summary>The bytes of each token (empty for tokens outside the trie).</summary>
    internal readonly byte[][] Bytes;

    // The tokens of the trie in depth-first order: node n's subtree (n included) holds SubtreeTokens[TokenLo[n] ..
    // TokenHi[n]). The bytes below node n (on the edges of its subtree) are the 256-bit set ByteSets[4 * SubtreeBytes[n]].
    internal readonly int[] SubtreeTokens;
    internal readonly int[] TokenLo, TokenHi;
    internal readonly int[] SubtreeBytes;
    internal readonly ulong[] ByteSets;

    public int VocabSize { get; }
    public int NodeCount => FirstToken.Length;

    public static TokenTrie For(BpeTokenizer tok) => Cache.GetValue(tok, t => new TokenTrie(t));

    private TokenTrie(BpeTokenizer tok)
    {
        VocabSize = tok.VocabSize;
        Bytes = new byte[VocabSize][];
        var ids = new List<int>(VocabSize);
        for (int id = 0; id < VocabSize; id++)
        {
            TokenType type = tok.TypeOf(id);
            byte[] b = type is TokenType.Normal or TokenType.Byte && !tok.IsEog(id) ? tok.TokenBytes(id) : [];
            Bytes[id] = b;
            if (b.Length > 0)
            {
                ids.Add(id);
            }
        }
        int[] sorted = ids.ToArray();
        Array.Sort(sorted, (a, b) => Bytes[a].AsSpan().SequenceCompareTo(Bytes[b]));

        var childStart = new List<int>();
        var childByte = new List<byte>();
        var childNode = new List<int>();
        var firstToken = new List<int>();
        NextToken = new int[VocabSize];
        Array.Fill(NextToken, -1);

        // Breadth-first over (node, token range, depth) so each node's children are contiguous.
        var queue = new Queue<(int Node, int Lo, int Hi, int Depth)>();
        firstToken.Add(-1);
        queue.Enqueue((0, 0, sorted.Length, 0));
        var starts = new List<int>();
        while (queue.Count > 0)
        {
            (int node, int lo, int hi, int depth) = queue.Dequeue();
            // Tokens that end here sort first.
            while (lo < hi && Bytes[sorted[lo]].Length == depth)
            {
                int t = sorted[lo++];
                NextToken[t] = firstToken[node];
                firstToken[node] = t;
            }
            int start = childByte.Count;
            int i = lo;
            while (i < hi)
            {
                byte b = Bytes[sorted[i]][depth];
                int j = i + 1;
                while (j < hi && Bytes[sorted[j]][depth] == b)
                {
                    j++;
                }
                int child = firstToken.Count;
                firstToken.Add(-1);
                childByte.Add(b);
                childNode.Add(child);
                queue.Enqueue((child, i, j, depth + 1));
                i = j;
            }
            starts.Add(start);
        }
        FirstToken = firstToken.ToArray();
        ChildStart = new int[FirstToken.Length + 1];
        ChildByte = childByte.ToArray();
        ChildNode = childNode.ToArray();
        // Nodes were numbered in the order their parents were dequeued, so the child blocks are in node order.
        starts.CopyTo(ChildStart);
        ChildStart[FirstToken.Length] = ChildByte.Length;

        int nodes = FirstToken.Length;
        // Byte sets bottom-up: children have larger ids than their parents.
        var sets = new ulong[nodes * 4];
        for (int n = nodes - 1; n >= 0; n--)
        {
            for (int c = ChildStart[n]; c < ChildStart[n + 1]; c++)
            {
                int child = ChildNode[c];
                byte b = ChildByte[c];
                sets[n * 4 + (b >> 6)] |= 1UL << (b & 63);
                for (int w = 0; w < 4; w++)
                {
                    sets[n * 4 + w] |= sets[child * 4 + w];
                }
            }
        }
        SubtreeBytes = new int[nodes];
        var setIds = new Dictionary<(ulong, ulong, ulong, ulong), int>();
        var table = new List<ulong>();
        for (int n = 0; n < nodes; n++)
        {
            var key = (sets[n * 4], sets[n * 4 + 1], sets[n * 4 + 2], sets[n * 4 + 3]);
            if (!setIds.TryGetValue(key, out int id))
            {
                id = setIds.Count;
                setIds[key] = id;
                table.AddRange([key.Item1, key.Item2, key.Item3, key.Item4]);
            }
            SubtreeBytes[n] = id;
        }
        ByteSets = table.ToArray();

        // Token ranges: a depth-first walk (enter: own tokens, then the children; leave: close the range).
        SubtreeTokens = new int[ids.Count];
        TokenLo = new int[nodes];
        TokenHi = new int[nodes];
        int k = 0;
        var walk = new Stack<(int Node, bool Leave)>();
        walk.Push((0, false));
        while (walk.Count > 0)
        {
            (int node, bool leave) = walk.Pop();
            if (leave)
            {
                TokenHi[node] = k;
                continue;
            }
            TokenLo[node] = k;
            for (int t = FirstToken[node]; t >= 0; t = NextToken[t])
            {
                SubtreeTokens[k++] = t;
            }
            walk.Push((node, true));
            for (int c = ChildStart[node + 1] - 1; c >= ChildStart[node]; c--)
            {
                walk.Push((ChildNode[c], false));
            }
        }
    }
}
