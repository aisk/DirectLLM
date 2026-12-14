using System.Collections.Concurrent;
using System.Text;
using DirectLLM.Gguf;

namespace DirectLLM.Tokenizer;

/// <summary>llama.cpp token types (tokenizer.ggml.token_type).</summary>
internal enum TokenType
{
    Undefined = 0,
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

/// <summary>GPT-2 style byte-level BPE read from GGUF (tokenizer.ggml.*), with the qwen2 (or qwen35) pre-tokenizer and
/// llama.cpp's special-token partitioning.</summary>
internal sealed class BpeTokenizer
{
    private readonly string[] _tokens;
    private readonly TokenType[] _types;
    private readonly Dictionary<string, int> _tokenToId;
    private readonly Dictionary<long, (int Rank, int Result)> _merges;
    private readonly (string Text, int Id, TokenType Type, bool Tag)[] _special;
    private readonly byte[]?[] _pieces;
    private readonly Dictionary<char, int> _charToId;
    private readonly bool _marks; // qwen35 pre-tokenizer: letter runs take combining marks
    private readonly bool _ignoreMerges; // qwen4, llama3: a word that is itself a token is emitted whole
    private readonly int _digits; // llama3: digits in runs of up to three
    private readonly bool _gpt2; // granite-docling: the GPT-2 pattern
    private readonly ConcurrentDictionary<string, int[]> _cache = new(StringComparer.Ordinal);
    private int _cacheCount;

    /// <summary>Only words up to this many UTF-16 units are cached.</summary>
    private const int MaxCachedWordLength = 64;

    /// <summary>The word cache is cleared when it grows past this many entries.</summary>
    private const int MaxCacheEntries = 1 << 16;

    public int VocabSize => _tokens.Length;
    public int BosId { get; }
    public int EosId { get; }
    public int EotId { get; }
    public bool AddBos { get; }
    public IReadOnlySet<int> EogIds => _eog;
    private readonly HashSet<int> _eog;
    public string PreTokenizer { get; }

    public BpeTokenizer(string[] tokens, int[] types, string[] merges, int bos, int eos, int eot, bool addBos, string pre)
    {
        if (types.Length != tokens.Length)
        {
            throw new InvalidDataException("token_type and tokens differ in length");
        }
        EnsurePreTokenizerSupported(pre);
        _tokens = tokens;
        _types = Array.ConvertAll(types, t => (TokenType)t);
        _tokenToId = new Dictionary<string, int>(tokens.Length, StringComparer.Ordinal);
        _charToId = new Dictionary<char, int>();
        for (int i = 0; i < tokens.Length; i++)
        {
            _tokenToId.TryAdd(tokens[i], i);
            if (tokens[i].Length == 1)
            {
                _charToId.TryAdd(tokens[i][0], i);
            }
        }

        _merges = new Dictionary<long, (int, int)>(merges.Length);
        for (int rank = 0; rank < merges.Length; rank++)
        {
            string m = merges[rank];
            int sp = m.IndexOf(' ', 1);
            if (sp < 0)
            {
                throw new InvalidDataException($"Bad merge '{m}'");
            }
            string left = m[..sp], right = m[(sp + 1)..];
            if (_tokenToId.TryGetValue(left, out int l) && _tokenToId.TryGetValue(right, out int r)
                && _tokenToId.TryGetValue(left + right, out int res))
            {
                _merges.TryAdd(Key(l, r), (rank, res));
            }
        }

        var special = new List<(string, int, TokenType, bool)>();
        for (int i = 0; i < tokens.Length; i++)
        {
            if (_types[i] is TokenType.Control or TokenType.UserDefined or TokenType.Unknown && tokens[i].Length > 0)
            {
                special.Add((tokens[i], i, _types[i], IsTagShaped(tokens[i])));
            }
        }
        // Longest first, like llama.cpp's cache_special_tokens. Ties by id for determinism.
        _special = special.OrderByDescending(s => Encoding.UTF8.GetByteCount(s.Item1)).ThenBy(s => s.Item2).ToArray();

        BosId = bos;
        EosId = eos;
        EotId = eot;
        AddBos = addBos;
        PreTokenizer = pre;
        _marks = pre is "qwen35" or "qwen4";
        _ignoreMerges = pre == "qwen4" || Llama3PreTokenizers.Contains(pre);
        _digits = Llama3PreTokenizers.Contains(pre) ? 3 : 1;
        _gpt2 = pre == "granite-docling";

        var eog = new HashSet<int>();
        if (eos >= 0)
        {
            eog.Add(eos);
        }
        if (eot >= 0)
        {
            eog.Add(eot);
        }
        foreach (string name in new[] { "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<|end|>", "<end_of_turn>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>" })
        {
            if (_tokenToId.TryGetValue(name, out int id) && _types[id] is TokenType.Control or TokenType.UserDefined)
            {
                eog.Add(id);
            }
        }
        _eog = eog;
        _pieces = new byte[tokens.Length][];
    }

    public static BpeTokenizer FromGguf(GgufFile f)
    {
        string model = f.GetStringOrDefault("tokenizer.ggml.model", "")!;
        if (model != "gpt2")
        {
            throw new NotSupportedException($"Tokenizer model '{model}' is not supported (only gpt2 byte-level BPE)");
        }
        // A missing pre-tokenizer means llama.cpp's "default" one, which is rejected below.
        string pre = f.GetStringOrDefault("tokenizer.ggml.pre", "default")!;
        EnsurePreTokenizerSupported(pre);
        string[] tokens = f.GetArray<string>("tokenizer.ggml.tokens");
        int[] types = ReadTokenTypes(f.Find("tokenizer.ggml.token_type"), tokens.Length);
        string[] merges = f.GetArrayOrDefault<string>("tokenizer.ggml.merges") ?? [];
        int bos = f.GetInt32OrDefault("tokenizer.ggml.bos_token_id", -1);
        int eos = f.GetInt32OrDefault("tokenizer.ggml.eos_token_id", -1);
        int eot = f.GetInt32OrDefault("tokenizer.ggml.eot_token_id", -1);
        // llama.cpp adds BOS by default for the llama3 pre-tokenizers when the file does not say.
        bool addBos = f.GetBoolOrDefault("tokenizer.ggml.add_bos_token", Llama3PreTokenizers.Contains(pre));
        return new BpeTokenizer(tokens, types, merges, bos, eos, eot, addBos, pre);
    }

    /// <summary>tokenizer.ggml.pre values of LLAMA_VOCAB_PRE_TYPE_LLAMA3 (Llama 3.x): the qwen2 rules with digits in runs
    /// of up to three, ignore_merges, and BOS added unless the file says otherwise.</summary>
    public static IReadOnlyList<string> Llama3PreTokenizers { get; } = ["llama3", "llama-v3", "llama-bpe"];

    /// <summary>tokenizer.ggml.pre values that llama.cpp maps to LLAMA_VOCAB_PRE_TYPE_QWEN2, plus "qwen35"
    /// (LLAMA_VOCAB_PRE_TYPE_QWEN35: the qwen2 rules with combining marks in letter runs), "qwen4" (qwen35's rules
    /// with ignore_merges: a pre-tokenized word that is a vocabulary token is not merged), the llama3 ones
    /// (<see cref="Llama3PreTokenizers"/>) and "granite-docling" (the GPT-2 pattern, <see cref="Gpt2PreTokenizer"/>).</summary>
    public static IReadOnlyList<string> SupportedPreTokenizers { get; } =
        ["qwen2", "deepseek-r1-qwen", "kormo", "f2llmv2", "domyn-edge", "qwen35", "qwen4", .. Llama3PreTokenizers, "granite-docling"];

    /// <summary>Throws for pre-tokenizers other than qwen2's and qwen35's. llama.cpp's "default" (used when tokenizer.ggml.pre is
    /// missing) and the others are different regex chains: using the qwen2 rules would silently give different ids.</summary>
    public static void EnsurePreTokenizerSupported(string pre)
    {
        if (!SupportedPreTokenizers.Contains(pre))
        {
            throw new NotSupportedException(
                $"Pre-tokenizer '{pre}' (tokenizer.ggml.pre) is not supported; supported: {string.Join(", ", SupportedPreTokenizers)}");
        }
    }

    /// <summary>tokenizer.ggml.token_type as ints, accepting any integer element type; all Normal when absent.</summary>
    internal static int[] ReadTokenTypes(GgufValue? value, int count)
    {
        if (value == null)
        {
            return Enumerable.Repeat((int)TokenType.Normal, count).ToArray();
        }
        int[] types;
        try
        {
            // Switch on the declared element type: the CLR lets e.g. a uint[] pass an "is int[]" test.
            types = (value.IsArray ? value.ElementType : (GgufValueType)(-1), value.Value) switch
            {
                (GgufValueType.Int32, int[] a) => a,
                (GgufValueType.UInt32, uint[] a) => Array.ConvertAll(a, x => checked((int)x)),
                (GgufValueType.Int8, sbyte[] a) => Array.ConvertAll(a, x => (int)x),
                (GgufValueType.UInt8, byte[] a) => Array.ConvertAll(a, x => (int)x),
                (GgufValueType.Int16, short[] a) => Array.ConvertAll(a, x => (int)x),
                (GgufValueType.UInt16, ushort[] a) => Array.ConvertAll(a, x => (int)x),
                (GgufValueType.Int64, long[] a) => Array.ConvertAll(a, x => checked((int)x)),
                (GgufValueType.UInt64, ulong[] a) => Array.ConvertAll(a, x => checked((int)x)),
                _ => throw new InvalidDataException(value.IsArray
                    ? $"tokenizer.ggml.token_type must be an integer array, not an array of {value.ElementType}"
                    : $"tokenizer.ggml.token_type must be an integer array, not {value.Type}"),
            };
        }
        catch (OverflowException)
        {
            throw new InvalidDataException("tokenizer.ggml.token_type has an out-of-range value");
        }
        if (types.Length != count)
        {
            throw new InvalidDataException($"tokenizer.ggml.token_type has {types.Length} entries for {count} tokens");
        }
        return types;
    }

    private static long Key(int l, int r) => ((long)l << 32) | (uint)r;

    public string TokenText(int id) => _tokens[id];

    public TokenType TypeOf(int id) => _types[id];

    public int? Find(string tokenText) => _tokenToId.TryGetValue(tokenText, out int id) ? id : null;

    public bool IsEog(int id) => _eog.Contains(id);

    /// <summary>Makes <paramref name="tokenText"/> end generation too, if it is a control or user-defined token of the
    /// vocabulary (a chat template's end-of-turn tags: <see cref="IChatTemplate.StopTags"/>).</summary>
    public void AddEog(string tokenText)
    {
        if (Find(tokenText) is int id && _types[id] is TokenType.Control or TokenType.UserDefined)
        {
            _eog.Add(id);
        }
    }

    /// <summary>Tokenizes <paramref name="text"/>. With <paramref name="parseSpecial"/>, control tokens written in the text
    /// (e.g. &lt;|im_start|&gt;) become their ids; user-defined tokens are always matched (llama.cpp semantics).</summary>
    public List<int> Encode(string text, bool parseSpecial = true, bool addBos = false) =>
        Encode(text, parseSpecial, addBos, tags: true);

    /// <summary>Tokenizes untrusted text, such as message contents and tool results: no control or unknown token
    /// matches, and neither does a user-defined token shaped like a markup tag (Qwen3's &lt;tool_call&gt;,
    /// &lt;tool_response&gt;, &lt;think&gt; and their closing tags are user-defined), so the text cannot forge a
    /// template's tags. Other user-defined tokens (plain text pieces in some vocabularies) still match, so text holding
    /// no tag gives the ids of <see cref="Encode"/> with <c>parseSpecial: false</c>, as llama.cpp's.</summary>
    public List<int> EncodeText(string text) => Encode(text, parseSpecial: false, addBos: false, tags: false);

    private List<int> Encode(string text, bool parseSpecial, bool addBos, bool tags)
    {
        var ids = new List<int>();
        if (addBos && BosId >= 0)
        {
            ids.Add(BosId);
        }
        foreach ((string? raw, int id) in Partition(text, parseSpecial, tags))
        {
            if (raw == null)
            {
                ids.Add(id);
                continue;
            }
            foreach (string word in _gpt2 ? Gpt2PreTokenizer.Split(raw) : Qwen2PreTokenizer.Split(raw, _marks, _digits))
            {
                ids.AddRange(EncodeWord(word));
            }
        }
        return ids;
    }

    /// <summary>True for a token written like a markup tag: &lt;name&gt;, &lt;/name&gt; or &lt;|name|&gt;, with no
    /// whitespace.</summary>
    private static bool IsTagShaped(string token) =>
        token.Length > 2 && token[0] == '<' && token[^1] == '>' && !token.Any(char.IsWhiteSpace);

    /// <summary>Splits text on special-token occurrences, processing tokens longest first (tokenizer_st_partition).
    /// Without <paramref name="tags"/>, tag-shaped user-defined tokens are skipped as well.</summary>
    private List<(string? Raw, int Id)> Partition(string text, bool parseSpecial, bool tags)
    {
        var frags = new List<(string? Raw, int Id)> { (text, -1) };
        if (text.Length == 0)
        {
            return [];
        }
        foreach ((string sp, int spId, TokenType type, bool tag) in _special)
        {
            if (!parseSpecial && type is TokenType.Control or TokenType.Unknown || !tags && tag)
            {
                continue;
            }
            for (int i = 0; i < frags.Count; i++)
            {
                string? raw = frags[i].Raw;
                if (raw == null)
                {
                    continue;
                }
                int at = raw.IndexOf(sp, StringComparison.Ordinal);
                if (at < 0)
                {
                    continue;
                }
                var parts = new List<(string?, int)>();
                int start = 0;
                while (at >= 0)
                {
                    if (at > start)
                    {
                        parts.Add((raw[start..at], -1));
                    }
                    parts.Add((null, spId));
                    start = at + sp.Length;
                    at = raw.IndexOf(sp, start, StringComparison.Ordinal);
                }
                if (start < raw.Length)
                {
                    parts.Add((raw[start..], -1));
                }
                frags.RemoveAt(i);
                frags.InsertRange(i, parts);
                i += parts.Count - 1;
            }
        }
        return frags;
    }

    private int[] EncodeWord(string word)
    {
        bool cacheable = word.Length <= MaxCachedWordLength;
        if (cacheable && _cache.TryGetValue(word, out int[]? cached))
        {
            return cached;
        }
        string encoded = ByteLevel.Encode(Encoding.UTF8.GetBytes(word));
        int[] result = _ignoreMerges && _tokenToId.TryGetValue(encoded, out int whole) ? [whole] : Merge(encoded);
        if (cacheable)
        {
            if (Interlocked.Increment(ref _cacheCount) > MaxCacheEntries)
            {
                // Size cap: start over rather than track recency (hot words come back quickly).
                _cache.Clear();
                Interlocked.Exchange(ref _cacheCount, 0);
            }
            _cache.TryAdd(word, result);
        }
        return result;
    }

    /// <summary>BPE over a byte-level string, like llama.cpp's llm_tokenizer_bpe_session: a priority queue of adjacent
    /// pairs ordered by (merge rank, left position) over a linked list of symbols; entries made stale by an earlier
    /// merge are skipped when popped. Equivalent to repeatedly merging the lowest-ranked, leftmost pair.</summary>
    private int[] Merge(string encoded)
    {
        int n = encoded.Length;
        // Symbols: one per char of the byte-level string (all BMP, all single-char tokens).
        var ids = new int[n];
        var next = new int[n];
        var prev = new int[n];
        for (int i = 0; i < n; i++)
        {
            ids[i] = _charToId.TryGetValue(encoded[i], out int id) ? id : -1; // -1: unmergeable, dropped below
            prev[i] = i - 1;
            next[i] = i + 1 < n ? i + 1 : -1;
        }
        var queue = new PriorityQueue<(int Left, int Right, int LeftId, int RightId), long>();
        void AddPair(int left, int right)
        {
            if (left < 0 || right < 0 || ids[left] < 0 || ids[right] < 0)
            {
                return;
            }
            if (_merges.TryGetValue(Key(ids[left], ids[right]), out var m))
            {
                queue.Enqueue((left, right, ids[left], ids[right]), ((long)m.Rank << 32) | (uint)left);
            }
        }
        for (int i = 1; i < n; i++)
        {
            AddPair(i - 1, i);
        }
        while (queue.TryDequeue(out var pair, out _))
        {
            // Stale: one side was merged away or changed since this pair was queued.
            if (next[pair.Left] != pair.Right || ids[pair.Left] != pair.LeftId || ids[pair.Right] != pair.RightId)
            {
                continue;
            }
            ids[pair.Left] = _merges[Key(pair.LeftId, pair.RightId)].Result;
            ids[pair.Right] = -2; // removed
            int after = next[pair.Right];
            next[pair.Left] = after;
            if (after >= 0)
            {
                prev[after] = pair.Left;
            }
            next[pair.Right] = -1;
            AddPair(prev[pair.Left], pair.Left);
            AddPair(pair.Left, after);
        }
        var result = new List<int>();
        for (int i = n > 0 ? 0 : -1; i >= 0; i = next[i])
        {
            if (ids[i] >= 0)
            {
                result.Add(ids[i]);
            }
        }
        return result.ToArray();
    }

    // ------------------------------------------------------------------ decoding

    /// <summary>Raw bytes of a token (token_to_piece). Control/unknown tokens give their text only when
    /// <paramref name="special"/> is set; user-defined tokens always give their text.</summary>
    public byte[] TokenBytes(int id, bool special = true)
    {
        if ((uint)id >= (uint)_tokens.Length)
        {
            return [];
        }
        TokenType t = _types[id];
        if (t is TokenType.Control or TokenType.Unknown)
        {
            return special ? Encoding.UTF8.GetBytes(_tokens[id]) : [];
        }
        if (t == TokenType.UserDefined)
        {
            return Encoding.UTF8.GetBytes(_tokens[id]);
        }
        return _pieces[id] ??= ByteLevel.Decode(_tokens[id]);
    }

    /// <summary>Decodes a token sequence to text (invalid UTF-8 replaced).</summary>
    public string Decode(IEnumerable<int> ids, bool special = true)
    {
        var bytes = new List<byte>();
        foreach (int id in ids)
        {
            bytes.AddRange(TokenBytes(id, special));
        }
        return Encoding.UTF8.GetString(bytes.ToArray());
    }
}
