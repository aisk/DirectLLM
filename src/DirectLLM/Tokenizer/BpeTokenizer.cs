using System.Collections.Concurrent;
using System.Text;
using DirectLLM.Gguf;

namespace DirectLLM.Tokenizer;

/// <summary>llama.cpp token types (tokenizer.ggml.token_type).</summary>
public enum TokenType
{
    Undefined = 0,
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

/// <summary>GPT-2 style byte-level BPE read from GGUF (tokenizer.ggml.*), with the qwen2 pre-tokenizer and
/// llama.cpp's special-token partitioning.</summary>
public sealed class BpeTokenizer
{
    private readonly string[] _tokens;
    private readonly TokenType[] _types;
    private readonly Dictionary<string, int> _tokenToId;
    private readonly Dictionary<long, (int Rank, int Result)> _merges;
    private readonly (string Text, int Id, TokenType Type)[] _special;
    private readonly byte[]?[] _pieces;
    private readonly ConcurrentDictionary<string, int[]> _cache = new();

    public int VocabSize => _tokens.Length;
    public int BosId { get; }
    public int EosId { get; }
    public int EotId { get; }
    public bool AddBos { get; }
    public IReadOnlySet<int> EogIds { get; }
    public string PreTokenizer { get; }

    public BpeTokenizer(string[] tokens, int[] types, string[] merges, int bos, int eos, int eot, bool addBos, string pre)
    {
        if (types.Length != tokens.Length)
        {
            throw new InvalidDataException("token_type and tokens differ in length");
        }
        _tokens = tokens;
        _types = Array.ConvertAll(types, t => (TokenType)t);
        _tokenToId = new Dictionary<string, int>(tokens.Length, StringComparer.Ordinal);
        for (int i = 0; i < tokens.Length; i++)
        {
            _tokenToId.TryAdd(tokens[i], i);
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

        var special = new List<(string, int, TokenType)>();
        for (int i = 0; i < tokens.Length; i++)
        {
            if (_types[i] is TokenType.Control or TokenType.UserDefined or TokenType.Unknown && tokens[i].Length > 0)
            {
                special.Add((tokens[i], i, _types[i]));
            }
        }
        // Longest first, like llama.cpp's cache_special_tokens. Ties by id for determinism.
        _special = special.OrderByDescending(s => Encoding.UTF8.GetByteCount(s.Item1)).ThenBy(s => s.Item2).ToArray();

        BosId = bos;
        EosId = eos;
        EotId = eot;
        AddBos = addBos;
        PreTokenizer = pre;

        var eog = new HashSet<int>();
        if (eos >= 0)
        {
            eog.Add(eos);
        }
        if (eot >= 0)
        {
            eog.Add(eot);
        }
        foreach (string name in new[] { "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>", "<end_of_turn>", "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>" })
        {
            if (_tokenToId.TryGetValue(name, out int id) && _types[id] is TokenType.Control or TokenType.UserDefined)
            {
                eog.Add(id);
            }
        }
        EogIds = eog;
        _pieces = new byte[tokens.Length][];
    }

    public static BpeTokenizer FromGguf(GgufFile f)
    {
        string model = f.GetStringOrDefault("tokenizer.ggml.model", "")!;
        if (model != "gpt2")
        {
            throw new NotSupportedException($"Tokenizer model '{model}' is not supported (only gpt2 byte-level BPE)");
        }
        string pre = f.GetStringOrDefault("tokenizer.ggml.pre", "default")!;
        if (pre is not ("qwen2" or "default"))
        {
            Console.Error.WriteLine($"warning: pre-tokenizer '{pre}' is not implemented; using qwen2 rules");
        }
        string[] tokens = f.GetArray<string>("tokenizer.ggml.tokens");
        int[] types = f.GetArrayOrDefault<int>("tokenizer.ggml.token_type") ?? Enumerable.Repeat(1, tokens.Length).ToArray();
        string[] merges = f.GetArrayOrDefault<string>("tokenizer.ggml.merges") ?? [];
        int bos = f.GetInt32OrDefault("tokenizer.ggml.bos_token_id", -1);
        int eos = f.GetInt32OrDefault("tokenizer.ggml.eos_token_id", -1);
        int eot = f.GetInt32OrDefault("tokenizer.ggml.eot_token_id", -1);
        bool addBos = f.GetBoolOrDefault("tokenizer.ggml.add_bos_token", false);
        return new BpeTokenizer(tokens, types, merges, bos, eos, eot, addBos, pre);
    }

    private static long Key(int l, int r) => ((long)l << 32) | (uint)r;

    public string TokenText(int id) => _tokens[id];

    public TokenType TypeOf(int id) => _types[id];

    public int? Find(string tokenText) => _tokenToId.TryGetValue(tokenText, out int id) ? id : null;

    public bool IsEog(int id) => EogIds.Contains(id);

    /// <summary>Tokenizes <paramref name="text"/>. With <paramref name="parseSpecial"/>, control tokens written in the text
    /// (e.g. &lt;|im_start|&gt;) become their ids; user-defined tokens are always matched (llama.cpp semantics).</summary>
    public List<int> Encode(string text, bool parseSpecial = true, bool addBos = false)
    {
        var ids = new List<int>();
        if (addBos && BosId >= 0)
        {
            ids.Add(BosId);
        }
        foreach ((string? raw, int id) in Partition(text, parseSpecial))
        {
            if (raw == null)
            {
                ids.Add(id);
                continue;
            }
            foreach (string word in Qwen2PreTokenizer.Split(raw))
            {
                ids.AddRange(EncodeWord(word));
            }
        }
        return ids;
    }

    /// <summary>Splits text on special-token occurrences, processing tokens longest first (tokenizer_st_partition).</summary>
    private List<(string? Raw, int Id)> Partition(string text, bool parseSpecial)
    {
        var frags = new List<(string? Raw, int Id)> { (text, -1) };
        if (text.Length == 0)
        {
            return [];
        }
        foreach ((string sp, int spId, TokenType type) in _special)
        {
            if (!parseSpecial && type is TokenType.Control or TokenType.Unknown)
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
        if (_cache.TryGetValue(word, out int[]? cached))
        {
            return cached;
        }
        string encoded = ByteLevel.Encode(Encoding.UTF8.GetBytes(word));
        // Symbols: one per code point of the byte-level string (all BMP, all single-char tokens).
        var syms = new List<int>(encoded.Length);
        foreach (char c in encoded)
        {
            if (_tokenToId.TryGetValue(c.ToString(), out int id))
            {
                syms.Add(id);
            }
            else
            {
                syms.Add(-1); // unmergeable; dropped below like llama.cpp's missing byte fallback
            }
        }
        // Repeatedly merge the lowest-ranked adjacent pair (leftmost on ties).
        while (syms.Count > 1)
        {
            int bestRank = int.MaxValue, bestAt = -1, bestResult = -1;
            for (int i = 0; i + 1 < syms.Count; i++)
            {
                if (syms[i] >= 0 && syms[i + 1] >= 0 && _merges.TryGetValue(Key(syms[i], syms[i + 1]), out var m) && m.Rank < bestRank)
                {
                    bestRank = m.Rank;
                    bestAt = i;
                    bestResult = m.Result;
                }
            }
            if (bestAt < 0)
            {
                break;
            }
            syms[bestAt] = bestResult;
            syms.RemoveAt(bestAt + 1);
        }
        int[] result = syms.Where(s => s >= 0).ToArray();
        if (word.Length < 64)
        {
            _cache.TryAdd(word, result);
        }
        return result;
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
