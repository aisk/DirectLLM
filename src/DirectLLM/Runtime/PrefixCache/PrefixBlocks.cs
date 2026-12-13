using System.Security.Cryptography;
using System.Text;
using DirectLLM.Gguf;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>A prefix of a token log, named by a chained hash: <see cref="Hash"/> covers tokens [0,
/// <see cref="Position"/>) and their media keys, so two logs share a block exactly when they share that prefix.
/// <see cref="Restorable"/>: every layer of the state can resume at the position (always for KV-only models).</summary>
internal readonly record struct PrefixBlock(int Position, ulong Hash, bool Restorable);

/// <summary>Prefix-granular names for token logs (the key a disk tier files entries under): a chained FNV-1a hash at
/// every <see cref="BlockTokens"/> tokens and at the extra positions given (a state's restore points, its prompt end
/// and its length). A prompt's blocks against an entry's blocks give the longest shared prefix without the token
/// logs; the RAM tier still compares the logs, which it holds anyway.</summary>
internal static class PrefixBlocks
{
    /// <summary>Tokens between fixed block boundaries.</summary>
    public const int BlockTokens = 256;

    private const ulong Offset = 14695981039346656037UL, Prime = 1099511628211UL;

    /// <summary>The blocks of <paramref name="tokens"/>: one per fixed boundary and per position in
    /// <paramref name="extra"/> (in range, above 0), ascending. <paramref name="mediaKey"/> gives a position's media key
    /// (0 for text); <paramref name="restorable"/> whether a position can be resumed at (null: all).</summary>
    public static PrefixBlock[] Of(ReadOnlySpan<int> tokens, Func<int, ulong>? mediaKey = null,
        IEnumerable<int>? extra = null, Func<int, bool>? restorable = null)
    {
        var marks = new SortedSet<int>();
        for (int p = BlockTokens; p <= tokens.Length; p += BlockTokens)
        {
            marks.Add(p);
        }
        foreach (int p in extra ?? [])
        {
            if (p > 0 && p <= tokens.Length)
            {
                marks.Add(p);
            }
        }
        var blocks = new PrefixBlock[marks.Count];
        ulong h = Offset;
        int at = 0, n = 0;
        foreach (int mark in marks)
        {
            for (; at < mark; at++)
            {
                h = Mix(h, (uint)tokens[at]);
                if (mediaKey?.Invoke(at) is { } key and not 0)
                {
                    h = Mix(Mix(h, (uint)key), (uint)(key >> 32));
                }
            }
            blocks[n++] = new PrefixBlock(mark, h, restorable?.Invoke(mark) ?? true);
        }
        return blocks;
    }

    /// <summary>The longest position at which <paramref name="a"/> and <paramref name="b"/> have a block with the same
    /// hash (0: none), restorable in <paramref name="a"/> when <paramref name="restorableOnly"/>.</summary>
    public static int LongestShared(IReadOnlyList<PrefixBlock> a, IReadOnlyList<PrefixBlock> b, bool restorableOnly = false)
    {
        var hashes = new Dictionary<int, ulong>(b.Count);
        foreach (PrefixBlock x in b)
        {
            hashes[x.Position] = x.Hash;
        }
        int best = 0;
        foreach (PrefixBlock x in a)
        {
            if ((!restorableOnly || x.Restorable) && hashes.TryGetValue(x.Position, out ulong h) && h == x.Hash)
            {
                best = Math.Max(best, x.Position);
            }
        }
        return best;
    }

    private static ulong Mix(ulong h, uint v)
    {
        for (int i = 0; i < 4; i++)
        {
            h = (h ^ (byte)(v >> (8 * i))) * Prime;
        }
        return h;
    }
}

/// <summary>What a parked state can only be restored into: the same model weights (a hash of the GGUF headers: every
/// metadata value and every tensor's name, type, shape and offset, so a requantized or edited file differs), the same
/// LoRA set, context and RoPE parameters, and the same state layout. The RAM tier never crosses engines, so it only
/// stamps entries; a disk tier writes it beside each entry and loads only entries whose <see cref="Key"/> matches.</summary>
internal sealed record SnapshotIdentity(string ModelHash, string Quant, string LoraSet, int ContextSize, string Rope,
    int LayoutVersion)
{
    /// <summary>The version of <see cref="Model.KvCacheState"/>'s layout; raise it when the layout changes.</summary>
    public const int CurrentLayout = 1;

    /// <summary>One hash of every field.</summary>
    public string Key => Hash($"{ModelHash}|{Quant}|{LoraSet}|{ContextSize}|{Rope}|{LayoutVersion}");

    public static SnapshotIdentity Of(GgufFile file, IReadOnlyList<Adapters.LoraSpec> adapters, int contextSize)
    {
        var header = new StringBuilder();
        header.Append(file.FileLength).Append('|').Append(file.Version).Append('|');
        foreach (string key in file.MetadataKeys)
        {
            GgufValue v = file.Metadata[key];
            header.Append(key).Append('=').Append(v.IsArray ? $"[{v.ElementType}]" : Convert.ToString(v.Value, System.Globalization.CultureInfo.InvariantCulture)).Append(';');
        }
        foreach (GgufTensor t in file.Tensors)
        {
            header.Append(t.Name).Append(':').Append(t.Type).Append(':').Append(string.Join('x', t.Dims)).Append('@').Append(t.FileOffset).Append(';');
        }
        string quant = string.Join(',', file.Tensors.GroupBy(t => t.Type).OrderByDescending(g => g.Sum(t => t.ByteSize)).Select(g => g.Key));
        string lora = string.Join(';', adapters.Select(a =>
            $"{System.IO.Path.GetFileName(a.Path)}:{(System.IO.File.Exists(a.Path) ? new System.IO.FileInfo(a.Path).Length : 0)}:" +
            a.Scale.ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
        string rope = string.Join(';', file.MetadataKeys.Where(k => k.Contains(".rope.", StringComparison.Ordinal))
            .Select(k => $"{k}={(file.Metadata[k].IsArray ? "[..]" : Convert.ToString(file.Metadata[k].Value, System.Globalization.CultureInfo.InvariantCulture))}"));
        return new SnapshotIdentity(Hash(header.ToString()), quant, lora, contextSize, rope, CurrentLayout);
    }

    private static string Hash(string s) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(s)))[..32];
}
