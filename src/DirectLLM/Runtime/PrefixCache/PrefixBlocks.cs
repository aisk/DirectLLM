using System.Security.Cryptography;
using System.Text;
using DirectLLM.Gguf;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>A prefix of a token log, named by the chained hash (<see cref="PrefixChain"/>): <see cref="Hash"/> covers
/// tokens [0, <see cref="Position"/>) and their media keys, so two logs share a block exactly when they share that
/// prefix. <see cref="Restorable"/>: every layer of the state can resume at the position (always for KV-only
/// models).</summary>
internal readonly record struct PrefixBlock(int Position, UInt128 Hash, bool Restorable);

/// <summary>Prefix-granular names for token logs: the chained hash (<see cref="PrefixChain"/>) at every
/// <see cref="BlockTokens"/> tokens and at the extra positions given (a state's restore points, its prompt end and its
/// length). A prompt's blocks against an entry's blocks give the longest shared prefix without the token logs; the
/// RAM tier still compares the logs, which it holds anyway.</summary>
internal static class PrefixBlocks
{
    /// <summary>Tokens between fixed block boundaries (<see cref="PrefixChain.BlockTokens"/>).</summary>
    public const int BlockTokens = PrefixChain.BlockTokens;

    /// <summary>The blocks of <paramref name="tokens"/>: one per fixed boundary and per position in
    /// <paramref name="extra"/> (in range, above 0), ascending. <paramref name="mediaKey"/> gives a position's media key
    /// (0 for text); <paramref name="restorable"/> whether a position can be resumed at (null: all).</summary>
    public static PrefixBlock[] Of(ReadOnlySpan<int> tokens, Func<int, ulong>? mediaKey = null,
        IEnumerable<int>? extra = null, Func<int, bool>? restorable = null, PrefixChain? chain = null)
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
        int[] positions = [.. marks];
        UInt128[] hashes = (chain ?? PrefixChain.Process).At(tokens, mediaKey, positions);
        var blocks = new PrefixBlock[positions.Length];
        for (int i = 0; i < positions.Length; i++)
        {
            blocks[i] = new PrefixBlock(positions[i], hashes[i], restorable?.Invoke(positions[i]) ?? true);
        }
        return blocks;
    }

    /// <summary>The longest position at which <paramref name="a"/> and <paramref name="b"/> have a block with the same
    /// hash (0: none), restorable in <paramref name="a"/> when <paramref name="restorableOnly"/>.</summary>
    public static int LongestShared(IReadOnlyList<PrefixBlock> a, IReadOnlyList<PrefixBlock> b, bool restorableOnly = false)
    {
        var hashes = new Dictionary<int, UInt128>(b.Count);
        foreach (PrefixBlock x in b)
        {
            hashes[x.Position] = x.Hash;
        }
        int best = 0;
        foreach (PrefixBlock x in a)
        {
            if ((!restorableOnly || x.Restorable) && hashes.TryGetValue(x.Position, out UInt128 h) && h == x.Hash)
            {
                best = Math.Max(best, x.Position);
            }
        }
        return best;
    }
}

/// <summary>What a saved state can only be restored into (docs/design-prefix-cache-tiers.md 6.5, R4): the same model
/// file (a hash of the GGUF headers: every metadata value and every tensor's name, type, shape and offset, with the file
/// length; and a fingerprint of its content, so a fine-tune requantized with the same layout differs), the same vision
/// encoder, the same LoRA adapters (content and scale, in order), the same state layout, the same KV row format and the
/// same numerics epoch. Not the context size: a prefix of p tokens fits any context of at least p. The RAM tier never crosses engines and
/// only stamps entries; the disk tier files states under <see cref="Key"/> and never opens another key's folder.</summary>
internal sealed record SnapshotIdentity(string ModelHash, string ModelContent, string Vision, string LoraSet,
    string Quant, string Rope, int LayoutVersion, int NumericsEpoch, string KvFormat = SnapshotIdentity.CurrentKvFormat)
{
    /// <summary>The format of the attention layers' K and V rows: fp16 today. A quantized KV cache (int8 rows with
    /// per-head scales, docs/design-agent-context.md) gets its own value, so its states file beside the fp16 ones
    /// under another key instead of needing a layout bump that would empty the disk cache.</summary>
    public const string CurrentKvFormat = "f16";

    /// <summary>The version of <see cref="Model.KvCacheState"/>'s layout (and of the disk's row formats); raise it when
    /// the layout changes.</summary>
    public const int CurrentLayout = 2;

    /// <summary>Raised when an engine change makes saved states wrong (not merely rounded differently): a kernel fix
    /// that changes what a layer writes into its cache.</summary>
    public const int CurrentNumerics = 1;

    /// <summary>One hash of every field: 32 hex digits, the disk tier's folder name.</summary>
    public string Key => Hash($"{ModelHash}|{ModelContent}|{Vision}|{LoraSet}|{Quant}|{Rope}|{LayoutVersion}|{NumericsEpoch}|{KvFormat}");

    /// <summary>The identity of <paramref name="file"/> with <paramref name="adapters"/> and the vision encoder at
    /// <paramref name="mmproj"/> (null: none). <paramref name="content"/>: compute the content fingerprints (64 sampled
    /// pages per file, <see cref="ContentFingerprint"/>); without it they are file names only (the RAM tier, which
    /// only stamps).</summary>
    public static SnapshotIdentity Of(GgufFile file, IReadOnlyList<Adapters.LoraSpec> adapters, string? mmproj = null,
        bool content = false)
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
            $"{(content ? ContentFingerprint.Of(a.Path) : System.IO.Path.GetFileName(a.Path))}:" +
            a.Scale.ToString("R", System.Globalization.CultureInfo.InvariantCulture)));
        string rope = string.Join(';', file.MetadataKeys.Where(k => k.Contains(".rope.", StringComparison.Ordinal))
            .Select(k => $"{k}={(file.Metadata[k].IsArray ? "[..]" : Convert.ToString(file.Metadata[k].Value, System.Globalization.CultureInfo.InvariantCulture))}"));
        string modelContent = content ? string.Join(',', file.Shards.Select(s => ContentFingerprint.Of(s.Path, s.DataOffset))) : "";
        string vision = mmproj is null ? "" : content ? ContentFingerprint.Of(mmproj) : System.IO.Path.GetFileName(mmproj);
        return new SnapshotIdentity(Hash(header.ToString()), modelContent, vision, lora, quant, rope, CurrentLayout,
            CurrentNumerics);
    }

    private static string Hash(string s) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(s)))[..32].ToLowerInvariant();
}

/// <summary>A fingerprint of a file's content without reading it whole (docs/design-prefix-cache-tiers.md 6.5):
/// SHA-256 over the file length and 64 pages of 4 KiB at offsets spread evenly over [<c>start</c>, length), which for a
/// GGUF is its tensor data. Two files that differ in any sampled page, or in length, differ; a requantization or a
/// fine-tune changes nearly every page.</summary>
internal static class ContentFingerprint
{
    public const int Pages = 64, PageBytes = 4096;

    /// <summary>32 hex digits; "missing" when the file cannot be read (the identity then never matches one that could).</summary>
    public static string Of(string path, long start = 0)
    {
        try
        {
            using var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete, 1,
                FileOptions.RandomAccess);
            long length = f.Length;
            using var h = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            h.AppendData(BitConverter.GetBytes(length));
            byte[] page = new byte[PageBytes];
            long span = Math.Max(0, length - start - PageBytes);
            for (int i = 0; i < Pages; i++)
            {
                long offset = start + span * i / (Pages - 1);
                f.Position = offset;
                int n = f.ReadAtLeast(page, (int)Math.Clamp(length - offset, 0, PageBytes), throwOnEndOfStream: false);
                h.AppendData(page, 0, n);
            }
            return Convert.ToHexString(h.GetHashAndReset())[..32].ToLowerInvariant();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return "missing";
        }
    }
}
