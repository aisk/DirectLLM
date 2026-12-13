using System.Buffers.Binary;
using System.Security.Cryptography;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>The chained hash every tier names prefixes by (docs/design-prefix-cache-tiers.md 4.1): the hash at position
/// <c>p</c> names the tokens and media keys of [0, p). <c>h(0) = H(salt)</c>; <c>h(p) = H(h(b), tokens [b, p), their
/// media keys)</c> with <c>b</c> the block boundary before <c>p</c> (the largest multiple of <see cref="BlockTokens"/>
/// below it), so two logs have the same hash at <c>p</c> exactly when they share that prefix, and a position that is
/// not a boundary chains from the boundary before it. <c>H</c> is SHA-256 truncated to 128 bits over the parent hash
/// and, per position, its token id (int32, little-endian) and, for a media position, a -1 marker and its 64-bit key.
/// The salt is the cache folder's (so names cannot be computed without the folder) or, without a disk tier, random per
/// process. This is the one hash function of the prefix cache (R1).</summary>
internal sealed class PrefixChain
{
    /// <summary>Tokens between block boundaries: the unit of the hash, of a disk extent and of the RAM tier's names.</summary>
    public const int BlockTokens = 256;

    private readonly byte[] _salt;

    public PrefixChain(ReadOnlySpan<byte> salt)
    {
        _salt = salt.ToArray();
        Root = Finish(SHA256.HashData(_salt));
    }

    /// <summary>A chain with a random salt, for a process without a disk tier.</summary>
    public static PrefixChain Process { get; } = new(RandomNumberGenerator.GetBytes(16));

    /// <summary>The salt this chain hashes with.</summary>
    public ReadOnlySpan<byte> Salt => _salt;

    /// <summary>The hash of the empty prefix.</summary>
    public UInt128 Root { get; }

    /// <summary>The boundary a position chains from: the largest multiple of <see cref="BlockTokens"/> below
    /// <paramref name="position"/> (0 for positions up to one block).</summary>
    public static int ParentOf(int position) => position <= 0 ? 0 : (position - 1) / BlockTokens * BlockTokens;

    /// <summary>The hash after <paramref name="parent"/> of the positions [<paramref name="start"/>,
    /// <paramref name="end"/>) of <paramref name="tokens"/> (<paramref name="mediaKey"/>: a position's key, 0 for text;
    /// null: all text).</summary>
    public static UInt128 Next(UInt128 parent, ReadOnlySpan<int> tokens, int start, int end, Func<int, ulong>? mediaKey)
    {
        using var h = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> buffer = stackalloc byte[16];
        BinaryPrimitives.WriteUInt128LittleEndian(buffer, parent);
        h.AppendData(buffer);
        if (mediaKey is null)
        {
            // Text only: the ids in one append (little-endian on every supported machine).
            h.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(tokens[start..end]));
        }
        else
        {
            Span<byte> one = stackalloc byte[12];
            for (int i = start; i < end; i++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(one, tokens[i]);
                h.AppendData(one[..4]);
                ulong key = mediaKey(i);
                if (key != 0)
                {
                    BinaryPrimitives.WriteInt32LittleEndian(one, -1);
                    BinaryPrimitives.WriteUInt64LittleEndian(one[4..], key);
                    h.AppendData(one);
                }
            }
        }
        Span<byte> digest = stackalloc byte[32];
        h.GetHashAndReset(digest);
        return Finish(digest);
    }

    /// <summary>The hashes at <paramref name="positions"/> (ascending, each in (0, tokens.Length]) of a log.</summary>
    public UInt128[] At(ReadOnlySpan<int> tokens, Func<int, ulong>? mediaKey, ReadOnlySpan<int> positions)
    {
        var result = new UInt128[positions.Length];
        UInt128 boundary = Root;
        int at = 0; // the boundary whose hash is in `boundary`
        for (int i = 0; i < positions.Length; i++)
        {
            int p = positions[i];
            if (p <= 0 || p > tokens.Length || (i > 0 && p < positions[i - 1]))
            {
                throw new ArgumentOutOfRangeException(nameof(positions), $"position {p} (log of {tokens.Length})");
            }
            int parent = ParentOf(p);
            while (at < parent)
            {
                boundary = Next(boundary, tokens, at, at + BlockTokens, mediaKey);
                at += BlockTokens;
            }
            result[i] = Next(boundary, tokens, parent, p, mediaKey);
        }
        return result;
    }

    /// <summary>The hash at every block boundary of a log: element <c>i</c> is the hash at <c>(i + 1) x 256</c>.</summary>
    public UInt128[] Boundaries(ReadOnlySpan<int> tokens, Func<int, ulong>? mediaKey)
    {
        var result = new UInt128[tokens.Length / BlockTokens];
        UInt128 h = Root;
        for (int i = 0; i < result.Length; i++)
        {
            h = Next(h, tokens, i * BlockTokens, (i + 1) * BlockTokens, mediaKey);
            result[i] = h;
        }
        return result;
    }

    /// <summary>The hash at <paramref name="position"/> given the boundary hashes of the log
    /// (<see cref="Boundaries"/>): one more step for a position that is not a boundary.</summary>
    public UInt128 At(UInt128[] boundaries, ReadOnlySpan<int> tokens, Func<int, ulong>? mediaKey, int position)
    {
        if (position == 0)
        {
            return Root;
        }
        if (position % BlockTokens == 0)
        {
            return boundaries[position / BlockTokens - 1];
        }
        int parent = ParentOf(position);
        return Next(parent == 0 ? Root : boundaries[parent / BlockTokens - 1], tokens, parent, position, mediaKey);
    }

    private static UInt128 Finish(ReadOnlySpan<byte> digest) => BinaryPrimitives.ReadUInt128LittleEndian(digest[..16]);

    /// <summary>A hash as 32 hex digits (file names).</summary>
    public static string Hex(UInt128 hash) => hash.ToString("x32", System.Globalization.CultureInfo.InvariantCulture);
}
