using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace DirectLLM.Gpu;

/// <summary>A routed expert of a MoE layer: what the VRAM expert cache holds and the hot-expert list names.</summary>
internal readonly record struct HotExpert(int Layer, int Expert);

/// <summary>The hot-expert list of one model (<c>CacheDirectory\hot-experts\&lt;identity&gt;.bin</c>): the experts the
/// VRAM expert cache held, most recently used first, so the next load uploads them while the engine is idle
/// (<see cref="GpuMoeShared.PreloadStep"/>). Little endian:
/// <code>
/// "DLHE" | u32 version | u32 layers | u32 experts | u32 count | 32 bytes identity (ASCII)
/// count x (u16 layer, u16 expert)
/// u64 checksum: the first 8 bytes of the SHA-256 of everything before it
/// </code>
/// A file of another model identity, another shape, another version, a wrong length or checksum, or an entry out of
/// range is not used (<see cref="TryRead"/>); a list is only a guess, so a bad one costs a few uploads, never a wrong
/// result.</summary>
internal static class HotExpertFile
{
    public const int Version = 1;
    public const string Folder = "hot-experts";
    private const int HeaderBytes = 4 + 4 * 4 + IdentityBytes;
    private const int IdentityBytes = 32;
    private static ReadOnlySpan<byte> Magic => "DLHE"u8;

    /// <summary>The file of the model with <paramref name="identity"/> under <paramref name="cacheDirectory"/>.</summary>
    public static string PathFor(string cacheDirectory, string identity) =>
        Path.Combine(cacheDirectory, Folder, identity + ".bin");

    /// <summary>The file's bytes for <paramref name="experts"/> of a model with <paramref name="identity"/> (32 ASCII
    /// characters), <paramref name="layers"/> layers and <paramref name="expertCount"/> experts per layer.</summary>
    public static byte[] Encode(string identity, int layers, int expertCount, IReadOnlyList<HotExpert> experts)
    {
        byte[] id = IdentityField(identity);
        if (layers is <= 0 or > ushort.MaxValue + 1 || expertCount is <= 0 or > ushort.MaxValue + 1)
        {
            throw new ArgumentOutOfRangeException(nameof(layers), $"{layers} layers of {expertCount} experts");
        }
        byte[] data = new byte[HeaderBytes + experts.Count * 4 + 8];
        Span<byte> d = data;
        Magic.CopyTo(d);
        BinaryPrimitives.WriteUInt32LittleEndian(d[4..], Version);
        BinaryPrimitives.WriteUInt32LittleEndian(d[8..], (uint)layers);
        BinaryPrimitives.WriteUInt32LittleEndian(d[12..], (uint)expertCount);
        BinaryPrimitives.WriteUInt32LittleEndian(d[16..], (uint)experts.Count);
        id.CopyTo(d[20..]);
        for (int i = 0; i < experts.Count; i++)
        {
            (int layer, int expert) = experts[i];
            if ((uint)layer >= (uint)layers || (uint)expert >= (uint)expertCount)
            {
                throw new ArgumentOutOfRangeException(nameof(experts), $"expert ({layer}, {expert}) is out of range");
            }
            BinaryPrimitives.WriteUInt16LittleEndian(d[(HeaderBytes + i * 4)..], (ushort)layer);
            BinaryPrimitives.WriteUInt16LittleEndian(d[(HeaderBytes + i * 4 + 2)..], (ushort)expert);
        }
        BinaryPrimitives.WriteUInt64LittleEndian(d[^8..], Checksum(d[..^8]));
        return data;
    }

    /// <summary>The list in <paramref name="data"/> when it is a valid file of the model with
    /// <paramref name="identity"/>, <paramref name="layers"/> layers and <paramref name="expertCount"/> experts;
    /// otherwise null, with the reason in <paramref name="problem"/>. Repeated entries are dropped.</summary>
    public static List<HotExpert>? Decode(ReadOnlySpan<byte> data, string identity, int layers, int expertCount,
        out string? problem)
    {
        problem = null;
        if (data.Length < HeaderBytes + 8 || !data[..4].SequenceEqual(Magic))
        {
            problem = "not a hot-expert list";
            return null;
        }
        if (BinaryPrimitives.ReadUInt64LittleEndian(data[^8..]) != Checksum(data[..^8]))
        {
            problem = "the checksum does not match (a truncated or damaged file)";
            return null;
        }
        uint version = BinaryPrimitives.ReadUInt32LittleEndian(data[4..]);
        if (version != Version)
        {
            problem = $"version {version}, expected {Version}";
            return null;
        }
        if (!data.Slice(20, IdentityBytes).SequenceEqual(IdentityField(identity)))
        {
            problem = "another model's list";
            return null;
        }
        uint l = BinaryPrimitives.ReadUInt32LittleEndian(data[8..]);
        uint e = BinaryPrimitives.ReadUInt32LittleEndian(data[12..]);
        if (l != layers || e != expertCount)
        {
            problem = $"a list for {l} layers of {e} experts, the model has {layers} of {expertCount}";
            return null;
        }
        uint count = BinaryPrimitives.ReadUInt32LittleEndian(data[16..]);
        if ((long)data.Length != HeaderBytes + (long)count * 4 + 8)
        {
            problem = $"{data.Length} bytes for {count} entries";
            return null;
        }
        var seen = new bool[layers * expertCount];
        var list = new List<HotExpert>((int)count);
        for (int i = 0; i < count; i++)
        {
            int layer = BinaryPrimitives.ReadUInt16LittleEndian(data[(HeaderBytes + i * 4)..]);
            int expert = BinaryPrimitives.ReadUInt16LittleEndian(data[(HeaderBytes + i * 4 + 2)..]);
            if (layer >= layers || expert >= expertCount)
            {
                problem = $"entry {i} ({layer}, {expert}) is out of range";
                return null;
            }
            if (!seen[layer * expertCount + expert])
            {
                seen[layer * expertCount + expert] = true;
                list.Add(new HotExpert(layer, expert));
            }
        }
        return list;
    }

    /// <summary>The list in the file at <paramref name="path"/> (<see cref="Decode"/>); null when there is none
    /// (<paramref name="problem"/> null) or it is not usable (the reason in <paramref name="problem"/>).</summary>
    public static List<HotExpert>? TryRead(string path, string identity, int layers, int expertCount,
        out string? problem)
    {
        problem = null;
        byte[] data;
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }
            data = File.ReadAllBytes(path);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            problem = e.Message;
            return null;
        }
        return Decode(data, identity, layers, expertCount, out problem);
    }

    /// <summary>Writes the list to <paramref name="path"/> through a temporary file in the same folder, so a reader
    /// (another process loading the model) sees the old file or the new one, never a part.</summary>
    public static void Write(string path, string identity, int layers, int expertCount, IReadOnlyList<HotExpert> experts)
    {
        byte[] data = Encode(identity, layers, expertCount, experts);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        string temp = $"{path}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            File.WriteAllBytes(temp, data);
            File.Move(temp, path, overwrite: true);
        }
        finally
        {
            if (File.Exists(temp))
            {
                File.Delete(temp);
            }
        }
    }

    /// <summary><paramref name="first"/>, then the entries of <paramref name="rest"/> it does not hold, at most
    /// <paramref name="max"/> in all: the cache's recency, then what the last list named that the cache has not
    /// seen yet (a preload cut short by requests).</summary>
    public static List<HotExpert> Merge(IReadOnlyList<HotExpert> first, IEnumerable<HotExpert> rest, int max)
    {
        var seen = new HashSet<HotExpert>();
        var merged = new List<HotExpert>();
        foreach (HotExpert h in first.Concat(rest))
        {
            if (merged.Count >= max)
            {
                break;
            }
            if (seen.Add(h))
            {
                merged.Add(h);
            }
        }
        return merged;
    }

    private static byte[] IdentityField(string identity)
    {
        byte[] id = Encoding.ASCII.GetBytes(identity);
        if (id.Length != IdentityBytes)
        {
            throw new ArgumentException($"a model identity has {IdentityBytes} characters, got '{identity}'",
                nameof(identity));
        }
        return id;
    }

    private static ulong Checksum(ReadOnlySpan<byte> data) =>
        BinaryPrimitives.ReadUInt64LittleEndian(SHA256.HashData(data));
}
