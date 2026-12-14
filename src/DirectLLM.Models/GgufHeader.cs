using System.IO.Compression;
using System.Text;
using DirectLLM.Gguf;

namespace DirectLLM.Models;

/// <summary>GGUF headers for planning without the file: fetched from the start of a remote file, and stored in the
/// catalog in a reduced form.
///
/// The catalog stores each shard's header rather than a serialized <see cref="Runtime.ModelInventory"/>: the
/// inventory holds the weight manifest, kernel counts and arena request lists that this build's code derives from the
/// tensor table, so a stored inventory would be a second copy of that logic, stale whenever it changes. A header is
/// the input of that logic; <see cref="GgufFile.FromHeaders"/> turns it back into a model the planner reads, and the
/// inventory then is exactly what <see cref="Runtime.ModelInventory.FromGguf"/> computes for the real file (a test
/// checks it). The reduction empties the strings of string arrays (the tokenizer's vocabulary and merges: their
/// lengths stay, the vocabulary size is read from them) and long strings (the chat template); every number, the
/// tensor table and the shard keys are kept. Gzip shrinks the result to a few KiB per file.</summary>
internal static class GgufHeader
{
    /// <summary>Strings longer than this are emptied in the reduced header.</summary>
    public const int MaxStringLength = 256;

    /// <summary>The reduced header of <paramref name="file"/>'s shard <paramref name="shard"/> (a header-only or
    /// opened model), gzip-compressed.</summary>
    public static byte[] Reduce(GgufFile file, int shard, IReadOnlyList<(string Key, GgufValue Value)> metadata)
    {
        var tensors = file.Tensors.Where(t => t.Shard == shard).ToList();
        long dataOffset = file.Shards[shard].DataOffset;
        using var raw = new MemoryStream();
        using (var w = new BinaryWriter(raw, Encoding.UTF8, leaveOpen: true))
        {
            w.Write(0x46554747u);
            w.Write(3u);
            w.Write((long)tensors.Count);
            w.Write((long)metadata.Count);
            foreach ((string key, GgufValue value) in metadata)
            {
                WriteString(w, key);
                w.Write((int)value.Type);
                WriteValue(w, Reduce(value));
            }
            foreach (GgufTensor t in tensors)
            {
                WriteString(w, t.Name);
                w.Write((uint)t.Dims.Length);
                foreach (long d in t.Dims)
                {
                    w.Write(d);
                }
                w.Write((int)t.Type);
                w.Write((ulong)(t.FileOffset - dataOffset)); // relative to the data section, as in the file
            }
        }
        // The metadata is shorter than the original's, so the data section starts earlier; offsets stay relative to
        // it and stay aligned. Pad to the shard's alignment like a real header.
        int alignment = shard == 0 ? file.Alignment : AlignmentOf(metadata);
        while (raw.Length % alignment != 0)
        {
            raw.WriteByte(0);
        }
        using var packed = new MemoryStream();
        using (var gz = new GZipStream(packed, CompressionLevel.SmallestSize, leaveOpen: true))
        {
            raw.Position = 0;
            raw.CopyTo(gz);
        }
        return packed.ToArray();
    }

    /// <summary>Every shard's metadata in file order: the first shard's is the model's; the others carry the
    /// split keys only (gguf-split's layout).</summary>
    public static IReadOnlyList<(string Key, GgufValue Value)> ShardMetadata(GgufFile file, int shard)
    {
        if (shard == 0)
        {
            return file.MetadataKeys.Select(k => (k, file.Metadata[k])).ToArray();
        }
        return
        [
            (GgufFile.SplitNoKey, new GgufValue(GgufValueType.UInt16, (ushort)shard)),
            (GgufFile.SplitCountKey, new GgufValue(GgufValueType.UInt16, (ushort)file.Shards.Count)),
            (GgufFile.SplitTensorsKey, new GgufValue(GgufValueType.Int32, file.Tensors.Count)),
        ];
    }

    /// <summary>The gzip-compressed reduced headers of every shard of <paramref name="file"/>.</summary>
    public static IReadOnlyList<byte[]> ReduceAll(GgufFile file) =>
        Enumerable.Range(0, file.Shards.Count).Select(s => Reduce(file, s, ShardMetadata(file, s))).ToArray();

    /// <summary>A header-only model from compressed headers (one per shard) and the shards' file sizes.</summary>
    public static GgufFile Open(string name, IReadOnlyList<byte[]> compressed, IReadOnlyList<long> sizes)
    {
        var shards = new List<(string, byte[], long)>();
        for (int i = 0; i < compressed.Count; i++)
        {
            using var gz = new GZipStream(new MemoryStream(compressed[i]), CompressionMode.Decompress);
            using var raw = new MemoryStream();
            gz.CopyTo(raw);
            shards.Add((compressed.Count == 1 ? name : GgufFile.ShardName(name, i, compressed.Count), raw.ToArray(), sizes[i]));
        }
        return GgufFile.FromHeaders(shards);
    }

    /// <summary>Reads the header of a remote file from its first bytes, growing the range until the metadata and the
    /// tensor table are complete (at most <paramref name="maxBytes"/>).</summary>
    public static async Task<byte[]> FetchAsync(HuggingFaceClient client, string repo, string revision, HfFile file,
        CancellationToken ct = default, int initialBytes = 4 << 20, int maxBytes = 256 << 20)
    {
        var buffer = new MemoryStream();
        int want = (int)Math.Min(initialBytes, file.Size);
        while (true)
        {
            int need = want - (int)buffer.Length;
            if (need > 0)
            {
                byte[] more = await client.ReadRangeAsync(repo, revision, file.Path, buffer.Length, need, ct)
                    .ConfigureAwait(false);
                if (more.Length == 0)
                {
                    throw new InvalidDataException($"{repo}/{file.Path}: the server returned no bytes at {buffer.Length}");
                }
                buffer.Write(more);
            }
            byte[] bytes = buffer.ToArray();
            try
            {
                long length = GgufFile.HeaderLength(file.Path, bytes, file.Size);
                return bytes[..(int)Math.Min(length, bytes.Length)];
            }
            catch (InvalidDataException) when (bytes.Length < file.Size && bytes.Length < maxBytes)
            {
                want = (int)Math.Min(Math.Min((long)bytes.Length * 2, maxBytes), file.Size);
            }
        }
    }

    private static int AlignmentOf(IReadOnlyList<(string Key, GgufValue Value)> metadata) =>
        metadata.FirstOrDefault(m => m.Key == "general.alignment").Value?.Value is { } a ? Convert.ToInt32(a) : 32;

    private static GgufValue Reduce(GgufValue v) => v switch
    {
        { IsArray: true, ElementType: GgufValueType.String } => v with { Value = new string[((string[])v.Value).Length] },
        { Type: GgufValueType.String, Value: string { Length: > MaxStringLength } } => v with { Value = "" },
        _ => v,
    };

    private static void WriteString(BinaryWriter w, string? s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s ?? "");
        w.Write((ulong)b.Length);
        w.Write(b);
    }

    private static void WriteValue(BinaryWriter w, GgufValue v)
    {
        if (v.IsArray)
        {
            w.Write((int)v.ElementType);
            var a = (Array)v.Value;
            w.Write((ulong)a.Length);
            foreach (object? e in a)
            {
                WriteScalar(w, v.ElementType, e);
            }
            return;
        }
        WriteScalar(w, v.Type, v.Value);
    }

    private static void WriteScalar(BinaryWriter w, GgufValueType type, object? value)
    {
        switch (type)
        {
            case GgufValueType.UInt8: w.Write((byte)value!); break;
            case GgufValueType.Int8: w.Write((sbyte)value!); break;
            case GgufValueType.UInt16: w.Write((ushort)value!); break;
            case GgufValueType.Int16: w.Write((short)value!); break;
            case GgufValueType.UInt32: w.Write((uint)value!); break;
            case GgufValueType.Int32: w.Write((int)value!); break;
            case GgufValueType.Float32: w.Write((float)value!); break;
            case GgufValueType.UInt64: w.Write((ulong)value!); break;
            case GgufValueType.Int64: w.Write((long)value!); break;
            case GgufValueType.Float64: w.Write((double)value!); break;
            case GgufValueType.Bool: w.Write((byte)((bool)value! ? 1 : 0)); break;
            case GgufValueType.String: WriteString(w, (string?)value); break;
            default: throw new NotSupportedException($"GGUF value type {type}");
        }
    }
}
