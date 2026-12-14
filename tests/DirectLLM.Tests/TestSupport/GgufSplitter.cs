using System.Text;
using DirectLLM.Gguf;

namespace DirectLLM.TestSupport;

/// <summary>Splits a GGUF file the way llama.cpp's gguf-split does (<c>--split-max-tensors</c>): every metadata key in
/// the first shard, <c>split.no</c> (from 0), <c>split.count</c> and <c>split.tensors.count</c> in every shard, the
/// tensors in file order, named <c>prefix-0000N-of-0000M.gguf</c>. Later shards keep the default alignment (32), as
/// gguf-split's do.</summary>
internal static unsafe class GgufSplitter
{
    /// <summary>Splits <paramref name="source"/> into <paramref name="shards"/> files of about the same tensor count
    /// in <paramref name="directory"/>; returns their paths in order.</summary>
    public static string[] Split(string source, string directory, int shards, string? prefix = null)
    {
        using GgufFile f = GgufFile.Open(source);
        prefix ??= Path.GetFileNameWithoutExtension(source);
        Directory.CreateDirectory(directory);
        int n = f.Tensors.Count;
        var paths = new string[shards];
        for (int s = 0; s < shards; s++)
        {
            int from = (int)((long)n * s / shards), to = (int)((long)n * (s + 1) / shards);
            var metadata = new List<(string Key, GgufValue Value)>();
            if (s == 0)
            {
                metadata.AddRange(f.MetadataKeys.Select(k => (k, f.Metadata[k])));
            }
            metadata.Add((GgufFile.SplitNoKey, new GgufValue(GgufValueType.UInt16, (ushort)s)));
            metadata.Add((GgufFile.SplitCountKey, new GgufValue(GgufValueType.UInt16, (ushort)shards)));
            metadata.Add((GgufFile.SplitTensorsKey, new GgufValue(GgufValueType.Int32, n)));
            int alignment = s == 0 ? f.Alignment : 32;
            paths[s] = Path.Combine(directory, GgufFile.ShardName(prefix, s, shards));
            Write(paths[s], metadata, f.Tensors.Skip(from).Take(to - from).ToList(), alignment, f);
        }
        return paths;
    }

    /// <summary>Writes a GGUF v3 file with <paramref name="metadata"/> and the data of <paramref name="tensors"/>
    /// read from <paramref name="source"/>.</summary>
    public static void Write(string path, IReadOnlyList<(string Key, GgufValue Value)> metadata,
        IReadOnlyList<GgufTensor> tensors, int alignment, GgufFile source)
    {
        using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        using var w = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        w.Write(0x46554747u);
        w.Write(3u);
        w.Write((long)tensors.Count);
        w.Write((long)metadata.Count);
        foreach ((string key, GgufValue value) in metadata)
        {
            WriteString(w, key);
            w.Write((int)value.Type);
            WriteValue(w, value);
        }
        long offset = 0;
        var offsets = new long[tensors.Count];
        for (int i = 0; i < tensors.Count; i++)
        {
            GgufTensor t = tensors[i];
            WriteString(w, t.Name);
            w.Write((uint)t.Dims.Length);
            foreach (long d in t.Dims)
            {
                w.Write(d);
            }
            w.Write((int)t.Type);
            offsets[i] = offset;
            w.Write((ulong)offset);
            offset = Align(offset + t.ByteSize, alignment);
        }
        w.Flush();
        Pad(stream, alignment);
        long dataStart = stream.Position;
        for (int i = 0; i < tensors.Count; i++)
        {
            stream.Position = dataStart + offsets[i];
            byte* p = source.TensorData(tensors[i]);
            for (long done = 0; done < tensors[i].ByteSize; done += int.MaxValue / 2)
            {
                int count = (int)Math.Min(int.MaxValue / 2, tensors[i].ByteSize - done);
                stream.Write(new ReadOnlySpan<byte>(p + done, count));
            }
        }
        Pad(stream, alignment);
    }

    private static long Align(long v, int a) => (v + a - 1) / a * a;

    private static void Pad(Stream s, int alignment)
    {
        long target = Align(s.Position, alignment);
        while (s.Position < target)
        {
            s.WriteByte(0);
        }
    }

    internal static void WriteString(BinaryWriter w, string s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s);
        w.Write((ulong)b.Length);
        w.Write(b);
    }

    internal static void WriteValue(BinaryWriter w, GgufValue v)
    {
        if (v.IsArray)
        {
            w.Write((int)v.ElementType);
            var a = (Array)v.Value;
            w.Write((ulong)a.Length);
            foreach (object e in a)
            {
                WriteScalar(w, v.ElementType, e);
            }
            return;
        }
        WriteScalar(w, v.Type, v.Value);
    }

    private static void WriteScalar(BinaryWriter w, GgufValueType type, object value)
    {
        switch (type)
        {
            case GgufValueType.UInt8: w.Write((byte)value); break;
            case GgufValueType.Int8: w.Write((sbyte)value); break;
            case GgufValueType.UInt16: w.Write((ushort)value); break;
            case GgufValueType.Int16: w.Write((short)value); break;
            case GgufValueType.UInt32: w.Write((uint)value); break;
            case GgufValueType.Int32: w.Write((int)value); break;
            case GgufValueType.Float32: w.Write((float)value); break;
            case GgufValueType.UInt64: w.Write((ulong)value); break;
            case GgufValueType.Int64: w.Write((long)value); break;
            case GgufValueType.Float64: w.Write((double)value); break;
            case GgufValueType.Bool: w.Write((byte)((bool)value ? 1 : 0)); break;
            case GgufValueType.String: WriteString(w, (string)value); break;
            default: throw new NotSupportedException($"value type {type}");
        }
    }
}
