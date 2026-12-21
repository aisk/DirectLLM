using System.Text;
using DirectLLM.Gguf;

namespace DirectLLM.TestSupport;

/// <summary>Metadata and tensors of a GGUF file to write (the synthetic models, the server tests' tiny model).</summary>
internal sealed partial class GgufBuilder
{
    private readonly List<(string Key, GgufValue Value)> _metadata = [];
    private readonly List<(string Name, long[] Dims, GgmlType Type, byte[] Data)> _tensors = [];

    public GgufBuilder(string arch, string name)
    {
        Add("general.architecture", arch);
        Add("general.name", name);
    }

    /// <summary>A copy of <paramref name="f"/>'s metadata and tensors; <paramref name="replace"/> gives a tensor's new
    /// type and data, or null to copy it.</summary>
    public static GgufBuilder Copy(GgufFile f, Func<GgufTensor, (GgmlType Type, byte[] Data)?>? replace = null)
    {
        var b = new GgufBuilder();
        foreach (string key in f.MetadataKeys)
        {
            b._metadata.Add((key, f.Metadata[key]));
        }
        foreach (GgufTensor t in f.Tensors)
        {
            (GgmlType type, byte[] data) = replace?.Invoke(t) ?? (t.Type, f.TensorSpan(t).ToArray());
            b._tensors.Add((t.Name, t.Dims, type, data));
        }
        return b;
    }

    /// <summary>A tensor of <paramref name="type"/> with the given bytes.</summary>
    public void Raw(string name, long[] dims, GgmlType type, byte[] data) => _tensors.Add((name, dims, type, data));

    public int VocabSize { get; set; }

    public void Add(string key, string value) => _metadata.Add((key, new GgufValue(GgufValueType.String, value)));
    public void Add(string key, int value) => _metadata.Add((key, new GgufValue(GgufValueType.Int32, value)));
    public void Add(string key, float value) => _metadata.Add((key, new GgufValue(GgufValueType.Float32, value)));
    public void Add(string key, bool value) => _metadata.Add((key, new GgufValue(GgufValueType.Bool, value)));

    public void Add(string key, int[] value) =>
        _metadata.Add((key, new GgufValue(GgufValueType.Array, value, GgufValueType.Int32)));

    public void Add(string key, string[] value) =>
        _metadata.Add((key, new GgufValue(GgufValueType.Array, value, GgufValueType.String)));

    /// <summary>An F32 tensor whose element i is <paramref name="value"/>(i).</summary>
    public void F32(string name, long[] dims, Func<int, float> value)
    {
        int n = checked((int)dims.Aggregate(1L, (a, d) => a * d));
        var data = new byte[n * 4];
        for (int i = 0; i < n; i++)
        {
            BitConverter.TryWriteBytes(data.AsSpan(i * 4), value(i));
        }
        _tensors.Add((name, dims, GgmlType.F32, data));
    }

    /// <summary>An RMSNorm weight near <paramref name="scale"/>.</summary>
    public void Norm(string name, int n, Random rng, float scale = 1f) =>
        F32(name, [n], _ => scale * (1f + (float)(rng.NextDouble() - 0.5) * 0.2f));

    /// <summary>The metadata and tensors of <paramref name="f"/> (its bytes as they are), to rewrite some.</summary>
    public static GgufBuilder From(GgufFile f)
    {
        var b = new GgufBuilder();
        b._metadata.AddRange(f.MetadataKeys.Select(k => (k, f.Metadata[k])));
        foreach (GgufTensor t in f.Tensors)
        {
            b._tensors.Add((t.Name, t.Dims.ToArray(), t.Type, f.TensorSpan(t).ToArray()));
        }
        return b;
    }

    private GgufBuilder()
    {
    }

    /// <summary>This file without the metadata keys and tensors the predicates select.</summary>
    public GgufBuilder Without(Func<string, bool> key, Func<string, bool> tensor)
    {
        var b = new GgufBuilder { VocabSize = VocabSize };
        b._metadata.AddRange(_metadata.Where(m => !key(m.Key)));
        b._tensors.AddRange(_tensors.Where(t => !tensor(t.Name)));
        return b;
    }

    public void Write(string path)
    {
        using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 1 << 20);
        Write(stream);
    }

    /// <summary>The file's bytes.</summary>
    public byte[] ToArray()
    {
        using var stream = new MemoryStream();
        Write(stream);
        return stream.ToArray();
    }

    private void Write(Stream stream)
    {
        const int alignment = 32;
        using var w = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        w.Write(0x46554747u);
        w.Write(3u);
        w.Write((long)_tensors.Count);
        w.Write((long)_metadata.Count);
        foreach ((string key, GgufValue value) in _metadata)
        {
            GgufSplitter.WriteString(w, key);
            w.Write((int)value.Type);
            GgufSplitter.WriteValue(w, value);
        }
        long offset = 0;
        foreach ((string name, long[] dims, GgmlType type, byte[] data) in _tensors)
        {
            GgufSplitter.WriteString(w, name);
            w.Write((uint)dims.Length);
            foreach (long d in dims)
            {
                w.Write(d);
            }
            w.Write((int)type);
            w.Write((ulong)offset);
            offset = Align(offset + data.Length, alignment);
        }
        w.Flush();
        Pad(stream, alignment);
        foreach ((_, _, _, byte[] data) in _tensors)
        {
            stream.Write(data);
            Pad(stream, alignment);
        }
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
}
