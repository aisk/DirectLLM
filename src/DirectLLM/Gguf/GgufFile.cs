using System.IO.MemoryMappedFiles;
using System.Text;
using System.Text.RegularExpressions;

namespace DirectLLM.Gguf;

internal enum GgufValueType
{
    UInt8 = 0,
    Int8 = 1,
    UInt16 = 2,
    Int16 = 3,
    UInt32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    UInt64 = 10,
    Int64 = 11,
    Float64 = 12,
}

/// <summary>One metadata value. Scalars are boxed as their .NET type; arrays are typed .NET arrays
/// (string[], int[], float[], ...).</summary>
internal sealed record GgufValue(GgufValueType Type, object Value, GgufValueType ElementType = GgufValueType.UInt8)
{
    public bool IsArray => Type == GgufValueType.Array;
}

/// <summary>One tensor of the model. <see cref="Dims"/> is ggml order: Dims[0] is the contiguous dimension.</summary>
internal sealed class GgufTensor
{
    public required string Name { get; init; }
    public required GgmlType Type { get; init; }
    public required long[] Dims { get; init; }

    /// <summary>Absolute byte offset in the file of its shard (<see cref="Shard"/>).</summary>
    public required long FileOffset { get; init; }

    public required long ByteSize { get; init; }

    /// <summary>Index in <see cref="GgufFile.Shards"/> of the file holding the tensor's data (0 for an unsplit
    /// model).</summary>
    public int Shard { get; init; }

    public long ElementCount
    {
        get
        {
            long n = 1;
            foreach (long d in Dims)
            {
                n *= d;
            }
            return n;
        }
    }

    public long Ne(int i) => i < Dims.Length ? Dims[i] : 1;

    /// <summary>Bytes of one row (Dims[0] elements).</summary>
    public long RowBytes => GgmlTypeInfo.RowSize(Type, Dims[0]);

    public override string ToString() => $"{Name} {Type} [{string.Join(", ", Dims)}]";
}

/// <summary>One file of a model: the whole model, or one shard of a model split with llama.cpp's gguf-split
/// (<c>name-00001-of-00003.gguf</c>).</summary>
internal sealed record GgufShard(string Path, long Length, long DataOffset);

/// <summary>A memory-mapped GGUF model: metadata, the tensor table and zero-copy pointers to tensor data.
/// The mapping is the RAM / SSD tier: pages are read from the file on first touch.
/// Every offset and size is validated against the file length when the file is opened.
///
/// A model split with gguf-split (<c>split.count</c> &gt; 1) opens as one model from any of its shards: the
/// metadata comes from the first shard, the tensor table is the union of every shard's, and each tensor records the
/// shard holding its data (<see cref="GgufTensor.Shard"/>). A header-only instance (<see cref="FromHeaders"/>, no
/// mapping) serves the planner for files that are not on disk.</summary>
internal sealed unsafe partial class GgufFile : IDisposable
{
    /// <summary>Shard metadata keys written by llama.cpp's gguf-split (split.no counts from 0).</summary>
    public const string SplitNoKey = "split.no", SplitCountKey = "split.count", SplitTensorsKey = "split.tensors.count";

    private static readonly Regex s_shardName = new(@"^(?<prefix>.*)-(?<no>\d{5})-of-(?<count>\d{5})\.gguf$",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private readonly Mapping?[] _maps;
    private readonly Dictionary<string, GgufTensor> _tensorsByName;

    /// <summary>The first shard's path (the model's file when it is not split).</summary>
    public string Path { get; }

    /// <summary>Bytes of every shard together.</summary>
    public long FileLength { get; }

    public uint Version { get; }
    public int Alignment { get; }

    /// <summary>Start of the first shard's data section.</summary>
    public long DataOffset { get; }

    public IReadOnlyDictionary<string, GgufValue> Metadata { get; }

    /// <summary>Metadata keys in file order.</summary>
    public IReadOnlyList<string> MetadataKeys { get; }

    public IReadOnlyList<GgufTensor> Tensors { get; }

    /// <summary>The model's files in shard order (one for an unsplit model).</summary>
    public IReadOnlyList<GgufShard> Shards { get; }

    /// <summary>Whether tensor data is mapped (false: <see cref="FromHeaders"/>).</summary>
    public bool HasData { get; }

    private GgufFile(IReadOnlyList<Header> headers, Mapping?[] maps)
    {
        _maps = maps;
        Header first = headers[0];
        Path = first.Path;
        Version = first.Version;
        Alignment = first.Alignment;
        DataOffset = first.DataOffset;
        Metadata = first.Metadata;
        MetadataKeys = first.Keys;
        HasData = maps.All(m => m is not null);
        Shards = headers.Select(h => new GgufShard(h.Path, h.FileLength, h.DataOffset)).ToArray();
        FileLength = headers.Sum(h => h.FileLength);
        var tensors = new List<GgufTensor>();
        _tensorsByName = new Dictionary<string, GgufTensor>();
        for (int s = 0; s < headers.Count; s++)
        {
            foreach (GgufTensor t in headers[s].Tensors)
            {
                GgufTensor tensor = s == 0 ? t : new GgufTensor
                {
                    Name = t.Name, Type = t.Type, Dims = t.Dims, FileOffset = t.FileOffset, ByteSize = t.ByteSize,
                    Shard = s,
                };
                if (!_tensorsByName.TryAdd(tensor.Name, tensor))
                {
                    throw new InvalidDataException($"{headers[s].Path}: duplicate tensor {tensor.Name}");
                }
                tensors.Add(tensor);
            }
        }
        Tensors = tensors;
        if (headers.Count > 1 && first.Metadata.TryGetValue(SplitTensorsKey, out GgufValue? total) &&
            ToInt64(total) != tensors.Count)
        {
            throw new InvalidDataException(
                $"{Path}: the shards hold {tensors.Count} tensors, {SplitTensorsKey} says {ToInt64(total)}");
        }
    }

    private const long MinKvBytes = 8 + 4 + 1;
    private const long MinTensorInfoBytes = 8 + 4 + 8 + 4 + 8;

    /// <summary>Opens a model file. Any shard of a split model opens the whole model: the other shards are found
    /// next to it by gguf-split's naming scheme.</summary>
    public static GgufFile Open(string path)
    {
        var opened = new List<Mapping>();
        try
        {
            Mapping given = Mapping.Open(path);
            opened.Add(given);
            (int no, int count) = SplitOf(given.Header);
            if (count <= 1)
            {
                return new GgufFile([given.Header], [given]);
            }
            var shards = new Mapping?[count];
            shards[no] = given;
            for (int i = 0; i < count; i++)
            {
                if (shards[i] is not null)
                {
                    continue;
                }
                string other = ShardPath(path, i, count) ?? throw new InvalidDataException(
                    $"{path}: shard {no + 1} of {count}, but not named <name>-{no + 1:D5}-of-{count:D5}.gguf, so the " +
                    "other shards cannot be found");
                if (!File.Exists(other))
                {
                    throw new FileNotFoundException($"{path}: shard {i + 1} of {count} is missing ({other})", other);
                }
                Mapping m = Mapping.Open(other);
                opened.Add(m);
                (int otherNo, int otherCount) = SplitOf(m.Header);
                if (otherNo != i || otherCount != count)
                {
                    throw new InvalidDataException(
                        $"{other}: expected shard {i + 1} of {count}, the file says {otherNo + 1} of {otherCount}");
                }
                shards[i] = m;
            }
            return new GgufFile(shards.Select(m => m!.Header).ToArray(), shards);
        }
        catch
        {
            foreach (Mapping m in opened)
            {
                m.Dispose();
            }
            throw;
        }
    }

    /// <summary>A header-only model (no tensor data): one header per shard, in shard order, each the first bytes of
    /// its file (at least the metadata and the tensor table) with the file's full length. The planner reads it like
    /// an opened file; <see cref="TensorData"/> throws.</summary>
    public static GgufFile FromHeaders(IReadOnlyList<(string Name, byte[] Bytes, long FileLength)> shards)
    {
        if (shards.Count == 0)
        {
            throw new ArgumentException("no shards", nameof(shards));
        }
        var headers = new Header[shards.Count];
        for (int i = 0; i < shards.Count; i++)
        {
            (string name, byte[] bytes, long length) = shards[i];
            fixed (byte* p = bytes)
            {
                headers[i] = Header.Parse(name, p, bytes.Length, length);
            }
            (int no, int count) = SplitOf(headers[i]);
            if (no != i || count != shards.Count)
            {
                throw new InvalidDataException(
                    $"{name}: expected shard {i + 1} of {shards.Count}, the file says {no + 1} of {count}");
            }
        }
        return new GgufFile(headers, new Mapping?[shards.Count]);
    }

    /// <summary>The length of the header (metadata and tensor table, up to the aligned start of the data) at the
    /// start of <paramref name="bytes"/>, the first bytes of a file of <paramref name="fileLength"/> bytes. Throws
    /// <see cref="InvalidDataException"/> when the bytes end inside the header (or it is malformed).</summary>
    public static long HeaderLength(string name, byte[] bytes, long fileLength)
    {
        fixed (byte* p = bytes)
        {
            return Header.Parse(name, p, bytes.Length, fileLength).DataOffset;
        }
    }

    /// <summary>(split.no, split.count) of a header: (0, 1) for an unsplit file.</summary>
    private static (int No, int Count) SplitOf(Header h)
    {
        if (!h.Metadata.TryGetValue(SplitCountKey, out GgufValue? countValue))
        {
            return (0, 1);
        }
        long count = ToInt64(countValue);
        long no = h.Metadata.TryGetValue(SplitNoKey, out GgufValue? noValue) ? ToInt64(noValue) : 0;
        if (count < 1 || count > 99_999 || no < 0 || no >= count)
        {
            throw new InvalidDataException($"{h.Path}: invalid split metadata (split.no {no}, split.count {count})");
        }
        return ((int)no, (int)count);
    }

    /// <summary>The path of shard <paramref name="index"/> (from 0) of a model split into <paramref name="count"/>
    /// files, given the path of any of its shards; null when <paramref name="path"/> is not named like a shard of
    /// <paramref name="count"/>.</summary>
    public static string? ShardPath(string path, int index, int count)
    {
        if (ParseShardName(path) is not { } name || name.Count != count)
        {
            return null;
        }
        return System.IO.Path.Combine(System.IO.Path.GetDirectoryName(path) ?? "", ShardName(name.Prefix, index, count));
    }

    /// <summary>gguf-split's file name of shard <paramref name="index"/> (from 0) of <paramref name="count"/>.</summary>
    public static string ShardName(string prefix, int index, int count) => $"{prefix}-{index + 1:D5}-of-{count:D5}.gguf";

    /// <summary>The parts of a gguf-split shard's file name (index from 0), or null when the name is not one.</summary>
    public static (string Prefix, int Index, int Count)? ParseShardName(string path)
    {
        Match m = s_shardName.Match(System.IO.Path.GetFileName(path));
        if (!m.Success)
        {
            return null;
        }
        int no = int.Parse(m.Groups["no"].Value), count = int.Parse(m.Groups["count"].Value);
        return no >= 1 && no <= count ? (m.Groups["prefix"].Value, no - 1, count) : null;
    }

    /// <summary>The model's name from its file name: without the extension and, for a shard, without the
    /// <c>-0000N-of-0000M</c> suffix.</summary>
    public static string ModelName(string path) =>
        ParseShardName(path)?.Prefix ?? System.IO.Path.GetFileNameWithoutExtension(path);

    /// <summary>Base pointer of the first shard's mapping. Valid until <see cref="Dispose"/>.</summary>
    public byte* BasePointer => ShardBase(0);

    private byte* ShardBase(int shard)
    {
        if (!HasData)
        {
            throw new InvalidOperationException($"{Path}: only the header was read; tensor data is not available");
        }
        byte* p = _maps[shard]!.Base;
        return p != null ? p : throw new ObjectDisposedException(nameof(GgufFile));
    }

    public GgufTensor? FindTensor(string name) => _tensorsByName.GetValueOrDefault(name);

    public GgufTensor GetTensor(string name) =>
        _tensorsByName.TryGetValue(name, out GgufTensor? t) ? t : throw new KeyNotFoundException($"Tensor {name} not found");

    public byte* TensorData(GgufTensor tensor) => ShardBase(tensor.Shard) + tensor.FileOffset;

    public ReadOnlySpan<byte> TensorSpan(GgufTensor tensor)
    {
        if (tensor.ByteSize > int.MaxValue)
        {
            throw new InvalidOperationException($"Tensor {tensor.Name} is larger than 2 GiB; use the pointer");
        }
        return new ReadOnlySpan<byte>(TensorData(tensor), (int)tensor.ByteSize);
    }

    // ---- metadata accessors ----

    public bool Has(string key) => Metadata.ContainsKey(key);

    public GgufValue? Find(string key) => Metadata.GetValueOrDefault(key);

    public string GetString(string key) =>
        Get(key).Value as string ?? throw new InvalidDataException($"Metadata {key} is not a string");

    public string? GetStringOrDefault(string key, string? fallback = null) =>
        Metadata.TryGetValue(key, out GgufValue? v) && v.Value is string s ? s : fallback;

    public long GetInt64(string key) => ToInt64(Get(key));

    public int GetInt32(string key) => ToInt32(key, Get(key));

    public int GetInt32OrDefault(string key, int fallback) =>
        Metadata.TryGetValue(key, out GgufValue? v) ? ToInt32(key, v) : fallback;

    private static int ToInt32(string key, GgufValue v)
    {
        long x = ToInt64(v);
        return x is >= int.MinValue and <= int.MaxValue ? (int)x : throw new InvalidDataException($"Metadata {key} = {x} is out of range");
    }

    public float GetFloat(string key) => ToFloat(Get(key));

    public float GetFloatOrDefault(string key, float fallback) =>
        Metadata.TryGetValue(key, out GgufValue? v) ? ToFloat(v) : fallback;

    public bool GetBoolOrDefault(string key, bool fallback) =>
        Metadata.TryGetValue(key, out GgufValue? v) && v.Value is bool b ? b : fallback;

    public T[] GetArray<T>(string key)
    {
        GgufValue v = Get(key);
        return v.Value as T[] ?? throw new InvalidDataException($"Metadata {key} is not an array of {typeof(T).Name}");
    }

    public T[]? GetArrayOrDefault<T>(string key) => Metadata.TryGetValue(key, out GgufValue? v) ? v.Value as T[] : null;

    private GgufValue Get(string key) =>
        Metadata.TryGetValue(key, out GgufValue? v) ? v : throw new KeyNotFoundException($"Metadata key {key} not found");

    private static long ToInt64(GgufValue v) => v.Value switch
    {
        byte b => b,
        sbyte b => b,
        ushort s => s,
        short s => s,
        uint u => u,
        int i => i,
        ulong u => u <= long.MaxValue ? (long)u : throw new InvalidDataException($"Metadata value {u} is out of range"),
        long l => l,
        bool b => b ? 1 : 0,
        _ => throw new InvalidDataException($"Metadata value of type {v.Type} is not an integer"),
    };

    private static float ToFloat(GgufValue v) => v.Value switch
    {
        float f => f,
        double d => (float)d,
        _ => ToInt64(v),
    };

    public void Dispose()
    {
        FreeWidened();
        foreach (Mapping? m in _maps)
        {
            m?.Dispose();
        }
    }

    /// <summary>One file's mapping and parsed header.</summary>
    private sealed class Mapping : IDisposable
    {
        private readonly MemoryMappedFile _mmf;
        private readonly MemoryMappedViewAccessor? _view;

        public byte* Base { get; private set; }

        public Header Header { get; } = null!;

        private Mapping(string path)
        {
            long length = new FileInfo(path).Length;
            if (length < 24)
            {
                throw new InvalidDataException($"{path}: too small to be a GGUF file");
            }
            _mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            try
            {
                _view = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
                byte* p = null;
                _view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
                Base = p + _view.PointerOffset;
                Header = Header.Parse(path, Base, length, length);
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public static Mapping Open(string path) => new(path);

        public void Dispose()
        {
            if (Base != null)
            {
                _view!.SafeMemoryMappedViewHandle.ReleasePointer();
                Base = null;
            }
            _view?.Dispose();
            _mmf.Dispose();
        }
    }
}
