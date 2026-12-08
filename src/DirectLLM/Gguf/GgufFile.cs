using System.IO.MemoryMappedFiles;
using System.Text;

namespace DirectLLM.Gguf;

public enum GgufValueType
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
public sealed record GgufValue(GgufValueType Type, object Value, GgufValueType ElementType = GgufValueType.UInt8)
{
    public bool IsArray => Type == GgufValueType.Array;
}

/// <summary>One tensor of the file. <see cref="Dims"/> is ggml order: Dims[0] is the contiguous dimension.</summary>
public sealed class GgufTensor
{
    public required string Name { get; init; }
    public required GgmlType Type { get; init; }
    public required long[] Dims { get; init; }

    /// <summary>Absolute byte offset in the file.</summary>
    public required long FileOffset { get; init; }

    public required long ByteSize { get; init; }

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

/// <summary>A memory-mapped GGUF file: metadata, the tensor table and zero-copy pointers to tensor data.
/// The mapping is the RAM / SSD tier: pages are read from the file on first touch.
/// Every offset and size is validated against the file length when the file is opened.</summary>
public sealed unsafe class GgufFile : IDisposable
{
    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _view;
    private byte* _base;
    private readonly Dictionary<string, GgufTensor> _tensorsByName;

    public string Path { get; }
    public long FileLength { get; }
    public uint Version { get; }
    public int Alignment { get; }
    public long DataOffset { get; }
    public IReadOnlyDictionary<string, GgufValue> Metadata { get; }

    /// <summary>Metadata keys in file order.</summary>
    public IReadOnlyList<string> MetadataKeys { get; }

    public IReadOnlyList<GgufTensor> Tensors { get; }

    private GgufFile(string path)
    {
        Path = path;
        FileLength = new FileInfo(path).Length;
        if (FileLength < 24)
        {
            throw new InvalidDataException($"{path}: too small to be a GGUF file");
        }
        _mmf = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        try
        {
            _view = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* p = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref p);
            _base = p + _view.PointerOffset;

            var reader = new Reader(_base, FileLength);
            uint magic = reader.U32();
            if (magic != 0x46554747) // "GGUF"
            {
                throw new InvalidDataException($"{path}: bad magic 0x{magic:X8}");
            }
            Version = reader.U32();
            if (Version is < 2 or > 3)
            {
                throw new InvalidDataException($"{path}: unsupported GGUF version {Version}");
            }
            long nTensors = reader.I64();
            long nKv = reader.I64();
            // Each kv needs at least a key length, a type and one byte; each tensor info at least 32 bytes.
            if (nTensors < 0 || nTensors > 1_000_000 || nKv < 0 || nKv > 1_000_000
                || nKv * MinKvBytes + nTensors * MinTensorInfoBytes > reader.Remaining)
            {
                throw new InvalidDataException($"{path}: implausible counts (tensors {nTensors}, kv {nKv})");
            }

            var metadata = new Dictionary<string, GgufValue>((int)nKv);
            var keys = new List<string>((int)nKv);
            for (long i = 0; i < nKv; i++)
            {
                string key = reader.Str();
                var type = (GgufValueType)reader.I32();
                GgufValue value = ReadValue(ref reader, type);
                if (!metadata.TryAdd(key, value))
                {
                    throw new InvalidDataException($"{path}: duplicate metadata key {key}");
                }
                keys.Add(key);
            }
            Metadata = metadata;
            MetadataKeys = keys;

            Alignment = 32;
            if (metadata.TryGetValue("general.alignment", out GgufValue? alignValue))
            {
                long align = alignValue.IsArray || alignValue.Value is string or float or double ? -1 : ToInt64(alignValue);
                if (align <= 0 || align > 1 << 30 || (align & (align - 1)) != 0)
                {
                    throw new InvalidDataException($"{path}: alignment {alignValue.Value} is not a power of two");
                }
                Alignment = (int)align;
            }

            var infos = new List<(string Name, GgmlType Type, long[] Dims, ulong Offset)>((int)nTensors);
            for (long i = 0; i < nTensors; i++)
            {
                string name = reader.Str();
                uint nDims = reader.U32();
                if (nDims is 0 or > 4)
                {
                    throw new InvalidDataException($"{path}: tensor {name} has {nDims} dims");
                }
                var dims = new long[nDims];
                for (int d = 0; d < nDims; d++)
                {
                    dims[d] = reader.I64();
                    if (dims[d] <= 0)
                    {
                        throw new InvalidDataException($"{path}: tensor {name} has dim {d} = {dims[d]}");
                    }
                }
                var type = (GgmlType)reader.I32();
                ulong offset = reader.U64();
                infos.Add((name, type, dims, offset));
            }

            long pos = reader.Position;
            DataOffset = (pos + Alignment - 1) / Alignment * Alignment;
            if (DataOffset > FileLength)
            {
                throw new InvalidDataException($"{path}: data section starts past end of file");
            }

            var tensors = new List<GgufTensor>(infos.Count);
            _tensorsByName = new Dictionary<string, GgufTensor>(infos.Count);
            foreach (var info in infos)
            {
                if (!GgmlTypeInfo.IsKnown(info.Type))
                {
                    throw new InvalidDataException($"{path}: tensor {info.Name} has unknown type {(int)info.Type}");
                }
                // Overflow-safe size: elements / block * bytes per block, each step bounded by the file length.
                long n = 1;
                foreach (long d in info.Dims)
                {
                    if (d > FileLength * 256 / n) // no tensor can have more elements than 256 per file byte (1 bit types excluded)
                    {
                        throw new InvalidDataException($"{path}: tensor {info.Name} shape [{string.Join(", ", info.Dims)}] is too large");
                    }
                    n *= d;
                }
                int bs = GgmlTypeInfo.BlockSize(info.Type);
                if (info.Dims[0] % bs != 0)
                {
                    throw new InvalidDataException($"{path}: tensor {info.Name} row {info.Dims[0]} not a multiple of block {bs}");
                }
                long blocks = n / bs;
                int typeSize = GgmlTypeInfo.TypeSize(info.Type);
                if (blocks > FileLength / typeSize)
                {
                    throw new InvalidDataException($"{path}: tensor {info.Name} extends past end of file");
                }
                long size = blocks * typeSize;
                if (info.Offset > (ulong)(FileLength - DataOffset) || info.Offset % (ulong)Alignment != 0)
                {
                    throw new InvalidDataException($"{path}: tensor {info.Name} offset {info.Offset} invalid");
                }
                long abs = DataOffset + (long)info.Offset;
                if (size > FileLength - abs)
                {
                    throw new InvalidDataException($"{path}: tensor {info.Name} extends past end of file");
                }
                var tensor = new GgufTensor { Name = info.Name, Type = info.Type, Dims = info.Dims, FileOffset = abs, ByteSize = size };
                tensors.Add(tensor);
                if (!_tensorsByName.TryAdd(info.Name, tensor))
                {
                    throw new InvalidDataException($"{path}: duplicate tensor {info.Name}");
                }
            }
            Tensors = tensors;
        }
        catch (Exception e) when (e is OverflowException or ArgumentException or FormatException or InvalidCastException)
        {
            Dispose();
            throw new InvalidDataException($"{path}: malformed GGUF header ({e.Message})", e);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private const long MinKvBytes = 8 + 4 + 1;
    private const long MinTensorInfoBytes = 8 + 4 + 8 + 4 + 8;

    public static GgufFile Open(string path) => new(path);

    /// <summary>Base pointer of the mapping. Valid until <see cref="Dispose"/>.</summary>
    public byte* BasePointer => _base != null ? _base : throw new ObjectDisposedException(nameof(GgufFile));

    public GgufTensor? FindTensor(string name) => _tensorsByName.GetValueOrDefault(name);

    public GgufTensor GetTensor(string name) =>
        _tensorsByName.TryGetValue(name, out GgufTensor? t) ? t : throw new KeyNotFoundException($"Tensor {name} not found");

    public byte* TensorData(GgufTensor tensor) => BasePointer + tensor.FileOffset;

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
        if (_base != null)
        {
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
            _base = null;
        }
        _view?.Dispose();
        _mmf?.Dispose();
    }

    // ---- parsing ----

    private static GgufValue ReadValue(ref Reader r, GgufValueType type)
    {
        switch (type)
        {
            case GgufValueType.Array:
            {
                var elemType = (GgufValueType)r.I32();
                ulong count = r.U64();
                int elemBytes = elemType switch
                {
                    GgufValueType.UInt8 or GgufValueType.Int8 or GgufValueType.Bool => 1,
                    GgufValueType.UInt16 or GgufValueType.Int16 => 2,
                    GgufValueType.UInt32 or GgufValueType.Int32 or GgufValueType.Float32 => 4,
                    GgufValueType.UInt64 or GgufValueType.Int64 or GgufValueType.Float64 => 8,
                    GgufValueType.String => 8, // at least the length prefix
                    _ => throw new InvalidDataException($"Unsupported array element type {(int)elemType}"),
                };
                // Check before allocating: the remaining bytes must be able to hold every element.
                if (count > (ulong)(r.Remaining / elemBytes) || count > int.MaxValue)
                {
                    throw new InvalidDataException($"Array of {count} {elemType} elements exceeds the file");
                }
                int n = (int)count;
                object arr = elemType switch
                {
                    GgufValueType.UInt8 => r.Array<byte>(n),
                    GgufValueType.Int8 => r.Array<sbyte>(n),
                    GgufValueType.UInt16 => r.Array<ushort>(n),
                    GgufValueType.Int16 => r.Array<short>(n),
                    GgufValueType.UInt32 => r.Array<uint>(n),
                    GgufValueType.Int32 => r.Array<int>(n),
                    GgufValueType.Float32 => r.Array<float>(n),
                    GgufValueType.UInt64 => r.Array<ulong>(n),
                    GgufValueType.Int64 => r.Array<long>(n),
                    GgufValueType.Float64 => r.Array<double>(n),
                    GgufValueType.Bool => Array.ConvertAll(r.Array<byte>(n), b => b != 0),
                    GgufValueType.String => ReadStrings(ref r, n),
                    _ => throw new InvalidDataException($"Unsupported array element type {elemType}"),
                };
                return new GgufValue(type, arr, elemType);
            }
            case GgufValueType.UInt8: return new GgufValue(type, r.Scalar<byte>());
            case GgufValueType.Int8: return new GgufValue(type, r.Scalar<sbyte>());
            case GgufValueType.UInt16: return new GgufValue(type, r.Scalar<ushort>());
            case GgufValueType.Int16: return new GgufValue(type, r.Scalar<short>());
            case GgufValueType.UInt32: return new GgufValue(type, r.Scalar<uint>());
            case GgufValueType.Int32: return new GgufValue(type, r.Scalar<int>());
            case GgufValueType.Float32: return new GgufValue(type, r.Scalar<float>());
            case GgufValueType.UInt64: return new GgufValue(type, r.Scalar<ulong>());
            case GgufValueType.Int64: return new GgufValue(type, r.Scalar<long>());
            case GgufValueType.Float64: return new GgufValue(type, r.Scalar<double>());
            case GgufValueType.Bool: return new GgufValue(type, r.Scalar<byte>() != 0);
            case GgufValueType.String: return new GgufValue(type, r.Str());
            default: throw new InvalidDataException($"Unsupported metadata value type {(int)type}");
        }
    }

    private static string[] ReadStrings(ref Reader r, int n)
    {
        var result = new string[n];
        for (int i = 0; i < n; i++)
        {
            result[i] = r.Str();
        }
        return result;
    }

    /// <summary>Bounds-checked little-endian reader over the mapping.</summary>
    private struct Reader(byte* basePtr, long length)
    {
        private long _pos;

        public readonly long Position => _pos;
        public readonly long Remaining => length - _pos;

        private void Need(long n)
        {
            if (n < 0 || _pos + n > length)
            {
                throw new InvalidDataException($"GGUF header truncated at offset {_pos} (need {n} bytes)");
            }
        }

        public T Scalar<T>() where T : unmanaged
        {
            Need(sizeof(T));
            T v = *(T*)(basePtr + _pos);
            _pos += sizeof(T);
            return v;
        }

        public uint U32() => Scalar<uint>();
        public int I32() => Scalar<int>();
        public ulong U64() => Scalar<ulong>();
        public long I64() => Scalar<long>();

        public T[] Array<T>(int n) where T : unmanaged
        {
            long bytes = (long)n * sizeof(T);
            Need(bytes);
            var arr = new T[n];
            new ReadOnlySpan<T>(basePtr + _pos, n).CopyTo(arr);
            _pos += bytes;
            return arr;
        }

        public string Str()
        {
            ulong len = U64();
            if (len > (ulong)Remaining || len > int.MaxValue)
            {
                throw new InvalidDataException($"GGUF string of length {len} exceeds the file at offset {_pos}");
            }
            string s = Encoding.UTF8.GetString(basePtr + _pos, (int)len);
            _pos += (long)len;
            return s;
        }
    }
}
