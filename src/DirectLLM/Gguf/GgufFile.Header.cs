using System.Text;

namespace DirectLLM.Gguf;

// GgufFile: the header parser (one file's metadata and tensor table, read and validated against its length).
internal sealed unsafe partial class GgufFile
{
    /// <summary>One file's header: metadata and tensor table, validated against the file length.</summary>
    private sealed class Header
    {
        public required string Path { get; init; }
        public required long FileLength { get; init; }
        public required uint Version { get; init; }
        public required int Alignment { get; init; }
        public required long DataOffset { get; init; }
        public required Dictionary<string, GgufValue> Metadata { get; init; }
        public required List<string> Keys { get; init; }
        public required List<GgufTensor> Tensors { get; init; }

        /// <summary>Parses the header in the <paramref name="available"/> bytes at <paramref name="basePtr"/> (the
        /// whole file, or its first bytes) of a file of <paramref name="fileLength"/> bytes.</summary>
        public static Header Parse(string path, byte* basePtr, long available, long fileLength)
        {
            try
            {
                return ParseCore(path, basePtr, Math.Min(available, fileLength), fileLength);
            }
            catch (Exception e) when (e is OverflowException or ArgumentException or FormatException or InvalidCastException)
            {
                throw new InvalidDataException($"{path}: malformed GGUF header ({e.Message})", e);
            }
        }

        private static Header ParseCore(string path, byte* basePtr, long available, long fileLength)
        {
            if (fileLength < 24)
            {
                throw new InvalidDataException($"{path}: too small to be a GGUF file");
            }
            var reader = new Reader(basePtr, available);
            uint magic = reader.U32();
            if (magic != 0x46554747) // "GGUF"
            {
                throw new InvalidDataException($"{path}: bad magic 0x{magic:X8}");
            }
            uint version = reader.U32();
            if (version is < 2 or > 3)
            {
                throw new InvalidDataException($"{path}: unsupported GGUF version {version}");
            }
            long nTensors = reader.I64();
            long nKv = reader.I64();
            // Each kv needs at least a key length, a type and one byte; each tensor info at least 32 bytes.
            if (nTensors < 0 || nTensors > 1_000_000 || nKv < 0 || nKv > 1_000_000
                || nKv * MinKvBytes + nTensors * MinTensorInfoBytes > fileLength - reader.Position)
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

            int alignment = 32;
            if (metadata.TryGetValue("general.alignment", out GgufValue? alignValue))
            {
                long align = alignValue.IsArray || alignValue.Value is string or float or double ? -1 : ToInt64(alignValue);
                if (align <= 0 || align > 1 << 30 || (align & (align - 1)) != 0)
                {
                    throw new InvalidDataException($"{path}: alignment {alignValue.Value} is not a power of two");
                }
                alignment = (int)align;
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
            long dataOffset = (pos + alignment - 1) / alignment * alignment;
            if (dataOffset > fileLength)
            {
                throw new InvalidDataException($"{path}: data section starts past end of file");
            }

            var tensors = new List<GgufTensor>(infos.Count);
            var names = new HashSet<string>(infos.Count);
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
                    if (d > fileLength * 256 / n) // no tensor can have more elements than 256 per file byte (1 bit types excluded)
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
                if (blocks > fileLength / typeSize)
                {
                    throw new InvalidDataException($"{path}: tensor {info.Name} extends past end of file");
                }
                long size = blocks * typeSize;
                if (info.Offset > (ulong)(fileLength - dataOffset) || info.Offset % (ulong)alignment != 0)
                {
                    throw new InvalidDataException($"{path}: tensor {info.Name} offset {info.Offset} invalid");
                }
                long abs = dataOffset + (long)info.Offset;
                if (size > fileLength - abs)
                {
                    throw new InvalidDataException($"{path}: tensor {info.Name} extends past end of file");
                }
                if (!names.Add(info.Name))
                {
                    throw new InvalidDataException($"{path}: duplicate tensor {info.Name}");
                }
                tensors.Add(new GgufTensor { Name = info.Name, Type = info.Type, Dims = info.Dims, FileOffset = abs, ByteSize = size });
            }
            return new Header
            {
                Path = path, FileLength = fileLength, Version = version, Alignment = alignment,
                DataOffset = dataOffset, Metadata = metadata, Keys = keys, Tensors = tensors,
            };
        }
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
