using System.Buffers.Binary;
using System.Globalization;

namespace DirectLLM.Runtime.PrefixCache;

internal enum DiskNodeKind : byte
{
    Extent = 1,
    Anchor = 2,
}

/// <summary>A file of the disk tier as the index knows it (docs/design-prefix-cache.md, "Index and journals"): an
/// extent (blocks [<see cref="First"/>, <see cref="End"/>) of a chain) or an anchor (the recurrent states at
/// <see cref="First"/>), with the statistics the eviction score reads.</summary>
internal sealed class DiskNode
{
    public required DiskNodeKind Kind { get; init; }

    /// <summary>The chain hash at <see cref="End"/>: the file's name.</summary>
    public required UInt128 Name { get; init; }

    /// <summary>An extent's chain hash at <see cref="First"/> (an anchor's: unused).</summary>
    public UInt128 Parent { get; init; }

    public int First { get; init; }

    public int End { get; init; }

    /// <summary>The file's length.</summary>
    public long Bytes { get; init; }

    /// <summary>An extent's padded bytes per block.</summary>
    public long BlockBytes { get; init; }

    /// <summary>Seconds of prefill this file saves, from the writer's prefill rate: comparable across models.</summary>
    public double Saved { get; set; }

    public UseCount Uses { get; set; }

    public DateTimeOffset Created { get; init; }

    public int Hits { get; set; }

    /// <summary>An extent's chain hash at the end of each block.</summary>
    public UInt128[] Blocks { get; init; } = [];

    /// <summary>The path below the identity folder.</summary>
    public string RelativePath => PathOf(Kind, Name);

    public static string PathOf(DiskNodeKind kind, UInt128 name)
    {
        string hex = PrefixChain.Hex(name);
        return kind == DiskNodeKind.Extent
            ? Path.Combine("kv", hex[..2], hex + ".kvx")
            : Path.Combine("an", hex[..2], hex + ".anc");
    }

    public (DiskNodeKind, UInt128) Key => (Kind, Name);

    internal void Write(BinaryWriter w)
    {
        w.Write((byte)Kind);
        Write128(w, Name);
        Write128(w, Parent);
        w.Write(First);
        w.Write(End);
        w.Write(Bytes);
        w.Write(BlockBytes);
        w.Write(Saved);
        w.Write(Uses.F);
        w.Write(Uses.Last.UtcTicks);
        w.Write(Created.UtcTicks);
        w.Write(Hits);
        w.Write(Blocks.Length);
        foreach (UInt128 b in Blocks)
        {
            Write128(w, b);
        }
    }

    internal static DiskNode Read(BinaryReader r)
    {
        var kind = (DiskNodeKind)r.ReadByte();
        if (kind is not (DiskNodeKind.Extent or DiskNodeKind.Anchor))
        {
            throw new InvalidDataException("node kind");
        }
        UInt128 name = Read128(r), parent = Read128(r);
        int first = r.ReadInt32(), end = r.ReadInt32();
        long bytes = r.ReadInt64(), blockBytes = r.ReadInt64();
        double saved = r.ReadDouble(), f = r.ReadDouble();
        long last = r.ReadInt64(), created = r.ReadInt64();
        int hits = r.ReadInt32(), count = r.ReadInt32();
        if (count is < 0 or > 4096)
        {
            throw new InvalidDataException("block count");
        }
        var blocks = new UInt128[count];
        for (int i = 0; i < count; i++)
        {
            blocks[i] = Read128(r);
        }
        return new DiskNode
        {
            Kind = kind,
            Name = name,
            Parent = parent,
            First = first,
            End = end,
            Bytes = bytes,
            BlockBytes = blockBytes,
            Saved = saved,
            Uses = new UseCount(f, new DateTimeOffset(Math.Clamp(last, 0, DateTimeOffset.MaxValue.UtcTicks), TimeSpan.Zero)),
            Created = new DateTimeOffset(Math.Clamp(created, 0, DateTimeOffset.MaxValue.UtcTicks), TimeSpan.Zero),
            Hits = hits,
            Blocks = blocks,
        };
    }

    internal static void Write128(BinaryWriter w, UInt128 v)
    {
        Span<byte> b = stackalloc byte[16];
        BinaryPrimitives.WriteUInt128LittleEndian(b, v);
        w.Write(b);
    }

    internal static UInt128 Read128(BinaryReader r)
    {
        Span<byte> b = stackalloc byte[16];
        if (r.Read(b) != 16)
        {
            throw new EndOfStreamException();
        }
        return BinaryPrimitives.ReadUInt128LittleEndian(b);
    }
}

/// <summary>The disk tier's index of one identity folder (docs/design-prefix-cache.md, "Index and journals"):
/// <c>index.bin</c> (the last compaction) and the journals of every process that wrote since, merged; plus the
/// doorkeeper's counts. The files are the truth: <see cref="DiskPrefixStore"/> reconciles this with the
/// folder.</summary>
internal sealed class DiskIndex
{
    public const string IndexFile = "index.bin";

    private static ReadOnlySpan<byte> Magic => "DLPI"u8;

    public Dictionary<(DiskNodeKind, UInt128), DiskNode> Nodes { get; } = new();

    /// <summary>Chain hashes at anchor positions that requests reached, with their decayed count (written with
    /// trigger T2, <see cref="DiskTriggers.SeenTwice"/>).</summary>
    public Dictionary<UInt128, UseCount> Doorkeeper { get; } = new();

    public const int DoorkeeperCapacity = 4096;

    // ------------------------------------------------------------------ index.bin

    /// <summary>Reads <c>index.bin</c>; a missing or corrupt one yields an empty index (the folder is reconciled).</summary>
    public static DiskIndex Load(string path, out string? problem)
    {
        var index = new DiskIndex();
        problem = null;
        try
        {
            if (!File.Exists(path))
            {
                return index;
            }
            byte[] data = File.ReadAllBytes(path);
            if (data.Length < 20 || !data.AsSpan(0, 4).SequenceEqual(Magic) ||
                BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(data.Length - 8)) != DiskFormat.Checksum(data.AsSpan(0, data.Length - 8)))
            {
                problem = "corrupt index";
                return new DiskIndex();
            }
            using var r = new BinaryReader(new MemoryStream(data, 4, data.Length - 12));
            if (r.ReadInt32() != DiskFormat.Version)
            {
                problem = "another index version";
                return new DiskIndex();
            }
            int nodes = r.ReadInt32();
            for (int i = 0; i < nodes; i++)
            {
                DiskNode n = DiskNode.Read(r);
                index.Nodes[n.Key] = n;
            }
            int door = r.ReadInt32();
            for (int i = 0; i < door; i++)
            {
                UInt128 h = DiskNode.Read128(r);
                index.Doorkeeper[h] = new UseCount(r.ReadDouble(), new DateTimeOffset(r.ReadInt64(), TimeSpan.Zero));
            }
        }
        catch (Exception e) when (e is IOException or InvalidDataException or EndOfStreamException or ArgumentException
                                      or UnauthorizedAccessException)
        {
            problem = "corrupt index (" + e.Message + ")";
            return new DiskIndex();
        }
        return index;
    }

    /// <summary>Writes <c>index.bin</c> through a temporary file and a rename.</summary>
    public void Save(string path)
    {
        var ms = new MemoryStream();
        using (var w = new BinaryWriter(ms, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            w.Write(Magic);
            w.Write(DiskFormat.Version);
            w.Write(Nodes.Count);
            foreach (DiskNode n in Nodes.Values)
            {
                n.Write(w);
            }
            w.Write(Doorkeeper.Count);
            foreach ((UInt128 h, UseCount u) in Doorkeeper)
            {
                DiskNode.Write128(w, h);
                w.Write(u.F);
                w.Write(u.Last.UtcTicks);
            }
        }
        byte[] body = ms.ToArray();
        byte[] data = new byte[body.Length + 8];
        body.CopyTo(data, 0);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(body.Length), DiskFormat.Checksum(body));
        string tmp = path + "." + Environment.ProcessId.ToString(CultureInfo.InvariantCulture) + ".tmp";
        using (var f = new FileStream(tmp, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            f.Write(data);
            f.Flush(flushToDisk: true);
        }
        File.Move(tmp, path, overwrite: true);
    }

    // ------------------------------------------------------------------ journals

    /// <summary>Applies one journal's records; a torn or corrupt record ends the journal (the records before it count).
    /// Records hold absolute values, so applying a journal twice changes nothing.</summary>
    public int ApplyJournal(string path)
    {
        byte[] data;
        try
        {
            using var f = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            data = new byte[f.Length];
            f.ReadExactly(data);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return 0;
        }
        int applied = 0, at = 0;
        while (at + 4 <= data.Length)
        {
            int length = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(at));
            if (length < 1 || at + 4 + length + 8 > data.Length)
            {
                break;
            }
            ReadOnlySpan<byte> record = data.AsSpan(at + 4, length);
            if (BinaryPrimitives.ReadUInt64LittleEndian(data.AsSpan(at + 4 + length)) != DiskFormat.Checksum(record))
            {
                break;
            }
            try
            {
                Apply(record);
            }
            catch (Exception e) when (e is InvalidDataException or EndOfStreamException)
            {
                break;
            }
            applied++;
            at += 4 + length + 8;
        }
        return applied;
    }

    private void Apply(ReadOnlySpan<byte> record)
    {
        using var r = new BinaryReader(new MemoryStream(record.ToArray()));
        var type = (JournalRecord)r.ReadByte();
        switch (type)
        {
            case JournalRecord.Add:
            {
                DiskNode n = DiskNode.Read(r);
                if (Nodes.TryGetValue(n.Key, out DiskNode? old))
                {
                    MergeUse(old, n.Uses, n.Hits);
                }
                else
                {
                    Nodes[n.Key] = n;
                }
                break;
            }
            case JournalRecord.Remove:
                Nodes.Remove(((DiskNodeKind)r.ReadByte(), DiskNode.Read128(r)));
                break;
            case JournalRecord.Use:
            {
                var key = ((DiskNodeKind)r.ReadByte(), DiskNode.Read128(r));
                var u = new UseCount(r.ReadDouble(), new DateTimeOffset(r.ReadInt64(), TimeSpan.Zero));
                int hits = r.ReadInt32();
                if (Nodes.TryGetValue(key, out DiskNode? n))
                {
                    MergeUse(n, u, hits);
                }
                break;
            }
            case JournalRecord.Seen:
            {
                UInt128 h = DiskNode.Read128(r);
                var u = new UseCount(r.ReadDouble(), new DateTimeOffset(r.ReadInt64(), TimeSpan.Zero));
                if (!Doorkeeper.TryGetValue(h, out UseCount old) || old.Last < u.Last)
                {
                    Doorkeeper[h] = u;
                }
                break;
            }
            default:
                throw new InvalidDataException("record type");
        }
    }

    /// <summary>Takes the uses <paramref name="other"/> has of this index's nodes when they are later.</summary>
    public void MergeUses(DiskIndex other)
    {
        foreach (DiskNode n in Nodes.Values)
        {
            if (other.Nodes.TryGetValue(n.Key, out DiskNode? o))
            {
                MergeUse(n, o.Uses, o.Hits);
            }
        }
    }

    private static void MergeUse(DiskNode n, UseCount u, int hits)
    {
        if (u.Last > n.Uses.Last)
        {
            n.Uses = u;
        }
        n.Hits = Math.Max(n.Hits, hits);
    }

    /// <summary>Drops the oldest doorkeeper counts beyond its capacity.</summary>
    public void TrimDoorkeeper()
    {
        if (Doorkeeper.Count <= DoorkeeperCapacity)
        {
            return;
        }
        foreach (UInt128 h in Doorkeeper.OrderBy(d => d.Value.Last).Take(Doorkeeper.Count - DoorkeeperCapacity)
                     .Select(d => d.Key).ToList())
        {
            Doorkeeper.Remove(h);
        }
    }

    public static byte[] EncodeAdd(DiskNode n) => Encode(JournalRecord.Add, w => n.Write(w));

    public static byte[] EncodeRemove(DiskNodeKind kind, UInt128 name) => Encode(JournalRecord.Remove, w =>
    {
        w.Write((byte)kind);
        DiskNode.Write128(w, name);
    });

    public static byte[] EncodeUse(DiskNode n) => Encode(JournalRecord.Use, w =>
    {
        w.Write((byte)n.Kind);
        DiskNode.Write128(w, n.Name);
        w.Write(n.Uses.F);
        w.Write(n.Uses.Last.UtcTicks);
        w.Write(n.Hits);
    });

    public static byte[] EncodeSeen(UInt128 hash, UseCount u) => Encode(JournalRecord.Seen, w =>
    {
        DiskNode.Write128(w, hash);
        w.Write(u.F);
        w.Write(u.Last.UtcTicks);
    });

    private static byte[] Encode(JournalRecord type, Action<BinaryWriter> body)
    {
        var ms = new MemoryStream();
        using (var w = new BinaryWriter(ms))
        {
            w.Write(0); // length, below
            w.Write((byte)type);
            body(w);
            w.Write(0UL); // checksum, below
        }
        byte[] data = ms.ToArray();
        int length = data.Length - 12;
        BinaryPrimitives.WriteInt32LittleEndian(data, length);
        BinaryPrimitives.WriteUInt64LittleEndian(data.AsSpan(4 + length), DiskFormat.Checksum(data.AsSpan(4, length)));
        return data;
    }

    private enum JournalRecord : byte
    {
        Add = 1,
        Remove = 2,
        Use = 3,
        Seen = 4,
    }
}
