using System.Buffers.Binary;
using System.IO.Hashing;
using System.Runtime.InteropServices;
using DirectLLM.Model;

namespace DirectLLM.Runtime.PrefixCache;

/// <summary>The disk tier's file formats (docs/design-prefix-cache.md, "Disk files"): extents of KV blocks and anchors.
/// Little-endian, every part padded to 4 KiB so files are read and written unbuffered; checksums are XXH3-64.</summary>
internal static class DiskFormat
{
    /// <summary>The version of the files; another one in <c>cache.json</c> empties the folder.</summary>
    public const int Version = 1;

    /// <summary>Alignment of every part of a file (unbuffered IO on any sector size up to 4 KiB).</summary>
    public const int Page = 4096;

    public const int BlockTokens = PrefixChain.BlockTokens;

    /// <summary>Most blocks in an extent (4096 tokens).</summary>
    public const int MaxExtentBlocks = 16;

    /// <summary>Most bytes in an extent; fewer blocks when a block is large (Qwen3-8B fits 7).</summary>
    public const long MaxExtentBytes = 256L << 20;

    public static ReadOnlySpan<byte> ExtentMagic => "DLPX"u8;
    public static ReadOnlySpan<byte> AnchorMagic => "DLPA"u8;

    public static long Pad(long bytes) => (bytes + Page - 1) / Page * Page;

    public static ulong Checksum(ReadOnlySpan<byte> data) => XxHash3.HashToUInt64(data);

    /// <summary>The identity key (32 hex digits) as 128 bits.</summary>
    public static UInt128 IdentityBits(string key) =>
        UInt128.Parse(key, System.Globalization.NumberStyles.HexNumber, System.Globalization.CultureInfo.InvariantCulture);

    /// <summary>Bytes of one block's rows (256 positions) of the layers with rows; the draft layers' after them when
    /// <paramref name="draft"/> is given.</summary>
    public static long BlockBytes(KvRowLayout[] layers, KvRowLayout[]? draft)
    {
        long b = 0;
        foreach (KvRowLayout l in layers.Concat(draft ?? []))
        {
            b += LayerBlockBytes(l);
        }
        return b;
    }

    /// <summary>One layer's bytes in a block: K and V rows, and for QSA the raw indexer keys and the pools the block
    /// completes (fp16).</summary>
    public static long LayerBlockBytes(KvRowLayout l) => l.Kind switch
    {
        KvLayerKind.Kv => (long)BlockTokens * (l.KRowBytes + l.VRowBytes),
        KvLayerKind.Qsa => (long)BlockTokens * (l.KRowBytes + l.VRowBytes) + 2L * BlockTokens * l.IndexRowElements +
                           2L * (BlockTokens / Math.Max(1, l.PoolRatio)) * l.IndexRowElements,
        _ => 0,
    };

    /// <summary>Blocks in a new extent when each takes <paramref name="blockBytes"/>.</summary>
    public static int ExtentBlocks(long blockBytes) =>
        (int)Math.Clamp(MaxExtentBytes / Math.Max(1, blockBytes), 1, MaxExtentBlocks);

    /// <summary>Host bytes that a spill and a restore of a prefix of any length take at most: the rows of two extents (one
    /// and the shorter last one, before the first is collected), a file buffer, and the recurrent states with theirs.</summary>
    public static long WindowBytes(KvRowLayout[] layers, KvRowLayout[]? draft)
    {
        long block = Pad(BlockBytes(layers, draft));
        return (2 * ExtentBlocks(block) + 1) * block + 2 * StateBytes(layers);
    }

    /// <summary>Bytes of the recurrent states at one position.</summary>
    public static long StateBytes(KvRowLayout[] layers) =>
        layers.Where(l => l.Kind == KvLayerKind.Recurrent).Sum(l => 4L * l.StateFloats);

    /// <summary>Copies the rows of positions [<paramref name="start"/>, start + <paramref name="rows"/>) of
    /// <paramref name="states"/> (one per layer, whole or a range that holds them) into a block
    /// (<paramref name="block"/>, <see cref="BlockBytes"/> long, zeroed beyond the rows).</summary>
    public static void PackBlock(KvLayerState[] states, KvRowLayout[] layers, int start, int rows, Span<byte> block)
    {
        int at = 0;
        for (int i = 0; i < layers.Length; i++)
        {
            at += PackLayer(states[i], layers[i], start, rows, block[at..]);
        }
    }

    private static int PackLayer(KvLayerState s, KvRowLayout l, int start, int rows, Span<byte> dst)
    {
        if (l.Kind is not (KvLayerKind.Kv or KvLayerKind.Qsa))
        {
            return 0;
        }
        int size = (int)LayerBlockBytes(l);
        int ratio = Math.Max(1, l.PoolRatio);
        // Rows that are not there would be written as zeros, under a checksum that says they are right.
        if (start < s.Start || start + rows > s.Length || s.Start % ratio != 0 || start % ratio != 0)
        {
            throw new InvalidOperationException(
                $"rows [{start}, {start + rows}) of a state that holds [{s.Start}, {s.Length}), pools of {ratio}");
        }
        dst = dst[..size];
        dst.Clear();
        int at = 0, first = start - s.Start;
        Rows(s.K!, l.KRowBytes, first, rows, dst[at..]);
        at += BlockTokens * l.KRowBytes;
        Rows(s.V!, l.VRowBytes, first, rows, dst[at..]);
        at += BlockTokens * l.VRowBytes;
        if (l.Kind == KvLayerKind.Qsa)
        {
            int rowBytes = 2 * l.IndexRowElements;
            Rows(MemoryMarshal.AsBytes(s.IndexRaw.AsSpan()), rowBytes, first, rows, dst[at..]);
            at += BlockTokens * rowBytes;
            Rows(MemoryMarshal.AsBytes(s.IndexPooled.AsSpan()), rowBytes, first / ratio, rows / ratio, dst[at..]);
        }
        return size;
    }

    private static void Rows(ReadOnlySpan<byte> source, int rowBytes, int first, int count, Span<byte> dst)
    {
        long from = (long)first * rowBytes;
        int n = Math.Max(0, (int)Math.Min((long)count * rowBytes, source.Length - from));
        if (n > 0)
        {
            source.Slice((int)from, n).CopyTo(dst);
        }
    }

    /// <summary>Copies a block's rows of positions [<paramref name="start"/>, start + <paramref name="rows"/>) into
    /// the destination arrays of each layer (<see cref="Assembly"/>, whose range holds them).</summary>
    public static void UnpackBlock(ReadOnlySpan<byte> block, KvRowLayout[] layers, Assembly into, int start, int rows)
    {
        int at = 0;
        start -= into.Start;
        for (int i = 0; i < layers.Length; i++)
        {
            KvRowLayout l = layers[i];
            if (l.Kind is not (KvLayerKind.Kv or KvLayerKind.Qsa))
            {
                continue;
            }
            ReadOnlySpan<byte> src = block.Slice(at, (int)LayerBlockBytes(l));
            at += src.Length;
            int o = 0;
            Copy(src[o..], l.KRowBytes, rows, into.K[i]!, start);
            o += BlockTokens * l.KRowBytes;
            Copy(src[o..], l.VRowBytes, rows, into.V[i]!, start);
            o += BlockTokens * l.VRowBytes;
            if (l.Kind == KvLayerKind.Qsa)
            {
                int rowBytes = 2 * l.IndexRowElements;
                Copy(src[o..], rowBytes, rows, MemoryMarshal.AsBytes(into.Raw[i].AsSpan()), start);
                o += BlockTokens * rowBytes;
                int ratio = Math.Max(1, l.PoolRatio);
                Copy(src[o..], rowBytes, rows / ratio, MemoryMarshal.AsBytes(into.Pooled[i].AsSpan()), start / ratio);
            }
        }
    }

    private static void Copy(ReadOnlySpan<byte> src, int rowBytes, int rows, Span<byte> dst, int first)
    {
        long to = (long)first * rowBytes;
        int n = Math.Max(0, (int)Math.Min((long)rows * rowBytes, dst.Length - to));
        if (n > 0)
        {
            src[..n].CopyTo(dst.Slice((int)to, n));
        }
    }

    /// <summary>The destination of a read: per layer the rows of [start, end) (null for layers without rows), start at a
    /// block's first position. It takes the arrays of an earlier range, which is lost, where the sizes match.</summary>
    internal sealed class Assembly
    {
        public Assembly(KvRowLayout[] layers, int start, int end, Assembly? reuse = null)
        {
            Layers = layers;
            (Start, End) = (start, end);
            int length = end - start;
            K = new byte[]?[layers.Length];
            V = new byte[]?[layers.Length];
            Raw = new ushort[]?[layers.Length];
            Pooled = new ushort[]?[layers.Length];
            for (int i = 0; i < layers.Length; i++)
            {
                KvRowLayout l = layers[i];
                if (l.Kind is not (KvLayerKind.Kv or KvLayerKind.Qsa))
                {
                    continue;
                }
                K[i] = KvLayerState.Room(reuse?.K[i], (long)length * l.KRowBytes);
                V[i] = KvLayerState.Room(reuse?.V[i], (long)length * l.VRowBytes);
                if (l.Kind == KvLayerKind.Qsa)
                {
                    Raw[i] = KvLayerState.Room(reuse?.Raw[i], (long)length * l.IndexRowElements);
                    Pooled[i] = KvLayerState.Room(reuse?.Pooled[i], PoolElements(length, l));
                }
            }
        }

        public KvRowLayout[] Layers { get; }
        public int Start { get; }
        public int End { get; }
        public byte[]?[] K { get; }
        public byte[]?[] V { get; }
        public ushort[]?[] Raw { get; }
        public ushort[]?[] Pooled { get; }

        /// <summary>The layers' rows of [<see cref="Start"/>, <paramref name="end"/>) (at most <see cref="End"/>); a
        /// recurrent layer has none.</summary>
        public KvLayerState[] States(int end)
        {
            int length = end - Start;
            var states = new KvLayerState[Layers.Length];
            for (int i = 0; i < Layers.Length; i++)
            {
                KvRowLayout l = Layers[i];
                states[i] = l.Kind switch
                {
                    KvLayerKind.Kv => new KvLayerState { Start = Start, Length = end, K = Cut(K[i]!, length * l.KRowBytes), V = Cut(V[i]!, length * l.VRowBytes) },
                    KvLayerKind.Qsa => new KvLayerState
                    {
                        Start = Start,
                        Length = end,
                        K = Cut(K[i]!, length * l.KRowBytes),
                        V = Cut(V[i]!, length * l.VRowBytes),
                        IndexRaw = Cut(Raw[i]!, length * l.IndexRowElements),
                        IndexPooled = Cut(Pooled[i]!, PoolElements(length, l)),
                    },
                    _ => new KvLayerState { Start = Start, Length = end },
                };
            }
            return states;
        }

        private static T[] Cut<T>(T[] a, int n) => a.Length == n ? a : a[..n];

        /// <summary>The complete pools of <paramref name="length"/> positions: a started one is not saved
        /// (<see cref="KvLayerState.IndexPooled"/>).</summary>
        private static int PoolElements(int length, KvRowLayout l) =>
            checked(length / Math.Max(1, l.PoolRatio) * l.IndexRowElements);
    }
}

/// <summary>The header of an extent file (docs/design-prefix-cache.md, "Disk files"): consecutive blocks of one chain
/// from <see cref="First"/>, the last one possibly partial (a conversation's tail), named by the chain hash at its end.
/// Self-describing: the layer table says what each block holds, so a reader that expects other shapes rejects the file.</summary>
internal sealed record ExtentHeader(UInt128 Identity, int First, int BlockCount, int LastBlockTokens, UInt128 Parent,
    int DraftRows, KvRowLayout[] Layers, KvRowLayout[]? DraftLayers, UInt128[] BlockHashes, ulong[] BlockChecksums,
    bool HasMedia)
{
    private const int FixedBytes = 96, LayerBytes = 24, BlockEntryBytes = 24;

    /// <summary>The position after the last block.</summary>
    public int End => First + (BlockCount - 1) * DiskFormat.BlockTokens + LastBlockTokens;

    /// <summary>The chain hash at <see cref="End"/>: the extent's name.</summary>
    public UInt128 EndHash => BlockHashes[^1];

    public long BlockBytes => DiskFormat.BlockBytes(Layers, DraftLayers);

    public long PaddedBlockBytes => DiskFormat.Pad(BlockBytes);

    public int HeaderBytes => (int)DiskFormat.Pad(FixedBytes + LayerBytes * (Layers.Length + (DraftLayers?.Length ?? 0)) +
                                                  BlockEntryBytes * BlockCount + 8);

    public long FileBytes => HeaderBytes + BlockCount * PaddedBlockBytes;

    /// <summary>Tokens of block <paramref name="i"/>.</summary>
    public int TokensOf(int i) => i == BlockCount - 1 ? LastBlockTokens : DiskFormat.BlockTokens;

    /// <summary>The offset of block <paramref name="i"/> in the file.</summary>
    public long OffsetOf(int i) => HeaderBytes + i * PaddedBlockBytes;

    public byte[] Encode()
    {
        byte[] h = new byte[HeaderBytes];
        Span<byte> s = h;
        DiskFormat.ExtentMagic.CopyTo(s);
        BinaryPrimitives.WriteInt32LittleEndian(s[4..], DiskFormat.Version);
        BinaryPrimitives.WriteInt32LittleEndian(s[8..], HeaderBytes);
        BinaryPrimitives.WriteUInt128LittleEndian(s[12..], Identity);
        BinaryPrimitives.WriteInt32LittleEndian(s[28..], First);
        BinaryPrimitives.WriteInt32LittleEndian(s[32..], DiskFormat.BlockTokens);
        BinaryPrimitives.WriteInt32LittleEndian(s[36..], BlockCount);
        BinaryPrimitives.WriteInt32LittleEndian(s[40..], LastBlockTokens);
        BinaryPrimitives.WriteInt64LittleEndian(s[44..], PaddedBlockBytes);
        BinaryPrimitives.WriteUInt128LittleEndian(s[52..], Parent);
        BinaryPrimitives.WriteInt32LittleEndian(s[68..], (HasMedia ? 1 : 0) | (DraftLayers is null ? 0 : 2));
        BinaryPrimitives.WriteInt32LittleEndian(s[72..], DraftRows);
        BinaryPrimitives.WriteInt32LittleEndian(s[76..], Layers.Length);
        BinaryPrimitives.WriteInt32LittleEndian(s[80..], DraftLayers?.Length ?? 0);
        int at = FixedBytes;
        foreach (KvRowLayout l in Layers.Concat(DraftLayers ?? []))
        {
            WriteLayer(s[at..], l);
            at += LayerBytes;
        }
        for (int i = 0; i < BlockCount; i++)
        {
            BinaryPrimitives.WriteUInt128LittleEndian(s[at..], BlockHashes[i]);
            BinaryPrimitives.WriteUInt64LittleEndian(s[(at + 16)..], BlockChecksums[i]);
            at += BlockEntryBytes;
        }
        BinaryPrimitives.WriteUInt64LittleEndian(s[^8..], DiskFormat.Checksum(s[..^8]));
        return h;
    }

    private static void WriteLayer(Span<byte> s, KvRowLayout l)
    {
        BinaryPrimitives.WriteInt32LittleEndian(s, (int)l.Kind);
        BinaryPrimitives.WriteInt32LittleEndian(s[4..], l.KRowBytes);
        BinaryPrimitives.WriteInt32LittleEndian(s[8..], l.VRowBytes);
        BinaryPrimitives.WriteInt32LittleEndian(s[12..], l.IndexRowElements);
        BinaryPrimitives.WriteInt32LittleEndian(s[16..], l.PoolRatio);
        BinaryPrimitives.WriteInt32LittleEndian(s[20..], (int)Math.Min(int.MaxValue, l.StateFloats));
    }

    private static KvRowLayout ReadLayer(ReadOnlySpan<byte> s) => new(
        (KvLayerKind)BinaryPrimitives.ReadInt32LittleEndian(s), BinaryPrimitives.ReadInt32LittleEndian(s[4..]),
        BinaryPrimitives.ReadInt32LittleEndian(s[8..]), BinaryPrimitives.ReadInt32LittleEndian(s[12..]),
        BinaryPrimitives.ReadInt32LittleEndian(s[16..]), BinaryPrimitives.ReadInt32LittleEndian(s[20..]));

    /// <summary>The header length a file declares in its first page (0 when the page is not an extent's).</summary>
    public static int DeclaredBytes(ReadOnlySpan<byte> page) =>
        page.Length >= 12 && page[..4].SequenceEqual(DiskFormat.ExtentMagic) ? BinaryPrimitives.ReadInt32LittleEndian(page[8..]) : 0;

    /// <summary>Decodes and checks a header (magic, version, checksum, lengths); throws <see cref="InvalidDataException"/>.</summary>
    public static ExtentHeader Decode(ReadOnlySpan<byte> h, long fileLength)
    {
        if (h.Length < 4096 || !h[..4].SequenceEqual(DiskFormat.ExtentMagic))
        {
            throw new InvalidDataException("not an extent");
        }
        if (BinaryPrimitives.ReadInt32LittleEndian(h[4..]) != DiskFormat.Version)
        {
            throw new InvalidDataException("another format version");
        }
        int bytes = BinaryPrimitives.ReadInt32LittleEndian(h[8..]);
        if (bytes != h.Length || bytes % DiskFormat.Page != 0)
        {
            throw new InvalidDataException("header length");
        }
        if (BinaryPrimitives.ReadUInt64LittleEndian(h[^8..]) != DiskFormat.Checksum(h[..^8]))
        {
            throw new InvalidDataException("header checksum");
        }
        int count = BinaryPrimitives.ReadInt32LittleEndian(h[36..]);
        int layers = BinaryPrimitives.ReadInt32LittleEndian(h[76..]), draft = BinaryPrimitives.ReadInt32LittleEndian(h[80..]);
        int flags = BinaryPrimitives.ReadInt32LittleEndian(h[68..]);
        if (BinaryPrimitives.ReadInt32LittleEndian(h[32..]) != DiskFormat.BlockTokens || count is < 1 or > 4096 ||
            layers is < 0 or > 4096 || draft is < 0 or > 64)
        {
            throw new InvalidDataException("header fields");
        }
        int at = FixedBytes;
        var table = new KvRowLayout[layers];
        for (int i = 0; i < layers; i++, at += LayerBytes)
        {
            table[i] = ReadLayer(h[at..]);
        }
        KvRowLayout[]? draftTable = (flags & 2) != 0 ? new KvRowLayout[draft] : null;
        for (int i = 0; i < draft; i++, at += LayerBytes)
        {
            KvRowLayout l = ReadLayer(h[at..]);
            if (draftTable is not null)
            {
                draftTable[i] = l;
            }
        }
        var hashes = new UInt128[count];
        var sums = new ulong[count];
        for (int i = 0; i < count; i++, at += BlockEntryBytes)
        {
            hashes[i] = BinaryPrimitives.ReadUInt128LittleEndian(h[at..]);
            sums[i] = BinaryPrimitives.ReadUInt64LittleEndian(h[(at + 16)..]);
        }
        var header = new ExtentHeader(BinaryPrimitives.ReadUInt128LittleEndian(h[12..]),
            BinaryPrimitives.ReadInt32LittleEndian(h[28..]), count, BinaryPrimitives.ReadInt32LittleEndian(h[40..]),
            BinaryPrimitives.ReadUInt128LittleEndian(h[52..]), BinaryPrimitives.ReadInt32LittleEndian(h[72..]), table,
            draftTable, hashes, sums, (flags & 1) != 0);
        if (header.HeaderBytes != bytes || header.PaddedBlockBytes != BinaryPrimitives.ReadInt64LittleEndian(h[44..]) ||
            header.LastBlockTokens is < 1 or > DiskFormat.BlockTokens || header.First % DiskFormat.BlockTokens != 0 ||
            header.First < 0)
        {
            throw new InvalidDataException("header layout");
        }
        if (fileLength < header.FileBytes)
        {
            throw new InvalidDataException($"truncated: {fileLength} of {header.FileBytes} bytes");
        }
        return header;
    }
}

/// <summary>The header of an anchor file (docs/design-prefix-cache.md, "Disk files"): the recurrent states of every
/// layer at one position, named by the chain hash there, and a checksum of the states.</summary>
internal sealed record AnchorHeader(UInt128 Identity, int Position, UInt128 Hash, int[] LayerIndex, long[] Floats,
    ulong StatesChecksum)
{
    private const int FixedBytes = 64;

    public int HeaderBytes => (int)DiskFormat.Pad(FixedBytes + 12 * LayerIndex.Length + 8);

    public long StateBytes => 4 * Floats.Sum();

    public long FileBytes => HeaderBytes + DiskFormat.Pad(StateBytes);

    public byte[] Encode()
    {
        byte[] h = new byte[HeaderBytes];
        Span<byte> s = h;
        DiskFormat.AnchorMagic.CopyTo(s);
        BinaryPrimitives.WriteInt32LittleEndian(s[4..], DiskFormat.Version);
        BinaryPrimitives.WriteInt32LittleEndian(s[8..], HeaderBytes);
        BinaryPrimitives.WriteUInt128LittleEndian(s[12..], Identity);
        BinaryPrimitives.WriteInt32LittleEndian(s[28..], Position);
        BinaryPrimitives.WriteUInt128LittleEndian(s[32..], Hash);
        BinaryPrimitives.WriteInt32LittleEndian(s[48..], LayerIndex.Length);
        BinaryPrimitives.WriteUInt64LittleEndian(s[52..], StatesChecksum);
        int at = FixedBytes;
        for (int i = 0; i < LayerIndex.Length; i++, at += 12)
        {
            BinaryPrimitives.WriteInt32LittleEndian(s[at..], LayerIndex[i]);
            BinaryPrimitives.WriteInt64LittleEndian(s[(at + 4)..], Floats[i]);
        }
        BinaryPrimitives.WriteUInt64LittleEndian(s[^8..], DiskFormat.Checksum(s[..^8]));
        return h;
    }

    public static int DeclaredBytes(ReadOnlySpan<byte> page) =>
        page.Length >= 12 && page[..4].SequenceEqual(DiskFormat.AnchorMagic) ? BinaryPrimitives.ReadInt32LittleEndian(page[8..]) : 0;

    public static AnchorHeader Decode(ReadOnlySpan<byte> h, long fileLength)
    {
        if (h.Length < 4096 || !h[..4].SequenceEqual(DiskFormat.AnchorMagic))
        {
            throw new InvalidDataException("not an anchor");
        }
        if (BinaryPrimitives.ReadInt32LittleEndian(h[4..]) != DiskFormat.Version)
        {
            throw new InvalidDataException("another format version");
        }
        if (BinaryPrimitives.ReadInt32LittleEndian(h[8..]) != h.Length ||
            BinaryPrimitives.ReadUInt64LittleEndian(h[^8..]) != DiskFormat.Checksum(h[..^8]))
        {
            throw new InvalidDataException("header checksum");
        }
        int n = BinaryPrimitives.ReadInt32LittleEndian(h[48..]);
        if (n is < 0 or > 4096 || FixedBytes + 12 * n + 8 > h.Length)
        {
            throw new InvalidDataException("header fields");
        }
        var index = new int[n];
        var floats = new long[n];
        for (int i = 0, at = FixedBytes; i < n; i++, at += 12)
        {
            index[i] = BinaryPrimitives.ReadInt32LittleEndian(h[at..]);
            floats[i] = BinaryPrimitives.ReadInt64LittleEndian(h[(at + 4)..]);
            if (floats[i] is < 0 or > (1L << 30))
            {
                throw new InvalidDataException("header fields");
            }
        }
        var header = new AnchorHeader(BinaryPrimitives.ReadUInt128LittleEndian(h[12..]),
            BinaryPrimitives.ReadInt32LittleEndian(h[28..]), BinaryPrimitives.ReadUInt128LittleEndian(h[32..]), index,
            floats, BinaryPrimitives.ReadUInt64LittleEndian(h[52..]));
        if (header.HeaderBytes != h.Length)
        {
            throw new InvalidDataException("header layout");
        }
        if (fileLength < header.FileBytes)
        {
            throw new InvalidDataException($"truncated: {fileLength} of {header.FileBytes} bytes");
        }
        return header;
    }
}
