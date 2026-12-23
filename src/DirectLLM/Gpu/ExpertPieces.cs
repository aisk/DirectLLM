using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The memcpy of a few experts (their matrices back to back) cut into pieces of a fixed size, so several threads
/// can share it whatever the experts' sizes. Reused from one copy to the next: it allocates only to grow. Filled by one
/// thread; <see cref="Copy"/> is safe on any thread for the pieces it was told about.</summary>
internal sealed unsafe class ExpertPieces
{
    public const long PieceBytes = 256 << 10;

    private struct Item
    {
        public byte* Gate, Up, Down, To;
        public long GateBytes, UpBytes, Bytes;
        public int First;
    }

    private Item[] _items = new Item[4];

    // The expert of every piece.
    private int[] _itemOf = new int[64];

    /// <summary>Experts added since <see cref="Clear"/>.</summary>
    public int Experts { get; private set; }

    /// <summary>Their pieces: 0 .. Count-1, expert after expert.</summary>
    public int Count { get; private set; }

    /// <summary>Their bytes.</summary>
    public long Bytes { get; private set; }

    /// <summary>Pieces an expert of <paramref name="bytes"/> bytes is cut into.</summary>
    public static int Of(long bytes) => (int)((bytes + PieceBytes - 1) / PieceBytes);

    /// <summary>Forgets every expert and makes room for <paramref name="experts"/> of them and
    /// <paramref name="pieces"/> pieces in all, so <see cref="Add"/> moves nothing another thread may be reading.</summary>
    public void Clear(int experts, int pieces)
    {
        (Experts, Count, Bytes) = (0, 0, 0);
        if (_items.Length < experts)
        {
            _items = new Item[Math.Max(experts, 2 * _items.Length)];
        }
        if (_itemOf.Length < pieces)
        {
            _itemOf = new int[Math.Max(pieces, 2 * _itemOf.Length)];
        }
    }

    /// <summary>Adds the copy of <paramref name="w"/> to <paramref name="to"/>; returns its pieces.</summary>
    public int Add(byte* to, in ExpertWeights w)
    {
        int pieces = Of(w.Bytes);
        _items[Experts] = new Item
        {
            Gate = w.Gate.Data, Up = w.Up.Data, Down = w.Down.Data, To = to,
            GateBytes = w.Gate.ByteSize, UpBytes = w.Up.ByteSize, Bytes = w.Bytes, First = Count,
        };
        _itemOf.AsSpan(Count, pieces).Fill(Experts);
        Experts++;
        Count += pieces;
        Bytes += w.Bytes;
        return pieces;
    }

    /// <summary>The expert (in the order added) of <paramref name="piece"/>.</summary>
    public int ExpertOf(int piece) => _itemOf[piece];

    /// <summary>Copies pieces [<paramref name="start"/>, <paramref name="end"/>).</summary>
    public void CopyRange(int start, int end)
    {
        for (int i = start; i < end; i++)
        {
            Copy(i);
        }
    }

    public void Copy(int piece)
    {
        ref readonly Item x = ref _items[_itemOf[piece]];
        long at = (piece - x.First) * PieceBytes, end = Math.Min(x.Bytes, at + PieceBytes);
        while (at < end)
        {
            byte* from;
            long offset, length;
            if (at < x.GateBytes)
            {
                from = x.Gate; offset = at; length = x.GateBytes;
            }
            else if (at < x.GateBytes + x.UpBytes)
            {
                from = x.Up; offset = at - x.GateBytes; length = x.UpBytes;
            }
            else
            {
                from = x.Down; offset = at - x.GateBytes - x.UpBytes; length = x.Bytes - x.GateBytes - x.UpBytes;
            }
            long n = Math.Min(end - at, length - offset);
            Buffer.MemoryCopy(from + offset, x.To + at, n, n);
            at += n;
        }
    }
}
