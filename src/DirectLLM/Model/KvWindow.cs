namespace DirectLLM.Model;

/// <summary>Which positions a KV layer keeps rows for. A layer with a sliding window reads only the last window of keys,
/// so its storage holds the positions [<see cref="Origin"/>, Origin + <see cref="Rows"/>): slot = position - Origin. When a
/// batch would run past the storage (<see cref="Next"/>), the layer moves its newest rows to slot 0 and Origin goes up.
/// The rows it keeps behind the window (the reserve) let a session go back that far (a chat template that renders the last
/// reply differently); further back the layer can only return to 0. The gap spreads the cost: a move every gap tokens. A
/// layer without a window keeps every position (Origin 0).</summary>
internal sealed class KvWindow
{
    /// <summary>Positions behind the window a session can go back to, at least, once the layer has dropped rows; the planner
    /// takes <see cref="SmallReserve"/> before it takes a layer off the GPU.</summary>
    public const int DefaultReserve = 4096, SmallReserve = 1024;

    /// <summary>Rows free after a move.</summary>
    public static int Gap => ForTest.Value?.Gap ?? 1024;

    /// <summary>Origin and the storage are multiples of this: DirectML's cache range starts at one, so a trimmed layer
    /// gives it the ranges an untrimmed one does.</summary>
    public const int Step = 4;

    /// <summary>Tests: the reserve and gap of layers created in this async flow, so small models drop rows.</summary>
    internal static readonly AsyncLocal<(int Reserve, int Gap)?> ForTest = new();

    private readonly int _capacity, _gap;

    /// <summary>The keys a query reads, its own included; 0: all.</summary>
    public int Window { get; }

    /// <summary>Rows the storage holds at most.</summary>
    public int Rows { get; }

    /// <summary>The position in slot 0.</summary>
    public int Origin { get; private set; }

    public KvWindow(int capacity, int window, int reserve = DefaultReserve)
    {
        _capacity = capacity;
        _gap = Gap;
        Window = window;
        Rows = RowsFor(capacity, window, reserve);
    }

    /// <summary>The first key a query at <paramref name="pos"/> reads, and so the first of a batch that starts there: its
    /// own is the last of the <paramref name="window"/>'s (0: no window, it reads from 0). In positions or in slots.</summary>
    public static int FirstKey(int pos, int window) => window > 0 ? Math.Max(0, pos - (window - 1)) : 0;

    /// <summary>The keys a query at <paramref name="pos"/> reads, its own included.</summary>
    public static int KeysAt(int pos, int window) => pos + 1 - FirstKey(pos, window);

    /// <summary>Rows of a layer in a session of <paramref name="capacity"/> positions.</summary>
    public static int RowsFor(int capacity, int window, int reserve) =>
        window > 0
            ? (int)Math.Min(capacity, ((long)window + (ForTest.Value?.Reserve ?? reserve) + Gap + Step - 1) / Step * Step)
            : capacity;

    /// <summary>The largest batch that always fits beside the window of its first token.</summary>
    public int MaxBatch => MaxBatchOf(_capacity, Window, Rows);

    /// <summary><see cref="MaxBatch"/> of a layer in a session of <paramref name="capacity"/> positions.</summary>
    public static int MaxBatchFor(int capacity, int window, int reserve) =>
        MaxBatchOf(capacity, window, RowsFor(capacity, window, reserve));

    private static int MaxBatchOf(int capacity, int window, int rows) =>
        rows == capacity ? int.MaxValue : rows - (window - 1) - (Step - 1);

    /// <summary>The Origin a batch of <paramref name="n"/> tokens at <paramref name="pos0"/> needs: the current one while
    /// the batch fits, else one that leaves the gap free after it, but never past the first key it reads.</summary>
    public int Next(int pos0, int n)
    {
        if (pos0 + n - Origin <= Rows)
        {
            return Origin;
        }
        int next = Math.Min(pos0 + n - Rows + _gap, FirstKey(pos0, Window));
        next -= next % Step;
        if (next <= Origin || pos0 + n - next > Rows)
        {
            throw new InvalidOperationException(
                $"{n} tokens at {pos0} do not fit {Rows} rows from {Origin} with a window of {Window}");
        }
        return next;
    }

    /// <summary>The shortest length above 0 the layer can go back to (0: any).</summary>
    public int MinLength => Origin == 0 ? 0 : Origin + Window - 1;

    /// <summary>The rows of <paramref name="state"/> this layer takes over, K and V: all of them, or the newest that fit it
    /// (a state saved with a longer reserve, or a whole prefix from disk). Slot 0 is theirs from here on.</summary>
    public (ReadOnlyMemory<byte> K, ReadOnlyMemory<byte> V) Load(KvLayerState state, int capacity, int kRowBytes, int vRowBytes)
    {
        if (state.Length > capacity || (state.Start > 0 && Window == 0))
        {
            throw new InvalidOperationException("Not the state of a KV layer of this capacity and window");
        }
        (byte[] k, byte[] v) = state.Rows(kRowBytes, vRowBytes);
        Origin = LoadOrigin(state.Start, state.Length);
        int skip = Origin - state.Start;
        return (k.AsMemory(skip * kRowBytes), v.AsMemory(skip * vRowBytes));
    }

    /// <summary>The Origin of a layer that takes over rows [<paramref name="start"/>, <paramref name="length"/>) of a saved
    /// state: <paramref name="start"/> when they fit, else the newest that leave the gap free.</summary>
    private int LoadOrigin(int start, int length)
    {
        if (length - start <= Rows)
        {
            return start;
        }
        int next = Math.Min(length - Rows + _gap, FirstKey(length, Window));
        return next - next % Step;
    }

    /// <summary>The Origin for loading the rows [<paramref name="first"/>, <paramref name="end"/>) after those before them
    /// (<see cref="IKvLayer.LoadRows"/>): the current one while they fit, else one that leaves the gap free and keeps the
    /// window of the token at <paramref name="end"/>. Throws when rows before <paramref name="first"/> would have to move
    /// along: no layer writes such a range (the reserve would have to shrink between a write and its restore).</summary>
    public int OriginForRows(int first, int end)
    {
        int next = Window == 0 || end > _capacity ? Origin : LoadOrigin(Origin, end);
        return next == Origin || next >= first ? next
            : throw new InvalidOperationException($"the rows [{first}, {end}) do not fit {Rows} rows beside those from {next} on");
    }

    /// <summary>The caller's storage now starts at <paramref name="origin"/>.</summary>
    public void MoveTo(int origin) => Origin = origin;

    /// <summary>The longest length not above <paramref name="length"/> the layer can go back to: the next token's window must
    /// be there.</summary>
    public int RestorableLength(int length) => Holds(length) ? length : 0;

    private bool Holds(int length) => Origin <= FirstKey(length, Window);

    /// <summary>Drops the positions from <paramref name="length"/> on.</summary>
    public void Truncate(int length)
    {
        if (length == 0)
        {
            Origin = 0;
        }
        else if (!Holds(length))
        {
            throw new InvalidOperationException($"length {length} needs rows before {Origin}, which the layer dropped");
        }
    }

    /// <summary>The slot of <paramref name="pos0"/> for a batch of <paramref name="n"/> tokens there; throws unless the rows
    /// it reads and writes are in the storage of <paramref name="rows"/> rows.</summary>
    public int Slot(int pos0, int n, int rows)
    {
        if (!Holds(pos0))
        {
            throw new InvalidOperationException($"a batch at {pos0} reads rows before {Origin}, which the layer dropped");
        }
        if (pos0 + n - Origin > rows)
        {
            throw new InvalidOperationException(
                $"KV cache overflow: positions [{pos0}, {pos0 + n}) exceed the {rows} rows from {Origin} (KvCache.Stage makes room)");
        }
        return pos0 - Origin;
    }

    /// <summary>The slot of <paramref name="first"/> for a copy of the rows [<paramref name="first"/>,
    /// <paramref name="end"/>); throws unless the storage of <paramref name="rows"/> rows has them all.</summary>
    public int SlotOfRange(int first, int end, int rows)
    {
        if (first < Origin || end < first || end - Origin > rows)
        {
            throw new InvalidOperationException($"rows [{first}, {end}) are not in the {rows} rows from {Origin}");
        }
        return first - Origin;
    }
}
