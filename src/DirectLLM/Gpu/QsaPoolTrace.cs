using System.Globalization;
using System.Text;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The pools one token of a QSA layer selected (ascending), without its incomplete pool.</summary>
internal readonly record struct QsaRow(int Position, int[] Pools);

/// <summary>How a decode run reuses the pools a QSA layer selects (<see cref="QsaPoolTrace.Analyze"/>); shares are means over the
/// run's tokens.</summary>
internal sealed record QsaReuse
{
    public int From { get; init; }
    public int Tokens { get; init; }
    /// <summary>Complete pools the run's last token saw, and the mean of the pools a token selected.</summary>
    public int Pools { get; init; }
    public double Selected { get; init; }
    /// <summary>Share of a token's pools the token before, or any of the last 16 or 64 tokens, selected.</summary>
    public double Last1 { get; init; }
    public double Last16 { get; init; }
    public double Last64 { get; init; }
    /// <summary>Different pools selected over the run.</summary>
    public int Touched { get; init; }
    /// <summary>Per tier size (<see cref="QsaPoolTrace.Tiers"/>): the share of the selections an LRU tier holds, and the
    /// best fixed set of that size, chosen with the run already known.</summary>
    public double[] Lru { get; init; } = [];
    public double[] Fixed { get; init; } = [];
    /// <summary>Most pools one token misses in the LRU tier, per tier size.</summary>
    public int[] WorstMiss { get; init; } = [];
}

/// <summary>Debug key <c>qsa-trace</c>: copies the cells each decode token selected (and the last rows of the prompt's
/// last batch, which warm the simulated tier) into a readback buffer, and appends one line of reuse figures per decode
/// run to a CSV file when the layer is released. Nothing is read, waited for or written while tokens run.</summary>
internal sealed unsafe class QsaPoolTrace(GpuDevice device, int layer, int stride, int ratio, int poolBytes, string path) : IDisposable
{
    public static readonly double[] Tiers = [0.125, 0.25, 0.5];
    private const int WarmRows = 64, BatchRows = 1024, MaxRows = 2 * (BatchRows + WarmRows) + 512;

    private readonly record struct Entry(int Pos0, int Rows, int Offset, Kind Kind);

    private enum Kind { Batch, Tail, Decode }

    private readonly List<Entry> _entries = [];
    private readonly GpuBuffer _rows = device.CreateBuffer((ulong)MaxRows * (ulong)stride * 4, GpuBufferKind.Readback, $"qsa-trace.{layer}");
    private int _used;
    private int _dropped;

    /// <summary>Records the copy of the selection of a batch at <paramref name="pos0"/>; every token must be past the
    /// dense range, so its row is top pools and then the incomplete one. Of a prompt two things are kept: its largest
    /// batch (the last of them), and the end of its last batch.</summary>
    public void Record(GpuBuffer selection, int n, int pos0, int sparseFrom)
    {
        if (n == 1)
        {
            Keep(Kind.Decode, _used, 1, selection, n, pos0, sparseFrom);
            return;
        }
        if (_entries.Count == 0 || _entries[^1].Kind == Kind.Decode)
        {
            int at = _used;
            if (Keep(Kind.Batch, at, BatchRows, selection, n, pos0, sparseFrom) &&
                !Keep(Kind.Tail, at + BatchRows, WarmRows, selection, n, pos0, sparseFrom))
            {
                _entries.RemoveAt(_entries.Count - 1);
            }
            return;
        }
        Entry tail = _entries[^1], batch = _entries[^2];
        _entries.RemoveRange(_entries.Count - 2, 2);
        if (Math.Min(n, BatchRows) < batch.Rows || !Keep(Kind.Batch, batch.Offset, BatchRows, selection, n, pos0, sparseFrom))
        {
            _entries.Add(batch);
        }
        Keep(Kind.Tail, tail.Offset, WarmRows, selection, n, pos0, sparseFrom);
    }

    private bool Keep(Kind kind, int at, int room, GpuBuffer selection, int n, int pos0, int sparseFrom)
    {
        int rows = Math.Min(Math.Min(n, room), pos0 + n - sparseFrom);
        if (rows <= 0 || at + room > MaxRows)
        {
            _dropped++;
            return false;
        }
        ulong rowBytes = (ulong)stride * 4;
        device.Copy(_rows, (ulong)at * rowBytes, selection, (ulong)(n - rows) * rowBytes, (ulong)rows * rowBytes);
        _entries.Add(new Entry(pos0 + n - rows, rows, at, kind));
        _used = at + room;
        return true;
    }

    /// <summary>Writes the figures and releases the buffer. Never throws: a release after a lost device or a failed run
    /// says in the file why the figures are missing.</summary>
    public void Dispose()
    {
        string text;
        try
        {
            string? why = _entries.Count == 0 ? null
                : device.IsLost ? "the device was lost"
                : _rows.Epoch == device.OpenEpoch || !device.IsComplete(_rows.LastUseFence) ? "the GPU had not finished the copies"
                : null;
            text = why is null ? Report() : $"# layer {layer}: no figures, {why}{Environment.NewLine}";
        }
        catch (Exception e)
        {
            text = $"# layer {layer}: no figures, {e.Message.ReplaceLineEndings(" ")}{Environment.NewLine}";
        }
        _rows.Dispose();
        if (text.Length == 0)
        {
            return;
        }
        try
        {
            File.AppendAllText(path, text);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            // A diagnostic: a release must not fail for it.
        }
    }

    private string Report()
    {
        var text = new StringBuilder();
        var warm = new List<QsaRow>();
        var run = new List<QsaRow>();
        void End()
        {
            if (run.Count >= 16)
            {
                text.AppendLine(Line(Analyze(warm, run, ratio)));
            }
            run.Clear();
        }
        foreach (Entry e in _entries)
        {
            if (e.Kind != Kind.Decode)
            {
                End();
                warm = [.. Enumerable.Range(0, e.Rows).Select(i => Read(e, i))];
                foreach (string line in e.Kind == Kind.Batch ? BatchLines(warm, ratio) : [])
                {
                    text.AppendLine($"batch,{layer},{line}");
                }
                continue;
            }
            if (run.Count > 0 && run[^1].Position + 1 != e.Pos0)
            {
                End();
                warm = [];
            }
            run.Add(Read(e, 0));
        }
        End();
        if (_dropped > 0)
        {
            text.AppendLine($"# layer {layer}: {_dropped} batches past the buffer were not recorded");
        }
        return text.ToString();
    }

    private QsaRow Read(Entry e, int row)
    {
        var cells = new ReadOnlySpan<uint>((uint*)_rows.MappedPointer + (long)(e.Offset + row) * stride, stride);
        int pos = e.Pos0 + row, top = stride / ratio, visible = (pos + 1) / ratio;
        var pools = new int[top];
        for (int i = 0; i < top; i++)
        {
            pools[i] = (int)(cells[i * ratio] / (uint)ratio);
            if (cells[i * ratio] % ratio != 0 || pools[i] >= visible || (i > 0 && pools[i] <= pools[i - 1]))
            {
                throw new InvalidDataException($"qsa-trace: layer {layer}, position {pos}: cell {i * ratio} is {cells[i * ratio]}");
            }
        }
        return new QsaRow(pos, pools);
    }

    private string Line(QsaReuse r) => string.Join(',', new[] { layer, r.From, r.Tokens, r.Pools }.Select(v => v.ToString(CultureInfo.InvariantCulture))
        .Concat(new[] { r.Selected, r.Last1, r.Last16, r.Last64, r.Touched }.Concat(r.Lru).Concat(r.Fixed)
            .Concat(r.WorstMiss.Select(v => (double)v)).Append(poolBytes).Select(v => v.ToString("0.#####", CultureInfo.InvariantCulture))));

    /// <summary>The reuse figures of the decode rows <paramref name="run"/> after the prompt rows
    /// <paramref name="warm"/>. The LRU tier starts with the newest pools (as the prompt wrote them), then sees the
    /// warm rows; a pool a token completes enters it as just used.</summary>
    public static QsaReuse Analyze(IReadOnlyList<QsaRow> warm, IReadOnlyList<QsaRow> run, int ratio)
    {
        var lastUse = new Dictionary<int, int>(); // pool -> position of the last token that selected it
        foreach (QsaRow row in warm)
        {
            foreach (int p in row.Pools)
            {
                lastUse[p] = row.Position;
            }
        }
        var uses = new Dictionary<int, int>();
        double selected = 0, in1 = 0, in16 = 0, in64 = 0;
        foreach (QsaRow row in run)
        {
            foreach (int p in row.Pools)
            {
                int age = lastUse.TryGetValue(p, out int at) ? row.Position - at : int.MaxValue;
                in1 += age <= 1 ? 1 : 0;
                in16 += age <= 16 ? 1 : 0;
                in64 += age <= 64 ? 1 : 0;
                lastUse[p] = row.Position;
                uses[p] = uses.GetValueOrDefault(p) + 1;
            }
            selected += row.Pools.Length;
        }
        int pools = (run[^1].Position + 1) / ratio;
        int[] counts = [.. uses.Values.OrderDescending()];
        var lru = new double[Tiers.Length];
        var best = new double[Tiers.Length];
        var worst = new int[Tiers.Length];
        for (int t = 0; t < Tiers.Length; t++)
        {
            int capacity = (int)(pools * Tiers[t]);
            best[t] = counts.Take(capacity).Sum() / selected;
            (lru[t], worst[t]) = Lru(warm, run, ratio, capacity);
        }
        return new QsaReuse
        {
            From = run[0].Position, Tokens = run.Count, Pools = pools, Selected = selected / run.Count,
            Last1 = in1 / selected, Last16 = in16 / selected, Last64 = in64 / selected, Touched = uses.Count,
            Lru = lru, Fixed = best, WorstMiss = worst,
        };
    }

    /// <summary>The different pools the tokens of a prompt batch select together, per window of 1 to all of its rows
    /// (the mean over the windows that fit): position, window, pools seen, the union, and how many of it lie outside the
    /// newest eighth, quarter and half of the pools.</summary>
    public static IEnumerable<string> BatchLines(IReadOnlyList<QsaRow> rows, int ratio)
    {
        int pools = (rows[^1].Position + 1) / ratio;
        for (int window = 1; window <= rows.Count; window *= 2)
        {
            double union = 0;
            var outside = new double[Tiers.Length];
            int windows = rows.Count / window;
            for (int w = 0; w < windows; w++)
            {
                HashSet<int> set = [.. rows.Skip(w * window).Take(window).SelectMany(r => r.Pools)];
                union += set.Count;
                for (int t = 0; t < Tiers.Length; t++)
                {
                    outside[t] += set.Count(p => p < pools * (1 - Tiers[t]));
                }
            }
            yield return string.Join(',', new[] { rows[^1].Position, window, pools, union / windows }.Concat(outside.Select(o => o / windows))
                .Select(v => v.ToString("0.#", CultureInfo.InvariantCulture)));
        }
    }

    private static (double Held, int Worst) Lru(IReadOnlyList<QsaRow> warm, IReadOnlyList<QsaRow> run, int ratio, int capacity)
    {
        var order = new LinkedList<int>(); // most recently used first
        var nodes = new Dictionary<int, LinkedListNode<int>>();
        bool Use(int pool)
        {
            bool held = nodes.Remove(pool, out LinkedListNode<int>? node);
            if (held)
            {
                order.Remove(node!);
            }
            nodes[pool] = order.AddFirst(pool);
            return held;
        }
        void Trim()
        {
            while (nodes.Count > capacity)
            {
                nodes.Remove(order.Last!.Value);
                order.RemoveLast();
            }
        }
        int seen = ((warm.Count > 0 ? warm[0] : run[0]).Position + 1) / ratio;
        for (int p = Math.Max(0, seen - capacity); p < seen; p++)
        {
            Use(p);
        }
        long hits = 0, all = 0;
        int worst = 0;
        foreach (QsaRow row in warm.Concat(run))
        {
            for (; seen < (row.Position + 1) / ratio; seen++)
            {
                Use(seen);
            }
            Trim();
            // The whole selection is looked up before anything is evicted for it.
            int held = row.Pools.Count(nodes.ContainsKey);
            foreach (int p in row.Pools)
            {
                Use(p);
            }
            Trim();
            if (row.Position >= run[0].Position)
            {
                hits += held;
                all += row.Pools.Length;
                worst = Math.Max(worst, row.Pools.Length - held);
            }
        }
        return ((double)hits / all, worst);
    }
}
