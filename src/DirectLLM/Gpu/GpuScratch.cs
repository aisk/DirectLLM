namespace DirectLLM.Gpu;

/// <summary>One VRAM scratch buffer a GPU block, body or wrapper declares: its name and its bytes for a batch of up
/// to maxBatch tokens and sessions of up to context tokens. Buffers are shared by name: two parts that declare the
/// same name (the gated attention's [q | gate] and the DeltaNet q|k|v|z projection, both "qkvz") get one buffer of the
/// larger size. A buffer that <see cref="GrowsWithContext"/> is allocated when the first session needs it and grown
/// for larger ones (<see cref="GpuScratchPool.Grow"/>); the others are allocated with the pool.</summary>
internal sealed record ScratchBuffer(string Name, Func<int, int, ulong> Bytes, bool GrowsWithContext = false)
{
    /// <summary><paramref name="floats"/> fp32 values per token of the batch.</summary>
    public static ScratchBuffer PerToken(string name, long floats) =>
        new(name, (batch, _) => (ulong)Math.Max(1, batch) * (ulong)Math.Max(1, floats) * 4);

    /// <summary>Bytes that depend on the batch only.</summary>
    public static ScratchBuffer OfBatch(string name, Func<int, ulong> bytes) =>
        new(name, (batch, _) => bytes(Math.Max(1, batch)));

    /// <summary>Bytes that also depend on the session context (grown at session creation).</summary>
    public static ScratchBuffer OfContext(string name, Func<int, int, ulong> bytes) =>
        new(name, (batch, context) => bytes(Math.Max(1, batch), Math.Max(1, context)), GrowsWithContext: true);

    /// <summary>The declarations merged by name: each name once, at the largest size any declaration asks for.</summary>
    public static IReadOnlyList<ScratchBuffer> Union(IEnumerable<ScratchBuffer> declarations) =>
        declarations.GroupBy(d => d.Name).Select(g =>
        {
            ScratchBuffer[] all = g.ToArray();
            return all.Length == 1
                ? all[0]
                : new ScratchBuffer(g.Key, (b, c) => all.Max(d => d.Bytes(b, c)), all.Any(d => d.GrowsWithContext));
        }).ToArray();

    /// <summary>VRAM of the pool of <paramref name="declarations"/> for a batch of <paramref name="maxBatch"/> and
    /// sessions of <paramref name="context"/> tokens: what <see cref="GpuScratchPool"/> allocates (plus the 16-byte
    /// rounding of each buffer).</summary>
    public static ulong TotalBytes(IEnumerable<ScratchBuffer> declarations, int maxBatch, int context) =>
        Union(declarations).Aggregate(0UL, (s, d) => s + ((d.Bytes(maxBatch, context) + 15) & ~15UL));
}

/// <summary>Names of the scratch buffers more than one part shares (the rest are named where they are declared).</summary>
internal static class ScratchNames
{
    public const string Hidden = "hidden", Norm = "norm";
    public const string Q = "q", K = "k", V = "v", Att = "att", Partials = "attn-partials", Rope = "rope", KvMove = "kv-move", KvPack = "kv-pack", GemmQ8 = "gemm-q8";
    public const string Gate = "gate", Up = "up";
    public const string Qkvz = "qkvz", AttGate = "att-gate", PostNorm = "post-norm";
    public const string HcXn = "hc-xn", HcGate = "hc-gate", HcDown = "hc-down", HcLo = "hc-lo", Y = "hc-y";
    public const string HcDownFfn = "hc-down-ffn", HcScale = "hc-scale";
}

/// <summary>The scratch buffers of one <see cref="GpuBackend"/>, allocated from the union of the declarations of the
/// parts the model is built from (the architecture's <c>GpuScratch</c>), so the planner's scratch figure
/// (<see cref="ScratchBuffer.TotalBytes"/>) and the allocation come from the same list.</summary>
/// <summary>One buffer of <see cref="GpuScratchPool"/>: the current buffer (null until a buffer that grows with the
/// context is first sized) and the context it was sized for.</summary>
internal class ScratchSlot
{
    public GpuBuffer? Buffer { get; internal set; }
    public int Context { get; internal set; }
}

internal sealed class GpuScratchPool : IDisposable
{
    private readonly GpuDevice _device;
    private readonly int _maxBatch;
    private readonly Dictionary<string, Entry> _entries = new();

    private sealed class Entry(ScratchBuffer declaration) : ScratchSlot
    {
        public ScratchBuffer Declaration { get; } = declaration;
    }

    public GpuScratchPool(GpuDevice device, IEnumerable<ScratchBuffer> declarations, int maxBatch)
    {
        _device = device;
        _maxBatch = Math.Max(1, maxBatch);
        foreach (ScratchBuffer d in ScratchBuffer.Union(declarations))
        {
            _entries.Add(d.Name, new Entry(d));
        }
    }

    /// <summary>Whether a part declared <paramref name="name"/>.</summary>
    public bool Contains(string name) => _entries.ContainsKey(name);

    /// <summary>The buffer <paramref name="name"/>: allocated by the first part that asks for it (so each buffer is
    /// created where its part is built, in load order), or grown by <see cref="Grow"/>.</summary>
    public GpuBuffer this[string name] => Resolve(name)?.Buffer ??
        throw new InvalidOperationException(_entries.ContainsKey(name)
            ? $"scratch buffer '{name}' grows with the context and has not been sized yet (Grow)"
            : $"no part of this model declared the scratch buffer '{name}'");

    private Entry? Find(string name) => _entries.GetValueOrDefault(name);

    private Entry? Resolve(string name)
    {
        Entry? e = Find(name);
        if (e is { Buffer: null, Declaration.GrowsWithContext: false })
        {
            e.Buffer = _device.CreateBuffer(e.Declaration.Bytes(_maxBatch, 0), GpuBufferKind.Device, name);
        }
        return e;
    }

    /// <summary>The slot of buffer <paramref name="name"/>, resolved once by the part that records with it: a buffer
    /// that grows with the context is replaced in the slot (<see cref="Grow"/>), so the record path reads a field
    /// instead of looking the name up.</summary>
    public ScratchSlot Slot(string name) => Find(name) ??
        throw new InvalidOperationException($"no part of this model declared the scratch buffer '{name}'");


    /// <summary>Sizes buffer <paramref name="name"/> for sessions of <paramref name="context"/> tokens: allocated, or
    /// replaced by a larger one (<paramref name="replaced"/>; the old one is released once the GPU is done with it).
    /// A smaller context keeps the buffer.</summary>
    public GpuBuffer Grow(string name, int context, out bool replaced)
    {
        Entry e = Find(name) ?? throw new InvalidOperationException($"no part of this model declared the scratch buffer '{name}'");
        replaced = false;
        if (e.Buffer is null || (e.Declaration.GrowsWithContext && context > e.Context))
        {
            GpuBuffer next = _device.CreateBuffer(e.Declaration.Bytes(_maxBatch, context), GpuBufferKind.Device, name);
            e.Buffer?.Dispose();
            e.Buffer = next;
            e.Context = context;
            replaced = true;
        }
        return e.Buffer;
    }

    /// <summary>Device bytes allocated now.</summary>
    public ulong AllocatedBytes => _entries.Values.Aggregate(0UL, (s, e) => s + (e.Buffer?.Size ?? 0));

    public void Dispose()
    {
        foreach (Entry e in _entries.Values)
        {
            e.Buffer?.Dispose();
            e.Buffer = null;
        }
    }
}
