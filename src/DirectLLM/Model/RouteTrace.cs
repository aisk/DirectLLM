using System.Buffers.Binary;
using System.Text;

namespace DirectLLM.Model;

/// <summary>What kind of forward pass a routing trace record belongs to.</summary>
internal enum RoutePhase : byte
{
    /// <summary>A prompt batch (also a one-token prompt).</summary>
    Prefill = 0,

    /// <summary>A decode step of one token.</summary>
    Decode = 1,

    /// <summary>A speculative verify: a decode batch of 2 to 4 rows.</summary>
    Verify = 2,
}

/// <summary>What the engine did with one routed (token, expert) pair of a traced batch.</summary>
internal enum RouteDecision : byte
{
    /// <summary>Found in the VRAM expert cache and computed on the GPU.</summary>
    Hit = 0,

    /// <summary>Not cached: computed on the CPU (the Cpu miss policy, or no slot left).</summary>
    Cpu = 1,

    /// <summary>Not cached: uploaded into a slot in this batch and computed on the GPU (the Upload miss policy).</summary>
    Upload = 2,

    /// <summary>Resident experts: no cache.</summary>
    Resident = 3,

    /// <summary>Every expert of the layer runs on the CPU: a CPU layer, or the Cpu expert mode.</summary>
    CpuLayer = 4,
}

/// <summary>Record types of a routing trace file (<see cref="RouteTraceWriter"/>).</summary>
internal enum RouteTraceRecord : byte
{
    Cache = 1,
    Step = 2,
    Batch = 3,
    Commit = 4,
    Reset = 5,
    PageDrop = 6,
    PageAdd = 7,
    Invalidate = 8,
    Stats = 9,
}

/// <summary>Flags of a batch record.</summary>
[Flags]
internal enum RouteBatchFlags : byte
{
    None = 0,

    /// <summary>The routing weights follow the ids (decode and verify rows).</summary>
    Weights = 1,

    /// <summary>A <see cref="RouteDecision"/> per pair follows.</summary>
    Decisions = 2,

    /// <summary>The batch went through the VRAM expert cache.</summary>
    Cache = 4,

    /// <summary>Mapped decode: the GPU found the hits in its slot map, misses ran on the CPU.</summary>
    Mapped = 8,

    /// <summary>A later sub-batch of a super-batch that kept the earlier sub-batches' pins (and committed no
    /// background upload).</summary>
    KeepPins = 16,

    /// <summary>The batch's misses follow the Upload policy (else Cpu).</summary>
    UploadPolicy = 32,

    /// <summary>The batch ran the grouped expert GEMM (and, with <see cref="UploadPolicy"/>, in passes).</summary>
    Gemm = 64,
}

/// <summary>A routing trace (debug key <c>route-trace</c>): per MoE layer and batch the routed experts, their weights,
/// the phase and what the engine decided for each (cache hit, CPU, upload), plus the expert cache's own events, so
/// <c>dllm dev expert-sim</c> can replay a run against other cache policies.
///
/// File layout, little-endian. Header: the magic <c>DLRT</c>, u16 version (<see cref="Version"/>), u16 trunk layers,
/// u16 experts, u16 experts per token (k), three strings (architecture, model name, file name; each u16 byte count and
/// UTF-8), i64 Unix time in ms. Then records, each a u8 <see cref="RouteTraceRecord"/> and its fields:
/// <list type="bullet">
/// <item>Cache (once per GPU MoE state, also after a rebuild): u8 expert mode (0 cpu, 1 resident, 2 cache), u32 slots,
/// u16 per-layer partitions (0: one global LRU), u16 GPU layers, u8 decode / prefill / verify miss policy (0 upload,
/// 1 cpu), u16 scan-min tokens, u16 GEMM-min tokens, u16 background uploads per layer and row, u32 decode steps after
/// which no background upload starts (0: none), u8 decode-bound; from version 2 f32 admission half-life in decode
/// tokens (0: no admission, <see cref="Gpu.ExpertAdmission"/>) and f32 its prompt weight.</item>
/// <item>Step (at layer 0 of each forward pass or super-batch): u8 <see cref="RoutePhase"/>, u32 tokens.</item>
/// <item>Batch: u8 phase, u16 layer, u16 rows, u16 sub-batch, u8 <see cref="RouteBatchFlags"/>, u16 ids
/// [rows x k], with Weights fp16 weights [rows x k], with Decisions u8 <see cref="RouteDecision"/> [rows x k], u8
/// count and u16 experts of the background uploads the batch started, u8 count and u16 experts the CPU warmer
/// predicted for the layer (decode, those not in VRAM).</item>
/// <item>Commit (a background upload entered the cache): u16 layer, u16 expert, u8 cold (1: the hot-expert preload's,
/// into a free slot at the LRU end).</item>
/// <item>Reset (the cache forgot everything). PageDrop / PageAdd: u32 first global slot, u32 slots.
/// Invalidate: u16 layer, u16 expert.</item>
/// <item>Stats (when the GPU MoE state is released): i64 hits, misses, CPU experts, uploaded bytes, tokens of the
/// engine's <see cref="ExpertStats"/> since the state was built.</item>
/// </list></summary>
internal static class RouteTrace
{
    public const uint Magic = 0x54524C44; // "DLRT"
    public const ushort Version = 2;
}

/// <summary>Writes a routing trace (<see cref="RouteTrace"/>): records go into a 1 MiB buffer that a background task
/// writes out when it fills, so a forward pass only copies a few hundred bytes per layer. Thread-safe.</summary>
internal sealed class RouteTraceWriter : IDisposable
{
    private const int BufferBytes = 1 << 20;
    private readonly FileStream _file;
    private readonly object _lock = new();
    private readonly Action<string>? _log;
    private byte[] _buf = new byte[BufferBytes];
    private int _len;
    private Task _writes = Task.CompletedTask;
    private bool _disposed;

    public RouteTraceWriter(string path, ModelConfig config, string fileName, Action<string>? log = null)
    {
        Path = System.IO.Path.GetFullPath(path);
        _log = log;
        _file = new FileStream(Path, FileMode.Create, FileAccess.Write, FileShare.Read, 1, FileOptions.None);
        Layers = config.LayerCount;
        K = config.ExpertUsedCount;
        Experts = config.ExpertCount;
        lock (_lock)
        {
            Span<byte> s = Reserve(10);
            BinaryPrimitives.WriteUInt32LittleEndian(s, RouteTrace.Magic);
            BinaryPrimitives.WriteUInt16LittleEndian(s[4..], RouteTrace.Version);
            BinaryPrimitives.WriteUInt16LittleEndian(s[6..], (ushort)config.LayerCount);
            BinaryPrimitives.WriteUInt16LittleEndian(s[8..], (ushort)config.ExpertCount);
            U16((ushort)config.ExpertUsedCount);
            Str(config.Architecture);
            Str(config.Name);
            Str(fileName);
            I64(DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
        }
    }

    public string Path { get; }
    public int Layers { get; }
    public int Experts { get; }
    public int K { get; }

    /// <summary>The expert cache of a GPU MoE state that was just built.</summary>
    public void Cache(byte mode, int slots, int partitions, int gpuLayers, byte decodeMiss, byte prefillMiss,
        byte verifyMiss, int scanMinTokens, int gemmMinTokens, int uploadsPerLayer, int uploadsStop, byte decodeBound,
        double admitHalfLife, double admitPromptWeight)
    {
        lock (_lock)
        {
            Type(RouteTraceRecord.Cache);
            U8(mode);
            U32((uint)slots);
            U16((ushort)partitions);
            U16((ushort)gpuLayers);
            U8(decodeMiss);
            U8(prefillMiss);
            U8(verifyMiss);
            U16((ushort)Math.Min(scanMinTokens, ushort.MaxValue));
            U16((ushort)Math.Min(gemmMinTokens, ushort.MaxValue));
            U16((ushort)Math.Min(uploadsPerLayer, ushort.MaxValue));
            U32((uint)Math.Max(0, uploadsStop));
            U8(decodeBound);
            F32((float)admitHalfLife);
            F32((float)admitPromptWeight);
        }
    }

    /// <summary>A forward pass (or a super-batch) of <paramref name="tokens"/> tokens starts.</summary>
    public void Step(RoutePhase phase, int tokens)
    {
        lock (_lock)
        {
            Type(RouteTraceRecord.Step);
            U8((byte)phase);
            U32((uint)tokens);
        }
    }

    /// <summary>One MoE layer batch: <paramref name="ids"/> and <paramref name="weights"/> [rows x k] as routed;
    /// <paramref name="decisions"/> per pair (empty: not recorded); the experts of the background uploads it started
    /// and the warmer's prediction for it. Weights are written for decode and verify rows only.</summary>
    public void Batch(RoutePhase phase, int layer, int rows, int subBatch, RouteBatchFlags flags, ReadOnlySpan<int> ids,
        ReadOnlySpan<float> weights, ReadOnlySpan<RouteDecision> decisions, ReadOnlySpan<int> uploads,
        ReadOnlySpan<int> predicted)
    {
        int pairs = rows * K;
        bool withWeights = phase != RoutePhase.Prefill && weights.Length >= pairs;
        flags = flags & ~(RouteBatchFlags.Weights | RouteBatchFlags.Decisions)
                | (withWeights ? RouteBatchFlags.Weights : 0)
                | (decisions.Length >= pairs ? RouteBatchFlags.Decisions : 0);
        int nUp = Math.Min(uploads.Length, byte.MaxValue), nPred = Math.Min(predicted.Length, byte.MaxValue);
        lock (_lock)
        {
            Type(RouteTraceRecord.Batch);
            U8((byte)phase);
            U16((ushort)layer);
            U16((ushort)rows);
            U16((ushort)subBatch);
            U8((byte)flags);
            Span<byte> s = Reserve(pairs * 2);
            for (int p = 0; p < pairs; p++)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(s[(2 * p)..], (ushort)ids[p]);
            }
            if (withWeights)
            {
                s = Reserve(pairs * 2);
                for (int p = 0; p < pairs; p++)
                {
                    BinaryPrimitives.WriteHalfLittleEndian(s[(2 * p)..], (Half)weights[p]);
                }
            }
            if ((flags & RouteBatchFlags.Decisions) != 0)
            {
                s = Reserve(pairs);
                for (int p = 0; p < pairs; p++)
                {
                    s[p] = (byte)decisions[p];
                }
            }
            U8((byte)nUp);
            for (int i = 0; i < nUp; i++)
            {
                U16((ushort)uploads[i]);
            }
            U8((byte)nPred);
            for (int i = 0; i < nPred; i++)
            {
                U16((ushort)predicted[i]);
            }
        }
    }

    /// <summary>A background upload of (<paramref name="layer"/>, <paramref name="expert"/>) entered the cache.</summary>
    public void Commit(int layer, int expert, bool cold)
    {
        lock (_lock)
        {
            Type(RouteTraceRecord.Commit);
            U16((ushort)layer);
            U16((ushort)expert);
            U8(cold ? (byte)1 : (byte)0);
        }
    }

    public void Reset()
    {
        lock (_lock)
        {
            Type(RouteTraceRecord.Reset);
        }
    }

    /// <summary>A cache page of <paramref name="count"/> slots from global slot <paramref name="first"/> was released
    /// (<paramref name="add"/> false) or allocated again.</summary>
    public void Page(bool add, int first, int count)
    {
        lock (_lock)
        {
            Type(add ? RouteTraceRecord.PageAdd : RouteTraceRecord.PageDrop);
            U32((uint)first);
            U32((uint)count);
        }
    }

    public void Invalidate(int layer, int expert)
    {
        lock (_lock)
        {
            Type(RouteTraceRecord.Invalidate);
            U16((ushort)layer);
            U16((ushort)expert);
        }
    }

    public void Stats(ExpertStats stats)
    {
        lock (_lock)
        {
            Type(RouteTraceRecord.Stats);
            I64(stats.Hits);
            I64(stats.Misses);
            I64(stats.CpuExperts);
            I64(stats.UploadedBytes);
            I64(stats.Tokens);
        }
    }

    /// <summary>Writes out what is buffered and waits for it.</summary>
    public void Flush()
    {
        Task writes;
        lock (_lock)
        {
            Submit();
            writes = _writes;
        }
        writes.GetAwaiter().GetResult();
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            Submit();
        }
        try
        {
            _writes.GetAwaiter().GetResult();
            _file.Flush();
        }
        catch (IOException e)
        {
            _log?.Invoke($"warning: route trace {Path}: {e.Message}");
        }
        finally
        {
            _file.Dispose();
        }
    }

    /// <summary>Hands the buffer to the background writer (under the lock).</summary>
    private void Submit()
    {
        if (_len == 0)
        {
            return;
        }
        byte[] full = _buf;
        int n = _len;
        _buf = new byte[BufferBytes];
        _len = 0;
        FileStream file = _file;
        _writes = _writes.ContinueWith(t =>
        {
            t.GetAwaiter().GetResult(); // a failed write fails the ones after it
            file.Write(full, 0, n);
        }, CancellationToken.None, TaskContinuationOptions.None, TaskScheduler.Default);
    }

    private Span<byte> Reserve(int bytes)
    {
        if (_disposed)
        {
            return new byte[bytes]; // a late record (a model released after the engine's trace): dropped
        }
        if (_len + bytes > _buf.Length)
        {
            Submit();
            if (bytes > _buf.Length)
            {
                _buf = new byte[bytes];
            }
        }
        Span<byte> s = _buf.AsSpan(_len, bytes);
        _len += bytes;
        return s;
    }

    private void Type(RouteTraceRecord type) => U8((byte)type);

    private void U8(byte v) => Reserve(1)[0] = v;

    private void U16(ushort v) => BinaryPrimitives.WriteUInt16LittleEndian(Reserve(2), v);

    private void U32(uint v) => BinaryPrimitives.WriteUInt32LittleEndian(Reserve(4), v);

    private void I64(long v) => BinaryPrimitives.WriteInt64LittleEndian(Reserve(8), v);

    private void F32(float v) => BinaryPrimitives.WriteSingleLittleEndian(Reserve(4), v);

    private void Str(string s)
    {
        byte[] b = Encoding.UTF8.GetBytes(s);
        int n = Math.Min(b.Length, ushort.MaxValue);
        U16((ushort)n);
        b.AsSpan(0, n).CopyTo(Reserve(n));
    }
}

/// <summary>The header of a routing trace.</summary>
internal sealed record RouteTraceHeader(int Layers, int Experts, int K, string Architecture, string Name, string File,
    DateTimeOffset Time);

/// <summary>A record of a routing trace (<see cref="RouteTrace"/>).</summary>
internal abstract record RouteTraceEvent;

/// <summary>The expert cache of a GPU MoE state (see the Cache record of <see cref="RouteTrace"/>).</summary>
internal sealed record RouteCacheEvent(byte Mode, int Slots, int Partitions, int GpuLayers, byte DecodeMiss,
    byte PrefillMiss, byte VerifyMiss, int ScanMinTokens, int GemmMinTokens, int UploadsPerLayer, int UploadsStop,
    byte DecodeBound, double AdmitHalfLife = 0, double AdmitPromptWeight = 0) : RouteTraceEvent
{
    /// <summary>Expert mode Cache (2): the cache serves decode.</summary>
    public bool CacheMode => Mode == 2;
}

internal sealed record RouteStepEvent(RoutePhase Phase, int Tokens) : RouteTraceEvent;

/// <summary>One MoE layer batch. <see cref="Ids"/> [rows x k]; <see cref="Weights"/> and <see cref="Decisions"/> null
/// when not recorded.</summary>
internal sealed record RouteBatchEvent(RoutePhase Phase, int Layer, int Rows, int SubBatch, RouteBatchFlags Flags,
    ushort[] Ids, float[]? Weights, RouteDecision[]? Decisions, ushort[] Uploads, ushort[] Predicted) : RouteTraceEvent
{
    public bool Has(RouteBatchFlags flag) => (Flags & flag) == flag;
}

internal sealed record RouteCommitEvent(int Layer, int Expert, bool Cold) : RouteTraceEvent;

internal sealed record RouteResetEvent : RouteTraceEvent;

internal sealed record RoutePageEvent(bool Add, int First, int Count) : RouteTraceEvent;

internal sealed record RouteInvalidateEvent(int Layer, int Expert) : RouteTraceEvent;

internal sealed record RouteStatsEvent(long Hits, long Misses, long CpuExperts, long UploadedBytes, long Tokens)
    : RouteTraceEvent;

/// <summary>Reads a routing trace written by <see cref="RouteTraceWriter"/>. A file cut short (a process that did
/// not exit cleanly) ends at its last whole record.</summary>
internal sealed class RouteTraceReader
{
    public RouteTraceHeader Header { get; }
    public IReadOnlyList<RouteTraceEvent> Events { get; }

    /// <summary>Whether the file ended inside a record.</summary>
    public bool Truncated { get; }

    private RouteTraceReader(RouteTraceHeader header, List<RouteTraceEvent> events, bool truncated)
    {
        Header = header;
        Events = events;
        Truncated = truncated;
    }

    public static RouteTraceReader Read(string path) => Parse(File.ReadAllBytes(path));

    public static RouteTraceReader Parse(byte[] data)
    {
        int at = 0;
        ReadOnlySpan<byte> d = data;
        if (d.Length < 10 || BinaryPrimitives.ReadUInt32LittleEndian(d) != RouteTrace.Magic)
        {
            throw new InvalidDataException("not a DirectLLM routing trace (no DLRT magic)");
        }
        ushort version = BinaryPrimitives.ReadUInt16LittleEndian(d[4..]);
        if (version is < 1 or > RouteTrace.Version)
        {
            throw new InvalidDataException($"routing trace version {version}; this build reads {RouteTrace.Version}");
        }
        at = 6;
        int layers = U16(d, ref at), experts = U16(d, ref at), k = U16(d, ref at);
        string arch = Str(d, ref at), name = Str(d, ref at), file = Str(d, ref at);
        long time = I64(d, ref at);
        var header = new RouteTraceHeader(layers, experts, k, arch, name, file, DateTimeOffset.FromUnixTimeMilliseconds(time));
        var events = new List<RouteTraceEvent>();
        bool truncated = false;
        while (at < d.Length)
        {
            int start = at;
            try
            {
                events.Add(ReadEvent(d, ref at, k, version));
            }
            catch (IndexOutOfRangeException)
            {
                truncated = true;
                at = start;
                break;
            }
            catch (ArgumentOutOfRangeException)
            {
                truncated = true;
                at = start;
                break;
            }
        }
        return new RouteTraceReader(header, events, truncated);
    }

    private static RouteTraceEvent ReadEvent(ReadOnlySpan<byte> d, ref int at, int k, int version)
    {
        var type = (RouteTraceRecord)d[at++];
        switch (type)
        {
            case RouteTraceRecord.Cache:
            {
                var cache = new RouteCacheEvent(d[at++], (int)U32(d, ref at), U16(d, ref at), U16(d, ref at), d[at++],
                    d[at++], d[at++], U16(d, ref at), U16(d, ref at), U16(d, ref at), (int)U32(d, ref at), d[at++]);
                return version < 2 ? cache : cache with { AdmitHalfLife = F32(d, ref at), AdmitPromptWeight = F32(d, ref at) };
            }
            case RouteTraceRecord.Step:
                return new RouteStepEvent((RoutePhase)d[at++], (int)U32(d, ref at));
            case RouteTraceRecord.Batch:
            {
                var phase = (RoutePhase)d[at++];
                int layer = U16(d, ref at), rows = U16(d, ref at), sub = U16(d, ref at);
                var flags = (RouteBatchFlags)d[at++];
                int pairs = rows * k;
                var ids = new ushort[pairs];
                for (int p = 0; p < pairs; p++)
                {
                    ids[p] = (ushort)U16(d, ref at);
                }
                float[]? weights = null;
                if ((flags & RouteBatchFlags.Weights) != 0)
                {
                    weights = new float[pairs];
                    for (int p = 0; p < pairs; p++)
                    {
                        weights[p] = (float)BinaryPrimitives.ReadHalfLittleEndian(d.Slice(at, 2));
                        at += 2;
                    }
                }
                RouteDecision[]? decisions = null;
                if ((flags & RouteBatchFlags.Decisions) != 0)
                {
                    decisions = new RouteDecision[pairs];
                    for (int p = 0; p < pairs; p++)
                    {
                        decisions[p] = (RouteDecision)d[at + p];
                    }
                    at += pairs;
                }
                var uploads = new ushort[d[at++]];
                for (int i = 0; i < uploads.Length; i++)
                {
                    uploads[i] = (ushort)U16(d, ref at);
                }
                var predicted = new ushort[d[at++]];
                for (int i = 0; i < predicted.Length; i++)
                {
                    predicted[i] = (ushort)U16(d, ref at);
                }
                return new RouteBatchEvent(phase, layer, rows, sub, flags, ids, weights, decisions, uploads, predicted);
            }
            case RouteTraceRecord.Commit:
                return new RouteCommitEvent(U16(d, ref at), U16(d, ref at), d[at++] != 0);
            case RouteTraceRecord.Reset:
                return new RouteResetEvent();
            case RouteTraceRecord.PageDrop:
            case RouteTraceRecord.PageAdd:
                return new RoutePageEvent(type == RouteTraceRecord.PageAdd, (int)U32(d, ref at), (int)U32(d, ref at));
            case RouteTraceRecord.Invalidate:
                return new RouteInvalidateEvent(U16(d, ref at), U16(d, ref at));
            case RouteTraceRecord.Stats:
                return new RouteStatsEvent(I64(d, ref at), I64(d, ref at), I64(d, ref at), I64(d, ref at), I64(d, ref at));
            default:
                throw new InvalidDataException($"unknown routing trace record {(byte)type} at byte {at - 1}");
        }
    }

    private static int U16(ReadOnlySpan<byte> d, ref int at)
    {
        int v = BinaryPrimitives.ReadUInt16LittleEndian(d.Slice(at, 2));
        at += 2;
        return v;
    }

    private static uint U32(ReadOnlySpan<byte> d, ref int at)
    {
        uint v = BinaryPrimitives.ReadUInt32LittleEndian(d.Slice(at, 4));
        at += 4;
        return v;
    }

    private static float F32(ReadOnlySpan<byte> d, ref int at)
    {
        float v = BinaryPrimitives.ReadSingleLittleEndian(d.Slice(at, 4));
        at += 4;
        return v;
    }

    private static long I64(ReadOnlySpan<byte> d, ref int at)
    {
        long v = BinaryPrimitives.ReadInt64LittleEndian(d.Slice(at, 8));
        at += 8;
        return v;
    }

    private static string Str(ReadOnlySpan<byte> d, ref int at)
    {
        int n = U16(d, ref at);
        string s = Encoding.UTF8.GetString(d.Slice(at, n));
        at += n;
        return s;
    }
}
