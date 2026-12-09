using System.Diagnostics;
using System.Numerics;
using SharpGen.Runtime;
using Vortice.DirectML;

namespace DirectLLM.Gpu;

/// <summary>Settings of a <see cref="DmlAttention"/>, chosen by the planner (<c>PlacementPlan</c>).</summary>
public sealed record DmlAttentionOptions
{
    /// <summary>Smallest pos0 + n (keys of the last query) of a batch that goes through DirectML.</summary>
    public int MinKeys { get; init; } = DmlAttention.DefaultMinKeys;

    /// <summary>Most query rows per DirectML pass (a power of two, at least <see cref="DmlAttention.MinRows"/>).
    /// The execution temporary grows with rows x keys, so the planner lowers it when VRAM is short.</summary>
    public int RowCap { get; init; } = DmlAttention.MaxRows;

    /// <summary>VRAM the planner reserved: execution temporary plus mask. A shape needing more runs on the own
    /// kernel instead.</summary>
    public ulong MaxBytes { get; init; } = ulong.MaxValue;

    /// <summary>KV capacity (context) the reservation was planned for; with <see cref="MaxBytes"/> the shared
    /// temporary and the mask are allocated at their planned sizes when the instance is created (at model build, so
    /// VRAM budget checks see them) and never grow (0 = no plan: they grow per shape on first use).</summary>
    public int KeyCapacity { get; init; }

    /// <summary>Binding sets per compiled shape: one per distinct binding (layer x session x query offset, see
    /// <see cref="DmlAttention.QueryOffsetsPerShape"/>).</summary>
    public int BindingSets { get; init; } = 48;

    /// <summary>Compiled shapes kept (least recently used ones are released beyond this).</summary>
    public int MaxShapes { get; init; } = DmlAttention.DefaultMaxShapes;

    /// <summary>Receives the one warning when DirectML fails and the own kernel takes over.</summary>
    public Action<string>? Log { get; init; }

    /// <summary>Descriptors a device needs for these options (per-shape binding sets of the largest graph), within
    /// the 1,000,000 a shader-visible heap may hold (beyond that shapes are released and rebuilt as needed).</summary>
    public int DescriptorCapacity =>
        (int)Math.Min(1_000_000L, (long)MaxShapes * BindingSets * DmlAttention.DescriptorsPerSet + 4096);
}

/// <summary>Causal GQA prefill attention through DirectML MultiheadAttention1 (feature level 6.3) over the fp16 KV
/// cache. Measured on the RX 6800 it is ~2.5x faster than the own split-K kernel once a pass covers 2K+ keys and
/// slower below ~1.3K (docs/reviews/dml-evaluation.md), so only long passes use it (<see cref="Applies"/>).
///
/// One graph per shape (query rows, key slots): Cast of the fp32 Q to fp16, MHA1 with a Boolean causal mask, Cast
/// of the output back to fp32. Shapes are bucketed so a long prompt compiles few of them:
/// - query rows: a power of two from <see cref="MinRows"/> to <see cref="DmlAttentionOptions.RowCap"/>
///   (<see cref="Rows"/>); a batch runs as passes of that many rows, the last one overlapping the previous (rows are
///   independent, so recomputing them is harmless) or padded into the buffers' spare rows;
/// - key slots: rounded up to <see cref="KeyBucket"/> (at least <see cref="MinKeyBucket"/>, which also skips the
///   slow 1024-key algorithm). Padded keys are masked out, but MHA1 still reads them (a masked score becomes the
///   finite filter value, and NaN or Inf in K or V poisons every row), so the caller zeroes the cache slots a batch
///   reads past its last key first (<see cref="GpuKernels"/>; they hold no valid position).
///
/// All shapes share one execution temporary: allocated at its planned size up front, or without a plan grown with a
/// flush first, every cached graph rebound. Binding sets are written on the CPU when bound and read by the GPU when
/// the work runs, so a set is never rebound while work using it may be in flight: each distinct binding keeps its
/// own set, and running out flushes first. The shapes of the batch being recorded are pinned: evicting least
/// recently used shapes (beyond <see cref="DmlAttentionOptions.MaxShapes"/>, or to free descriptors) skips them.
///
/// DirectML failures (operator creation, compile, initialize, descriptors) surface as
/// <see cref="DmlAttentionException"/>; the caller disables the instance with one warning and the own kernel runs
/// from then on. Device loss and running out of video memory propagate.</summary>
public sealed class DmlAttention : IDisposable
{
    /// <summary>Default <see cref="DmlAttentionOptions.MinKeys"/>: DirectML wins from ~1.3K keys at 256 rows and
    /// ~1.5K at 128 (dml-evaluation.md, section 4 and the 2026-12 sweep).</summary>
    public const int DefaultMinKeys = 1536;

    /// <summary>Fewest queries of a batch that uses DirectML: at 32 rows DirectML loses at every key count.</summary>
    public const int MinQueries = 64;

    /// <summary>Smallest key bucket: 1024 to 1792 keys hit slow per-shape algorithms (8B, 128 rows: 3.7-6.3 ms
    /// against 3.45 ms at 2048), so shorter passes are padded to 2048.</summary>
    public const int MinKeyBucket = 2048;

    /// <summary>Row bounds of a pass. 64-row passes are only fast from ~3K keys (<see cref="RowFloor"/>).</summary>
    public const int MinRows = 64;
    public const int MaxRows = 256;

    public const int DefaultMaxShapes = 48;

    /// <summary>Descriptors of one binding set of the attention graph (34 reported by DirectML 1.15; rounded up).</summary>
    public const int DescriptorsPerSet = 40;

    private readonly GpuDevice _device;
    private readonly int _nHead, _nKv, _hd;
    private readonly DmlAttentionOptions _options;

    private sealed class Shaped(DmlOperator op)
    {
        public readonly DmlOperator Op = op;
        public readonly Dictionary<(GpuBufferRange Q, GpuBufferRange K, GpuBufferRange V, GpuBufferRange M, GpuBufferRange O), int> Sets = new();
        public long LastUse;
    }

    // null = a shape whose temporary exceeds the reservation (runs on the own kernel).
    private readonly Dictionary<(int Rows, int Keys), Shaped?> _ops = new();
    // Shapes of the batch being prepared and recorded: never evicted.
    private readonly HashSet<(int Rows, int Keys)> _pinned = new();
    private GpuBuffer? _temporary;
    private GpuBuffer? _mask;
    private long _useClock;

    public DmlAttention(GpuDevice device, int nHead, int nKv, int hd, DmlAttentionOptions? options = null)
    {
        if (!device.HasDml)
        {
            throw new InvalidOperationException("DML attention needs a device created with EnableDirectML");
        }
        _options = options ?? new DmlAttentionOptions();
        if (_options.RowCap < MinRows || !BitOperations.IsPow2(_options.RowCap) || _options.BindingSets < 1 ||
            _options.MaxShapes < 1)
        {
            throw new ArgumentException($"DML attention options: {_options}");
        }
        _device = device;
        _nHead = nHead;
        _nKv = nKv;
        _hd = hd;
        if (PlannedTemporaryBytes is { } temporary)
        {
            // The reservation is part of the plan: take it now, so VRAM budget checks (a new session's KV cache) see
            // it. If it cannot be allocated, the own kernel runs instead.
            try
            {
                _mask = device.CreateBuffer(PlannedMaskBytes, GpuBufferKind.Device, "dml-attn-mask");
                _temporary = device.CreateBuffer(Math.Max(temporary, 16), GpuBufferKind.Device, "dml-attn-temp");
            }
            catch (Exception e) when (e is OutOfVideoMemoryException or ArgumentOutOfRangeException)
            {
                _mask?.Dispose();
                _mask = null;
                Disable(e);
            }
        }
    }

    /// <summary>Mask bytes of the largest planned pass (row cap x the bucket of the whole context); 0 without a
    /// plan.</summary>
    private ulong PlannedMaskBytes => _options.MaxBytes != ulong.MaxValue && _options.KeyCapacity > 0
        ? MaskBytes(_options.RowCap, KeyBucket(_options.KeyCapacity, _options.KeyCapacity))
        : 0;

    /// <summary>The shared temporary of a plan: the reservation minus the largest mask; null without a plan.</summary>
    private ulong? PlannedTemporaryBytes => _options.MaxBytes != ulong.MaxValue && _options.KeyCapacity > 0
        ? _options.MaxBytes - Math.Min(_options.MaxBytes, PlannedMaskBytes)
        : null;

    public DmlAttentionOptions Options => _options;

    /// <summary>Smallest pos0 + n for which the DML path is used.</summary>
    public int MinKeys => _options.MinKeys;

    public int RowCap => _options.RowCap;

    /// <summary>False once DirectML failed (<see cref="DisabledReason"/>); the own kernel runs from then on.</summary>
    public bool Enabled => DisabledReason is null;

    public string? DisabledReason { get; private set; }

    /// <summary>Compiled shapes currently cached.</summary>
    public int CompiledShapes => _ops.Values.Count(s => s is not null);

    /// <summary>Shapes compiled and initialized so far, and the wall time that took (the first-use cost; the
    /// initializer runs on an isolated list and is waited for).</summary>
    public int ShapesBuilt { get; private set; }
    public double BuildMilliseconds { get; private set; }

    /// <summary>DirectML passes recorded so far.</summary>
    public long Passes { get; private set; }

    /// <summary>Bytes of the shared temporary and mask now allocated.</summary>
    public ulong AllocatedBytes => (_temporary?.Size ?? 0) + (_mask?.Size ?? 0);

    /// <summary>Test hook: the next shape build throws, as a failing DirectML would.</summary>
    internal bool SimulateFailure { get; set; }

    /// <summary>Whether a batch of <paramref name="n"/> queries at <paramref name="pos0"/> goes through DML.</summary>
    public bool Applies(int n, int pos0) => Enabled && n >= MinQueries && pos0 + n >= MinKeys;

    // ------------------------------------------------------------------ shapes (pure)

    /// <summary>Key slots of a pass whose last query sees <paramref name="keys"/> keys: rounded up to 512 (to 1024
    /// past 8K, 2048 past 16K: at most ~12% padding, a dozen shapes up to 8K), at least <see cref="MinKeyBucket"/>,
    /// at most <paramref name="capacity"/> (the KV cache length).</summary>
    public static int KeyBucket(int keys, int capacity)
    {
        int step = keys <= 8192 ? 512 : keys <= 16384 ? 1024 : 2048;
        long bucket = Math.Max(MinKeyBucket, (keys + (long)step - 1) / step * step);
        return (int)Math.Max(keys, Math.Min(bucket, capacity));
    }

    /// <summary>Distinct query offsets one shape sees per layer and session in a batch: the passes that share a key
    /// bucket (the widest bucket over the rows of a pass, plus the overlapping last pass; the first bucket spans
    /// <see cref="MinKeyBucket"/> keys), at most the passes of the largest batch. Sizes
    /// <see cref="DmlAttentionOptions.BindingSets"/>; batches at other alignments add sets until they run out (then
    /// a flush).</summary>
    public static int QueryOffsetsPerShape(int maxBatch, int rowCap, int capacity)
    {
        int step = Math.Max(MinKeyBucket, capacity <= 8192 ? 512 : capacity <= 16384 ? 1024 : 2048);
        int rows = Math.Min(rowCap, Math.Max(MinRows, 1 << BitOperations.Log2((uint)Math.Max(1, maxBatch))));
        int passes = (Math.Max(1, maxBatch) + rows - 1) / rows;
        return Math.Max(1, Math.Min(passes, (step + rows - 1) / rows + 1));
    }

    /// <summary>Fewest rows worth a pass over <paramref name="keyBucket"/> keys: 64-row passes lose below ~2.8K keys
    /// (8B: 12 ms against 4 ms own at 1536), 128-row passes win from 2048.</summary>
    public static int RowFloor(int keyBucket) => keyBucket < 3072 ? 128 : MinRows;

    /// <summary>Rows per pass for <paramref name="n"/> queries whose last key bucket is <paramref name="keyBucket"/>:
    /// the power of two covering n, at least <see cref="RowFloor"/> (short batches are padded), at most
    /// <paramref name="rowCap"/> and the <paramref name="rowsAvailable"/> rows of the Q and output buffers; 0 = no
    /// pass shape fits (own kernel).</summary>
    public static int Rows(int n, int keyBucket, int rowCap, int rowsAvailable)
    {
        int rows = (int)Math.Min(BitOperations.RoundUpToPowerOf2((uint)Math.Max(n, RowFloor(keyBucket))), (uint)rowCap);
        if (rows > rowsAvailable)
        {
            rows = rowsAvailable >= 1 ? 1 << BitOperations.Log2((uint)rowsAvailable) : 0;
        }
        return rows >= RowFloor(keyBucket) ? rows : 0;
    }

    /// <summary>The passes of a batch: (first query row, key slots) per pass of <paramref name="rows"/> rows.</summary>
    public static List<(int T0, int Keys)> PassPlan(int n, int pos0, int rows, int capacity)
    {
        var passes = new List<(int, int)>();
        for (int t = 0; t < n; t += rows)
        {
            int t0 = n >= rows ? Math.Min(t, n - rows) : 0;
            passes.Add((t0, KeyBucket(pos0 + Math.Min(t0 + rows, n), capacity)));
        }
        return passes;
    }

    /// <summary>Bytes of the causal mask of a pass (int32 per query-key pair).</summary>
    public static ulong MaskBytes(int rows, int keys) => (ulong)rows * (ulong)keys * 4;

    /// <summary>Conservative estimate of the execution temporary of the (rows, keys) graph, fitted to what
    /// DirectML 1.15 reports on the RX 6800 with 3-6% margin (8B 256 x 8192: 300 MiB reported, 316 estimated; the bare
    /// MHA1 operator of the evaluation needs 3x more): 4 bytes per key and K/V channel, ~4 per (row, key, query head)
    /// for the scores, 8 per Q element for the fp16 Q and output.</summary>
    public static ulong EstimateTemporaryBytes(int nHead, int nKv, int hd, int rows, int keys) =>
        (ulong)keys * (ulong)(4 * nKv * hd) + (ulong)(4.25 * rows * (double)keys * nHead) +
        (ulong)rows * (ulong)(nHead * hd) * 8 + (1UL << 20);

    /// <summary>Execution temporary plus persistent bytes DirectML reports for the (rows, keys) graph, by compiling
    /// it (about a millisecond; nothing is allocated or initialized). Null when DirectML cannot build it.</summary>
    public static ulong? MeasureBytes(GpuDevice device, int nHead, int nKv, int hd, int rows, int keys)
    {
        if (!device.HasDml)
        {
            return null;
        }
        try
        {
            using IDMLCompiledOperator compiled = Compile(device.Dml, nHead, nKv, hd, rows, keys);
            BindingProperties p = compiled.GetBindingProperties();
            return p.TemporaryResourceSize + p.PersistentResourceSize;
        }
        catch (Exception e) when (e is SharpGenException or ArgumentException or InvalidOperationException)
        {
            return null;
        }
    }

    /// <summary>Null when <paramref name="device"/> can run the attention graph, else why not: no DirectML device,
    /// a feature level below 6.3 (MultiheadAttention1), or a probe graph that fails to compile.</summary>
    public static string? Unsupported(GpuDevice device, int nHead, int nKv, int hd)
    {
        if (!device.HasDml)
        {
            return device.DmlError is { } e ? $"DirectML unavailable ({e})" : "DirectML not enabled";
        }
        try
        {
            FeatureLevel level = device.Dml.HighestFeatureLevel;
            if (level < FeatureLevel.Level6_3)
            {
                return $"DirectML feature level {level} (MultiheadAttention1 needs 6.3)";
            }
        }
        catch (SharpGenException e)
        {
            return $"DirectML feature query failed ({e.Message.Split('\n')[0].Trim()})";
        }
        if (nHead % nKv != 0 || hd is not (64 or 128 or 256))
        {
            return $"unsupported heads {nHead}/{nKv} x {hd}";
        }
        return MeasureBytes(device, nHead, nKv, hd, MinRows, MinKeyBucket) is null
            ? "DirectML could not build the attention graph"
            : null;
    }

    // ------------------------------------------------------------------ recording

    /// <summary>The causal-mask scratch: allocated at its planned size up front, or without a plan grown on demand.
    /// Bindings key on the buffer, so the sets of a replaced mask are dead: they are dropped after a flush (they may
    /// still be in flight), and the old buffer is released once recorded work no longer uses it.</summary>
    internal GpuBuffer Mask(int rows, int keys)
    {
        ulong bytes = MaskBytes(rows, keys);
        if (_mask is null || _mask.Size < bytes)
        {
            if (_mask is not null)
            {
                _device.Flush("dml attention mask");
                foreach (Shaped? s in _ops.Values)
                {
                    s?.Sets.Clear();
                }
                _mask.Dispose();
                _mask = null;
            }
            _mask = _device.CreateBuffer(bytes, GpuBufferKind.Device, "dml-attn-mask");
        }
        return _mask;
    }

    /// <summary>Compiles (or finds) every shape of <paramref name="shapes"/> and pins them until the next call, so
    /// no eviction releases a shape the batch is about to record. False when one needs more VRAM than reserved (the
    /// batch then runs on the own kernel). DirectML failures throw <see cref="DmlAttentionException"/>.</summary>
    internal bool Prepare(IEnumerable<(int Rows, int Keys)> shapes)
    {
        _pinned.Clear();
        foreach ((int Rows, int Keys) shape in shapes)
        {
            _pinned.Add(shape);
        }
        foreach ((int rows, int keys) in _pinned)
        {
            if (Guard(() => Get(rows, keys)) is null)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>Runs <paramref name="action"/>, turning DirectML-side failures (COM errors, descriptor exhaustion,
    /// rejected operator arguments) into <see cref="DmlAttentionException"/>. Device loss, running out of video
    /// memory and anything else propagate unchanged.</summary>
    private T Guard<T>(Func<T> action)
    {
        try
        {
            return action();
        }
        catch (Exception e) when (!_device.IsLost && IsDmlFailure(e))
        {
            throw new DmlAttentionException(e);
        }
    }

    private static bool IsDmlFailure(Exception e) =>
        e is SharpGenException or ArgumentException or InvalidOperationException &&
        e is not (OutOfVideoMemoryException or DeviceRemovedException or ObjectDisposedException);

    /// <summary>Record attention for <paramref name="rows"/> queries (Q and output ranges of exactly that many rows)
    /// over <paramref name="keys"/> cache slots (K/V ranges of exactly that many); <paramref name="mask"/> holds the
    /// causal mask of that shape. The shape must have been prepared.</summary>
    internal void Record(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache, GpuBufferRange output,
        GpuBufferRange mask, int rows, int keys)
    {
        if (!_ops.TryGetValue((rows, keys), out Shaped? shaped) || shaped is null)
        {
            throw new InvalidOperationException($"DML attention shape {rows}x{keys} not prepared");
        }
        shaped.LastUse = ++_useClock;
        Guard(() =>
        {
            RecordCore(shaped, q, kCache, vCache, output, mask);
            return 0;
        });
        Passes++;
    }

    private void RecordCore(Shaped shaped, GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache,
        GpuBufferRange output, GpuBufferRange mask)
    {
        GpuBufferRange[] ins = [q, kCache, vCache, mask];
        var key = (q, kCache, vCache, mask, output);
        if (!shaped.Sets.TryGetValue(key, out int set))
        {
            if (shaped.Sets.Count == shaped.Op.BindingSets)
            {
                // Out of sets: wait until nothing recorded so far runs, then start over.
                _device.Flush("dml attention sets");
                shaped.Sets.Clear();
            }
            set = shaped.Sets.Count;
            shaped.Op.Bind(set, ins, [output]);
            shaped.Sets[key] = set;
        }
        shaped.Op.Record(set, [.. ins, output]);
    }

    /// <summary>Stops using DirectML after <paramref name="error"/>; logs one warning.</summary>
    internal void Disable(Exception error)
    {
        if (DisabledReason is not null)
        {
            return;
        }
        DisabledReason = error.Message.Split('\n')[0].Trim();
        _options.Log?.Invoke($"warning: DirectML attention failed ({DisabledReason}); using the own attention kernel");
    }

    private Shaped? Get(int rows, int keys)
    {
        if (_ops.TryGetValue((rows, keys), out Shaped? shaped))
        {
            if (shaped is not null)
            {
                shaped.LastUse = ++_useClock;
            }
            return shaped;
        }
        if (SimulateFailure)
        {
            SimulateFailure = false;
            throw new InvalidOperationException("simulated DirectML failure");
        }
        long t0 = Stopwatch.GetTimestamp();
        EvictBeyond(_options.MaxShapes - 1);
        IDMLCompiledOperator compiled = Compile(_device.Dml, _nHead, _nKv, _hd, rows, keys);
        BindingProperties props;
        try
        {
            props = compiled.GetBindingProperties();
        }
        catch
        {
            compiled.Dispose();
            throw;
        }
        // With a plan the temporary and mask were allocated at their planned sizes: a shape must fit them (so they
        // never grow). Without one, the reservation bounds the shape.
        ulong bytes = props.TemporaryResourceSize + props.PersistentResourceSize;
        if (PlannedTemporaryBytes is { } planned
                ? bytes > planned || MaskBytes(rows, keys) > PlannedMaskBytes
                : bytes + MaskBytes(rows, keys) > _options.MaxBytes)
        {
            compiled.Dispose();
            _ops[(rows, keys)] = null;
            return null;
        }
        DmlOperator op;
        try
        {
            try
            {
                op = new DmlOperator(_device, compiled, 4, _options.BindingSets, sharedTemporary: true,
                    initializeInOpenList: true);
            }
            catch (InvalidOperationException e) when (e is not (OutOfVideoMemoryException or DeviceRemovedException) &&
                                                      !_device.IsLost && Evictable > 0)
            {
                // Descriptor heap exhausted: release every cached shape but the pinned ones once the GPU is done
                // with them, then retry.
                EvictBeyond(0);
                _device.Flush("dml attention descriptors");
                op = new DmlOperator(_device, compiled, 4, _options.BindingSets, sharedTemporary: true,
                    initializeInOpenList: true);
            }
        }
        catch
        {
            compiled.Dispose();
            throw;
        }
        if (_temporary is null || _temporary.Size < op.ExecutionTemporaryBytes)
        {
            // Only without a plan: a planned temporary was allocated up front and every shape fits it. Rebinding the
            // temporary rewrites descriptors of work that may be in flight: drain first.
            try
            {
                _device.Flush("dml attention temporary");
                _temporary?.Dispose();
                _temporary = null;
                _temporary = _device.CreateBuffer(Math.Max(op.ExecutionTemporaryBytes, 16), GpuBufferKind.Device,
                    "dml-attn-temp");
            }
            catch
            {
                // The cached shapes are bound to the released temporary: drop them all.
                op.Dispose();
                EvictAll();
                throw;
            }
            foreach (Shaped? o in _ops.Values)
            {
                o?.Op.BindTemporary(_temporary);
            }
        }
        op.BindTemporary(_temporary);
        shaped = new Shaped(op) { LastUse = ++_useClock };
        _ops[(rows, keys)] = shaped;
        ShapesBuilt++;
        double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        BuildMilliseconds += ms;
        Cpu.CpuProfiler.Add("dml-attention.build", ms);
        return shaped;
    }

    /// <summary>Compiled shapes that are not pinned.</summary>
    private int Evictable => _ops.Count(p => p.Value is not null && !_pinned.Contains(p.Key));

    /// <summary>Releases the least recently used shapes that are not pinned until at most <paramref name="keep"/>
    /// remain; pinned shapes may exceed it. Descriptors return to the heap once the GPU no longer uses them.</summary>
    private void EvictBeyond(int keep)
    {
        while (CompiledShapes > keep)
        {
            KeyValuePair<(int Rows, int Keys), Shaped?>[] candidates =
                _ops.Where(p => p.Value is not null && !_pinned.Contains(p.Key)).ToArray();
            if (candidates.Length == 0)
            {
                return;
            }
            var oldest = candidates.MinBy(p => p.Value!.LastUse);
            oldest.Value!.Op.Dispose();
            _ops.Remove(oldest.Key);
        }
    }

    /// <summary>The graph Cast(fp32 Q) -> MHA1(Q, K, V, Boolean mask) -> Cast(fp32 output).</summary>
    private static IDMLCompiledOperator Compile(IDMLDevice1 dml, int nHead, int nKv, int hd, int rows, int keys)
    {
        uint qd = (uint)(nHead * hd), kvd = (uint)(nKv * hd);
        BufferTensorDescription T(TensorDataType t, uint r, uint c) => new()
        {
            DataType = t, Sizes = [1, r, c],
            TotalTensorSizeInBytes = (ulong)r * c * (t == TensorDataType.Float32 ? 4UL : 2UL),
        };
        BufferTensorDescription q32 = T(TensorDataType.Float32, (uint)rows, qd);
        BufferTensorDescription q16 = T(TensorDataType.Float16, (uint)rows, qd);
        var ops = new List<IDMLOperator>();
        try
        {
            ops.Add(dml.CreateOperator(new CastOperatorDescription { InputTensor = q32, OutputTensor = q16 }));
            ops.Add(dml.CreateOperator(new MultiheadAttention1OperatorDescription
            {
                QueryTensor = q16,
                KeyTensor = T(TensorDataType.Float16, (uint)keys, kvd),
                ValueTensor = T(TensorDataType.Float16, (uint)keys, kvd),
                MaskTensor = new BufferTensorDescription
                {
                    DataType = TensorDataType.Int32, Sizes = [1, (uint)nHead, (uint)rows, (uint)keys],
                    Strides = [0, 0, (uint)keys, 1], TotalTensorSizeInBytes = MaskBytes(rows, keys),
                },
                OutputTensor = q16,
                Scale = 1.0f / MathF.Sqrt(hd),
                MaskFilterValue = -10000f,
                QueryHeadCount = nHead,
                KeyValueHeadCount = nKv,
                MaskType = MultiheadAttentionMaskType.Boolean,
            }));
            ops.Add(dml.CreateOperator(new CastOperatorDescription { InputTensor = q16, OutputTensor = q32 }));
            var graph = new GraphDescription
            {
                InputCount = 4,
                OutputCount = 1,
                Nodes = ops.Select(o => new OperatorGraphNodeDescription { Operator = o }).ToArray(),
                InputEdges =
                [
                    new InputGraphEdgeDescription { GraphInputIndex = 0, ToNodeIndex = 0, ToNodeInputIndex = 0 },
                    new InputGraphEdgeDescription { GraphInputIndex = 1, ToNodeIndex = 1, ToNodeInputIndex = 1 },
                    new InputGraphEdgeDescription { GraphInputIndex = 2, ToNodeIndex = 1, ToNodeInputIndex = 2 },
                    new InputGraphEdgeDescription { GraphInputIndex = 3, ToNodeIndex = 1, ToNodeInputIndex = 7 },
                ],
                IntermediateEdges =
                [
                    new IntermediateGraphEdgeDescription { FromNodeIndex = 0, FromNodeOutputIndex = 0, ToNodeIndex = 1, ToNodeInputIndex = 0 },
                    new IntermediateGraphEdgeDescription { FromNodeIndex = 1, FromNodeOutputIndex = 0, ToNodeIndex = 2, ToNodeInputIndex = 0 },
                ],
                OutputEdges = [new OutputGraphEdgeDescription { FromNodeIndex = 2, FromNodeOutputIndex = 0, GraphOutputIndex = 0 }],
            };
            return dml.CompileGraph(graph, ExecutionFlags.None);
        }
        finally
        {
            foreach (IDMLOperator o in ops)
            {
                o.Dispose();
            }
        }
    }

    private void EvictAll()
    {
        foreach (Shaped? s in _ops.Values)
        {
            s?.Op.Dispose();
        }
        _ops.Clear();
    }

    public void Dispose()
    {
        EvictAll();
        _temporary?.Dispose();
        _mask?.Dispose();
    }
}

/// <summary>A DirectML failure of <see cref="DmlAttention"/> (operator creation, compile, initialization,
/// descriptors): the caller falls back to the own attention kernel.</summary>
public sealed class DmlAttentionException(Exception inner) : Exception(inner.Message, inner);
