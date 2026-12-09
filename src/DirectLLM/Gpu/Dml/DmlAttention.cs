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
    /// temporary is allocated at its planned size on first use (0 = grow per shape).</summary>
    public int KeyCapacity { get; init; }

    /// <summary>Binding sets per compiled shape: one per distinct binding (layer x session x query offset).</summary>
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
///   slow 1024-key algorithm). Padded keys are masked out; they are finite (the KV cache is zero-initialized
///   committed memory or older finite entries), so masked products stay zero.
///
/// All shapes share one execution temporary (grown with a flush first, every cached graph rebound). Binding sets
/// are written on the CPU when bound and read by the GPU when the work runs, so a set is never rebound while work
/// using it may be in flight: each distinct binding keeps its own set, and running out flushes first.
///
/// Any DirectML failure other than device loss (operator creation, compile, initialize, descriptors) disables the
/// instance with one warning; the own kernel runs from then on.</summary>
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
    }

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

    /// <summary>The causal-mask scratch, grown on demand (bindings key on the buffer, so a replaced mask gets new
    /// binding sets; the old buffer is released once recorded work no longer uses it).</summary>
    internal GpuBuffer Mask(int rows, int keys)
    {
        ulong bytes = MaskBytes(rows, keys);
        if (_mask is null || _mask.Size < bytes)
        {
            _mask?.Dispose();
            _mask = _device.CreateBuffer(bytes, GpuBufferKind.Device, "dml-attn-mask");
        }
        return _mask;
    }

    /// <summary>Compiles (or finds) every shape of <paramref name="shapes"/>. False when one needs more VRAM than
    /// reserved (the batch then runs on the own kernel). Throws on DirectML failures.</summary>
    internal bool Prepare(IEnumerable<(int Rows, int Keys)> shapes)
    {
        foreach ((int rows, int keys) in shapes)
        {
            if (Get(rows, keys) is null)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>Record attention for <paramref name="rows"/> queries (Q and output ranges of exactly that many rows)
    /// over <paramref name="keys"/> cache slots (K/V ranges of exactly that many); <paramref name="mask"/> holds the
    /// causal mask of that shape. The shape must have been prepared.</summary>
    internal void Record(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache, GpuBufferRange output,
        GpuBufferRange mask, int rows, int keys)
    {
        Shaped shaped = _ops[(rows, keys)] ?? throw new InvalidOperationException($"DML attention shape {rows}x{keys} not prepared");
        shaped.LastUse = ++_useClock;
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
        Passes++;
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
        if (props.TemporaryResourceSize + props.PersistentResourceSize + MaskBytes(rows, keys) > _options.MaxBytes)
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
            catch (InvalidOperationException) when (CompiledShapes > 0 && !_device.IsLost)
            {
                // Descriptor heap exhausted: release every cached shape once the GPU is done with it, then retry.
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
        shaped = new Shaped(op);
        _ops[(rows, keys)] = shaped;
        if (_temporary is null || _temporary.Size < op.ExecutionTemporaryBytes)
        {
            // Rebinding the temporary rewrites descriptors of work that may be in flight: drain first.
            _device.Flush("dml attention temporary");
            _temporary?.Dispose();
            _temporary = null;
            // With a planned reservation the first allocation takes all of it (minus the mask), so it never grows again.
            ulong size = op.ExecutionTemporaryBytes;
            if (_options.MaxBytes != ulong.MaxValue && _options.KeyCapacity > 0)
            {
                ulong mask = MaskBytes(_options.RowCap, KeyBucket(_options.KeyCapacity, _options.KeyCapacity));
                size = Math.Max(size, _options.MaxBytes - Math.Min(_options.MaxBytes, mask));
            }
            _temporary = _device.CreateBuffer(Math.Max(size, 16), GpuBufferKind.Device, "dml-attn-temp");
            foreach (Shaped? o in _ops.Values)
            {
                o?.Op.BindTemporary(_temporary);
            }
        }
        else
        {
            op.BindTemporary(_temporary);
        }
        ShapesBuilt++;
        double ms = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        BuildMilliseconds += ms;
        Cpu.CpuProfiler.Add("dml-attention.build", ms);
        return shaped;
    }

    /// <summary>Releases the least recently used shapes until at most <paramref name="keep"/> remain (their
    /// descriptors return to the heap once the GPU no longer uses them).</summary>
    private void EvictBeyond(int keep)
    {
        while (CompiledShapes > keep)
        {
            var oldest = _ops.Where(p => p.Value is not null).MinBy(p => p.Value!.LastUse);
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

    public void Dispose()
    {
        foreach (Shaped? s in _ops.Values)
        {
            s?.Op.Dispose();
        }
        _ops.Clear();
        _temporary?.Dispose();
        _mask?.Dispose();
    }
}
