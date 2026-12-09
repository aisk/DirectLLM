using Vortice.DirectML;

namespace DirectLLM.Gpu;

/// <summary>Prototype (off by default, DLLM_DML_ATTENTION): causal GQA prefill attention through DirectML
/// MultiheadAttention1 (feature level 6.3) over the fp16 KV cache. One graph per (query rows, key slots): Cast of
/// the fp32 Q to fp16, MHA1 with a Boolean causal mask, Cast of the output back to fp32. Query rows are padded to a
/// multiple of 64 and key slots to a multiple of 256 (bounded by the buffers) so few shapes are compiled; padded
/// keys are masked out and padded query rows are computed but ignored. All graphs share one temporary buffer (it is
/// grown, and every cached graph rebound, when a new shape needs more). On the RX 6800 it is ~2.5x faster than the
/// own split-K kernel once a pass covers 2K+ keys and slower below ~1K (see docs/reviews/dml-evaluation.md).</summary>
public sealed class DmlAttention : IDisposable
{
    private readonly GpuDevice _device;
    private readonly int _nHead, _nKv, _hd;
    // Binding sets per compiled shape: a set's descriptors are written on the CPU when it is bound and read by
    // the GPU when the work executes, so a set is never rebound while work using it may be in flight. Each
    // distinct binding (in practice: one per layer's KV cache) gets its own set and keeps it.
    private const int SetsPerShape = 48;

    private sealed class Shaped(DmlOperator op)
    {
        public readonly DmlOperator Op = op;
        public readonly Dictionary<(GpuBufferRange Q, GpuBufferRange K, GpuBufferRange V, GpuBufferRange M, GpuBufferRange O), int> Sets = new();
    }

    private readonly Dictionary<(int Rows, int Keys), Shaped> _ops = new();
    private GpuBuffer? _temporary;
    private GpuBuffer? _mask;

    public DmlAttention(GpuDevice device, int nHead, int nKv, int hd, int minKeys)
    {
        if (!device.HasDml)
        {
            throw new InvalidOperationException("DML attention needs a device created with EnableDirectML");
        }
        _device = device;
        _nHead = nHead;
        _nKv = nKv;
        _hd = hd;
        MinKeys = minKeys;
    }

    /// <summary>Smallest pos0 + n for which the DML path is used.</summary>
    public int MinKeys { get; }

    /// <summary>Compiled shapes so far.</summary>
    public int CompiledShapes => _ops.Count;

    /// <summary>Whether a pass of <paramref name="n"/> queries at <paramref name="pos0"/> goes through DML.</summary>
    public bool Applies(int n, int pos0) => n >= 16 && pos0 + n >= MinKeys;

    /// <summary>The causal-mask scratch for a pass ([rows x keys] int32), grown on demand.</summary>
    internal GpuBuffer Mask(int rows, int keys)
    {
        ulong bytes = (ulong)rows * (ulong)keys * 4;
        if (_mask is null || _mask.Size < bytes)
        {
            _mask?.Dispose();
            _mask = _device.CreateBuffer(bytes, GpuBufferKind.Device, "dml-attn-mask");
        }
        return _mask;
    }

    /// <summary>Padded (rows, keys) of a pass, within what the Q / output and KV buffers hold.</summary>
    internal (int Rows, int Keys) Shape(int n, int pos0, ulong qRowsAvailable, ulong keySlotsAvailable)
    {
        int rows = (int)Math.Min((ulong)((n + 63) / 64 * 64), qRowsAvailable);
        int len = pos0 + n;
        int keys = (int)Math.Min((ulong)((len + 255) / 256 * 256), keySlotsAvailable);
        return (Math.Max(rows, n), Math.Max(keys, len));
    }

    /// <summary>Record attention for <paramref name="rows"/> (padded) queries over <paramref name="keys"/>
    /// (padded) cache slots; <paramref name="mask"/> holds the causal mask of exactly that shape.</summary>
    internal void Record(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache, GpuBufferRange output,
        GpuBufferRange mask, int rows, int keys)
    {
        Shaped shaped = Get(rows, keys);
        ulong qd = (ulong)_nHead * (ulong)_hd, kvd = (ulong)_nKv * (ulong)_hd;
        GpuBufferRange[] ins =
        [
            q.Slice(0, (ulong)rows * qd * 4), kCache.Slice(0, (ulong)keys * kvd * 2),
            vCache.Slice(0, (ulong)keys * kvd * 2), mask.Slice(0, (ulong)rows * (ulong)keys * 4),
        ];
        GpuBufferRange o = output.Slice(0, (ulong)rows * qd * 4);
        var key = (ins[0], ins[1], ins[2], ins[3], o);
        if (!shaped.Sets.TryGetValue(key, out int set))
        {
            if (shaped.Sets.Count == SetsPerShape)
            {
                // Out of sets: wait until nothing recorded so far runs, then start over.
                _device.Flush("dml attention sets");
                shaped.Sets.Clear();
            }
            set = shaped.Sets.Count;
            shaped.Op.Bind(set, ins, [o]);
            shaped.Sets[key] = set;
        }
        shaped.Op.Record(set, [.. ins, o]);
    }

    private Shaped Get(int rows, int keys)
    {
        if (_ops.TryGetValue((rows, keys), out Shaped? shaped))
        {
            return shaped;
        }
        DmlOperator op = Compile(rows, keys);
        shaped = new Shaped(op);
        _ops[(rows, keys)] = shaped;
        if (_temporary is null || _temporary.Size < op.ExecutionTemporaryBytes)
        {
            // Rebinding the temporary rewrites descriptors of work that may be in flight: drain first.
            _device.Flush("dml attention temporary");
            _temporary?.Dispose();
            _temporary = _device.CreateBuffer(Math.Max(op.ExecutionTemporaryBytes, 16), GpuBufferKind.Device,
                "dml-attn-temp");
            foreach (Shaped o in _ops.Values)
            {
                o.Op.BindTemporary(_temporary);
            }
        }
        else
        {
            op.BindTemporary(_temporary);
        }
        return shaped;
    }

    private DmlOperator Compile(int rows, int keys)
    {
        IDMLDevice1 dml = _device.Dml;
        uint qd = (uint)(_nHead * _hd), kvd = (uint)(_nKv * _hd);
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
                    DataType = TensorDataType.Int32, Sizes = [1, (uint)_nHead, (uint)rows, (uint)keys],
                    Strides = [0, 0, (uint)keys, 1], TotalTensorSizeInBytes = (ulong)rows * (ulong)keys * 4,
                },
                OutputTensor = q16,
                Scale = 1.0f / MathF.Sqrt(_hd),
                MaskFilterValue = -10000f,
                QueryHeadCount = _nHead,
                KeyValueHeadCount = _nKv,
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
            return new DmlOperator(_device, dml.CompileGraph(graph, ExecutionFlags.None), 4, SetsPerShape,
                sharedTemporary: true);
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
        foreach (Shaped s in _ops.Values)
        {
            s.Op.Dispose();
        }
        _ops.Clear();
        _temporary?.Dispose();
        _mask?.Dispose();
    }
}
