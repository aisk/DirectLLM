using Vortice.DirectML;

namespace DirectLLM.Gpu;

/// <summary>Weight formats a DirectML linear layer consumes natively.</summary>
internal enum DmlWeightFormat
{
    /// <summary>fp16 [N, K].</summary>
    F16,

    /// <summary>fp32 [N, K]: an fp32 GEMM (no Cast nodes; needs fp32 X and Y).</summary>
    F32,

    /// <summary>int8 [N, K] + fp16 scales [N, K/32] (Q8_0 split into two planes).</summary>
    Int8Block32,

    /// <summary>int4 [N, K] (two per byte, element 2i in the low nibble) + fp16 scales [N, K/32] (Q4_0 with the
    /// offset of 8 folded into a signed nibble, split into two planes).</summary>
    Int4Block32,

    /// <summary>uint4 [N, K] (element 2i in the low nibble) + fp16 scales [N, K/32] + uint4 zero points
    /// [N, K/32] (all 8 for Q4_0): exactly Q4_0's nibbles and scales, split into planes.</summary>
    Uint4Block32,

    /// <summary>int8 [N, K] + fp16 scales [N, K/32] + int8 zero points [N, K/32] (all 0): Q8_0 through
    /// DML's scale + zero point path.</summary>
    Int8Block32Zp,

    /// <summary>Like <see cref="Int8Block32"/> but dequantized by ElementWiseDequantizeLinear over a
    /// [1, N, K/32, 32] view with broadcast (stride 0) scales and a 4-byte zero-point tensor of 0.</summary>
    Int8Block32Ew,
}

/// <summary><c>Y[M, N] = X[M, K] * dequant(W)[N, K]^T</c> as one DirectML graph: optional Cast of X to fp16,
/// block-wise Dequantize of W to fp16 (DML_OPERATOR_DEQUANTIZE, feature level 6.3), fp16 GEMM, optional Cast of Y
/// back to fp32 (<see cref="DmlWeightFormat.F32"/>: one fp32 GEMM). Graph inputs: X, W, the scales for the quantized
/// formats and the zero points for the formats with one; one output Y. The engine's DirectML GEMM path
/// (<see cref="DmlGemm"/>) and GpuBench's DirectML sections build their graphs here.</summary>
internal static class DmlLinear
{
    public const int Block = 32;

    /// <summary>The DirectML feature level a format needs: Dequantize and the int4 / uint4 types are 6.3; a plain
    /// GEMM and Cast are 1.0.</summary>
    public static (int Major, int Minor) FeatureLevel(DmlWeightFormat format) =>
        format is DmlWeightFormat.F16 or DmlWeightFormat.F32 ? (1, 0) : (6, 3);

    /// <summary>Graph inputs of <paramref name="format"/>: X, W, then the scales and zero points it has.</summary>
    public static int Inputs(DmlWeightFormat format) =>
        format is DmlWeightFormat.F16 or DmlWeightFormat.F32 ? 2 : HasZeroPoint(format) ? 4 : 3;

    public static ulong WeightBytes(DmlWeightFormat format, int n, int k) => format switch
    {
        DmlWeightFormat.F16 => (ulong)n * (ulong)k * 2,
        DmlWeightFormat.F32 => (ulong)n * (ulong)k * 4,
        DmlWeightFormat.Int8Block32 or DmlWeightFormat.Int8Block32Zp or DmlWeightFormat.Int8Block32Ew => Align4((ulong)n * (ulong)k),
        DmlWeightFormat.Int4Block32 or DmlWeightFormat.Uint4Block32 => Align4(((ulong)n * (ulong)k + 1) / 2),
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    public static ulong ScaleBytes(DmlWeightFormat format, int n, int k) =>
        format is DmlWeightFormat.F16 or DmlWeightFormat.F32 ? 0 : Align4((ulong)n * (ulong)(k / Block) * 2);

    /// <summary>Bytes of the zero-point plane (the formats with one only).</summary>
    public static ulong ZeroPointBytes(DmlWeightFormat format, int n, int k) => format switch
    {
        DmlWeightFormat.Uint4Block32 => Align4(((ulong)n * (ulong)(k / Block) + 1) / 2),
        DmlWeightFormat.Int8Block32Zp => Align4((ulong)n * (ulong)(k / Block)),
        DmlWeightFormat.Int8Block32Ew => 4,
        _ => 0,
    };

    public static bool HasZeroPoint(DmlWeightFormat format) =>
        format is DmlWeightFormat.Uint4Block32 or DmlWeightFormat.Int8Block32Zp or DmlWeightFormat.Int8Block32Ew;

    private static ulong Align4(ulong v) => (v + 3) & ~3UL;

    private static BufferTensorDescription Tensor(TensorDataType type, uint rows, uint cols, ulong bytes = 0)
    {
        uint[] sizes = [1, 1, rows, cols];
        return new BufferTensorDescription
        {
            DataType = type,
            Sizes = sizes,
            TotalTensorSizeInBytes = bytes != 0 ? bytes : BufferTensorDescription.CalculateMinimumImpliedSize(type, sizes),
        };
    }

    /// <summary>Compile the graph and initialize it in a submission of its own (GpuBench). <paramref name="fp32Io"/>:
    /// X and Y are fp32 (Cast nodes in the graph), otherwise fp16.</summary>
    public static DmlOperator Create(GpuDevice device, int m, int n, int k, DmlWeightFormat format, bool fp32Io,
        int bindingSets = 1, ExecutionFlags flags = ExecutionFlags.None) =>
        new(device, Compile(device.Dml, m, n, k, format, fp32Io, flags), Inputs(format), bindingSets);

    /// <summary>Compile the graph of <paramref name="format"/> for (<paramref name="m"/>, <paramref name="n"/>,
    /// <paramref name="k"/>); the caller owns the result. <paramref name="flags"/>:
    /// <see cref="ExecutionFlags.DisableMetaCommands"/> keeps the driver's metacommands out (the A/B of whether one
    /// is in use).</summary>
    public static IDMLCompiledOperator Compile(IDMLDevice1 dml, int m, int n, int k, DmlWeightFormat format,
        bool fp32Io, ExecutionFlags flags = ExecutionFlags.None)
    {
        if (k % Block != 0)
        {
            throw new ArgumentException($"K {k} must be a multiple of {Block}");
        }
        if (format == DmlWeightFormat.F32 && !fp32Io)
        {
            throw new ArgumentException("F32 weights need fp32 X and Y");
        }
        // F32: one fp32 GEMM, no Cast nodes.
        TensorDataType gemmType = format == DmlWeightFormat.F32 ? TensorDataType.Float32 : TensorDataType.Float16;
        bool cast = fp32Io && format != DmlWeightFormat.F32;
        TensorDataType io = fp32Io ? TensorDataType.Float32 : TensorDataType.Float16;
        BufferTensorDescription x = Tensor(io, (uint)m, (uint)k);
        BufferTensorDescription x16 = Tensor(gemmType, (uint)m, (uint)k);
        BufferTensorDescription w16 = Tensor(gemmType, (uint)n, (uint)k);
        BufferTensorDescription y16 = Tensor(gemmType, (uint)m, (uint)n);
        BufferTensorDescription y = Tensor(io, (uint)m, (uint)n);

        var ops = new List<IDMLOperator>();
        var inputEdges = new List<InputGraphEdgeDescription>();
        var mid = new List<IntermediateGraphEdgeDescription>();
        try
        {
            int Add(OperatorDescription d)
            {
                ops.Add(dml.CreateOperator(d));
                return ops.Count - 1;
            }

            // X (input 0) -> [cast] -> GEMM port 0.
            int xNode = -1;
            if (cast)
            {
                xNode = Add(new CastOperatorDescription { InputTensor = x, OutputTensor = x16 });
                inputEdges.Add(new InputGraphEdgeDescription { GraphInputIndex = 0, ToNodeIndex = xNode, ToNodeInputIndex = 0 });
            }
            int wNode = -1;
            int inputs = 2;
            if (format is not (DmlWeightFormat.F16 or DmlWeightFormat.F32))
            {
                TensorDataType qt = format switch
                {
                    DmlWeightFormat.Int8Block32 or DmlWeightFormat.Int8Block32Zp or DmlWeightFormat.Int8Block32Ew => TensorDataType.Int8,
                    DmlWeightFormat.Int4Block32 => TensorDataType.Int4,
                    _ => TensorDataType.Uint4,
                };
                BufferTensorDescription wq = Tensor(qt, (uint)n, (uint)k, WeightBytes(format, n, k));
                BufferTensorDescription s = Tensor(TensorDataType.Float16, (uint)n, (uint)(k / Block));
                bool zp = HasZeroPoint(format);
                TensorDescription[] q = zp
                    ? [s, Tensor(qt, (uint)n, (uint)(k / Block), ZeroPointBytes(format, n, k))]
                    : [s];
                if (format == DmlWeightFormat.Int8Block32Ew)
                {
                    uint nb = (uint)(k / Block);
                    uint[] v = [1, (uint)n, nb, Block];
                    wNode = Add(new ElementWiseDequantizeLinearOperatorDescription
                    {
                        InputTensor = new BufferTensorDescription
                        {
                            DataType = TensorDataType.Int8, Sizes = v, TotalTensorSizeInBytes = WeightBytes(format, n, k),
                        },
                        ScaleTensor = new BufferTensorDescription
                        {
                            DataType = TensorDataType.Float16, Sizes = v, Strides = [0, nb, 1, 0],
                            TotalTensorSizeInBytes = ScaleBytes(format, n, k),
                        },
                        ZeroPointTensor = new BufferTensorDescription
                        {
                            DataType = TensorDataType.Int8, Sizes = v, Strides = [0, 0, 0, 0], TotalTensorSizeInBytes = 4,
                        },
                        OutputTensor = new BufferTensorDescription
                        {
                            DataType = TensorDataType.Float16, Sizes = v, TotalTensorSizeInBytes = w16.TotalTensorSizeInBytes,
                        },
                    });
                }
                else
                {
                    wNode = Add(new DequantizeOperatorDescription
                    {
                        InputTensor = wq,
                        QuantizationType = zp ? QuantizationType.ScaleZeroPoint : QuantizationType.Scale,
                        QuantizationTensors = q,
                        OutputTensor = w16,
                    });
                }
                inputEdges.Add(new InputGraphEdgeDescription { GraphInputIndex = 1, ToNodeIndex = wNode, ToNodeInputIndex = 0 });
                inputEdges.Add(new InputGraphEdgeDescription { GraphInputIndex = 2, ToNodeIndex = wNode, ToNodeInputIndex = 1 });
                inputs = 3;
                if (zp)
                {
                    inputEdges.Add(new InputGraphEdgeDescription { GraphInputIndex = 3, ToNodeIndex = wNode, ToNodeInputIndex = 2 });
                    inputs = 4;
                }
            }
            int gemm = Add(new GeneralMatrixMultiplyOperatorDescription
            {
                ATensor = x16,
                BTensor = w16,
                OutputTensor = y16,
                TransformA = MatrixTransform.None,
                TransformB = MatrixTransform.Transpose,
                Alpha = 1.0f,
                Beta = 0.0f,
            });
            if (xNode >= 0)
            {
                mid.Add(new IntermediateGraphEdgeDescription { FromNodeIndex = xNode, FromNodeOutputIndex = 0, ToNodeIndex = gemm, ToNodeInputIndex = 0 });
            }
            else
            {
                inputEdges.Add(new InputGraphEdgeDescription { GraphInputIndex = 0, ToNodeIndex = gemm, ToNodeInputIndex = 0 });
            }
            if (wNode >= 0)
            {
                mid.Add(new IntermediateGraphEdgeDescription { FromNodeIndex = wNode, FromNodeOutputIndex = 0, ToNodeIndex = gemm, ToNodeInputIndex = 1 });
            }
            else
            {
                inputEdges.Add(new InputGraphEdgeDescription { GraphInputIndex = 1, ToNodeIndex = gemm, ToNodeInputIndex = 1 });
            }
            int last = gemm;
            if (cast)
            {
                int yNode = Add(new CastOperatorDescription { InputTensor = y16, OutputTensor = y });
                mid.Add(new IntermediateGraphEdgeDescription { FromNodeIndex = gemm, FromNodeOutputIndex = 0, ToNodeIndex = yNode, ToNodeInputIndex = 0 });
                last = yNode;
            }
            var graph = new GraphDescription
            {
                InputCount = inputs,
                OutputCount = 1,
                Nodes = ops.Select(o => new OperatorGraphNodeDescription { Operator = o }).ToArray(),
                InputEdges = inputEdges.ToArray(),
                OutputEdges = [new OutputGraphEdgeDescription { FromNodeIndex = last, FromNodeOutputIndex = 0, GraphOutputIndex = 0 }],
                IntermediateEdges = mid.ToArray(),
            };
            return dml.CompileGraph(graph, flags);
        }
        finally
        {
            foreach (IDMLOperator o in ops)
            {
                o.Dispose();
            }
        }
    }
}
