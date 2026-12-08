using Vortice.DirectML;

namespace DirectLLM.Gpu;

/// <summary>A DirectML GEMM recorded into the device's command list next to
/// custom dispatches: <c>Y[M,N] = X[M,K] * W[N,K]^T</c> (W row-major as GGUF
/// stores it, so TransformB = Transpose). Inputs are bound at execution
/// (not owned by DML), so the weight buffer stays ours. Initialized once in
/// the constructor (one submission).</summary>
public sealed class DmlGemm : IDisposable
{
    private readonly GpuDevice _device;
    private readonly IDMLCompiledOperator _compiled;
    private readonly IDMLBindingTable _table;
    private readonly GpuBuffer? _temporary;
    private readonly GpuBuffer? _persistent;

    public DmlGemm(GpuDevice device, uint m, uint n, uint k, TensorDataType dataType = TensorDataType.Float16,
        ExecutionFlags flags = ExecutionFlags.None)
    {
        _device = device;
        M = m;
        N = n;
        K = k;
        DataType = dataType;
        BufferTensorDescription x = Describe(dataType, m, k);
        BufferTensorDescription w = Describe(dataType, n, k);
        BufferTensorDescription y = Describe(dataType, m, n);
        XBytes = x.TotalTensorSizeInBytes;
        WBytes = w.TotalTensorSizeInBytes;
        YBytes = y.TotalTensorSizeInBytes;

        IDMLDevice1 dml = device.Dml;
        using (IDMLOperator op = dml.CreateOperator(new GeneralMatrixMultiplyOperatorDescription
        {
            ATensor = x,
            BTensor = w,
            OutputTensor = y,
            TransformA = MatrixTransform.None,
            TransformB = MatrixTransform.Transpose,
            Alpha = 1.0f,
            Beta = 0.0f,
        }))
        {
            _compiled = dml.CompileOperator(op, flags);
        }

        using IDMLOperatorInitializer initializer = dml.CreateOperatorInitializer(_compiled);
        BindingProperties initProps = initializer.GetBindingProperties();
        BindingProperties execProps = _compiled.GetBindingProperties();
        uint descriptors = Math.Max(Math.Max(initProps.RequiredDescriptorCount, execProps.RequiredDescriptorCount), 1);
        (Vortice.Direct3D12.CpuDescriptorHandle cpu, Vortice.Direct3D12.GpuDescriptorHandle gpu) =
            device.AllocateDmlDescriptors(descriptors);

        ulong temporarySize = Math.Max(initProps.TemporaryResourceSize, execProps.TemporaryResourceSize);
        if (temporarySize > 0)
        {
            _temporary = device.CreateBuffer(temporarySize, GpuBufferKind.Device, "dml-gemm-temp");
        }
        if (execProps.PersistentResourceSize > 0)
        {
            _persistent = device.CreateBuffer(execProps.PersistentResourceSize, GpuBufferKind.Device,
                "dml-gemm-persistent");
        }
        TemporaryBytes = temporarySize;
        PersistentBytes = execProps.PersistentResourceSize;

        _table = dml.CreateBindingTable(new BindingTableDescription
        {
            Dispatchable = initializer,
            CPUDescriptorHandle = cpu,
            GPUDescriptorHandle = gpu,
            SizeInDescriptors = descriptors,
        });
        if (_persistent is not null)
        {
            _table.BindOutputs(new BufferBinding
            {
                Buffer = _persistent.Resource, Offset = 0, SizeInBytes = execProps.PersistentResourceSize,
            });
        }
        if (initProps.TemporaryResourceSize > 0)
        {
            _table.BindTemporaryResource(new BufferBinding
            {
                Buffer = _temporary!.Resource, Offset = 0, SizeInBytes = initProps.TemporaryResourceSize,
            });
        }
        device.RecordDml(initializer, _table, Buffers());
        device.ExecuteAndWait("DirectML GEMM initialize");

        _table.Reset(new BindingTableDescription
        {
            Dispatchable = _compiled,
            CPUDescriptorHandle = cpu,
            GPUDescriptorHandle = gpu,
            SizeInDescriptors = descriptors,
        }).CheckError();
        if (_persistent is not null)
        {
            _table.BindPersistentResource(new BufferBinding
            {
                Buffer = _persistent.Resource, Offset = 0, SizeInBytes = execProps.PersistentResourceSize,
            });
        }
        if (execProps.TemporaryResourceSize > 0)
        {
            _table.BindTemporaryResource(new BufferBinding
            {
                Buffer = _temporary!.Resource, Offset = 0, SizeInBytes = execProps.TemporaryResourceSize,
            });
        }
    }

    public uint M { get; }
    public uint N { get; }
    public uint K { get; }
    public TensorDataType DataType { get; }
    public ulong XBytes { get; }
    public ulong WBytes { get; }
    public ulong YBytes { get; }
    public ulong TemporaryBytes { get; }
    public ulong PersistentBytes { get; }

    private static BufferTensorDescription Describe(TensorDataType dataType, uint rows, uint columns)
    {
        uint[] sizes = [1, 1, rows, columns];
        return new BufferTensorDescription
        {
            DataType = dataType,
            Sizes = sizes,
            TotalTensorSizeInBytes = BufferTensorDescription.CalculateMinimumImpliedSize(dataType, sizes),
        };
    }

    private GpuBuffer[] Buffers(params GpuBuffer[] extra)
    {
        var list = new List<GpuBuffer>(extra);
        if (_temporary is not null)
        {
            list.Add(_temporary);
        }
        if (_persistent is not null)
        {
            list.Add(_persistent);
        }
        return list.ToArray();
    }

    /// <summary>Record the GEMM into the device's open command list. The
    /// binding table is rebound each call, so recording the same op twice
    /// with different buffers in one list is not supported (the second
    /// binding would win); use one DmlGemm per call site.</summary>
    public void Record(GpuBufferRange x, GpuBufferRange w, GpuBufferRange y)
    {
        Check(x, XBytes, "X");
        Check(w, WBytes, "W");
        Check(y, YBytes, "Y");
        _table.BindInputs(
            new BufferBinding { Buffer = x.Buffer.Resource, Offset = x.Offset, SizeInBytes = XBytes },
            new BufferBinding { Buffer = w.Buffer.Resource, Offset = w.Offset, SizeInBytes = WBytes },
            default(BindingDescription));
        _table.BindOutputs(new BufferBinding { Buffer = y.Buffer.Resource, Offset = y.Offset, SizeInBytes = YBytes });
        _device.RecordDml(_compiled, _table, Buffers(x.Buffer, w.Buffer, y.Buffer));
    }

    private static void Check(GpuBufferRange range, ulong bytes, string what)
    {
        range.Buffer.CheckRange(range.Offset, bytes);
        if (range.Buffer.Kind is not (GpuBufferKind.Device or GpuBufferKind.HostVisible))
        {
            throw new ArgumentException($"DML GEMM {what} must be a UAV-capable buffer");
        }
    }

    public void Dispose()
    {
        _table.Dispose();
        _compiled.Dispose();
        _temporary?.Dispose();
        _persistent?.Dispose();
    }
}
