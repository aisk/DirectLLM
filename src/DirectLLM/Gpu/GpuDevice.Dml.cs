using SharpGen.Runtime;
using Vortice.Direct3D12;
using Vortice.DirectML;

namespace DirectLLM.Gpu;

// GpuDevice: DirectML (off unless GpuDeviceOptions.EnableDirectML): the DML device and recorder, the shared
// descriptor heap of its binding tables, DML dispatches. The engine uses it for prefill attention (DmlAttention).
internal sealed unsafe partial class GpuDevice
{
    // DirectML.
    private readonly IDMLDevice1? _dml;
    private readonly IDMLCommandRecorder? _dmlRecorder;
    private ID3D12DescriptorHeap? _dmlHeap;
    private ID3D12DescriptorHeap[]? _dmlHeaps;
    private readonly uint _descriptorIncrement;
    private readonly List<(uint Start, uint Count)> _dmlFree = new();

    /// <summary>Descriptors of <see cref="_dmlHeap"/>.</summary>
    private uint _dmlCapacity;

    /// <summary>Whether a descriptor of <see cref="_dmlHeap"/> was handed out or the heap was set on a command list:
    /// from then on <see cref="ReserveDmlDescriptors"/> cannot replace it.</summary>
    private bool _dmlHeapUsed;

    public IDMLDevice1 Dml => _dml ?? throw new InvalidOperationException("DirectML was not enabled");

    public bool HasDml => _dml is not null;

    /// <summary>Why DirectML is unavailable on a device created with <see cref="GpuDeviceOptions.EnableDirectML"/>
    /// and <see cref="GpuDeviceOptions.DirectMLOptional"/> (null when it is available or was not requested).</summary>
    public string? DmlError { get; private set; }

    /// <summary>Size of one descriptor in the DirectML descriptor heap.</summary>
    public uint DmlDescriptorIncrement => _descriptorIncrement;

    /// <summary>Constructor part: the descriptor increment and, with <see cref="GpuDeviceOptions.EnableDirectML"/>,
    /// the DirectML device, its command recorder and the shader-visible descriptor heap of its binding tables.
    /// Nothing DirectML is created when it is off. The outputs are the readonly fields themselves, so whatever was
    /// created before a later step throws is disposed by the constructor's cleanup.</summary>
    private void CreateDml(GpuDeviceOptions options, out IDMLDevice1? dml, out IDMLCommandRecorder? recorder,
        out ID3D12DescriptorHeap? heap, out ID3D12DescriptorHeap[]? heaps, out uint descriptorIncrement)
    {
        dml = null;
        recorder = null;
        heap = null;
        heaps = null;
        descriptorIncrement = _device.GetDescriptorHandleIncrementSize(
            DescriptorHeapType.ConstantBufferViewShaderResourceViewUnorderedAccessView);
        if (!options.EnableDirectML)
        {
            return;
        }
        try
        {
            try
            {
                dml = DML.DMLCreateDevice<IDMLDevice1>(_device,
                    DebugLayerActive ? CreateDeviceFlags.Debug : CreateDeviceFlags.None);
            }
            catch (SharpGenException) when (DebugLayerActive)
            {
                dml = DML.DMLCreateDevice<IDMLDevice1>(_device, CreateDeviceFlags.None);
            }
            recorder = dml.CreateCommandRecorder();
            heap = CreateDmlHeap((uint)options.DmlDescriptorCapacity);
            heaps = [heap];
            _dmlCapacity = (uint)options.DmlDescriptorCapacity;
            _dmlFree.Add((0, _dmlCapacity));
        }
        catch (Exception e) when (options.DirectMLOptional && e is SharpGenException or DllNotFoundException
                                      or EntryPointNotFoundException or BadImageFormatException)
        {
            heap?.Dispose();
            recorder?.Dispose();
            dml?.Dispose();
            heap = null;
            heaps = null;
            recorder = null;
            dml = null;
            DmlError = e.Message.Split('\n')[0].Trim();
        }
    }

    /// <summary>The highest DirectML feature level <paramref name="dml"/> supports ("6.4"), or null if the query fails.</summary>
    private static string? DmlFeatureLevel(IDMLDevice1 dml)
    {
        try
        {
            FeatureLevel[] levels = Enum.GetValues<FeatureLevel>();
            FeatureLevel max = dml.CheckFeatureLevelsSupport(levels);
            return $"{((int)max >> 12) & 0xF}.{((int)max >> 8) & 0xF}";
        }
        catch (Exception e) when (e is SharpGenException or EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>The names of the metacommands the driver offers (ID3D12Device5::EnumerateMetaCommands): the
    /// vendor-optimized operators DirectML may use, e.g. a GEMM on matrix units. Empty when the runtime has no
    /// ID3D12Device5 or the query fails. Not cached; for reports, not for the hot path.</summary>
    public IReadOnlyList<string> MetaCommands()
    {
        ThrowIfLost();
        try
        {
            using ID3D12Device5? device5 = _device.QueryInterfaceOrNull<ID3D12Device5>();
            if (device5 is null)
            {
                return [];
            }
            uint count = 0;
            device5.EnumerateMetaCommands(ref count, null);
            if (count == 0)
            {
                return [];
            }
            var descriptions = new MetaCommandDescription[count];
            device5.EnumerateMetaCommands(ref count, descriptions);
            return descriptions.Take((int)count).Select(d => d.Name ?? d.Id.ToString()).ToArray();
        }
        catch (SharpGenException)
        {
            return [];
        }
    }

    // -------------------------------------------------------------- DirectML

    private ID3D12DescriptorHeap CreateDmlHeap(uint capacity) => _device.CreateDescriptorHeap(new DescriptorHeapDescription(
        DescriptorHeapType.ConstantBufferViewShaderResourceViewUnorderedAccessView, capacity,
        DescriptorHeapFlags.ShaderVisible));

    /// <summary>Descriptors of the shared DirectML descriptor heap (0 without DirectML).</summary>
    public int DmlDescriptorCapacity => (int)_dmlCapacity;

    /// <summary>Grows the shared DirectML descriptor heap to at least <paramref name="capacity"/> descriptors, for what
    /// is decided after the device exists (the DirectML GEMMs, once the kernel paths resolved): the heap is replaced
    /// while none of its descriptors was handed out yet. Returns whether it holds that many now: false without
    /// DirectML, or when the heap is in use already (a DirectML GEMM then releases and rebuilds shapes beyond it).</summary>
    public bool ReserveDmlDescriptors(int capacity)
    {
        ThrowIfLost();
        if (_dmlHeap is null)
        {
            return false;
        }
        if (capacity <= _dmlCapacity)
        {
            return true;
        }
        if (_dmlHeapUsed)
        {
            return false;
        }
        ID3D12DescriptorHeap heap = CreateDmlHeap((uint)capacity);
        _dmlHeap.Dispose();
        _dmlHeap = heap;
        _dmlHeaps = [heap];
        _dmlCapacity = (uint)capacity;
        _dmlFree.Clear();
        _dmlFree.Add((0, _dmlCapacity));
        return true;
    }

    /// <summary>Reserve <paramref name="count"/> descriptors in the shared
    /// DirectML descriptor heap (first fit). Return them with
    /// <see cref="FreeDmlDescriptors"/>.</summary>
    public (uint Start, CpuDescriptorHandle Cpu, GpuDescriptorHandle Gpu) AllocateDmlDescriptors(uint count)
    {
        ThrowIfLost();
        if (_dmlHeap is null)
        {
            throw new InvalidOperationException("DirectML was not enabled");
        }
        _dmlHeapUsed = true;
        for (int i = 0; i < _dmlFree.Count; i++)
        {
            (uint start, uint free) = _dmlFree[i];
            if (free < count)
            {
                continue;
            }
            if (free == count)
            {
                _dmlFree.RemoveAt(i);
            }
            else
            {
                _dmlFree[i] = (start + count, free - count);
            }
            var cpu = new CpuDescriptorHandle(_dmlHeap.GetCPUDescriptorHandleForHeapStart(), (int)start,
                _descriptorIncrement);
            var gpu = new GpuDescriptorHandle(_dmlHeap.GetGPUDescriptorHandleForHeapStart(), (int)start,
                _descriptorIncrement);
            return (start, cpu, gpu);
        }
        throw new DmlDescriptorsExhaustedException($"DirectML descriptor heap exhausted ({count} descriptors requested)");
    }

    /// <summary>Return descriptors once the GPU no longer uses them (after
    /// <paramref name="fence"/>; ulong.MaxValue = after the open list).</summary>
    public void FreeDmlDescriptors(uint start, uint count, ulong fence) =>
        ReleaseLater(new DescriptorRelease(this, start, count), fence);

    private sealed class DescriptorRelease(GpuDevice device, uint start, uint count) : IDisposable
    {
        public void Dispose()
        {
            device._dmlFree.Add((start, count));
            device._dmlFree.Sort((a, b) => a.Start.CompareTo(b.Start));
            for (int i = device._dmlFree.Count - 1; i > 0; i--)
            {
                (uint s0, uint c0) = device._dmlFree[i - 1];
                (uint s1, uint c1) = device._dmlFree[i];
                if (s0 + c0 == s1)
                {
                    device._dmlFree[i - 1] = (s0, c0 + c1);
                    device._dmlFree.RemoveAt(i);
                }
            }
        }
    }

    /// <summary>Record a DirectML dispatch (operator or initializer) into the
    /// open list. The buffers it binds are moved to UNORDERED_ACCESS first and
    /// treated as written afterwards (later consumers get barriers). The
    /// compute root signature and PSO are re-bound lazily on the next
    /// <see cref="Dispatch"/>; custom kernels need no descriptor heap, so the
    /// DML heap may stay set.</summary>
    public void RecordDml(IDMLDispatchable dispatchable, IDMLBindingTable bindings, ReadOnlySpan<GpuBufferRange> buffers)
    {
        ThrowIfLost();
        foreach (GpuBufferRange buffer in buffers)
        {
            Require(buffer, ResourceStates.UnorderedAccess);
        }
        FlushBarriers();
        _dmlHeapUsed = true;
        _list.SetDescriptorHeaps(1, _dmlHeaps!);
        _dmlRecorder!.RecordDispatch(_list, dispatchable, bindings);
        _recorded = true;
        CommandCount++;
        InvalidateComputeState();
        foreach (GpuBufferRange buffer in buffers)
        {
            buffer.Buffer.PendingWrites.Add((buffer.Offset, buffer.Length));
        }
    }

    /// <summary>Record a DirectML dispatch into an isolated list (see
    /// <see cref="ExecuteIsolated"/>), e.g. an operator initializer.</summary>
    internal ulong ExecuteDmlIsolated(IDMLDispatchable dispatchable, IDMLBindingTable bindings, string what) =>
        ExecuteIsolated(list =>
        {
            _dmlHeapUsed = true;
            list.SetDescriptorHeaps(1, _dmlHeaps!);
            _dmlRecorder!.RecordDispatch(list, dispatchable, bindings);
        }, what);

    private void DisposeDml()
    {
        _dmlHeap?.Dispose();
        _dmlRecorder?.Dispose();
        _dml?.Dispose();
    }
}
