using System.Diagnostics;
using DirectLLM.Gpu;
using Vortice.Direct3D12;
using Vortice.Direct3D12.Debug;
using Vortice.DXGI;

/// <summary>A buffer of <see cref="SpikeDevice"/> with its state in the open command list.</summary>
internal sealed unsafe class SpikeBuffer(ID3D12Resource resource, HeapType heap, byte* mapped)
{
    public readonly ID3D12Resource Resource = resource;
    public readonly HeapType Heap = heap;
    public readonly byte* Mapped = mapped;
    public readonly ulong Address = resource.GPUVirtualAddress;
    public ResourceStates State;
    public ulong Epoch;
    public bool Written;

    public Span<uint> Words(int count) => new(Mapped, count);
}

internal sealed record SpikeKernel(ID3D12PipelineState Pipeline, int Srvs, int Uavs);

/// <summary>A bare D3D12 compute device for the predication spike: predication, ExecuteIndirect and
/// WriteBufferImmediate have no entry point in <see cref="GpuDevice"/>, and the spike must not change the engine. It
/// submits as the engine does (one compute queue, one open list, rotating allocators, a fence signal per submission,
/// spin waits) and tracks buffer states per list the same way: promotion from COMMON, automatic transitions and UAV
/// barriers.</summary>
internal sealed unsafe class SpikeDevice : IDisposable
{
    private const int Queries = 2;
    private static readonly TimeSpan HangTimeout = TimeSpan.FromSeconds(10);

    private readonly ID3D12Device _device;
    private readonly ID3D12CommandQueue _queue;
    private readonly ID3D12GraphicsCommandList _list;
    private readonly ID3D12GraphicsCommandList2? _list2;
    private readonly ID3D12Fence _fence;
    private readonly AutoResetEvent _event = new(false);
    private readonly (ID3D12CommandAllocator Allocator, ulong Fence)[] _frames;
    private readonly ID3D12RootSignature _root;
    private readonly ID3D12CommandSignature _dispatchSignature;
    private readonly ID3D12QueryHeap _queries;
    private readonly SpikeBuffer _queryReadback;
    private readonly ID3D12InfoQueue? _info;
    private readonly List<SpikeBuffer> _buffers = [];
    private readonly List<ID3D12PipelineState> _pipelines = [];
    private readonly List<ResourceBarrier> _barriers = [];
    private readonly WriteBufferImmediateParameter[] _immediate = new WriteBufferImmediateParameter[1];
    private readonly WriteBufferImmediateMode[] _immediateMode = new WriteBufferImmediateMode[1];
    private readonly double _ticksToMs;
    private int _frame;
    private ulong _submitted;
    private ulong _epoch = 1;
    private SpikeKernel? _bound;

    public string AdapterName { get; } = "";

    public string Driver { get; } = "unknown";

    /// <summary>Whether compute lists take WriteBufferImmediate (D3D12_FEATURE_DATA_D3D12_OPTIONS3).</summary>
    public bool HasImmediateWrites => _list2 is not null;

    /// <summary>Messages the debug layer raised at warning level or above.</summary>
    public int DebugMessages { get; private set; }

    /// <summary>Off: no UAV barrier between dispatches that write the same buffer (they write different words).</summary>
    public bool UavBarriers { get; set; } = true;

    /// <summary>Submissions so far.</summary>
    public ulong Submissions => _submitted;

    public SpikeDevice(int adapterIndex, int frames, bool debugLayer)
    {
        if (debugLayer)
        {
            if (D3D12.D3D12GetDebugInterface(out ID3D12Debug? debug).Failure)
            {
                throw new InvalidOperationException("the D3D12 debug layer is not installed (Graphics Tools feature)");
            }
            debug!.EnableDebugLayer();
            debug.Dispose();
        }
        using IDXGIFactory6 factory = DXGI.CreateDXGIFactory2<IDXGIFactory6>(false);
        ID3D12Device? device = null;
        for (uint i = (uint)Math.Max(0, adapterIndex);
             device is null &&
             factory.EnumAdapterByGpuPreference(i, GpuPreference.HighPerformance, out IDXGIAdapter1? adapter).Success; i++)
        {
            using (adapter)
            {
                AdapterDescription1 description = adapter!.Description1;
                bool software = (description.Flags & AdapterFlags.Software) != AdapterFlags.None;
                if ((adapterIndex >= 0 || !software) &&
                    D3D12.D3D12CreateDevice(adapter, Vortice.Direct3D.FeatureLevel.Level_11_0, out device).Success)
                {
                    AdapterName = description.Description;
                    if (adapter.CheckInterfaceSupport<IDXGIDevice>(out long umd))
                    {
                        Driver = $"{(umd >> 48) & 0xFFFF}.{(umd >> 32) & 0xFFFF}.{(umd >> 16) & 0xFFFF}.{umd & 0xFFFF}";
                    }
                }
            }
            if (adapterIndex >= 0)
            {
                break;
            }
        }
        _device = device ?? throw new InvalidOperationException("no Direct3D 12 adapter");
        _info = debugLayer ? _device.QueryInterfaceOrNull<ID3D12InfoQueue>() : null;
        _queue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Compute));
        _queue.GetTimestampFrequency(out ulong frequency).CheckError();
        _ticksToMs = 1000.0 / frequency;
        _fence = _device.CreateFence();
        _frames = new (ID3D12CommandAllocator, ulong)[frames];
        for (int i = 0; i < frames; i++)
        {
            _frames[i].Allocator = _device.CreateCommandAllocator(CommandListType.Compute);
        }
        _list = _device.CreateCommandList<ID3D12GraphicsCommandList>(CommandListType.Compute, _frames[0].Allocator);
        var options3 = new FeatureDataD3D12Options3();
        if (_device.CheckFeatureSupport(Vortice.Direct3D12.Feature.Options3, ref options3) &&
            (options3.WriteBufferImmediateSupportFlags & CommandListSupportFlags.Compute) != 0)
        {
            _list2 = _list.QueryInterfaceOrNull<ID3D12GraphicsCommandList2>();
        }

        // b0: 8 constants; t0, t1; u0, u1.
        _root = _device.CreateRootSignature(new VersionedRootSignatureDescription(new RootSignatureDescription1(
            RootSignatureFlags.None,
            [
                new RootParameter1(new RootConstants(0, 0, 8), ShaderVisibility.All),
                new RootParameter1(RootParameterType.ShaderResourceView,
                    new RootDescriptor1(0, 0, RootDescriptorFlags.DataVolatile), ShaderVisibility.All),
                new RootParameter1(RootParameterType.ShaderResourceView,
                    new RootDescriptor1(1, 0, RootDescriptorFlags.DataVolatile), ShaderVisibility.All),
                new RootParameter1(RootParameterType.UnorderedAccessView,
                    new RootDescriptor1(0, 0, RootDescriptorFlags.DataVolatile), ShaderVisibility.All),
                new RootParameter1(RootParameterType.UnorderedAccessView,
                    new RootDescriptor1(1, 0, RootDescriptorFlags.DataVolatile), ShaderVisibility.All),
            ])));
        // Only the group counts come from the argument buffer, so the signature names no root signature.
        _dispatchSignature = _device.CreateCommandSignature<ID3D12CommandSignature>(new CommandSignatureDescription(12,
            [new IndirectArgumentDescription { Type = IndirectArgumentType.Dispatch }]), null);
        _queries = _device.CreateQueryHeap<ID3D12QueryHeap>(new QueryHeapDescription(QueryHeapType.Timestamp, Queries));
        _queryReadback = Buffer(Queries * 8, HeapType.Readback);
    }

    // --------------------------------------------------------------- resources

    public SpikeBuffer Buffer(int bytes, HeapType heap)
    {
        (ResourceFlags flags, ResourceStates state) = heap switch
        {
            HeapType.Upload => (ResourceFlags.None, ResourceStates.GenericRead),
            HeapType.Readback => (ResourceFlags.None, ResourceStates.CopyDest),
            _ => (ResourceFlags.AllowUnorderedAccess, ResourceStates.Common),
        };
        ID3D12Resource resource = _device.CreateCommittedResource(new HeapProperties(heap), HeapFlags.None,
            ResourceDescription.Buffer((ulong)bytes, flags), state);
        var buffer = new SpikeBuffer(resource, heap, heap == HeapType.Default ? null : resource.Map<byte>(0));
        _buffers.Add(buffer);
        return buffer;
    }

    public SpikeKernel Kernel(CompiledShader shader)
    {
        ID3D12PipelineState pipeline = _device.CreateComputePipelineState(new ComputePipelineStateDescription
        {
            RootSignature = _root,
            ComputeShader = shader.Bytecode,
        });
        _pipelines.Add(pipeline);
        return new SpikeKernel(pipeline, shader.SrvCount, shader.UavCount);
    }

    // --------------------------------------------------------------- recording

    private void Require(SpikeBuffer buffer, ResourceStates state)
    {
        if (buffer.Heap != HeapType.Default)
        {
            return; // GENERIC_READ or COPY_DEST for good
        }
        if (buffer.Epoch != _epoch)
        {
            // Buffers decay to COMMON after every ExecuteCommandLists.
            (buffer.Epoch, buffer.State, buffer.Written) = (_epoch, ResourceStates.Common, false);
        }
        if (buffer.State == ResourceStates.Common)
        {
            buffer.State = state;
        }
        else if (buffer.State != state)
        {
            _barriers.Add(ResourceBarrier.BarrierTransition(buffer.Resource, buffer.State, state));
            (buffer.State, buffer.Written) = (state, false);
        }
        else if (state == ResourceStates.UnorderedAccess && buffer.Written && UavBarriers)
        {
            _barriers.Add(ResourceBarrier.BarrierUnorderedAccessView(buffer.Resource));
            buffer.Written = false;
        }
    }

    private void FlushBarriers()
    {
        if (_barriers.Count > 0)
        {
            _list.ResourceBarrier(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_barriers));
            _barriers.Clear();
        }
    }

    /// <summary>Records a dispatch. With <paramref name="args"/> it is an ExecuteIndirect of at most one command whose
    /// group counts are read from <paramref name="args"/>, and whose command count from <paramref name="count"/> when
    /// that is given.</summary>
    public void Dispatch(SpikeKernel kernel, uint groups, ReadOnlySpan<uint> constants, SpikeBuffer? srv, SpikeBuffer uav,
        SpikeBuffer? uav1 = null, SpikeBuffer? args = null, uint argsOffset = 0, SpikeBuffer? count = null)
    {
        if (srv is not null)
        {
            Require(srv, ResourceStates.NonPixelShaderResource);
        }
        Require(uav, ResourceStates.UnorderedAccess);
        if (uav1 is not null)
        {
            Require(uav1, ResourceStates.UnorderedAccess);
        }
        if (args is not null)
        {
            Require(args, ResourceStates.IndirectArgument);
        }
        if (count is not null)
        {
            Require(count, ResourceStates.IndirectArgument);
        }
        FlushBarriers();
        if (_bound is null)
        {
            _list.SetComputeRootSignature(_root);
        }
        if (!ReferenceEquals(_bound, kernel))
        {
            _list.SetPipelineState(kernel.Pipeline);
            _bound = kernel;
        }
        fixed (uint* data = constants)
        {
            _list.SetComputeRoot32BitConstants(0, (uint)constants.Length, data, 0);
        }
        if (srv is not null)
        {
            _list.SetComputeRootShaderResourceView(1, srv.Address);
        }
        _list.SetComputeRootUnorderedAccessView(3, uav.Address);
        uav.Written = true;
        if (uav1 is not null)
        {
            _list.SetComputeRootUnorderedAccessView(4, uav1.Address);
            uav1.Written = true;
        }
        if (args is null)
        {
            _list.Dispatch(groups, 1, 1);
        }
        else
        {
            _list.ExecuteIndirect(_dispatchSignature, 1, args.Resource, argsOffset, count?.Resource, 0);
        }
    }

    public void Copy(SpikeBuffer to, int toOffset, SpikeBuffer from, int fromOffset, int bytes)
    {
        Require(to, ResourceStates.CopyDest);
        Require(from, ResourceStates.CopySource);
        FlushBarriers();
        _list.CopyBufferRegion(to.Resource, (ulong)toOffset, from.Resource, (ulong)fromOffset, (ulong)bytes);
    }

    /// <summary>The commands that follow run only while the 64-bit word is zero (<paramref name="skipIfZero"/>: only
    /// while it is not). The GPU reads the word here, once.</summary>
    public void Predicate(SpikeBuffer word, int offset, bool skipIfZero = false)
    {
        Require(word, ResourceStates.Predication);
        FlushBarriers();
        _list.SetPredication(word.Resource, (ulong)offset, skipIfZero ? PredicationOp.EqualZero : PredicationOp.NotEqualZero);
    }

    public void EndPredicate() => _list.SetPredication(null, 0, PredicationOp.EqualZero);

    /// <summary>WriteBufferImmediate of one word into a readback buffer.</summary>
    public void WriteImmediate(SpikeBuffer to, int offset, uint value, WriteBufferImmediateMode mode)
    {
        Require(to, ResourceStates.CopyDest);
        FlushBarriers();
        _immediate[0] = new WriteBufferImmediateParameter(to.Address + (ulong)offset, value);
        _immediateMode[0] = mode;
        _list2!.WriteBufferImmediate(_immediate, _immediateMode);
    }

    // --------------------------------------------------------------- submission

    public ulong Submit()
    {
        FlushBarriers();
        _list.Close();
        _queue.ExecuteCommandList(_list);
        ulong value = ++_submitted;
        _queue.Signal(_fence, value).CheckError();
        _frames[_frame].Fence = value;
        _frame = (_frame + 1) % _frames.Length;
        if (!IsComplete(_frames[_frame].Fence))
        {
            WaitSpin(_frames[_frame].Fence);
        }
        _frames[_frame].Allocator.Reset();
        _list.Reset(_frames[_frame].Allocator);
        _bound = null;
        _epoch++;
        if (_info is not null)
        {
            DrainMessages();
        }
        return value;
    }

    public bool IsComplete(ulong fence) => _fence.CompletedValue >= fence;

    /// <summary>The engine's route wait (GpuBackend.WaitSpin): spin up to 3 ms, then block.</summary>
    public void WaitSpin(ulong fence)
    {
        long end = Stopwatch.GetTimestamp() + 3 * Stopwatch.Frequency / 1000;
        while (!IsComplete(fence))
        {
            if (Stopwatch.GetTimestamp() >= end)
            {
                WaitEvent(fence);
                return;
            }
            Thread.SpinWait(20);
        }
        CheckRemoved();
    }

    public void WaitEvent(ulong fence)
    {
        if (!IsComplete(fence))
        {
            _fence.SetEventOnCompletion(fence, _event).CheckError();
            if (!_event.WaitOne(HangTimeout) && !IsComplete(fence))
            {
                CheckRemoved();
                throw new TimeoutException($"GPU work (fence {fence}) did not finish within {HangTimeout}");
            }
        }
        CheckRemoved();
    }

    /// <summary>A removed device completes every fence (with ulong.MaxValue): do not take that for a result.</summary>
    private void CheckRemoved()
    {
        if (_fence.CompletedValue == ulong.MaxValue || _device.DeviceRemovedReason.Failure)
        {
            throw new InvalidOperationException($"device removed: {_device.DeviceRemovedReason}");
        }
    }

    /// <summary>Submits one list and returns the GPU time of <paramref name="body"/> in ms. <paramref name="before"/>
    /// and <paramref name="after"/> are in the list but not in the time.</summary>
    public double Time(Action? before, Action body, Action? after = null)
    {
        before?.Invoke();
        FullBarrier();
        _list.EndQuery(_queries, QueryType.Timestamp, 0);
        body();
        FullBarrier();
        _list.EndQuery(_queries, QueryType.Timestamp, 1);
        after?.Invoke();
        _list.ResolveQueryData(_queries, QueryType.Timestamp, 0, Queries, _queryReadback.Resource, 0);
        WaitSpin(Submit());
        var ticks = (ulong*)_queryReadback.Mapped;
        return (ticks[1] - ticks[0]) * _ticksToMs;
    }

    private void FullBarrier()
    {
        _barriers.Add(ResourceBarrier.BarrierUnorderedAccessView(null));
        FlushBarriers();
    }

    private void DrainMessages()
    {
        ulong count = _info!.NumStoredMessages;
        for (ulong i = 0; i < count; i++)
        {
            Message message = _info.GetMessage(i);
            if (message.Severity is MessageSeverity.Info or MessageSeverity.Message)
            {
                continue;
            }
            if (DebugMessages++ < 20)
            {
                Console.Error.WriteLine($"D3D12 {message.Severity}: {message.Description}");
            }
        }
        _info.ClearStoredMessages();
    }

    public void Dispose()
    {
        try
        {
            if (_submitted > 0)
            {
                WaitEvent(_submitted);
            }
        }
        catch (Exception e) when (e is TimeoutException or InvalidOperationException)
        {
            // Hung or removed: release anyway, the failure was reported by the wait that hit it.
        }
        foreach (SpikeBuffer buffer in _buffers)
        {
            buffer.Resource.Dispose();
        }
        foreach (ID3D12PipelineState pipeline in _pipelines)
        {
            pipeline.Dispose();
        }
        _queries.Dispose();
        _dispatchSignature.Dispose();
        _root.Dispose();
        _list2?.Dispose();
        _list.Dispose();
        foreach ((ID3D12CommandAllocator allocator, ulong _) in _frames)
        {
            allocator.Dispose();
        }
        _fence.Dispose();
        _queue.Dispose();
        _info?.Dispose();
        _device.Dispose();
        _event.Dispose();
    }
}
