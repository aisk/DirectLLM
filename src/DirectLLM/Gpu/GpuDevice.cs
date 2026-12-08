using System.Diagnostics;
using SharpGen.Runtime;
using Vortice.Direct3D12;
using Vortice.DirectML;
using Vortice.DXGI;

namespace DirectLLM.Gpu;

/// <summary>How to open a <see cref="GpuDevice"/>.</summary>
public sealed record GpuDeviceOptions
{
    /// <summary>Index in DXGI high-performance order (see
    /// <see cref="GpuDevice.EnumerateAdapters"/>); -1 picks the first hardware
    /// adapter. An explicit index may select WARP.</summary>
    public int AdapterIndex { get; init; } = -1;

    /// <summary>Enable the D3D12 debug layer (and DML debug device).</summary>
    public bool DebugLayer { get; init; }

    /// <summary>Create a DirectML device on the same D3D12 device.</summary>
    public bool EnableDirectML { get; init; } = true;

    /// <summary>Timestamp queries available per submission (two per region).</summary>
    public int TimestampCapacity { get; init; } = 4096;

    /// <summary>Shader-visible descriptors reserved for DirectML binding tables.</summary>
    public int DmlDescriptorCapacity { get; init; } = 4096;
}

public readonly record struct GpuAdapterInfo(int Index, string Name, ulong DedicatedVideoMemory, bool Software);

/// <summary>GPU time of one region of the last submission.</summary>
public readonly record struct GpuTiming(string Name, double Milliseconds);

/// <summary>One D3D12 device with a compute queue, one command list that is
/// always open for recording, a fence, timestamp queries, and optionally a
/// DirectML device on the same D3D12 device. Synchronous by design: callers
/// record, then <see cref="ExecuteAndWait"/>.
///
/// Custom kernels share one root signature (<see cref="ComputeBinding"/>):
/// root constants at b0, raw-buffer root SRVs at t0..t3 and root UAVs at
/// u0..u3, all bound by GPU virtual address, so no descriptor heap is needed
/// for them. DirectML dispatches set their own descriptor heap; the device
/// re-binds root signature and PSO lazily after each one.</summary>
public sealed unsafe class GpuDevice : IDisposable
{
    private readonly ID3D12Device _device;
    private readonly ID3D12Device1? _device1;
    private readonly IDXGIAdapter3? _adapter3;
    private readonly ID3D12CommandQueue _queue;
    private readonly ID3D12CommandAllocator _allocator;
    private readonly ID3D12GraphicsCommandList _list;
    private readonly ID3D12Fence _fence;
    private readonly AutoResetEvent _fenceEvent = new(false);
    private ulong _fenceValue;

    private readonly ID3D12RootSignature _rootSignature;
    private readonly GpuBuffer _dummy;

    // Everything the open command list touches, made resident in one call
    // before submission (see ExecuteAndWait).
    private readonly HashSet<ID3D12Pageable> _residencySet = new();

    // Lazily re-bound compute state; cleared by a DML dispatch.
    private bool _rootSignatureBound;
    private ComputeKernel? _boundKernel;

    // Timestamps.
    private readonly ID3D12QueryHeap _queryHeap;
    private readonly GpuBuffer _queryReadback;
    private readonly int _queryCapacity;
    private int _nextQuery;
    private readonly List<(string Name, int Begin, int End)> _regions = new();

    // Staging for the synchronous Upload/Readback helpers.
    private GpuBuffer? _uploadStaging;
    private GpuBuffer? _readbackStaging;
    private const ulong StagingChunk = 64UL << 20;

    // DirectML.
    private readonly IDMLDevice1? _dml;
    private readonly IDMLCommandRecorder? _dmlRecorder;
    private readonly ID3D12DescriptorHeap? _dmlHeap;
    private readonly uint _dmlHeapCapacity;
    private readonly uint _descriptorIncrement;
    private uint _dmlHeapNext;

    private readonly Dictionary<GpuBufferKind, ulong> _allocated = new();

    public ID3D12Device Native => _device;

    /// <summary>The command list currently open for recording. Prefer the
    /// helpers on this class so state tracking stays right.</summary>
    public ID3D12GraphicsCommandList CommandList => _list;

    public string AdapterName { get; }

    public ulong DedicatedVideoMemory { get; }

    /// <summary>Timestamp ticks per second of the compute queue.</summary>
    public ulong TimestampFrequency { get; }

    public IDMLDevice1 Dml => _dml ?? throw new InvalidOperationException("DirectML was not enabled");

    public bool HasDml => _dml is not null;

    /// <summary>Whether the D3D12 debug layer could actually be enabled.</summary>
    public bool DebugLayerActive { get; }

    /// <summary>Timings of the last <see cref="ExecuteAndWait"/>, in recording order.</summary>
    public IReadOnlyList<GpuTiming> LastTimings { get; private set; } = Array.Empty<GpuTiming>();

    /// <summary>Number of submissions so far.</summary>
    public ulong SubmissionCount => _fenceValue;

    public static IReadOnlyList<GpuAdapterInfo> EnumerateAdapters()
    {
        using IDXGIFactory6 factory = DXGI.CreateDXGIFactory2<IDXGIFactory6>(false);
        var adapters = new List<GpuAdapterInfo>();
        for (uint i = 0;
             factory.EnumAdapterByGpuPreference(i, GpuPreference.HighPerformance, out IDXGIAdapter1? adapter).Success;
             i++)
        {
            using (adapter)
            {
                AdapterDescription1 description = adapter!.Description1;
                adapters.Add(new GpuAdapterInfo((int)i, description.Description,
                    (ulong)description.DedicatedVideoMemory,
                    (description.Flags & AdapterFlags.Software) != AdapterFlags.None));
            }
        }
        return adapters;
    }

    public GpuDevice(GpuDeviceOptions? options = null)
    {
        options ??= new GpuDeviceOptions();
        // The debug layers need the "Graphics Tools" optional feature (and
        // DirectML.Debug.dll); without them the run continues without and
        // DebugLayerActive says so.
        if (options.DebugLayer &&
            D3D12.D3D12GetDebugInterface(out Vortice.Direct3D12.Debug.ID3D12Debug? debug).Success)
        {
            debug!.EnableDebugLayer();
            debug.Dispose();
            DebugLayerActive = true;
        }

        IDXGIFactory6 factory;
        try
        {
            factory = DXGI.CreateDXGIFactory2<IDXGIFactory6>(DebugLayerActive);
        }
        catch (SharpGenException)
        {
            factory = DXGI.CreateDXGIFactory2<IDXGIFactory6>(false);
        }
        using var factoryScope = factory;
        ID3D12Device? device = null;
        int adapterIndex = options.AdapterIndex;
        for (uint i = adapterIndex < 0 ? 0u : (uint)adapterIndex;
             factory.EnumAdapterByGpuPreference(i, GpuPreference.HighPerformance, out IDXGIAdapter1? adapter).Success;
             i++)
        {
            using (adapter)
            {
                AdapterDescription1 description = adapter!.Description1;
                if (adapterIndex < 0 && (description.Flags & AdapterFlags.Software) != AdapterFlags.None)
                {
                    continue;
                }
                if (D3D12.D3D12CreateDevice(adapter, Vortice.Direct3D.FeatureLevel.Level_11_0, out device).Success)
                {
                    AdapterName = description.Description;
                    DedicatedVideoMemory = (ulong)description.DedicatedVideoMemory;
                    _adapter3 = adapter.QueryInterfaceOrNull<IDXGIAdapter3>();
                    break;
                }
                if (adapterIndex >= 0)
                {
                    throw new ArgumentException(
                        $"adapter {adapterIndex} ({description.Description}) cannot create a D3D12 device");
                }
            }
        }
        _device = device ?? throw new InvalidOperationException(
            adapterIndex < 0 ? "no hardware Direct3D 12 device is available" : $"no adapter at index {adapterIndex}");
        AdapterName ??= "unknown adapter";

        try
        {
            _device1 = _device.QueryInterfaceOrNull<ID3D12Device1>();
            _queue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Compute));
            _queue.GetTimestampFrequency(out ulong frequency).CheckError();
            TimestampFrequency = frequency;
            _allocator = _device.CreateCommandAllocator(CommandListType.Compute);
            _list = _device.CreateCommandList<ID3D12GraphicsCommandList>(CommandListType.Compute, _allocator);
            _fence = _device.CreateFence();
            _rootSignature = CreateComputeRootSignature();

            _queryCapacity = options.TimestampCapacity;
            _queryHeap = _device.CreateQueryHeap<ID3D12QueryHeap>(new QueryHeapDescription(
                QueryHeapType.Timestamp, (uint)_queryCapacity));
            _queryReadback = CreateBuffer((ulong)_queryCapacity * 8, GpuBufferKind.Readback, "timestamps");
            _dummy = CreateBuffer(256, GpuBufferKind.Device, "unbound-slot");

            _descriptorIncrement = _device.GetDescriptorHandleIncrementSize(
                DescriptorHeapType.ConstantBufferViewShaderResourceViewUnorderedAccessView);
            if (options.EnableDirectML)
            {
                try
                {
                    _dml = DML.DMLCreateDevice<IDMLDevice1>(_device,
                        DebugLayerActive ? CreateDeviceFlags.Debug : CreateDeviceFlags.None);
                }
                catch (SharpGenException) when (DebugLayerActive)
                {
                    _dml = DML.DMLCreateDevice<IDMLDevice1>(_device, CreateDeviceFlags.None);
                }
                _dmlRecorder = _dml.CreateCommandRecorder();
                _dmlHeapCapacity = (uint)options.DmlDescriptorCapacity;
                _dmlHeap = _device.CreateDescriptorHeap(new DescriptorHeapDescription(
                    DescriptorHeapType.ConstantBufferViewShaderResourceViewUnorderedAccessView,
                    _dmlHeapCapacity, DescriptorHeapFlags.ShaderVisible));
            }
        }
        catch
        {
            DisposeNative();
            throw;
        }
    }

    // ---------------------------------------------------------------- buffers

    /// <summary>Create a committed buffer. Throws for sizes of 4 GiB or more.</summary>
    public GpuBuffer CreateBuffer(ulong size, GpuBufferKind kind, string name = "buffer")
    {
        if (size == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(size), "buffers cannot be empty");
        }
        ulong rounded = (size + 15) & ~15UL;
        if (rounded >= GpuBuffer.MaxSize)
        {
            throw new ArgumentOutOfRangeException(nameof(size),
                $"{name}: {size} bytes; buffers must stay below 4 GiB (split the tensor)");
        }

        (HeapProperties heap, ResourceFlags flags, ResourceStates state) = kind switch
        {
            GpuBufferKind.Device => (new HeapProperties(HeapType.Default), ResourceFlags.AllowUnorderedAccess,
                ResourceStates.Common),
            GpuBufferKind.HostVisible => (new HeapProperties(CpuPageProperty.WriteCombine, MemoryPool.L0),
                ResourceFlags.AllowUnorderedAccess, ResourceStates.Common),
            GpuBufferKind.Upload => (new HeapProperties(HeapType.Upload), ResourceFlags.None,
                ResourceStates.GenericRead),
            GpuBufferKind.Readback => (new HeapProperties(HeapType.Readback), ResourceFlags.None,
                ResourceStates.CopyDest),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };

        ID3D12Resource resource;
        try
        {
            resource = _device.CreateCommittedResource(heap, HeapFlags.None,
                ResourceDescription.Buffer(rounded, flags), state);
        }
        catch (SharpGenException exception)
        {
            CheckDeviceRemoved(exception);
            throw new OutOfVideoMemoryException(
                $"cannot allocate {name} ({rounded >> 20} MiB, {kind}){DescribeBudget()}", exception);
        }
        resource.Name = name;
        _allocated[kind] = AllocatedBytes(kind) + rounded;
        return new GpuBuffer(this, resource, rounded, kind, state, name);
    }

    /// <summary>Bytes currently held in buffers of one kind created by this device.</summary>
    public ulong AllocatedBytes(GpuBufferKind kind) => _allocated.GetValueOrDefault(kind);

    internal void OnBufferDisposed(GpuBuffer buffer)
    {
        _allocated[buffer.Kind] = AllocatedBytes(buffer.Kind) - buffer.Size;
        _residencySet.Remove(buffer.Resource);
    }

    /// <summary>Add something the open command list uses to the residency set
    /// (buffers bound through the helpers are added automatically).</summary>
    public void TrackResidency(ID3D12Pageable pageable) => _residencySet.Add(pageable);

    /// <summary>Set a high residency priority (e.g. on weights).</summary>
    public void SetResidencyPriority(GpuBuffer buffer, ResidencyPriority priority)
    {
        _device1?.SetResidencyPriority(1, new ID3D12Pageable[] { buffer.Resource }, new[] { priority });
    }

    // -------------------------------------------------------------- recording

    /// <summary>Record a state transition if the buffer is not already in
    /// <paramref name="state"/>. Upload and readback buffers never change state.</summary>
    public void Transition(GpuBuffer buffer, ResourceStates state)
    {
        _residencySet.Add(buffer.Resource);
        if (buffer.Kind is GpuBufferKind.Upload or GpuBufferKind.Readback || buffer.State == state)
        {
            return;
        }
        _list.ResourceBarrierTransition(buffer.Resource, buffer.State, state);
        buffer.State = state;
    }

    /// <summary>UAV barrier on one buffer, or on all UAV accesses when null.
    /// Needed between dependent dispatches that write and then read the same
    /// buffer as a UAV.</summary>
    public void UavBarrier(GpuBuffer? buffer = null)
    {
        _list.ResourceBarrier(Vortice.Direct3D12.ResourceBarrier.BarrierUnorderedAccessView(buffer?.Resource));
    }

    /// <summary>Record a GPU copy between buffers.</summary>
    public void Copy(GpuBuffer destination, ulong destinationOffset, GpuBuffer source, ulong sourceOffset,
        ulong bytes)
    {
        destination.CheckRange(destinationOffset, bytes);
        source.CheckRange(sourceOffset, bytes);
        if (destination.Kind is GpuBufferKind.Upload)
        {
            throw new ArgumentException("an upload buffer cannot be a copy destination");
        }
        if (source.Kind is GpuBufferKind.Readback)
        {
            throw new ArgumentException("a readback buffer cannot be a copy source");
        }
        Transition(source, ResourceStates.CopySource);
        Transition(destination, ResourceStates.CopyDest);
        _list.CopyBufferRegion(destination.Resource, destinationOffset, source.Resource, sourceOffset, bytes);
    }

    /// <summary>Record one dispatch of a custom kernel. SRVs and UAVs are root
    /// raw-buffer descriptors at t0.. and u0..; constants go to b0. Buffers
    /// are transitioned automatically (SRV: non-pixel shader resource, UAV:
    /// unordered access). Insert <see cref="UavBarrier"/> yourself between
    /// dispatches that depend on each other through a UAV.</summary>
    public void Dispatch(ComputeKernel kernel, uint groupsX, uint groupsY, uint groupsZ,
        ReadOnlySpan<uint> constants, ReadOnlySpan<GpuBufferRange> srvs, ReadOnlySpan<GpuBufferRange> uavs)
    {
        if (constants.Length > ComputeBinding.MaxConstants || srvs.Length > ComputeBinding.MaxSrvs ||
            uavs.Length > ComputeBinding.MaxUavs)
        {
            throw new ArgumentException($"{kernel.Name}: too many bindings");
        }
        const uint maxGroups = 65535;
        if (groupsX == 0 || groupsY == 0 || groupsZ == 0)
        {
            return;
        }
        if (groupsX > maxGroups || groupsY > maxGroups || groupsZ > maxGroups)
        {
            throw new ArgumentOutOfRangeException(nameof(groupsX),
                $"{kernel.Name}: {groupsX}x{groupsY}x{groupsZ} groups exceeds 65535 per dimension");
        }

        foreach (GpuBufferRange srv in srvs)
        {
            CheckBindable(srv, kernel);
            if (srv.Buffer.Kind != GpuBufferKind.Upload)
            {
                Transition(srv.Buffer, ResourceStates.NonPixelShaderResource);
            }
            _residencySet.Add(srv.Buffer.Resource);
        }
        foreach (GpuBufferRange uav in uavs)
        {
            CheckBindable(uav, kernel);
            if (uav.Buffer.Kind is GpuBufferKind.Upload or GpuBufferKind.Readback)
            {
                throw new ArgumentException($"{kernel.Name}: {uav.Buffer.Name} cannot be a UAV");
            }
            Transition(uav.Buffer, ResourceStates.UnorderedAccess);
        }

        if (!_rootSignatureBound)
        {
            _list.SetComputeRootSignature(_rootSignature);
            _rootSignatureBound = true;
        }
        if (!ReferenceEquals(_boundKernel, kernel))
        {
            _list.SetPipelineState(kernel.Pipeline);
            _boundKernel = kernel;
        }
        if (constants.Length > 0)
        {
            fixed (uint* data = constants)
            {
                _list.SetComputeRoot32BitConstants(ComputeBinding.ConstantsParameter, (uint)constants.Length, data, 0);
            }
        }
        for (int i = 0; i < ComputeBinding.MaxSrvs; i++)
        {
            ulong address = i < srvs.Length ? srvs[i].Buffer.GpuAddress + srvs[i].Offset : _dummy.GpuAddress;
            _list.SetComputeRootShaderResourceView(ComputeBinding.FirstSrvParameter + (uint)i, address);
        }
        for (int i = 0; i < ComputeBinding.MaxUavs; i++)
        {
            ulong address = i < uavs.Length ? uavs[i].Buffer.GpuAddress + uavs[i].Offset : _dummy.GpuAddress;
            _list.SetComputeRootUnorderedAccessView(ComputeBinding.FirstUavParameter + (uint)i, address);
        }
        _list.Dispatch(groupsX, groupsY, groupsZ);
    }

    private static void CheckBindable(GpuBufferRange range, ComputeKernel kernel)
    {
        if (range.Buffer.IsDisposed)
        {
            throw new ObjectDisposedException(range.Buffer.Name);
        }
        if ((range.Offset & 3) != 0 || range.Offset >= range.Buffer.Size)
        {
            throw new ArgumentOutOfRangeException(nameof(range),
                $"{kernel.Name}: offset {range.Offset} into {range.Buffer.Name} must be 4-aligned and inside it");
        }
    }

    /// <summary>Forget the bound root signature and PSO, e.g. after anything
    /// else (DirectML) recorded into the list.</summary>
    public void InvalidateComputeState()
    {
        _rootSignatureBound = false;
        _boundKernel = null;
    }

    // ------------------------------------------------------------- timestamps

    /// <summary>Time the commands recorded until the scope is disposed. The
    /// result shows up in <see cref="LastTimings"/> after the next
    /// <see cref="ExecuteAndWait"/>. Regions may nest. Both ends are preceded
    /// by a global UAV barrier, so regions serialize the work around them.
    /// Caveat (RX 6800, see docs/spike-results.md): a region can come out one
    /// dispatch short (a lone 0.42 ms GEMM read as 0.006 ms; small grids, at
    /// the start or end of a list). A UAV barrier before the timestamp, a
    /// one-thread fence dispatch and resolving in a separate submission did
    /// not fix it. Put many iterations in a region for numbers you rely on;
    /// treat per-layer regions as +-1 dispatch.</summary>
    public TimingScope Time(string name)
    {
        UavBarrier();
        int begin = WriteTimestamp();
        return new TimingScope(this, name, begin);
    }

    private int WriteTimestamp()
    {
        if (_nextQuery >= _queryCapacity)
        {
            throw new InvalidOperationException($"more than {_queryCapacity} timestamps in one submission");
        }
        int index = _nextQuery++;
        _list.EndQuery(_queryHeap, QueryType.Timestamp, (uint)index);
        return index;
    }

    public readonly struct TimingScope : IDisposable
    {
        private readonly GpuDevice _device;
        private readonly string _name;
        private readonly int _begin;

        internal TimingScope(GpuDevice device, string name, int begin)
        {
            _device = device;
            _name = name;
            _begin = begin;
        }

        public void Dispose()
        {
            _device.UavBarrier();
            int end = _device.WriteTimestamp();
            _device._regions.Add((_name, _begin, end));
        }
    }

    // -------------------------------------------------------------- execution

    /// <summary>Close the list, make its working set resident, submit, wait,
    /// check for device removal, resolve timestamps, and reopen the list.
    /// <paramref name="what"/> labels errors.</summary>
    public IReadOnlyList<GpuTiming> ExecuteAndWait(string what = "submission")
    {
        int queries = _nextQuery;
        if (queries > 0)
        {
            _list.ResolveQueryData(_queryHeap, QueryType.Timestamp, 0, (uint)queries, _queryReadback.Resource, 0);
        }
        _list.Close();

        if (_residencySet.Count > 0)
        {
            try
            {
                _device.MakeResident(_residencySet.ToArray());
            }
            catch (SharpGenException exception)
            {
                ResetList();
                CheckDeviceRemoved(exception);
                throw new OutOfVideoMemoryException(
                    $"{what}: not enough video memory to make the working set resident{DescribeBudget()}", exception);
            }
        }

        SubmitAndWait(what);

        var timings = new List<GpuTiming>(_regions.Count);
        if (queries > 0)
        {
            ulong* ticks = (ulong*)_queryReadback.MappedPointer;
            double toMs = 1000.0 / TimestampFrequency;
            foreach ((string name, int begin, int end) in _regions)
            {
                timings.Add(new GpuTiming(name, (ticks[end] - ticks[begin]) * toMs));
            }
        }
        LastTimings = timings;
        ResetList();
        return timings;
    }

    private void SubmitAndWait(string what)
    {
        _queue.ExecuteCommandList(_list);
        _queue.Signal(_fence, ++_fenceValue);
        if (_fence.CompletedValue < _fenceValue)
        {
            _fence.SetEventOnCompletion(_fenceValue, _fenceEvent).CheckError();
            _fenceEvent.WaitOne();
        }

        Result removed = _device.DeviceRemovedReason;
        if (removed.Failure)
        {
            throw new DeviceRemovedException($"{what}: the device was removed: {removed}{DescribeBudget()}");
        }
    }

    private void ResetList()
    {
        _residencySet.Clear();
        _regions.Clear();
        _nextQuery = 0;
        _allocator.Reset();
        _list.Reset(_allocator);
        InvalidateComputeState();
    }

    private void CheckDeviceRemoved(Exception? inner = null)
    {
        Result removed = _device.DeviceRemovedReason;
        if (removed.Failure)
        {
            throw new DeviceRemovedException($"the device was removed: {removed}", inner);
        }
    }

    // --------------------------------------------------- synchronous transfers

    /// <summary>Copy host data into a buffer now. CPU-visible buffers are
    /// written in place; device buffers go through a reused UPLOAD-heap
    /// staging buffer in 64 MiB chunks, one submission per chunk. Anything
    /// already recorded is submitted with the first chunk.</summary>
    public void Upload(GpuBuffer destination, ReadOnlySpan<byte> data, ulong destinationOffset = 0)
    {
        destination.CheckRange(destinationOffset, (ulong)data.Length);
        if (destination.Kind is GpuBufferKind.HostVisible or GpuBufferKind.Upload)
        {
            data.CopyTo(destination.AsSpan(destinationOffset, data.Length));
            return;
        }
        if (destination.Kind is GpuBufferKind.Readback)
        {
            throw new ArgumentException("cannot upload into a readback buffer");
        }
        _uploadStaging ??= CreateBuffer(StagingChunk, GpuBufferKind.Upload, "upload-staging");
        for (int done = 0; done < data.Length;)
        {
            int chunk = (int)Math.Min((ulong)(data.Length - done), StagingChunk);
            data.Slice(done, chunk).CopyTo(_uploadStaging.AsSpan(0, chunk));
            Copy(destination, destinationOffset + (ulong)done, _uploadStaging, 0, (ulong)chunk);
            ExecuteAndWait("upload");
            done += chunk;
        }
    }

    public void Upload<T>(GpuBuffer destination, ReadOnlySpan<T> data, ulong destinationOffset = 0)
        where T : unmanaged =>
        Upload(destination, System.Runtime.InteropServices.MemoryMarshal.AsBytes(data), destinationOffset);

    /// <summary>Copy buffer contents to the host now (submits what is recorded).</summary>
    public void Readback(GpuBuffer source, Span<byte> data, ulong sourceOffset = 0)
    {
        source.CheckRange(sourceOffset, (ulong)data.Length);
        if (source.Kind is GpuBufferKind.Readback or GpuBufferKind.HostVisible)
        {
            ExecuteAndWait("readback");
            source.AsSpan(sourceOffset, data.Length).CopyTo(data);
            return;
        }
        _readbackStaging ??= CreateBuffer(StagingChunk, GpuBufferKind.Readback, "readback-staging");
        for (int done = 0; done < data.Length;)
        {
            int chunk = (int)Math.Min((ulong)(data.Length - done), StagingChunk);
            Copy(_readbackStaging, 0, source, sourceOffset + (ulong)done, (ulong)chunk);
            ExecuteAndWait("readback");
            _readbackStaging.AsSpan(0, chunk).CopyTo(data.Slice(done, chunk));
            done += chunk;
        }
    }

    public void Readback<T>(GpuBuffer source, Span<T> data, ulong sourceOffset = 0) where T : unmanaged =>
        Readback(source, System.Runtime.InteropServices.MemoryMarshal.AsBytes(data), sourceOffset);

    public T[] Readback<T>(GpuBuffer source, int count, ulong sourceOffset = 0) where T : unmanaged
    {
        var result = new T[count];
        Readback<T>(source, result.AsSpan(), sourceOffset);
        return result;
    }

    // ---------------------------------------------------------------- memory

    /// <summary>Local (VRAM) usage and budget, plus non-local (shared) usage.
    /// Zero on adapters that do not report.</summary>
    public (ulong Usage, ulong Budget, ulong SharedUsage) VideoMemory()
    {
        if (_adapter3 is null)
        {
            return (0, 0, 0);
        }
        try
        {
            QueryVideoMemoryInfo local = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.Local);
            QueryVideoMemoryInfo nonLocal = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.NonLocal);
            return (local.CurrentUsage, local.Budget, nonLocal.CurrentUsage);
        }
        catch (SharpGenException exception)
        {
            CheckDeviceRemoved(exception);
            throw;
        }
    }

    private string DescribeBudget()
    {
        try
        {
            (ulong usage, ulong budget, ulong shared) = VideoMemory();
            return budget == 0 ? "" :
                $" (video memory: {usage >> 20} MiB of a {budget >> 20} MiB budget, {shared >> 20} MiB shared)";
        }
        catch
        {
            return "";
        }
    }

    /// <summary>Occupy <paramref name="bytes"/> of VRAM at maximum residency
    /// priority until disposed, to simulate a smaller card.</summary>
    public IDisposable HoldVideoMemory(ulong bytes)
    {
        const ulong chunk = 1UL << 30;
        var buffers = new List<ID3D12Resource>();
        try
        {
            for (ulong held = 0; held < bytes; held += chunk)
            {
                ID3D12Resource buffer = _device.CreateCommittedResource(new HeapProperties(HeapType.Default),
                    HeapFlags.None, ResourceDescription.Buffer(Math.Min(chunk, bytes - held)), ResourceStates.Common);
                buffer.Name = "vram-hog";
                buffers.Add(buffer);
            }
            if (_device1 is not null && buffers.Count > 0)
            {
                _device1.SetResidencyPriority((uint)buffers.Count, buffers.Cast<ID3D12Pageable>().ToArray(),
                    Enumerable.Repeat(ResidencyPriority.Maximum, buffers.Count).ToArray());
            }
            if (buffers.Count > 0)
            {
                _device.MakeResident(buffers.Cast<ID3D12Pageable>().ToArray());
            }
        }
        catch
        {
            foreach (ID3D12Resource buffer in buffers)
            {
                buffer.Dispose();
            }
            throw;
        }
        return new HeldMemory(buffers);
    }

    private sealed class HeldMemory(List<ID3D12Resource> buffers) : IDisposable
    {
        public void Dispose()
        {
            foreach (ID3D12Resource buffer in buffers)
            {
                buffer.Dispose();
            }
            buffers.Clear();
        }
    }

    // -------------------------------------------------------------- DirectML

    /// <summary>Reserve <paramref name="count"/> descriptors in the shared
    /// DirectML descriptor heap. Linear allocation for the lifetime of the
    /// device (phase 0); returns the CPU and GPU handles of the first one.</summary>
    public (CpuDescriptorHandle Cpu, GpuDescriptorHandle Gpu) AllocateDmlDescriptors(uint count)
    {
        if (_dmlHeap is null)
        {
            throw new InvalidOperationException("DirectML was not enabled");
        }
        if (_dmlHeapNext + count > _dmlHeapCapacity)
        {
            throw new InvalidOperationException($"DirectML descriptor heap exhausted ({_dmlHeapCapacity})");
        }
        var cpu = new CpuDescriptorHandle(_dmlHeap.GetCPUDescriptorHandleForHeapStart(), (int)_dmlHeapNext,
            _descriptorIncrement);
        var gpu = new GpuDescriptorHandle(_dmlHeap.GetGPUDescriptorHandleForHeapStart(), (int)_dmlHeapNext,
            _descriptorIncrement);
        _dmlHeapNext += count;
        return (cpu, gpu);
    }

    /// <summary>Record a DirectML dispatch (operator or initializer) into the
    /// open list. The buffers it binds are moved to UNORDERED_ACCESS first.
    /// Afterwards the compute root signature and PSO are re-bound lazily on
    /// the next <see cref="Dispatch"/>; custom kernels need no descriptor heap,
    /// so the DML heap may stay set.</summary>
    public void RecordDml(IDMLDispatchable dispatchable, IDMLBindingTable bindings, ReadOnlySpan<GpuBuffer> buffers)
    {
        foreach (GpuBuffer buffer in buffers)
        {
            Transition(buffer, ResourceStates.UnorderedAccess);
        }
        _list.SetDescriptorHeaps(1, new[] { _dmlHeap! });
        _dmlRecorder!.RecordDispatch(_list, dispatchable, bindings);
        InvalidateComputeState();
    }

    // ---------------------------------------------------------- root signature

    private ID3D12RootSignature CreateComputeRootSignature()
    {
        var parameters = new RootParameter1[1 + ComputeBinding.MaxSrvs + ComputeBinding.MaxUavs];
        parameters[ComputeBinding.ConstantsParameter] = new RootParameter1(
            new RootConstants(0, 0, ComputeBinding.MaxConstants), ShaderVisibility.All);
        for (int i = 0; i < ComputeBinding.MaxSrvs; i++)
        {
            parameters[ComputeBinding.FirstSrvParameter + i] = new RootParameter1(RootParameterType.ShaderResourceView,
                new RootDescriptor1((uint)i, 0, RootDescriptorFlags.DataVolatile), ShaderVisibility.All);
        }
        for (int i = 0; i < ComputeBinding.MaxUavs; i++)
        {
            parameters[ComputeBinding.FirstUavParameter + i] = new RootParameter1(RootParameterType.UnorderedAccessView,
                new RootDescriptor1((uint)i, 0, RootDescriptorFlags.DataVolatile), ShaderVisibility.All);
        }
        var description = new RootSignatureDescription1(RootSignatureFlags.None, parameters);
        return _device.CreateRootSignature(new VersionedRootSignatureDescription(description));
    }

    internal ID3D12PipelineState CreatePipeline(ReadOnlyMemory<byte> bytecode, string name)
    {
        ID3D12PipelineState pipeline = _device.CreateComputePipelineState(new ComputePipelineStateDescription
        {
            RootSignature = _rootSignature,
            ComputeShader = bytecode,
        });
        pipeline.Name = name;
        return pipeline;
    }

    // ------------------------------------------------------------------ dispose

    public void Dispose()
    {
        _uploadStaging?.Dispose();
        _readbackStaging?.Dispose();
        _dummy?.Dispose();
        _queryReadback?.Dispose();
        DisposeNative();
    }

    private void DisposeNative()
    {
        _dmlHeap?.Dispose();
        _dmlRecorder?.Dispose();
        _dml?.Dispose();
        _queryHeap?.Dispose();
        _rootSignature?.Dispose();
        _fence?.Dispose();
        _list?.Dispose();
        _allocator?.Dispose();
        _queue?.Dispose();
        _device1?.Dispose();
        _adapter3?.Dispose();
        _device.Dispose();
        _fenceEvent.Dispose();
    }
}

/// <summary>The fixed root signature layout shared by all custom kernels.
/// HLSL side: <c>cbuffer Constants : register(b0)</c> with at most
/// <see cref="MaxConstants"/> dwords, <c>ByteAddressBuffer</c> at t0..t3 and
/// <c>RWByteAddressBuffer</c> at u0..u3 (see Shaders/common.hlsl).</summary>
public static class ComputeBinding
{
    public const int MaxConstants = 16;
    public const int MaxSrvs = 4;
    public const int MaxUavs = 4;
    public const uint ConstantsParameter = 0;
    public const uint FirstSrvParameter = 1;
    public const uint FirstUavParameter = 1 + MaxSrvs;
}
