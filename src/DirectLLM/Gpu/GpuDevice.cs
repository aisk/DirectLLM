using System.Diagnostics;
using DirectLLM.Cpu;
using SharpGen.Runtime;
using Vortice.Direct3D12;
using Vortice.Direct3D12.Debug;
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

    /// <summary>Enable the D3D12 debug layer (and DML debug device). Its messages
    /// go to <see cref="DebugMessages"/> after every submit and wait.</summary>
    public bool DebugLayer { get; init; }

    /// <summary>Receives debug-layer messages; defaults to stderr.</summary>
    public Action<string>? DebugMessages { get; init; }

    /// <summary>Create a DirectML device on the same D3D12 device.</summary>
    public bool EnableDirectML { get; init; }

    /// <summary>Timestamp queries available per submission (two per region).</summary>
    public int TimestampCapacity { get; init; } = 1024;

    /// <summary>Command allocators rotated across submissions: at most this many
    /// submissions are in flight before <see cref="GpuDevice.Submit"/> waits. MoE decode with the expert cache
    /// submits twice per layer (route, experts); with 3 frames the expert submit of a layer waited for the previous
    /// layer's experts (measured 350 ms of allocator waits per 256 tokens on Qwen3-30B), so the default is 8.</summary>
    public int FramesInFlight { get; init; } =
        int.TryParse(Environment.GetEnvironmentVariable("DLLM_GPU_FRAMES"), out int n) && n >= 2 ? n : 8;

    /// <summary>Shader-visible descriptors reserved for DirectML binding tables.</summary>
    public int DmlDescriptorCapacity { get; init; } = 4096;

    /// <summary>Default timeout of <see cref="GpuDevice.Wait"/>.</summary>
    public TimeSpan WaitTimeout { get; init; } = TimeSpan.FromSeconds(60);

    /// <summary>Shader disk cache directory (null = default, "" = off).</summary>
    public string? ShaderCacheDirectory { get; init; }

    /// <summary>Directory whose .hlsl files override the embedded shaders.</summary>
    public string? ShaderSourceDirectory { get; init; }
}

public readonly record struct GpuAdapterInfo(int Index, string Name, ulong DedicatedVideoMemory, bool Software);

/// <summary>GPU time of one region of a submission.</summary>
public readonly record struct GpuTiming(string Name, double Milliseconds);

/// <summary>One D3D12 device with a compute queue, one command list that is
/// always open for recording, a fence, timestamp queries, and optionally a
/// DirectML device on the same D3D12 device.
///
/// Submission is asynchronous: <see cref="Submit"/> closes and executes the
/// open list and returns its fence value; <see cref="Wait"/> blocks on a fence
/// (with a timeout). Command allocators rotate over
/// <see cref="GpuDeviceOptions.FramesInFlight"/> submissions. Disposed buffers
/// and kernels are released when the last submission using them completes.
///
/// Resource state: buffers decay to COMMON after each ExecuteCommandLists and
/// are promoted implicitly on first use, so states are tracked per command
/// list; a failed submission simply discards them. UAV barriers are inserted
/// automatically: every buffer remembers the byte ranges written through a UAV
/// (or by DirectML) since its last barrier, and a later binding that overlaps
/// them gets a UAV barrier (or a transition, which also orders the writes).
///
/// Transfers (<see cref="Upload"/>, <see cref="Readback"/>) run on separate
/// small command lists on the same queue: they are ordered after everything
/// already submitted and never submit the open list. They throw if the buffer
/// is used by the open list, because the result would not reflect that work.
///
/// Custom kernels share one root signature (<see cref="ComputeBinding"/>):
/// root constants at b0, raw-buffer root SRVs at t0.. and root UAVs at u0..,
/// all bound by GPU virtual address. Every binding is range-checked.
///
/// Residency: all buffers are committed resources, resident from creation; the
/// engine never evicts, so the device does not call MakeResident (it was pure
/// per-submission overhead). Out-of-budget allocation fails in CreateBuffer.
///
/// After device removal every entry point throws <see cref="DeviceRemovedException"/>.
/// Not thread-safe: use one device (and its buffers) from one thread at a time.</summary>
public sealed unsafe class GpuDevice : IDisposable
{
    private readonly ID3D12Device _device;
    private readonly ID3D12Device1? _device1;
    private readonly IDXGIAdapter3? _adapter3;
    private readonly ID3D12CommandQueue _queue;
    private readonly ID3D12GraphicsCommandList _list;
    private readonly ID3D12Fence _fence;
    private readonly AutoResetEvent _fenceEvent = new(false);
    private readonly ID3D12InfoQueue? _infoQueue;
    private readonly Action<string> _debugSink;
    private readonly TimeSpan _waitTimeout;
    private ulong _lastSubmitted;
    private ulong _submissions;
    private readonly ID3D12Pageable[] _residencyObject = new ID3D12Pageable[1];
    private readonly ResidencyPriority[] _residencyPriority = new ResidencyPriority[1];
    private bool _lost;
    private string? _lostReason;
    private bool _disposed;

    private sealed class Frame
    {
        public required ID3D12CommandAllocator Allocator;
        public ulong Fence;
        public int QueryBase;
        public List<(string Name, int Begin, int End)> Regions = new();
        public bool TimingsPending;
    }

    private readonly Frame[] _frames;
    private int _frameIndex;

    // Open-list bookkeeping: buffers/kernels with Epoch == _epoch are used by it.
    private ulong _epoch = 1;
    private readonly List<GpuBuffer> _touched = new();
    private readonly List<ComputeKernel> _touchedKernels = new();
    private bool _recorded;
    private readonly List<BarrierDescription> _barriers = new();
    private ResourceBarrier[] _barrierScratch = [];

    private readonly ID3D12RootSignature _rootSignature;
    private bool _rootSignatureBound;
    private ComputeKernel? _boundKernel;

    // Timestamps: one query range and readback range per frame.
    private readonly ID3D12QueryHeap _queryHeap;
    private readonly GpuBuffer _queryReadback;
    private readonly int _queryCapacity;
    private int _nextQuery;
    private readonly Dictionary<ulong, IReadOnlyList<GpuTiming>> _timings = new();

    // Transfers: small command lists with their own staging buffers.
    private sealed class TransferSlot
    {
        public required ID3D12CommandAllocator Allocator;
        public required ID3D12GraphicsCommandList List;
        public ulong Fence;
        public GpuBuffer? Upload;
        public GpuBuffer? Download;
    }

    private readonly TransferSlot[] _transfers = new TransferSlot[2];
    private int _transferIndex;
    private const ulong StagingChunk = 32UL << 20;

    // Deferred release: (fence, item); fence == ulong.MaxValue means "the open list".
    private readonly List<(ulong Fence, IDisposable Item)> _releases = new();

    // Kernels.
    private readonly Dictionary<string, ComputeKernel> _kernels = new();
    private ShaderCompiler? _compiler;
    private readonly string? _shaderCacheDirectory;
    private readonly string? _shaderSourceDirectory;

    // DirectML.
    private readonly IDMLDevice1? _dml;
    private readonly IDMLCommandRecorder? _dmlRecorder;
    private readonly ID3D12DescriptorHeap? _dmlHeap;
    private readonly ID3D12DescriptorHeap[]? _dmlHeaps;
    private readonly uint _descriptorIncrement;
    private readonly List<(uint Start, uint Count)> _dmlFree = new();

    private readonly Dictionary<GpuBufferKind, ulong> _allocated = new();

    private readonly struct BarrierDescription(GpuBuffer buffer, ResourceStates before, ResourceStates after, bool uav)
    {
        public readonly GpuBuffer Buffer = buffer;
        public readonly ResourceStates Before = before;
        public readonly ResourceStates After = after;
        public readonly bool Uav = uav;
    }

    public ID3D12Device Native => _device;

    /// <summary>The command list currently open for recording. Prefer the
    /// helpers on this class so state tracking stays right.</summary>
    public ID3D12GraphicsCommandList CommandList => _list;

    public string AdapterName { get; }

    public ulong DedicatedVideoMemory { get; }

    /// <summary>User-mode driver version (a.b.c.d), or "unknown".</summary>
    public string DriverVersion { get; } = "unknown";

    /// <summary>PCI vendor:device:subsystem:revision of the adapter.</summary>
    public string AdapterId { get; } = "unknown";

    /// <summary>Timestamp ticks per second of the compute queue.</summary>
    public ulong TimestampFrequency { get; }

    public IDMLDevice1 Dml => _dml ?? throw new InvalidOperationException("DirectML was not enabled");

    public bool HasDml => _dml is not null;

    /// <summary>Whether the D3D12 debug layer could actually be enabled.</summary>
    public bool DebugLayerActive { get; }

    /// <summary>Raised with the timestamp regions of every completed submission that had any.</summary>
    public event Action<IReadOnlyList<GpuTiming>>? TimingsCompleted;

    /// <summary>Timings of the most recently completed submission that had any.</summary>
    public IReadOnlyList<GpuTiming> LastTimings { get; private set; } = Array.Empty<GpuTiming>();

    /// <summary>Fence value of the last submission (main list or transfer).</summary>
    public ulong LastSubmittedFence => _lastSubmitted;

    /// <summary>Number of open-list submissions (<see cref="Submit"/> calls that executed work). Transfers
    /// (uploads, readbacks, isolated lists) also advance the fence but are not counted here.</summary>
    public ulong SubmissionCount => _submissions;

    /// <summary>Whether anything has been recorded into the open list.</summary>
    public bool HasPendingWork => _recorded || _nextQuery > 0;

    /// <summary>Set once the device has been removed.</summary>
    public bool IsLost => _lost;

    internal ulong OpenEpoch => _epoch;

    /// <summary>The device's shader compiler (created on first use).</summary>
    public ShaderCompiler Compiler => _compiler ??= new ShaderCompiler(_shaderCacheDirectory, _shaderSourceDirectory);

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

    /// <summary>Whether a hardware adapter that can create a D3D12 device exists.</summary>
    public static bool IsHardwareAvailable()
    {
        try
        {
            foreach (GpuAdapterInfo adapter in EnumerateAdapters())
            {
                if (!adapter.Software)
                {
                    return true;
                }
            }
        }
        catch (Exception)
        {
        }
        return false;
    }

    public GpuDevice(GpuDeviceOptions? options = null)
    {
        options ??= new GpuDeviceOptions();
        _debugSink = options.DebugMessages ?? (m => Console.Error.WriteLine(m));
        _waitTimeout = options.WaitTimeout;
        _shaderCacheDirectory = options.ShaderCacheDirectory;
        _shaderSourceDirectory = options.ShaderSourceDirectory;
        // The debug layers need the "Graphics Tools" optional feature (and
        // DirectML.Debug.dll); without them the run continues without and
        // DebugLayerActive says so.
        if (options.DebugLayer &&
            D3D12.D3D12GetDebugInterface(out ID3D12Debug? debug).Success)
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
                    string driver = "unknown";
                    try
                    {
                        if (adapter.CheckInterfaceSupport<IDXGIDevice>(out long umd))
                        {
                            driver = $"{(umd >> 48) & 0xFFFF}.{(umd >> 32) & 0xFFFF}.{(umd >> 16) & 0xFFFF}.{umd & 0xFFFF}";
                        }
                    }
                    catch (SharpGenException)
                    {
                    }
                    DriverVersion = driver;
                    AdapterId = $"{description.VendorId:x4}:{description.DeviceId:x4}:{description.SubsystemId:x8}:" +
                                $"{description.Revision:x2}";
                    _adapter3 = adapter.QueryInterfaceOrNull<IDXGIAdapter3>();
                    break;
                }
                if (adapterIndex >= 0)
                {
                    throw new ArgumentException(
                        $"adapter {adapterIndex} ({description.Description}) cannot create a D3D12 device");
                }
            }
            if (adapterIndex >= 0)
            {
                break;
            }
        }
        _device = device ?? throw new InvalidOperationException(
            adapterIndex < 0 ? "no hardware Direct3D 12 device is available" : $"no adapter at index {adapterIndex}");
        AdapterName ??= "unknown adapter";

        try
        {
            _device1 = _device.QueryInterfaceOrNull<ID3D12Device1>();
            if (DebugLayerActive)
            {
                _infoQueue = _device.QueryInterfaceOrNull<ID3D12InfoQueue>();
            }
            _queue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Compute));
            _queue.GetTimestampFrequency(out ulong frequency).CheckError();
            TimestampFrequency = frequency;
            _fence = _device.CreateFence();

            int frames = Math.Max(2, options.FramesInFlight);
            _queryCapacity = Math.Max(2, options.TimestampCapacity);
            _frames = new Frame[frames];
            for (int i = 0; i < frames; i++)
            {
                _frames[i] = new Frame
                {
                    Allocator = _device.CreateCommandAllocator(CommandListType.Compute),
                    QueryBase = i * _queryCapacity,
                };
            }
            _list = _device.CreateCommandList<ID3D12GraphicsCommandList>(CommandListType.Compute, _frames[0].Allocator);
            for (int i = 0; i < _transfers.Length; i++)
            {
                ID3D12CommandAllocator allocator = _device.CreateCommandAllocator(CommandListType.Compute);
                ID3D12GraphicsCommandList list =
                    _device.CreateCommandList<ID3D12GraphicsCommandList>(CommandListType.Compute, allocator);
                list.Close();
                _transfers[i] = new TransferSlot { Allocator = allocator, List = list };
            }
            _rootSignature = CreateComputeRootSignature();

            _queryHeap = _device.CreateQueryHeap<ID3D12QueryHeap>(new QueryHeapDescription(
                QueryHeapType.Timestamp, (uint)(_queryCapacity * frames)));
            _queryReadback = CreateBuffer((ulong)(_queryCapacity * frames) * 8, GpuBufferKind.Readback, "timestamps");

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
                _dmlHeap = _device.CreateDescriptorHeap(new DescriptorHeapDescription(
                    DescriptorHeapType.ConstantBufferViewShaderResourceViewUnorderedAccessView,
                    (uint)options.DmlDescriptorCapacity, DescriptorHeapFlags.ShaderVisible));
                _dmlHeaps = [_dmlHeap];
                _dmlFree.Add((0, (uint)options.DmlDescriptorCapacity));
            }
        }
        catch
        {
            DisposeNative();
            throw;
        }
    }

    // ---------------------------------------------------------------- checks

    private void ThrowIfLost()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_lost)
        {
            throw new DeviceRemovedException($"the device was removed earlier ({_lostReason}); recreate it");
        }
    }

    /// <summary>Marks the device lost: every later call throws <see cref="DeviceRemovedException"/>. Used when
    /// the GPU hangs (a wait timed out while the device was mid state change) and by tests to simulate device
    /// removal.</summary>
    internal void MarkLost(string reason)
    {
        if (!_lost)
        {
            _lost = true;
            _lostReason = reason;
        }
    }

    /// <summary>Test hook: behave as if the device had been removed. Recorded work is dropped and submitted work
    /// waited for first, so resources released right away (as after a real removal) are no longer in use.</summary>
    internal void SimulateDeviceLoss()
    {
        if (_lost || _disposed)
        {
            return;
        }
        try
        {
            Abandon(_frames[_frameIndex]);
            WaitCore(_lastSubmitted, _waitTimeout, "simulated loss");
        }
        catch (Exception)
        {
        }
        MarkLost("simulated device loss");
    }

    /// <summary>Throws <see cref="DeviceRemovedException"/> (and marks the device
    /// lost) if the device has been removed.</summary>
    public void CheckDeviceRemoved(Exception? inner = null, string what = "device")
    {
        if (_lost)
        {
            throw new DeviceRemovedException($"{what}: the device was removed ({_lostReason})", inner);
        }
        Result removed = _device.DeviceRemovedReason;
        if (removed.Failure)
        {
            _lost = true;
            _lostReason = removed.ToString();
            DrainDebugMessages();
            throw new DeviceRemovedException($"{what}: the device was removed: {removed}{DescribeBudget()}", inner);
        }
    }

    // ---------------------------------------------------------------- buffers

    /// <summary>Create a committed buffer. Throws for sizes of 4 GiB or more;
    /// <see cref="OutOfVideoMemoryException"/> when the allocation fails.</summary>
    public GpuBuffer CreateBuffer(ulong size, GpuBufferKind kind, string name = "buffer")
    {
        ThrowIfLost();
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
            CheckDeviceRemoved(exception, name);
            throw new OutOfVideoMemoryException(
                $"cannot allocate {name} ({rounded >> 20} MiB, {kind}){DescribeBudget()}", exception);
        }
        resource.Name = name;
        _allocated[kind] = AllocatedBytes(kind) + rounded;
        return new GpuBuffer(this, resource, rounded, kind, name);
    }

    /// <summary>Bytes currently held in buffers of one kind created by this device.</summary>
    public ulong AllocatedBytes(GpuBufferKind kind) => _allocated.GetValueOrDefault(kind);

    internal void ReleaseBuffer(GpuBuffer buffer)
    {
        _allocated[buffer.Kind] = AllocatedBytes(buffer.Kind) - buffer.Size;
        ulong fence = buffer.Epoch == _epoch ? ulong.MaxValue : buffer.LastUseFence;
        ReleaseLater(new BufferRelease(buffer), fence);
    }

    private sealed class BufferRelease(GpuBuffer buffer) : IDisposable
    {
        public void Dispose() => buffer.ReleaseNative();
    }

    /// <summary>Dispose <paramref name="item"/> once <paramref name="fence"/> has
    /// completed (ulong.MaxValue = after the open list's submission).</summary>
    internal void ReleaseLater(IDisposable item, ulong fence)
    {
        // A removed device runs nothing any more; a device marked lost after a hang (or a simulated loss) may still
        // be executing, so its releases wait for the fence (or Dispose) like before.
        if (_disposed || (_lost && IsRemoved()) || (fence != ulong.MaxValue && fence <= CompletedFenceValue()))
        {
            item.Dispose();
            return;
        }
        _releases.Add((fence, item));
    }

    /// <summary>Whether the driver reports the device removed (not merely marked lost by us).</summary>
    private bool IsRemoved()
    {
        try
        {
            return _device.DeviceRemovedReason.Failure;
        }
        catch (SharpGenException)
        {
            return true;
        }
    }

    private ulong CompletedFenceValue()
    {
        try
        {
            return _fence.CompletedValue;
        }
        catch (SharpGenException)
        {
            return ulong.MaxValue;
        }
    }

    private void ReleaseCompleted()
    {
        if (_releases.Count == 0)
        {
            return;
        }
        ulong completed = CompletedFenceValue();
        for (int i = _releases.Count - 1; i >= 0; i--)
        {
            if (_releases[i].Fence <= completed && _releases[i].Fence != ulong.MaxValue)
            {
                IDisposable item = _releases[i].Item;
                _releases.RemoveAt(i);
                item.Dispose();
            }
        }
    }

    /// <summary>Set a residency priority (e.g. high on weights).</summary>
    public void SetResidencyPriority(GpuBuffer buffer, ResidencyPriority priority)
    {
        ThrowIfLost();
        if (_device1 is null)
        {
            return;
        }
        _residencyObject[0] = buffer.Resource;
        _residencyPriority[0] = priority;
        try
        {
            _device1.SetResidencyPriority(1, _residencyObject, _residencyPriority);
        }
        finally
        {
            _residencyObject[0] = null!;
        }
    }

    // -------------------------------------------------------------- recording

    /// <summary>Note that the open list uses <paramref name="buffer"/>: resets its
    /// per-list state on first use in this list.</summary>
    private void Touch(GpuBuffer buffer)
    {
        if (buffer.IsDisposed)
        {
            throw new ObjectDisposedException(buffer.Name);
        }
        if (buffer.Device != this)
        {
            throw new ArgumentException($"{buffer.Name} belongs to another device");
        }
        if (buffer.Epoch != _epoch)
        {
            buffer.Epoch = _epoch;
            buffer.State = buffer.BaseState;
            buffer.PendingWrites.Clear();
            _touched.Add(buffer);
        }
    }

    /// <summary>Queue what <paramref name="range"/> needs before being accessed in
    /// <paramref name="state"/>: implicit promotion from COMMON, a transition, or
    /// a UAV barrier if it overlaps unordered writes.</summary>
    private void Require(GpuBufferRange range, ResourceStates state)
    {
        GpuBuffer buffer = range.Buffer;
        Touch(buffer);
        if (buffer.Kind is GpuBufferKind.Upload or GpuBufferKind.Readback)
        {
            return; // fixed state
        }
        if (buffer.State == state)
        {
            if (state == ResourceStates.UnorderedAccess && OverlapsPending(buffer, range))
            {
                if (!HasUavBarrier(buffer))
                {
                    _barriers.Add(new BarrierDescription(buffer, state, state, uav: true));
                }
                buffer.PendingWrites.Clear();
            }
            return;
        }
        if (buffer.State == ResourceStates.Common)
        {
            // Buffers are promoted implicitly from COMMON to any state.
            buffer.State = state;
            return;
        }
        _barriers.Add(new BarrierDescription(buffer, buffer.State, state, uav: false));
        buffer.State = state;
        buffer.PendingWrites.Clear();
    }

    private bool HasUavBarrier(GpuBuffer buffer)
    {
        foreach (BarrierDescription b in _barriers)
        {
            if (b.Uav && ReferenceEquals(b.Buffer, buffer))
            {
                return true;
            }
        }
        return false;
    }

    private static bool OverlapsPending(GpuBuffer buffer, GpuBufferRange range)
    {
        foreach ((ulong offset, ulong length) in buffer.PendingWrites)
        {
            if (range.Overlaps(offset, length))
            {
                return true;
            }
        }
        return false;
    }

    private void FlushBarriers()
    {
        if (_barriers.Count == 0)
        {
            return;
        }
        if (_barrierScratch.Length < _barriers.Count)
        {
            _barrierScratch = new ResourceBarrier[Math.Max(16, _barriers.Count)];
        }
        Span<ResourceBarrier> barriers = _barrierScratch.AsSpan(0, _barriers.Count);
        for (int i = 0; i < barriers.Length; i++)
        {
            BarrierDescription b = _barriers[i];
            barriers[i] = b.Uav
                ? ResourceBarrier.BarrierUnorderedAccessView(b.Buffer.Resource)
                : ResourceBarrier.BarrierTransition(b.Buffer.Resource, b.Before, b.After);
        }
        _list.ResourceBarrier(barriers);
        _barriers.Clear();
        _recorded = true;
    }

    /// <summary>Record a state transition of a whole buffer (rarely needed: the
    /// recording helpers transition automatically).</summary>
    public void Transition(GpuBuffer buffer, ResourceStates state)
    {
        ThrowIfLost();
        Require(buffer, state);
        FlushBarriers();
    }

    /// <summary>UAV barrier on one buffer, or on all UAV accesses when null.
    /// Rarely needed: dispatches insert barriers for overlapping writes.</summary>
    public void UavBarrier(GpuBuffer? buffer = null)
    {
        ThrowIfLost();
        _list.ResourceBarrier(ResourceBarrier.BarrierUnorderedAccessView(buffer?.Resource));
        _recorded = true;
        if (buffer is not null)
        {
            Touch(buffer);
            buffer.PendingWrites.Clear();
        }
        else
        {
            foreach (GpuBuffer b in _touched)
            {
                b.PendingWrites.Clear();
            }
        }
    }

    /// <summary>Record a GPU copy between buffers (same byte count on both sides).</summary>
    public void Copy(GpuBufferRange destination, GpuBufferRange source)
    {
        if (destination.Length != source.Length)
        {
            throw new ArgumentException($"copy {source} -> {destination}: lengths differ");
        }
        Copy(destination.Buffer, destination.Offset, source.Buffer, source.Offset, source.Length);
    }

    /// <summary>Record a GPU copy between buffers.</summary>
    public void Copy(GpuBuffer destination, ulong destinationOffset, GpuBuffer source, ulong sourceOffset,
        ulong bytes)
    {
        ThrowIfLost();
        if (bytes == 0)
        {
            return;
        }
        var dst = new GpuBufferRange(destination, destinationOffset, bytes);
        var src = new GpuBufferRange(source, sourceOffset, bytes);
        if (destination.Kind is GpuBufferKind.Upload)
        {
            throw new ArgumentException("an upload buffer cannot be a copy destination");
        }
        if (source.Kind is GpuBufferKind.Readback)
        {
            throw new ArgumentException("a readback buffer cannot be a copy source");
        }
        if (ReferenceEquals(destination, source))
        {
            throw new ArgumentException($"{source.Name}: copies within one buffer are not supported");
        }
        Require(src, ResourceStates.CopySource);
        Require(dst, ResourceStates.CopyDest);
        FlushBarriers();
        _list.CopyBufferRegion(destination.Resource, destinationOffset, source.Resource, sourceOffset, bytes);
        _recorded = true;
    }

    /// <summary>Record one dispatch of a custom kernel. SRVs and UAVs are root
    /// raw-buffer descriptors at t0.. and u0..; constants go to b0. The counts
    /// must match what the kernel declares, and every range must cover what the
    /// kernel touches (callers size ranges from the kernel's contract). A buffer
    /// cannot be bound as SRV and UAV in the same dispatch. Transitions and UAV
    /// barriers are inserted automatically.</summary>
    public void Dispatch(ComputeKernel kernel, uint groupsX, uint groupsY, uint groupsZ,
        ReadOnlySpan<uint> constants, ReadOnlySpan<GpuBufferRange> srvs, ReadOnlySpan<GpuBufferRange> uavs)
    {
        ThrowIfLost();
        if (constants.Length != kernel.ConstantCount || srvs.Length != kernel.SrvCount ||
            uavs.Length != kernel.UavCount)
        {
            throw new ArgumentException(
                $"{kernel.Name}: got {constants.Length} constants, {srvs.Length} SRVs, {uavs.Length} UAVs; " +
                $"the kernel declares {kernel.ConstantCount}, {kernel.SrvCount}, {kernel.UavCount}");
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

        for (int i = 0; i < srvs.Length; i++)
        {
            GpuBufferRange srv = srvs[i];
            CheckBindable(srv, kernel, 't', i);
            if (srv.Buffer.Kind is GpuBufferKind.Readback)
            {
                throw new ArgumentException($"{kernel.Name}: readback buffer {srv.Buffer.Name} cannot be an SRV");
            }
            for (int j = 0; j < uavs.Length; j++)
            {
                if (ReferenceEquals(uavs[j].Buffer, srv.Buffer))
                {
                    throw new ArgumentException(
                        $"{kernel.Name}: {srv.Buffer.Name} is bound as SRV t{i} and UAV u{j}; use separate buffers");
                }
            }
        }
        for (int i = 0; i < uavs.Length; i++)
        {
            CheckBindable(uavs[i], kernel, 'u', i);
            if (uavs[i].Buffer.Kind is GpuBufferKind.Upload or GpuBufferKind.Readback)
            {
                throw new ArgumentException($"{kernel.Name}: {uavs[i].Buffer.Name} cannot be a UAV");
            }
        }

        foreach (GpuBufferRange srv in srvs)
        {
            Require(srv, ResourceStates.NonPixelShaderResource);
        }
        foreach (GpuBufferRange uav in uavs)
        {
            Require(uav, ResourceStates.UnorderedAccess);
        }
        FlushBarriers();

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
        if (kernel.Epoch != _epoch)
        {
            kernel.Epoch = _epoch;
            _touchedKernels.Add(kernel);
        }
        if (constants.Length > 0)
        {
            fixed (uint* data = constants)
            {
                _list.SetComputeRoot32BitConstants(ComputeBinding.ConstantsParameter, (uint)constants.Length, data, 0);
            }
        }
        for (int i = 0; i < srvs.Length; i++)
        {
            _list.SetComputeRootShaderResourceView(ComputeBinding.FirstSrvParameter + (uint)i, srvs[i].GpuAddress);
        }
        for (int i = 0; i < uavs.Length; i++)
        {
            _list.SetComputeRootUnorderedAccessView(ComputeBinding.FirstUavParameter + (uint)i, uavs[i].GpuAddress);
        }
        _list.Dispatch(groupsX, groupsY, groupsZ);
        _recorded = true;
        foreach (GpuBufferRange uav in uavs)
        {
            uav.Buffer.PendingWrites.Add((uav.Offset, uav.Length));
        }
    }

    private static void CheckBindable(GpuBufferRange range, ComputeKernel kernel, char kind, int index)
    {
        if (range.Buffer is not null && !range.Buffer.IsDisposed && (range.Offset & 3) == 0 && range.Length != 0)
        {
            return;
        }
        string slot = $"{kind}{index}";
        if (range.Buffer is null)
        {
            throw new ArgumentException($"{kernel.Name}: {slot} is not bound");
        }
        if (range.Buffer.IsDisposed)
        {
            throw new ObjectDisposedException(range.Buffer.Name);
        }
        if ((range.Offset & 3) != 0 || range.Length == 0)
        {
            throw new ArgumentOutOfRangeException(nameof(range),
                $"{kernel.Name} {slot}: {range} must be 4-byte aligned and non-empty");
        }
    }

    /// <summary>Forget the bound root signature and PSO, e.g. after anything
    /// else (DirectML) recorded into the list.</summary>
    public void InvalidateComputeState()
    {
        _rootSignatureBound = false;
        _boundKernel = null;
    }

    // ---------------------------------------------------------------- kernels

    /// <summary>The device-owned kernel for (file, entry point, defines), compiled
    /// and cached on first use. Do not dispose it.</summary>
    public ComputeKernel GetKernel(string file, IReadOnlyDictionary<string, string>? defines = null,
        string entryPoint = "main")
    {
        ThrowIfLost();
        string key = entryPoint + "|" + ComputeKernel.DescribeName(file, defines);
        if (!_kernels.TryGetValue(key, out ComputeKernel? kernel))
        {
            kernel = BuildKernel(Compiler, file, defines, entryPoint, "cs_6_0", null, shared: true);
            _kernels[key] = kernel;
        }
        return kernel;
    }

    internal ComputeKernel BuildKernel(ShaderCompiler compiler, string file,
        IReadOnlyDictionary<string, string>? defines, string entryPoint, string profile, string? name, bool shared)
    {
        ThrowIfLost();
        name ??= ComputeKernel.DescribeName(file, defines);
        CompiledShader shader = compiler.CompileShader(file, entryPoint, profile, defines);
        ID3D12PipelineState pipeline;
        try
        {
            pipeline = CreatePipeline(shader.Bytecode, name);
        }
        catch (SharpGenException exception) when (shader.FromCache)
        {
            // A cached blob the driver rejects: drop it and compile again.
            CheckDeviceRemoved(exception, name);
            ShaderCompiler.Invalidate(shader.CachePath);
            shader = compiler.CompileShader(file, entryPoint, profile, defines, bypassCache: true);
            pipeline = CreatePipeline(shader.Bytecode, name);
        }
        return new ComputeKernel(this, name, pipeline, shader, shared);
    }

    // ------------------------------------------------------------- timestamps

    /// <summary>Time the commands recorded until the scope is disposed. The
    /// result shows up in <see cref="LastTimings"/> once the submission
    /// completes (and is returned by <see cref="ExecuteAndWait"/>). Regions may
    /// nest; a region that spans a submission is dropped. Both ends are preceded
    /// by a global UAV barrier, so regions serialize the work around them.
    /// Caveat (RX 6800, see docs/spike-results.md): a region can come out one
    /// dispatch short; put many iterations in a region for numbers you rely on.</summary>
    public TimingScope Time(string name)
    {
        ThrowIfLost();
        UavBarrier();
        int begin = WriteTimestamp();
        return new TimingScope(this, name, begin, _epoch);
    }

    private int WriteTimestamp()
    {
        if (_nextQuery >= _queryCapacity)
        {
            throw new InvalidOperationException($"more than {_queryCapacity} timestamps in one submission");
        }
        int index = _nextQuery++;
        _list.EndQuery(_queryHeap, QueryType.Timestamp, (uint)(_frames[_frameIndex].QueryBase + index));
        _recorded = true;
        return index;
    }

    public readonly struct TimingScope : IDisposable
    {
        private readonly GpuDevice _device;
        private readonly string _name;
        private readonly int _begin;
        private readonly ulong _epoch;

        internal TimingScope(GpuDevice device, string name, int begin, ulong epoch)
        {
            _device = device;
            _name = name;
            _begin = begin;
            _epoch = epoch;
        }

        public void Dispose()
        {
            if (_device is null || _device._lost || _device._disposed || _device._epoch != _epoch)
            {
                return; // the list was submitted (or lost) in between: no meaningful region
            }
            _device.UavBarrier();
            int end = _device.WriteTimestamp();
            _device._frames[_device._frameIndex].Regions.Add((_name, _begin, end));
        }
    }

    /// <summary>Timings of a completed submission (empty if it had none or they
    /// were already dropped; the device keeps the last few).</summary>
    public IReadOnlyList<GpuTiming> TimingsOf(ulong fence) =>
        _timings.TryGetValue(fence, out IReadOnlyList<GpuTiming>? t) ? t : Array.Empty<GpuTiming>();

    private void CollectTimings(Frame frame)
    {
        if (!frame.TimingsPending)
        {
            return;
        }
        frame.TimingsPending = false;
        ulong* ticks = (ulong*)_queryReadback.MappedPointer + frame.QueryBase;
        double toMs = 1000.0 / TimestampFrequency;
        var timings = new List<GpuTiming>(frame.Regions.Count);
        foreach ((string name, int begin, int end) in frame.Regions)
        {
            timings.Add(new GpuTiming(name, (ticks[end] - ticks[begin]) * toMs));
        }
        frame.Regions.Clear();
        LastTimings = timings;
        TimingsCompleted?.Invoke(timings);
        _timings[frame.Fence] = timings;
        if (_timings.Count > 16)
        {
            ulong oldest = _timings.Keys.Min();
            _timings.Remove(oldest);
        }
    }

    // -------------------------------------------------------------- execution

    /// <summary>Close the open list, execute it and signal; returns the fence
    /// value that marks its completion. Does not wait (except for the command
    /// allocator <see cref="GpuDeviceOptions.FramesInFlight"/> submissions back).
    /// Returns the last fence without submitting when nothing was recorded.
    /// On failure the recorded work is discarded and its state rolled back.</summary>
    public ulong Submit(string what = "submission")
    {
        ThrowIfLost();
        if (!HasPendingWork)
        {
            return _lastSubmitted;
        }
        Frame frame = _frames[_frameIndex];
        int queries = _nextQuery;
        try
        {
            if (queries > 0)
            {
                _list.ResolveQueryData(_queryHeap, QueryType.Timestamp, (uint)frame.QueryBase, (uint)queries,
                    _queryReadback.Resource, (ulong)frame.QueryBase * 8);
            }
            _list.Close();
            _queue.ExecuteCommandList(_list);
            _queue.Signal(_fence, _lastSubmitted + 1).CheckError();
        }
        catch (SharpGenException exception)
        {
            Abandon(frame);
            DrainDebugMessages();
            CheckDeviceRemoved(exception, what);
            throw new InvalidOperationException($"{what}: submission failed: {exception.Message}", exception);
        }

        ulong value = ++_lastSubmitted;
        _submissions++;
        frame.Fence = value;
        frame.TimingsPending = frame.Regions.Count > 0;
        foreach (GpuBuffer buffer in _touched)
        {
            buffer.LastUseFence = value;
        }
        foreach (ComputeKernel kernel in _touchedKernels)
        {
            kernel.LastUseFence = value;
        }
        for (int i = 0; i < _releases.Count; i++)
        {
            if (_releases[i].Fence == ulong.MaxValue)
            {
                _releases[i] = (value, _releases[i].Item);
            }
        }
        StartNewList();

        // Next frame: its allocator must be idle before reuse.
        _frameIndex = (_frameIndex + 1) % _frames.Length;
        Frame next = _frames[_frameIndex];
        if (next.Fence != 0)
        {
            try
            {
                if (CompletedFenceValue() < next.Fence)
                {
                    long tw = CpuProfiler.Start();
                    // A blocking wait wakes up late (tens of microseconds or more); the oldest frame is usually
                    // about to finish, so poll briefly first.
                    long spinEnd = Stopwatch.GetTimestamp() + Stopwatch.Frequency * FrameSpinMicroseconds / 1_000_000;
                    while (CompletedFenceValue() < next.Fence && Stopwatch.GetTimestamp() < spinEnd)
                    {
                        Thread.SpinWait(20);
                    }
                    WaitCore(next.Fence, _waitTimeout, what);
                    CpuProfiler.Stop("gpu.frame-wait", tw);
                }
            }
            catch (TimeoutException exception)
            {
                // The list is closed and cannot be reset onto a busy allocator: a hung GPU leaves the device in a
                // state no later call could use, so treat it like a removal (the engine rebuilds the device).
                MarkLost($"GPU hang: {exception.Message}");
                throw new DeviceRemovedException($"{what}: {exception.Message}; the device is unusable", exception);
            }
            CollectTimings(next);
        }
        next.Allocator.Reset();
        _list.Reset(next.Allocator);
        next.Regions.Clear();
        DrainDebugMessages();
        ReleaseCompleted();
        return value;
    }

    private static readonly long FrameSpinMicroseconds =
        long.TryParse(Environment.GetEnvironmentVariable("DLLM_GPU_FRAME_SPIN_US"), out long us) && us >= 0 ? us : 500;

    private void StartNewList()
    {
        _epoch++;
        _touched.Clear();
        _touchedKernels.Clear();
        _barriers.Clear();
        _recorded = false;
        _nextQuery = 0;
        InvalidateComputeState();
    }

    /// <summary>Drop everything recorded: the list is reset onto its (idle) allocator. Raises
    /// <see cref="WorkDiscarded"/> when anything had been recorded.</summary>
    private void Abandon(Frame frame)
    {
        bool hadWork = _recorded;
        try
        {
            _list.Close();
        }
        catch (SharpGenException)
        {
        }
        // Commands that never executed: their deferred releases can go now.
        for (int i = _releases.Count - 1; i >= 0; i--)
        {
            if (_releases[i].Fence == ulong.MaxValue)
            {
                _releases[i] = (_lastSubmitted, _releases[i].Item);
            }
        }
        frame.Regions.Clear();
        StartNewList();
        try
        {
            frame.Allocator.Reset();
            _list.Reset(frame.Allocator);
        }
        catch (SharpGenException)
        {
        }
        if (hadWork)
        {
            try
            {
                WorkDiscarded?.Invoke();
            }
            catch (Exception exception)
            {
                _debugSink($"WorkDiscarded handler failed: {exception}");
            }
        }
    }

    /// <summary>Raised whenever recorded work is dropped instead of executed (a failed submission,
    /// <see cref="DiscardPendingWork"/>, a simulated loss), after the open list was reset. State that assumed the
    /// recorded work would run (expert cache slots whose copies were recorded, GPU tables written by copies) must
    /// be rolled back. Handlers must not throw; they may record new work.</summary>
    public event Action? WorkDiscarded;

    /// <summary>Discard everything recorded since the last submission.</summary>
    public void DiscardPendingWork()
    {
        ThrowIfLost();
        Abandon(_frames[_frameIndex]);
    }

    /// <summary>Whether the submission with this fence value has completed.</summary>
    public bool IsComplete(ulong fence) => fence <= CompletedFenceValue();

    /// <summary>Block until <paramref name="fence"/> completes, then release
    /// finished resources and collect timings. Throws
    /// <see cref="DeviceRemovedException"/> on device removal and
    /// <see cref="TimeoutException"/> after the timeout (default from the options).</summary>
    public void Wait(ulong fence, TimeSpan? timeout = null)
    {
        ThrowIfLost();
        if (fence > _lastSubmitted)
        {
            throw new ArgumentOutOfRangeException(nameof(fence), $"fence {fence} was never submitted");
        }
        WaitCore(fence, timeout ?? _waitTimeout, "wait");
        ulong completed = CompletedFenceValue();
        foreach (Frame frame in _frames)
        {
            if (frame.TimingsPending && frame.Fence <= completed)
            {
                CollectTimings(frame);
            }
        }
        ReleaseCompleted();
        DrainDebugMessages();
    }

    private void WaitCore(ulong fence, TimeSpan timeout, string what)
    {
        if (fence == 0)
        {
            return;
        }
        var clock = Stopwatch.StartNew();
        while (CompletedFenceValue() < fence)
        {
            _fence.SetEventOnCompletion(fence, _fenceEvent).CheckError();
            if (CompletedFenceValue() >= fence)
            {
                break;
            }
            TimeSpan left = timeout - clock.Elapsed;
            if (left <= TimeSpan.Zero || !_fenceEvent.WaitOne(left))
            {
                CheckDeviceRemoved(null, what);
                if (CompletedFenceValue() >= fence)
                {
                    break;
                }
                throw new TimeoutException($"{what}: GPU work (fence {fence}) did not finish within {timeout}");
            }
        }
        CheckDeviceRemoved(null, what);
    }

    /// <summary>Submit the open list and wait for it.</summary>
    public void Flush(string what = "flush") => Wait(Submit(what));

    /// <summary>Submit, wait, and return the submission's timestamp regions.</summary>
    public IReadOnlyList<GpuTiming> ExecuteAndWait(string what = "submission")
    {
        bool hadWork = HasPendingWork;
        ulong fence = Submit(what);
        Wait(fence);
        return hadWork ? TimingsOf(fence) : Array.Empty<GpuTiming>();
    }

    private void DrainDebugMessages()
    {
        if (_infoQueue is null)
        {
            return;
        }
        try
        {
            ulong count = _infoQueue.NumStoredMessages;
            for (ulong i = 0; i < count; i++)
            {
                Message message = _infoQueue.GetMessage(i);
                _debugSink($"D3D12 {message.Severity}: {message.Description}");
            }
            _infoQueue.ClearStoredMessages();
        }
        catch (SharpGenException)
        {
        }
    }

    // ------------------------------------------------------------- transfers

    private TransferSlot NextTransferSlot(string what)
    {
        TransferSlot slot = _transfers[_transferIndex];
        _transferIndex = (_transferIndex + 1) % _transfers.Length;
        WaitCore(slot.Fence, _waitTimeout, what);
        slot.Allocator.Reset();
        slot.List.Reset(slot.Allocator);
        return slot;
    }

    private ulong ExecuteTransfer(TransferSlot slot, string what)
    {
        try
        {
            slot.List.Close();
            _queue.ExecuteCommandList(slot.List);
            _queue.Signal(_fence, _lastSubmitted + 1).CheckError();
        }
        catch (SharpGenException exception)
        {
            CheckDeviceRemoved(exception, what);
            throw new InvalidOperationException($"{what}: submission failed: {exception.Message}", exception);
        }
        slot.Fence = ++_lastSubmitted;
        return slot.Fence;
    }

    private void CheckNotInOpenList(GpuBuffer buffer, string what)
    {
        if (buffer.Epoch == _epoch)
        {
            throw new InvalidOperationException(
                $"{what}: {buffer.Name} is used by work recorded but not submitted; call Submit() first " +
                "(transfers run before the open list)");
        }
    }

    /// <summary>Copy host data into a buffer. CPU-visible buffers are written in
    /// place (the caller must make sure the GPU is not reading them). Device
    /// buffers go through double-buffered staging chunks on transfer lists
    /// executed now, ordered after all submitted work and before the open list;
    /// the open list itself is never submitted. Returns the fence of the last
    /// chunk (the data is already copied out of <paramref name="data"/>).</summary>
    public ulong Upload(GpuBuffer destination, ReadOnlySpan<byte> data, ulong destinationOffset = 0)
    {
        ThrowIfLost();
        destination.CheckRange(destinationOffset, (ulong)data.Length);
        if (destination.IsDisposed)
        {
            throw new ObjectDisposedException(destination.Name);
        }
        if (destination.Kind is GpuBufferKind.HostVisible or GpuBufferKind.Upload)
        {
            data.CopyTo(destination.AsSpan(destinationOffset, data.Length));
            return _lastSubmitted;
        }
        if (destination.Kind is GpuBufferKind.Readback)
        {
            throw new ArgumentException("cannot upload into a readback buffer");
        }
        CheckNotInOpenList(destination, "upload");
        ulong fence = _lastSubmitted;
        for (int done = 0; done < data.Length;)
        {
            int chunk = (int)Math.Min((ulong)(data.Length - done), StagingChunk);
            TransferSlot slot = NextTransferSlot("upload");
            slot.Upload ??= CreateBuffer(StagingChunk, GpuBufferKind.HostVisible, "upload-staging"); // write-combined
            data.Slice(done, chunk).CopyTo(slot.Upload.AsSpan(0, chunk));
            slot.List.CopyBufferRegion(destination.Resource, destinationOffset + (ulong)done, slot.Upload.Resource, 0,
                (ulong)chunk);
            fence = ExecuteTransfer(slot, "upload");
            done += chunk;
        }
        destination.LastUseFence = Math.Max(destination.LastUseFence, fence);
        return fence;
    }

    public ulong Upload<T>(GpuBuffer destination, ReadOnlySpan<T> data, ulong destinationOffset = 0)
        where T : unmanaged =>
        Upload(destination, System.Runtime.InteropServices.MemoryMarshal.AsBytes(data), destinationOffset);

    /// <summary>Upload from unmanaged memory (e.g. a memory-mapped file) in
    /// double-buffered chunks.</summary>
    public ulong Upload(GpuBufferRange destination, byte* data, ulong bytes)
    {
        ThrowIfLost();
        if (bytes > destination.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(bytes), $"{bytes} bytes do not fit {destination}");
        }
        ulong fence = _lastSubmitted;
        for (ulong done = 0; done < bytes;)
        {
            int chunk = (int)Math.Min(bytes - done, StagingChunk);
            fence = Upload(destination.Buffer, new ReadOnlySpan<byte>(data + done, chunk), destination.Offset + done);
            done += (ulong)chunk;
        }
        return fence;
    }

    /// <summary>Copy buffer contents to the host and wait for them. Sees all
    /// submitted work; throws if the open list uses the buffer (Submit first).
    /// Never submits the open list.</summary>
    public void Readback(GpuBuffer source, Span<byte> data, ulong sourceOffset = 0)
    {
        ThrowIfLost();
        source.CheckRange(sourceOffset, (ulong)data.Length);
        if (source.IsDisposed)
        {
            throw new ObjectDisposedException(source.Name);
        }
        CheckNotInOpenList(source, "readback");
        // HostVisible memory is write-combined (uncached): CPU reads of it are very slow, so it goes through a
        // readback copy like device memory.
        if (source.Kind is GpuBufferKind.Readback or GpuBufferKind.Upload)
        {
            Wait(source.LastUseFence);
            source.AsSpan(sourceOffset, data.Length).CopyTo(data);
            return;
        }
        for (int done = 0; done < data.Length;)
        {
            int chunk = (int)Math.Min((ulong)(data.Length - done), StagingChunk);
            TransferSlot slot = NextTransferSlot("readback");
            slot.Download ??= CreateBuffer(StagingChunk, GpuBufferKind.Readback, "readback-staging");
            slot.List.CopyBufferRegion(slot.Download.Resource, 0, source.Resource, sourceOffset + (ulong)done,
                (ulong)chunk);
            ulong fence = ExecuteTransfer(slot, "readback");
            source.LastUseFence = Math.Max(source.LastUseFence, fence);
            Wait(fence);
            slot.Download.AsSpan(0, chunk).CopyTo(data.Slice(done, chunk));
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

    /// <summary>Record arbitrary commands into a separate list and execute it now
    /// (before the open list); returns its fence. Buffers it touches start in
    /// COMMON (promotion) and decay afterwards.</summary>
    public ulong ExecuteIsolated(Action<ID3D12GraphicsCommandList> record, string what)
    {
        ThrowIfLost();
        TransferSlot slot = NextTransferSlot(what);
        record(slot.List);
        return ExecuteTransfer(slot, what);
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
            CheckDeviceRemoved(exception, "video memory query");
            throw;
        }
    }

    private string DescribeBudget()
    {
        try
        {
            if (_adapter3 is null)
            {
                return "";
            }
            QueryVideoMemoryInfo local = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.Local);
            QueryVideoMemoryInfo nonLocal = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.NonLocal);
            return local.Budget == 0 ? "" :
                $" (video memory: {local.CurrentUsage >> 20} MiB of a {local.Budget >> 20} MiB budget, " +
                $"{nonLocal.CurrentUsage >> 20} MiB shared)";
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
        ThrowIfLost();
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
        }
        catch (SharpGenException exception)
        {
            foreach (ID3D12Resource buffer in buffers)
            {
                buffer.Dispose();
            }
            CheckDeviceRemoved(exception, "vram hog");
            throw new OutOfVideoMemoryException($"cannot hold {bytes >> 20} MiB of video memory{DescribeBudget()}",
                exception);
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
    /// DirectML descriptor heap (first fit). Return them with
    /// <see cref="FreeDmlDescriptors"/>.</summary>
    public (uint Start, CpuDescriptorHandle Cpu, GpuDescriptorHandle Gpu) AllocateDmlDescriptors(uint count)
    {
        ThrowIfLost();
        if (_dmlHeap is null)
        {
            throw new InvalidOperationException("DirectML was not enabled");
        }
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
        throw new InvalidOperationException($"DirectML descriptor heap exhausted ({count} descriptors requested)");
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
        _list.SetDescriptorHeaps(1, _dmlHeaps!);
        _dmlRecorder!.RecordDispatch(_list, dispatchable, bindings);
        _recorded = true;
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
            list.SetDescriptorHeaps(1, _dmlHeaps!);
            _dmlRecorder!.RecordDispatch(list, dispatchable, bindings);
        }, what);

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

    /// <summary>Waits for submitted work (unless the device is lost), then
    /// releases everything. Buffers still alive become unusable.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        if (_lastSubmitted > 0 && !IsRemoved())
        {
            try
            {
                // Also after MarkLost (a hang or a simulated loss): the GPU may still be running submitted work.
                WaitCore(_lastSubmitted, _waitTimeout > TimeSpan.FromSeconds(10) ? _waitTimeout : TimeSpan.FromSeconds(10), "dispose");
            }
            catch (Exception)
            {
                // Lost or hung: release anyway.
            }
        }
        _disposed = true;
        foreach ((ulong _, IDisposable item) in _releases)
        {
            item.Dispose();
        }
        _releases.Clear();
        foreach (ComputeKernel kernel in _kernels.Values)
        {
            kernel.DisposeNow();
        }
        _kernels.Clear();
        foreach (TransferSlot? slot in _transfers)
        {
            slot?.Upload?.ReleaseNative();
            slot?.Download?.ReleaseNative();
        }
        _queryReadback?.ReleaseNative();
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
        if (_frames is not null)
        {
            foreach (Frame? frame in _frames)
            {
                frame?.Allocator.Dispose();
            }
        }
        foreach (TransferSlot? slot in _transfers)
        {
            slot?.List.Dispose();
            slot?.Allocator.Dispose();
        }
        _queue?.Dispose();
        _infoQueue?.Dispose();
        _device1?.Dispose();
        _adapter3?.Dispose();
        _device.Dispose();
        _fenceEvent.Dispose();
    }
}

/// <summary>The fixed root signature layout shared by all custom kernels.
/// HLSL side: <c>cbuffer Constants : register(b0)</c> with at most
/// <see cref="MaxConstants"/> dwords, <c>ByteAddressBuffer</c> at t0.. and
/// <c>RWByteAddressBuffer</c> at u0.. (see Shaders/common.hlsl).</summary>
public static class ComputeBinding
{
    public const int MaxConstants = 16;
    public const int MaxSrvs = 6;
    public const int MaxUavs = 4;
    public const uint ConstantsParameter = 0;
    public const uint FirstSrvParameter = 1;
    public const uint FirstUavParameter = 1 + MaxSrvs;
}
