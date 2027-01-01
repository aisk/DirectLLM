using SharpGen.Runtime;
using Vortice.Direct3D12;
using Vortice.Direct3D12.Debug;
using Vortice.DXGI;

namespace DirectLLM.Gpu;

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
internal sealed unsafe partial class GpuDevice : IDisposable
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
    private readonly long _frameSpinMicroseconds;
    private bool _lost;
    private string? _lostReason;
    private bool _disposed;

    public string AdapterName { get; }

    public ulong DedicatedVideoMemory { get; }

    /// <summary>The adapter's locally unique id (DXGI_ADAPTER_DESC1.AdapterLuid): names its performance counter
    /// instances and its kernel statistics.</summary>
    public (uint Low, int High) AdapterLuid { get; }

    /// <summary>User-mode driver version (a.b.c.d), or "unknown".</summary>
    public string DriverVersion { get; } = "unknown";

    /// <summary>PCI vendor:device:subsystem:revision of the adapter.</summary>
    public string AdapterId { get; } = "unknown";

    /// <summary>Command allocators in flight when <see cref="GpuDeviceOptions.FramesInFlight"/> is not set (debug key
    /// gpu-frames). MoE decode with the expert cache submits twice per layer (route, experts); with 3 frames the
    /// expert submit of a layer once waited for the previous layer's experts (350 ms of allocator waits per 256 tokens
    /// on Qwen3-30B). 3 to 16 now decode at the same speed (docs/decisions.md, "Frames in flight"), so it is not a
    /// per-adapter value.</summary>
    public const int DefaultFramesInFlight = 8;

    /// <summary>The hardware-dependent defaults of this adapter (<see cref="AdapterDefaults"/>).</summary>
    public AdapterValues Defaults { get; } = AdapterDefaults.Fallback;

    /// <summary>Where <see cref="AdapterValues.ComputeUnits"/> of <see cref="Defaults"/> came from: a table row, the
    /// lane counts, or the fallback.</summary>
    public ComputeUnitsSource ComputeUnitsSource { get; } = ComputeUnitsSource.Fallback;

    /// <summary>Whether the D3D12 debug layer could actually be enabled.</summary>
    public bool DebugLayerActive { get; }

    /// <summary>Set once the device has been removed.</summary>
    public bool IsLost => _lost;

    /// <summary>Unified memory architecture (an integrated GPU: "VRAM" is system memory), from
    /// D3D12_FEATURE_ARCHITECTURE of node 0.</summary>
    public bool IsUma { get; }

    /// <summary>UMA whose CPU and GPU caches are coherent (write-back upload memory is cheap).</summary>
    public bool IsCacheCoherentUma { get; }

    /// <summary>Highest HLSL shader model the device runs (D3D12_FEATURE_SHADER_MODEL, asked up to 6.8).</summary>
    public ShaderModel ShaderModel => Caps.ShaderModel;

    /// <summary>What the adapter reports about itself (lanes, shader model, UMA, DirectML), probed at creation.</summary>
    public DeviceCaps Caps { get; } = new();

    /// <summary>Whether the device runs SM 6.4 packed int8 dot products (<c>dot4add_i8packed</c>), which the int8
    /// GEMMs need.</summary>
    public bool SupportsInt8Dot => ShaderModel >= ShaderModel.Model6_4;

    /// <summary>Commands recorded so far that can write a buffer (dispatches, DirectML dispatches, copies, uploads
    /// and other transfer lists), plus one per discard of recorded work: equal counts mean nothing has written in
    /// between and nothing recorded since was dropped.</summary>
    public ulong CommandCount { get; private set; }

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
                    (description.Flags & AdapterFlags.Software) != AdapterFlags.None,
                    (description.Luid.LowPart, description.Luid.HighPart)));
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

    /// <summary>The DXGI index of the software adapter (WARP, the Microsoft Basic Render Driver), or null when DXGI
    /// lists none. WARP runs every kernel on the CPU with 4-lane waves and UMA memory: a second device for
    /// correctness tests (wave-size assumptions) on a machine with one GPU, not for speed.</summary>
    public static int? WarpAdapterIndex()
    {
        try
        {
            foreach (GpuAdapterInfo adapter in EnumerateAdapters())
            {
                if (adapter.Software)
                {
                    return adapter.Index;
                }
            }
        }
        catch (Exception)
        {
        }
        return null;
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
        uint vendorId = 0, deviceId = 0;
        bool software = false;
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
                    AdapterLuid = (description.Luid.LowPart, description.Luid.HighPart);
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
                    (vendorId, deviceId) = (description.VendorId, description.DeviceId);
                    software = (description.Flags & AdapterFlags.Software) != AdapterFlags.None;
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
            Caps = DeviceCaps.Probe(_device, AdapterName, vendorId, deviceId, DriverVersion, software);
            Defaults = AdapterDefaults.For(AdapterName, AdapterId, caps: Caps);
            ComputeUnitsSource = AdapterDefaults.ComputeUnitsOf(AdapterName, AdapterId, Caps).Source;
            _frameSpinMicroseconds = Math.Max(0, options.FrameSpinMicroseconds ?? Defaults.FrameSpinMicroseconds);
            IsUma = Caps.Uma;
            IsCacheCoherentUma = Caps.CacheCoherentUma;
            if (DebugLayerActive)
            {
                _infoQueue = _device.QueryInterfaceOrNull<ID3D12InfoQueue>();
            }
            _queue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Compute));
            _queue.Name = "compute queue"; // debug-layer messages name it
            _queue.GetTimestampFrequency(out ulong frequency).CheckError();
            TimestampFrequency = frequency;
            _fence = _device.CreateFence();

            int frames = Math.Max(2, options.FramesInFlight ?? DefaultFramesInFlight);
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
            if (options.QueueTimestamps)
            {
                _queueProfiler = new GpuQueueProfiler(this,
                    CreateStamps(_queue, QueryHeapType.Timestamp, frames + _transfers.Length, "queue-timestamps"));
                _queueProfiler.Compute.Open(_list, ref _openStamp);
            }

            CreateDml(options, out _dml, out _dmlRecorder, out _dmlHeap, out _dmlHeaps,
                out _descriptorIncrement);
            if (_dml is not null)
            {
                Caps = Caps with { DirectMLFeatureLevel = DmlFeatureLevel(_dml) };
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
            DrainCopies();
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

    // ------------------------------------------------------------------ dispose

    /// <summary>Waits for submitted work (unless the device is lost), then
    /// releases everything. Buffers still alive become unusable.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        if (!IsRemoved())
        {
            // The copy queue first: the compute submissions that waited for its copies are behind them.
            DrainCopies();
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
        foreach ((ulong _, ulong _, IDisposable item) in _releases)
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
        DisposeCopyQueue();
        DisposeDml();
        _queryHeap?.Dispose();
        _queueProfiler?.Dispose();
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
