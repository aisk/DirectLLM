namespace DirectLLM.Gpu;

/// <summary>How to open a <see cref="GpuDevice"/>.</summary>
internal sealed record GpuDeviceOptions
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

    /// <summary>With <see cref="EnableDirectML"/>: a DirectML device that cannot be created (DirectML.dll missing,
    /// driver without support) leaves the device without DirectML (<see cref="GpuDevice.HasDml"/> false,
    /// <see cref="GpuDevice.DmlError"/> says why) instead of failing the constructor.</summary>
    public bool DirectMLOptional { get; init; }

    /// <summary>Timestamp queries available per submission (two per region).</summary>
    public int TimestampCapacity { get; init; } = 1024;

    /// <summary>Command allocators rotated across submissions: at most this many
    /// submissions are in flight before <see cref="GpuDevice.Submit"/> waits. MoE decode with the expert cache
    /// submits twice per layer (route, experts); with 3 frames the expert submit of a layer waited for the previous
    /// layer's experts (measured 350 ms of allocator waits per 256 tokens on Qwen3-30B), so the default is 8.
    /// Null: the adapter's, from <see cref="AdapterDefaults"/>.</summary>
    public int? FramesInFlight { get; init; }

    /// <summary>Microseconds to spin on a frame fence before blocking on an event: a blocking wait wakes up late (tens
    /// of microseconds or more), and the oldest frame is usually about to finish. Null: the adapter's, from
    /// <see cref="AdapterDefaults"/>.</summary>
    public long? FrameSpinMicroseconds { get; init; }

    /// <summary>Shader-visible descriptors reserved for DirectML binding tables.</summary>
    public int DmlDescriptorCapacity { get; init; } = 4096;

    /// <summary>Descriptors added to <see cref="DmlDescriptorCapacity"/> once the adapter is known, from its name, PCI
    /// id and driver (<see cref="GpuDevice.AdapterName"/>, <see cref="GpuDevice.AdapterId"/>,
    /// <see cref="GpuDevice.DriverVersion"/>): what depends on the adapter's calibration, such as the DirectML GEMMs.
    /// Null adds none.</summary>
    public Func<(string Name, string Id, string Driver), int>? DmlExtraDescriptors { get; init; }

    /// <summary>Default timeout of <see cref="GpuDevice.Wait"/>.</summary>
    public TimeSpan WaitTimeout { get; init; } = TimeSpan.FromSeconds(60);

    /// <summary>Shader disk cache directory (null = default, "" = off).</summary>
    public string? ShaderCacheDirectory { get; init; }

    /// <summary>Directory whose .hlsl files override the embedded shaders.</summary>
    public string? ShaderSourceDirectory { get; init; }
}

internal readonly record struct GpuAdapterInfo(int Index, string Name, ulong DedicatedVideoMemory, bool Software);
