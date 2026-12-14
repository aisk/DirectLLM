namespace DirectLLM.Gpu;

/// <summary>A submission needed more video memory than the adapter could make
/// resident. The device itself is still usable.</summary>
internal sealed class OutOfVideoMemoryException : InvalidOperationException
{
    public OutOfVideoMemoryException(string message, Exception? inner = null)
        : base(message, inner)
    {
    }
}

/// <summary>The D3D12 device was removed (driver reset, TDR, page fault).
/// Nothing on it works any more; the device has to be recreated.</summary>
internal sealed class DeviceRemovedException : InvalidOperationException
{
    public DeviceRemovedException(string message, Exception? inner = null)
        : base(message, inner)
    {
    }
}
