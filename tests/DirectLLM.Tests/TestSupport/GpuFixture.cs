using DirectLLM.Gpu;

namespace DirectLLM.TestSupport;

/// <summary>One GPU device shared by the GPU tests; null (tests skip) without a hardware D3D12 adapter.</summary>
public sealed class GpuFixture : IDisposable
{
    internal GpuDevice? Device { get; }
    public string? Error { get; }

    public GpuFixture()
    {
        if (GpuGate.UnavailableReason is string reason)
        {
            Error = reason;
            return;
        }
        try
        {
            Device = new GpuDevice(new GpuDeviceOptions());
        }
        catch (Exception e)
        {
            Error = e.Message;
        }
    }

    internal GpuDevice Require()
    {
        Skip.If(Device is null, $"no D3D12 GPU: {Error}");
        return Device!;
    }

    /// <summary>The end of the gpu collection: the shared big engine (<see cref="BigEngines"/>) goes first.</summary>
    public void Dispose()
    {
        BigEngines.Release();
        Device?.Dispose();
    }
}

/// <summary>GPU tests run one at a time (one desktop GPU, VRAM-heavy models).</summary>
[CollectionDefinition("gpu")]
public sealed class GpuCollection : ICollectionFixture<GpuFixture>
{
}
