using DirectLLM.Gpu;

namespace DirectLLM.TestSupport;

/// <summary>A device the kernel and model tests run on: the hardware GPU (<see cref="GpuFixture"/>) or the software
/// adapter (<see cref="WarpFixture"/>). Test classes that take one run the same checks on either; each device has its
/// own collection, category and gate.</summary>
public abstract class DeviceFixture : IDisposable
{
    internal GpuDevice? Device { get; }
    public string? Error { get; }

    /// <summary>The DXGI adapter index of <see cref="Device"/> for engines the tests load
    /// (<see cref="Runtime.EngineOptions.AdapterIndex"/>); null = the first hardware adapter.</summary>
    public int? AdapterIndex { get; }

    private readonly string _what;
    private readonly string? _unavailable;

    protected DeviceFixture(string what, string? unavailable, int? adapterIndex)
    {
        _what = what;
        _unavailable = unavailable;
        AdapterIndex = adapterIndex;
        if (unavailable is not null)
        {
            Error = unavailable;
            return;
        }
        if (TestEnvironment.D3D12Debug)
        {
            // The layer must be on before the process's first device: the runtime removes the ones made before.
            Error = "DLLM_D3D12_DEBUG=1 runs only the tests that open a device of their own";
            return;
        }
        try
        {
            // With DirectML (optional), as a calibrating device has it: the DirectML GEMM candidates run too.
            Device = new GpuDevice(Runtime.Selection.KernelCalibration.DeviceOptions(adapterIndex ?? -1));
        }
        catch (Exception e)
        {
            Error = e.Message;
        }
    }

    internal GpuDevice Require()
    {
        Skip.If(Device is null, $"no {_what}: {Error}");
        return Device!;
    }

    /// <summary>For tests that open a device of their own at <see cref="AdapterIndex"/>.</summary>
    internal void RequireAdapter()
    {
        Skip.If(_unavailable is not null, $"no {_what}: {_unavailable}");
        if (!TestEnvironment.D3D12Debug)
        {
            Require();
        }
    }

    public virtual void Dispose() => Device?.Dispose();
}

/// <summary>One GPU device shared by the GPU tests; null (tests skip) without a hardware D3D12 adapter.</summary>
public sealed class GpuFixture() : DeviceFixture("D3D12 GPU", GpuGate.UnavailableReason, null)
{
    /// <summary>The end of the gpu collection: the shared big engine (<see cref="BigEngines"/>) goes first.</summary>
    public override void Dispose()
    {
        BigEngines.Release();
        base.Dispose();
    }
}

/// <summary>GPU tests run one at a time (one desktop GPU, VRAM-heavy models).</summary>
[CollectionDefinition("gpu")]
public sealed class GpuCollection : ICollectionFixture<GpuFixture>
{
}
