using DirectLLM.Gpu;

namespace DirectLLM.TestSupport;

/// <summary>The one check of whether GPU tests may run: not with DLLM_NO_GPU=1, and only with a hardware D3D12
/// adapter. Mark GPU tests with <c>[Trait("Category", "Gpu")]</c> as well.</summary>
public static class GpuGate
{
    private static readonly Lazy<string?> s_reason = new(() =>
        TestEnvironment.NoGpu ? "DLLM_NO_GPU=1" : GpuDevice.IsHardwareAvailable() ? null : "no hardware D3D12 adapter");

    /// <summary>Why GPU tests skip, or null when they may run.</summary>
    public static string? UnavailableReason => s_reason.Value;

    public static bool Available => UnavailableReason == null;

    public static void Require() => Skip.If(!Available, UnavailableReason);
}
