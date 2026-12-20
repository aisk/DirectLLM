using DirectLLM.Gpu;

namespace DirectLLM.TestSupport;

/// <summary>The WARP lane: kernel and small-model tests on the software adapter (the Microsoft Basic Render Driver),
/// whose waves have 4 lanes and whose memory is UMA and cache coherent. It catches what the RX 6800 cannot: a kernel
/// that assumes 16 or 32 lanes per wave, or a wave that is a run of consecutive thread indices. WARP runs every
/// kernel on the CPU cores, so these tests are slow and take the whole CPU: they run with DLLM_WARP_TESTS=1 (on
/// demand) or DLLM_SLOW_TESTS=1 (the slow suite's <c>warp</c> chunk), never next to timing-sensitive work. Mark them
/// <c>[Trait("Category", "Warp")]</c> and <c>[Trait("Category", "Slow")]</c>, in the warp collection.</summary>
public static class WarpGate
{
    private static readonly Lazy<string?> s_reason = new(() =>
        !TestEnvironment.WarpTests && !TestEnvironment.SlowTests ? "set DLLM_WARP_TESTS=1 (or DLLM_SLOW_TESTS=1)"
        : GpuDevice.WarpAdapterIndex() is null ? "DXGI lists no software adapter" : null);

    /// <summary>Why WARP tests skip, or null when they may run.</summary>
    public static string? UnavailableReason => s_reason.Value;
}

/// <summary>One WARP device shared by the WARP tests.</summary>
public sealed class WarpFixture() : DeviceFixture("WARP device", WarpGate.UnavailableReason,
    WarpGate.UnavailableReason is null ? GpuDevice.WarpAdapterIndex() : null);

/// <summary>WARP tests run one at a time: each already uses every core.</summary>
[CollectionDefinition("warp")]
public sealed class WarpCollection : ICollectionFixture<WarpFixture>
{
}
