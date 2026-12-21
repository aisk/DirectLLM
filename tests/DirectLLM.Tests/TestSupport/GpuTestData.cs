using DirectLLM.Gpu;

namespace DirectLLM.TestSupport;

/// <summary>Device buffers for the GPU kernel tests (<c>using static</c>).</summary>
internal static class GpuTestData
{
    /// <summary>A device buffer holding <paramref name="data"/>, with <paramref name="extra"/> bytes of slack after it
    /// (the kernels read whole 16-byte words).</summary>
    public static unsafe GpuBuffer Buffer<T>(GpuDevice gpu, ReadOnlySpan<T> data, string name, ulong extra = 16)
        where T : unmanaged
    {
        GpuBuffer b = gpu.CreateBuffer((ulong)(data.Length * sizeof(T)) + extra, GpuBufferKind.Device, name);
        gpu.Upload(b, data);
        return b;
    }

    /// <summary>Kernels on <paramref name="gpu"/> with the wave reduction <paramref name="wave"/> (0 tree, 32, 64;
    /// -1 the device's prior). A wave reduction the device cannot run skips the test with the reason.</summary>
    public static GpuKernels Kernels(GpuDevice gpu, int wave = -1)
    {
        if (wave < 0)
        {
            return new GpuKernels(gpu);
        }
        var reduction = (WaveReduction)wave;
        Skip.If(WaveReductions.Unsupported(gpu.Caps, reduction) is not null, WaveReductions.Unsupported(gpu.Caps, reduction));
        return new GpuKernels(gpu, KernelPaths.Defaults(gpu.Caps) with { WaveReduction = reduction });
    }

    /// <summary>The first <paramref name="count"/> floats of <paramref name="b"/>, after the recorded work ran.</summary>
    public static float[] Read(GpuDevice gpu, GpuBuffer b, int count)
    {
        gpu.Flush();
        return gpu.Readback<float>(b, count);
    }
}
