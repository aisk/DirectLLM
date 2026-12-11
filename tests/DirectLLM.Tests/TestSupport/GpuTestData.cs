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

    /// <summary>The first <paramref name="count"/> floats of <paramref name="b"/>, after the recorded work ran.</summary>
    public static float[] Read(GpuDevice gpu, GpuBuffer b, int count)
    {
        gpu.Flush();
        return gpu.Readback<float>(b, count);
    }
}
