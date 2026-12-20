using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>Inputs, device buffers and error measures the selectors' known-answer checks share.</summary>
internal static class CheckData
{
    /// <summary>||a - b|| / ||b|| over doubles.</summary>
    public static double RelError(ReadOnlySpan<float> actual, ReadOnlySpan<double> expected)
    {
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double e = actual[i] - expected[i];
            num += e * e;
            den += expected[i] * expected[i];
        }
        return Math.Sqrt(num / Math.Max(den, 1e-300));
    }

    public static float[] Floats(int count, Random rng, float amplitude = 1f)
    {
        var a = new float[count];
        for (int i = 0; i < count; i++)
        {
            a[i] = (float)(rng.NextDouble() * 2 - 1) * amplitude;
        }
        return a;
    }

    public static GpuBuffer Buffer<T>(GpuDevice d, ReadOnlySpan<T> data, string name) where T : unmanaged
    {
        GpuBuffer b = d.CreateBuffer((ulong)(data.Length * System.Runtime.CompilerServices.Unsafe.SizeOf<T>()) + 64,
            GpuBufferKind.Device, name);
        d.Upload(b, data);
        return b;
    }

    public static float[] Read(GpuDevice d, GpuBuffer b, int count)
    {
        d.Flush("calibration check");
        return d.Readback<float>(b, count);
    }
}
