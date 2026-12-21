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

/// <summary>Device buffers a timed workload owns, disposed together (<see cref="CalibrationContext.Shared"/>).</summary>
internal sealed class CalibrationBuffers : IDisposable
{
    private readonly List<IDisposable> _owned = [];

    /// <summary>What <paramref name="make"/> builds into a new set of buffers, kept with them (disposed if it throws).</summary>
    public static Kept<T> Keep<T>(Func<CalibrationBuffers, T> make)
    {
        var owned = new CalibrationBuffers();
        try
        {
            return new Kept<T>(make(owned), owned);
        }
        catch
        {
            owned.Dispose();
            throw;
        }
    }

    public T Add<T>(T owned) where T : IDisposable
    {
        _owned.Add(owned);
        return owned;
    }

    public void Dispose()
    {
        foreach (IDisposable o in _owned)
        {
            o.Dispose();
        }
        _owned.Clear();
    }
}

/// <summary>A value and the buffers behind it (<see cref="CalibrationBuffers.Keep"/>).</summary>
internal sealed class Kept<T>(T value, IDisposable owner) : IDisposable
{
    public T Value { get; } = value;

    public void Dispose() => owner.Dispose();
}
