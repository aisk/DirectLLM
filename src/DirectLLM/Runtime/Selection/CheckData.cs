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

    /// <summary>Uniform values in [-<paramref name="amplitude"/>, <paramref name="amplitude"/>): one seed from
    /// <paramref name="rng"/>, then SplitMix64. A seeded <see cref="Random"/> is .NET's compatible generator, about
    /// 15 ns a value: the attention workload's 17 Mi values took 0.25 s.</summary>
    public static float[] Floats(int count, Random rng, float amplitude = 1f)
    {
        var a = new float[count];
        ulong state = (ulong)rng.NextInt64();
        for (int i = 0; i < count; i++)
        {
            ulong z = state += 0x9E3779B97F4A7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            z ^= z >> 31;
            a[i] = ((z >> 40) * (1f / (1 << 24)) * 2 - 1) * amplitude;
        }
        return a;
    }

    /// <summary>A device buffer of <paramref name="bytes"/> bytes (64 more, as <see cref="Buffer{T}"/>) holding
    /// <paramref name="pattern"/> repeated (the last copy cut), uploaded copy by copy: timed workloads need finite
    /// values, not distinct ones, and building a 200 MB array first costs more than the upload.</summary>
    public static GpuBuffer Repeated(GpuDevice d, ReadOnlySpan<byte> pattern, ulong bytes, string name)
    {
        GpuBuffer b = d.CreateBuffer(bytes + 64, GpuBufferKind.Device, name);
        try
        {
            for (ulong done = 0; done < bytes; done += (ulong)pattern.Length)
            {
                d.Upload(b, pattern[..(int)Math.Min((ulong)pattern.Length, bytes - done)], done);
            }
        }
        catch
        {
            b.Dispose();
            throw;
        }
        return b;
    }

    /// <summary><see cref="Floats"/> rounded to fp16: the fp16 bits and their values as floats (what a reference
    /// computes with).</summary>
    public static (float[] Values, ushort[] Half) HalfFloats(int count, Random rng)
    {
        float[] values = Floats(count, rng);
        var half = new ushort[count];
        for (int i = 0; i < count; i++)
        {
            half[i] = Quant.Fp16.FromFloat(values[i]);
            values[i] = Quant.Fp16.ToFloat(half[i]);
        }
        return (values, half);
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
