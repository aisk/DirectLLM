using System.Buffers.Binary;
using DirectLLM.Gguf;
using DirectLLM.Gpu;

namespace DirectLLM.Runtime.Selection;

/// <summary>Inputs, device buffers and error measures the selectors' known-answer checks and timed workloads share
/// (their references: <see cref="Reference"/>). Every generator takes a seeded <see cref="Random"/> and draws from
/// it in a fixed order, so a check or workload is the same bits for every candidate and every run.</summary>
internal static unsafe class CheckData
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
            a[i] = ((SplitMix64(ref state) >> 40) * (1f / (1 << 24)) * 2 - 1) * amplitude;
        }
        return a;
    }

    /// <summary>The next value of the SplitMix64 generator at <paramref name="state"/>.</summary>
    public static ulong SplitMix64(ref ulong state)
    {
        ulong z = state += 0x9E3779B97F4A7C15UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return z ^ (z >> 31);
    }

    /// <summary>Random blocks of <paramref name="type"/> (an int8 GEMM type) with valid scales (finite, 0.001-0.011).</summary>
    public static byte[] QuantWeights(GgmlType type, int nIn, int nOut, Random rng)
    {
        var data = new byte[GgmlTypeInfo.RowSize(type, nIn) * nOut];
        rng.NextBytes(data);
        FixScales(type, data, rng);
        return data;
    }

    /// <summary>Byte offsets of the fp16 scales a random block must have valid (finite, small) in each type.</summary>
    private static int[] ScaleOffsets(GgmlType type) => type switch
    {
        GgmlType.Q4_K or GgmlType.Q5_K => [0, 2],
        GgmlType.Q6_K => [208],
        GgmlType.Q8_0 or GgmlType.Q4_0 or GgmlType.IQ4_NL => [0],
        _ => throw new ArgumentException($"{type} is not an int8 GEMM type"),
    };

    private static void FixScales(GgmlType type, Span<byte> data, Random rng)
    {
        int ts = GgmlTypeInfo.TypeSize(type);
        int[] offsets = ScaleOffsets(type);
        for (int b = 0; b + ts <= data.Length; b += ts)
        {
            foreach (int o in offsets)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(data.Slice(b + o),
                    BitConverter.HalfToUInt16Bits((Half)(0.001 + rng.NextDouble() * 0.01)));
            }
        }
    }

    /// <summary><see cref="QuantWeights"/> for timing in a device buffer: 8 MiB of random blocks repeated (the values do
    /// not matter, only that they are finite), so a 200 MB layer costs its upload and no 200 MB array.</summary>
    public static GpuBuffer PatternWeights(GpuDevice d, GgmlType type, int nIn, int nOut, Random rng, string name)
    {
        long bytes = GgmlTypeInfo.RowSize(type, nIn) * nOut;
        int ts = GgmlTypeInfo.TypeSize(type);
        var pattern = new byte[Math.Min(bytes, (8L << 20) / ts * ts)];
        rng.NextBytes(pattern.AsSpan(0, Math.Min(pattern.Length, ts * 4096)));
        FixScales(type, pattern.AsSpan(0, Math.Min(pattern.Length, ts * 4096)), rng);
        for (int filled = Math.Min(pattern.Length, ts * 4096); filled < pattern.Length; filled *= 2)
        {
            pattern.AsSpan(0, Math.Min(filled, pattern.Length - filled)).CopyTo(pattern.AsSpan(filled));
        }
        return Repeated(d, pattern, (ulong)bytes, name);
    }

    /// <summary>Random Q4_K blocks with finite scales (d = dmin = 1/16) over <paramref name="bytes"/> at
    /// <paramref name="p"/>.</summary>
    public static void FillQ4K(byte* p, long bytes, Random rng)
    {
        rng.NextBytes(new Span<byte>(p, checked((int)bytes)));
        for (long b = 0; b + 144 <= bytes; b += 144)
        {
            *(ushort*)(p + b) = 0x2C00;
            *(ushort*)(p + b + 2) = 0x2C00;
        }
    }

    /// <summary>Activations that lie on the int8 grid of their blocks of <paramref name="block"/>: d q with |q| at
    /// most 127, 127 reached in each block, d an fp16 value, so the int8 quantization reproduces them exactly.</summary>
    public static float[] GridActivations(int n, int block, Random rng)
    {
        var x = new float[n];
        for (int b = 0; b < n / block; b++)
        {
            float d = (float)(Half)(0.002 + rng.NextDouble() * 0.03);
            int peak = rng.Next(block);
            for (int i = 0; i < block; i++)
            {
                int q = i == peak ? (rng.Next(2) == 0 ? 127 : -127) : rng.Next(-127, 128);
                x[b * block + i] = q * d;
            }
        }
        return x;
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
        return ToHalf(Floats(count, rng));
    }

    /// <summary><paramref name="values"/> rounded to fp16, in place, and their bits.</summary>
    public static (float[] Values, ushort[] Half) ToHalf(float[] values)
    {
        var half = new ushort[values.Length];
        for (int i = 0; i < values.Length; i++)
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
