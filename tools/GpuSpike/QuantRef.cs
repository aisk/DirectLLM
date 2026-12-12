using System.Buffers.Binary;

namespace GpuSpike;

/// <summary>Scalar reference for the two block formats the spike measures,
/// following llama.cpp's dequantize_row_q8_0 / dequantize_row_q4_K
/// (docs/model-reference.md, "Block layouts"), plus random valid block data.</summary>
internal static class QuantRef
{
    public const int Q8_0BlockBytes = 34;
    public const int Q4_KBlockBytes = 144;

    public static float Half(ReadOnlySpan<byte> bytes) =>
        (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(bytes));

    private static void WriteHalf(Span<byte> bytes, float value) =>
        BinaryPrimitives.WriteUInt16LittleEndian(bytes, BitConverter.HalfToUInt16Bits((Half)value));

    /// <summary>Random Q8_0 tensor [rows][nIn]: d in [0.002, 0.012), quants
    /// uniform in [-127, 127] (what llama.cpp's quantizer emits).</summary>
    public static byte[] RandomQ8_0(int rows, int nIn, int seed)
    {
        int nb = nIn / 32;
        long blocks = (long)rows * nb;
        var data = new byte[blocks * Q8_0BlockBytes];
        Parallel.For(0, rows, row =>
        {
            var random = new Random(seed * 7919 + row);
            for (int b = 0; b < nb; b++)
            {
                Span<byte> block = data.AsSpan((int)(((long)row * nb + b) * Q8_0BlockBytes), Q8_0BlockBytes);
                WriteHalf(block, 0.002f + 0.01f * random.NextSingle());
                for (int i = 0; i < 32; i++)
                {
                    block[2 + i] = (byte)(sbyte)random.Next(-127, 128);
                }
            }
        });
        return data;
    }

    /// <summary>Random Q4_K tensor: d, dmin in [0.0005, 0.0045), the 12 scale
    /// bytes and the quants uniformly random (every bit pattern is valid).</summary>
    public static byte[] RandomQ4_K(int rows, int nIn, int seed)
    {
        int nb = nIn / 256;
        var data = new byte[(long)rows * nb * Q4_KBlockBytes];
        Parallel.For(0, rows, row =>
        {
            var random = new Random(seed * 7919 + row);
            Span<byte> rowBytes = data.AsSpan((int)((long)row * nb * Q4_KBlockBytes), nb * Q4_KBlockBytes);
            random.NextBytes(rowBytes);
            for (int b = 0; b < nb; b++)
            {
                Span<byte> block = rowBytes.Slice(b * Q4_KBlockBytes, Q4_KBlockBytes);
                WriteHalf(block, 0.0005f + 0.004f * random.NextSingle());
                WriteHalf(block[2..], 0.0005f + 0.004f * random.NextSingle());
            }
        });
        return data;
    }

    public static void DequantRowQ8_0(ReadOnlySpan<byte> row, Span<float> y)
    {
        int nb = y.Length / 32;
        for (int i = 0; i < nb; i++)
        {
            ReadOnlySpan<byte> x = row.Slice(i * Q8_0BlockBytes, Q8_0BlockBytes);
            float d = Half(x);
            for (int j = 0; j < 32; j++)
            {
                y[i * 32 + j] = (sbyte)x[2 + j] * d;
            }
        }
    }

    private static void GetScaleMinK4(int j, ReadOnlySpan<byte> q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
        }
    }

    public static void DequantRowQ4_K(ReadOnlySpan<byte> row, Span<float> y)
    {
        int nb = y.Length / 256;
        int o = 0;
        for (int i = 0; i < nb; i++)
        {
            ReadOnlySpan<byte> x = row.Slice(i * Q4_KBlockBytes, Q4_KBlockBytes);
            float d = Half(x);
            float min = Half(x[2..]);
            ReadOnlySpan<byte> scales = x.Slice(4, 12);
            ReadOnlySpan<byte> q = x.Slice(16, 128);
            int qi = 0;
            int isc = 0;
            for (int j = 0; j < 256; j += 64)
            {
                GetScaleMinK4(isc + 0, scales, out byte sc, out byte m);
                float d1 = d * sc, m1 = min * m;
                GetScaleMinK4(isc + 1, scales, out sc, out m);
                float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; ++l) y[o++] = d1 * (q[qi + l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) y[o++] = d2 * (q[qi + l] >> 4) - m2;
                qi += 32;
                isc += 2;
            }
        }
    }

    /// <summary>Q8_0 repacked for VRAM: all quants (32 B per block, same
    /// order), then all fp16 scales. Returns the scale region's byte offset.</summary>
    public static byte[] RepackQ8_0(byte[] gguf, out uint scaleOffset)
    {
        long blocks = gguf.LongLength / Q8_0BlockBytes;
        scaleOffset = checked((uint)(blocks * 32));
        var packed = new byte[blocks * 34];
        for (long b = 0; b < blocks; b++)
        {
            Buffer.BlockCopy(gguf, (int)(b * 34 + 2), packed, (int)(b * 32), 32);
            packed[scaleOffset + b * 2] = gguf[b * 34];
            packed[scaleOffset + b * 2 + 1] = gguf[b * 34 + 1];
        }
        return packed;
    }

    public delegate void RowDequant(ReadOnlySpan<byte> row, Span<float> y);

    /// <summary>Dequantize a whole tensor to fp32 [rows][nIn].</summary>
    public static float[] Dequantize(byte[] data, int rows, int nIn, int rowBytes, RowDequant dequant)
    {
        var result = new float[(long)rows * nIn];
        Parallel.For(0, rows, row =>
            dequant(data.AsSpan((int)((long)row * rowBytes), rowBytes), result.AsSpan((int)((long)row * nIn), nIn)));
        return result;
    }

    /// <summary>y = W x in double precision, W given by a row dequantizer.</summary>
    public static double[] MatVec(byte[] data, int rows, int nIn, int rowBytes, RowDequant dequant, float[] x)
    {
        var y = new double[rows];
        Parallel.For(0, rows, () => new float[nIn], (row, _, w) =>
        {
            dequant(data.AsSpan((int)((long)row * rowBytes), rowBytes), w);
            double sum = 0;
            for (int i = 0; i < nIn; i++)
            {
                sum += (double)w[i] * x[i];
            }
            y[row] = sum;
            return w;
        }, _ => { });
        return y;
    }

    public static float[] RandomFloats(long count, int seed, float scale = 1f)
    {
        var values = new float[count];
        var random = new Random(seed);
        for (long i = 0; i < count; i++)
        {
            values[i] = (random.NextSingle() * 2 - 1) * scale;
        }
        return values;
    }

    /// <summary>Max absolute error and that error relative to max |reference|.</summary>
    public static (double MaxAbs, double Rel) Compare(ReadOnlySpan<float> actual, ReadOnlySpan<double> expected)
    {
        double maxAbs = 0, maxRef = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double error = Math.Abs(actual[i] - expected[i]);
            if (double.IsNaN(error))
            {
                return (double.NaN, double.NaN);
            }
            maxAbs = Math.Max(maxAbs, error);
            maxRef = Math.Max(maxRef, Math.Abs(expected[i]));
        }
        return (maxAbs, maxRef == 0 ? maxAbs : maxAbs / maxRef);
    }
}
