using System.Runtime.InteropServices;
using DirectLLM.Gguf;
using DirectLLM.Quant;

namespace DirectLLM.TestSupport;

/// <summary>Random but valid GGUF quant blocks and helpers.</summary>
internal static unsafe class QuantRandom
{
    private static ushort H(float f) => BitConverter.HalfToUInt16Bits((Half)f);

    public static byte[] Weights(GgmlType type, int nIn, int nOut, Random rng)
    {
        long rowBytes = GgmlTypeInfo.RowSize(type, nIn);
        var data = new byte[rowBytes * nOut];
        rng.NextBytes(data);
        int bs = GgmlTypeInfo.BlockSize(type), ts = GgmlTypeInfo.TypeSize(type);
        int blocks = (int)(data.Length / ts);
        Span<byte> span = data;
        switch (type)
        {
            case GgmlType.F32:
                for (int i = 0; i < data.Length / 4; i++)
                {
                    MemoryMarshal.Write(span.Slice(i * 4), (float)(rng.NextDouble() * 2 - 1));
                }
                break;
            case GgmlType.F16:
                for (int i = 0; i < data.Length / 2; i++)
                {
                    MemoryMarshal.Write(span.Slice(i * 2), H((float)(rng.NextDouble() * 2 - 1)));
                }
                break;
            case GgmlType.BF16:
                for (int i = 0; i < data.Length / 2; i++)
                {
                    float f = (float)(rng.NextDouble() * 2 - 1);
                    MemoryMarshal.Write(span.Slice(i * 2), (ushort)(BitConverter.SingleToUInt32Bits(f) >> 16));
                }
                break;
            case GgmlType.Q8_0:
            case GgmlType.Q4_0:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts), H((float)(rng.NextDouble() * 0.02)));
                }
                break;
            case GgmlType.Q4_K:
            case GgmlType.Q5_K:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts), H((float)(rng.NextDouble() * 0.01)));
                    MemoryMarshal.Write(span.Slice(b * ts + 2), H((float)(rng.NextDouble() * 0.01)));
                }
                break;
            case GgmlType.Q6_K:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts + 208), H((float)(rng.NextDouble() * 0.01)));
                }
                break;
            case GgmlType.Q4_1:
            case GgmlType.Q5_1:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts), H((float)(rng.NextDouble() * 0.01)));
                    MemoryMarshal.Write(span.Slice(b * ts + 2), H((float)(rng.NextDouble() * 0.02 - 0.01)));
                }
                break;
            case GgmlType.Q2_K:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts + 80), H((float)(rng.NextDouble() * 0.01)));
                    MemoryMarshal.Write(span.Slice(b * ts + 82), H((float)(rng.NextDouble() * 0.01)));
                }
                break;
            case GgmlType.Q3_K:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts + 108), H((float)(rng.NextDouble() * 0.01)));
                }
                break;
            case GgmlType.Q5_0:
            case GgmlType.IQ4_NL:
            case GgmlType.IQ4_XS:
            case GgmlType.IQ3_XXS:
            case GgmlType.IQ3_S:
            case GgmlType.IQ2_XXS:
            case GgmlType.IQ2_XS:
            case GgmlType.IQ2_S:
                for (int b = 0; b < blocks; b++)
                {
                    MemoryMarshal.Write(span.Slice(b * ts), H((float)(rng.NextDouble() * 0.01)));
                }
                break;
            case GgmlType.MXFP4:
                for (int b = 0; b < blocks; b++)
                {
                    data[b * ts] = (byte)rng.Next(116, 124); // 2^-12 .. 2^-5
                }
                break;
            default:
                throw new NotSupportedException(type.ToString());
        }
        _ = bs;
        return data;
    }

    public static float[] Dequantize(GgmlType type, byte[] w, int nIn, int nOut)
    {
        var y = new float[(long)nIn * nOut];
        long rowBytes = GgmlTypeInfo.RowSize(type, nIn);
        fixed (byte* p = w)
        fixed (float* q = y)
        {
            for (int r = 0; r < nOut; r++)
            {
                Dequant.Row(type, p + r * rowBytes, q + (long)r * nIn, nIn);
            }
        }
        return y;
    }

    public static float[] Floats(int n, Random rng, float scale = 1f)
    {
        var x = new float[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = (float)(rng.NextDouble() * 2 - 1) * scale;
        }
        return x;
    }

    /// <summary>sqrt(sum (a - b)^2 / sum b^2).</summary>
    public static double RmsRelError(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double num = 0, den = 1e-30;
        for (int i = 0; i < a.Length; i++)
        {
            double d = (double)a[i] - b[i];
            num += d * d;
            den += (double)b[i] * b[i];
        }
        return Math.Sqrt(num / den);
    }

    /// <summary>max |a - b| / max |b|.</summary>
    public static double RelError(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double maxErr = 0, maxRef = 1e-30;
        for (int i = 0; i < a.Length; i++)
        {
            maxErr = Math.Max(maxErr, Math.Abs((double)a[i] - b[i]));
            maxRef = Math.Max(maxRef, Math.Abs((double)b[i]));
        }
        return maxErr / maxRef;
    }
}
