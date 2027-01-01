using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>The heads of quantized KV rows (<see cref="KvFormat"/>, <see cref="KvCoding.Q8"/> with a scale per head),
/// one at a time and scalar: the reference of the vector kernels and the shaders. A head x is rounded to fp16 (what the
/// fp16 cache would hold), rotated (x' = H x), and stored as scale = fp16(max |x'| / 127) and q = round(x' / scale),
/// half to even, in [-127, 127]; a scale of 0 stores zeros.</summary>
internal static unsafe class KvRows
{
    /// <summary>The orthonormal Walsh-Hadamard transform of each <paramref name="block"/> values (a power of two; 0:
    /// none) of <paramref name="x"/> [hd], in place. It is its own inverse.</summary>
    public static void Fwht(float* x, int hd, int block)
    {
        if (block == 0)
        {
            return;
        }
        for (int len = 1; len < block; len *= 2)
        {
            for (int start = 0; start < hd; start += 2 * len)
            {
                for (int i = start; i < start + len; i++)
                {
                    (x[i], x[i + len]) = (x[i] + x[i + len], x[i] - x[i + len]);
                }
            }
        }
        float norm = 1.0f / MathF.Sqrt(block);
        for (int i = 0; i < hd; i++)
        {
            x[i] *= norm;
        }
    }

    /// <summary>Stores the head <paramref name="x"/> [hd], not rotated, at <paramref name="head"/>.</summary>
    public static void PackScalar(float* x, byte* head, int hd, KvFormat format)
    {
        float* r = stackalloc float[hd];
        for (int i = 0; i < hd; i++)
        {
            r[i] = Fp16.ToFloat(Fp16.FromFloat(x[i]));
        }
        Fwht(r, hd, format.RotationBlock(hd));
        float max = 0;
        for (int i = 0; i < hd; i++)
        {
            max = MathF.Max(max, MathF.Abs(r[i]));
        }
        ushort stored = Fp16.FromFloat(max / 127);
        float scale = Fp16.ToFloat(stored);
        *(uint*)head = stored; // the scale, then two zero bytes
        var q = (sbyte*)(head + format.ValueOffset(hd));
        for (int i = 0; i < hd; i++)
        {
            q[i] = scale == 0 ? (sbyte)0 : (sbyte)Math.Clamp(MathF.Round(r[i] / scale), -127, 127);
        }
    }

    /// <summary>The values of a stored head as floats, still rotated.</summary>
    public static void WidenScalar(byte* head, float* x, int hd, KvFormat format)
    {
        float scale = Fp16.ToFloat(*(ushort*)head);
        var q = (sbyte*)(head + format.ValueOffset(hd));
        for (int i = 0; i < hd; i++)
        {
            x[i] = q[i] * scale;
        }
    }

    /// <summary>The head <paramref name="head"/> stands for, rotated back.</summary>
    public static void UnpackScalar(byte* head, float* x, int hd, KvFormat format)
    {
        WidenScalar(head, x, hd, format);
        Fwht(x, hd, format.RotationBlock(hd));
    }
}
