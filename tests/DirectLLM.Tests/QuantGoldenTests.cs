using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Quant;

namespace DirectLLM.Tests;

/// <summary>Every weight type against ggml itself: random blocks dequantized by ggml's to_float must match
/// <see cref="Dequant"/> to the bit, and ggml-cpu's vec_dot against a fixed activation row must match
/// <see cref="VecDot"/> (scalar and AVX2) to rounding. Data/quant_golden.bin comes from Data/gen_quant_golden.c.</summary>
public unsafe class QuantGoldenTests
{
    private sealed record Golden(GgmlType Type, int N, byte[] Blocks, float[] Y, float Dot);

    private static readonly Lazy<Dictionary<GgmlType, Golden>> s_golden = new(Load);

    private static Dictionary<GgmlType, Golden> Load()
    {
        var all = new Dictionary<GgmlType, Golden>();
        using var r = new BinaryReader(File.OpenRead(TestModels.DataFile("quant_golden.bin")));
        while (r.BaseStream.Position < r.BaseStream.Length)
        {
            var type = (GgmlType)r.ReadInt32();
            int n = r.ReadInt32(), bytes = r.ReadInt32();
            byte[] blocks = r.ReadBytes(bytes);
            var y = new float[n];
            for (int i = 0; i < n; i++)
            {
                y[i] = r.ReadSingle();
            }
            all[type] = new Golden(type, n, blocks, y, r.ReadSingle());
        }
        return all;
    }

    public static TheoryData<Enum> Types => new()
    {
        GgmlType.Q4_0, GgmlType.Q4_1, GgmlType.Q5_0, GgmlType.Q5_1, GgmlType.Q8_0, GgmlType.Q2_K, GgmlType.Q3_K,
        GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.IQ2_XXS, GgmlType.IQ2_XS, GgmlType.IQ2_S,
        GgmlType.IQ3_XXS, GgmlType.IQ3_S, GgmlType.IQ4_NL, GgmlType.IQ4_XS, GgmlType.MXFP4,
    };

    [Theory]
    [MemberData(nameof(Types))]
    public void DequantIsBitExact(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        Golden g = s_golden.Value[type];
        Assert.Equal(GgmlTypeInfo.RowSize(type, g.N), g.Blocks.Length);
        Assert.True(Dequant.IsSupported(type));
        float[] y = Dequant.Row(type, g.Blocks, g.N);
        for (int i = 0; i < g.N; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(y[i]) == BitConverter.SingleToInt32Bits(g.Y[i]),
                $"{type} element {i}: {y[i]} vs ggml {g.Y[i]}");
        }
    }

    /// <summary>The generator's splitmix64 stream (seeded per type) after the blocks: the activation row.</summary>
    private static float[] Activations(Golden g)
    {
        ulong state = 1000 + (ulong)g.Type;
        ulong Next()
        {
            ulong z = state += 0x9E3779B97F4A7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }
        int halves = g.Type switch
        {
            GgmlType.Q4_1 or GgmlType.Q5_1 or GgmlType.Q2_K or GgmlType.Q4_K or GgmlType.Q5_K => 2,
            _ => 1, // one fp16 scale, or MXFP4's scale byte

        };
        for (int i = 0; i < g.Blocks.Length + g.N / GgmlTypeInfo.BlockSize(g.Type) * halves; i++)
        {
            Next();
        }
        var x = new float[g.N];
        for (int i = 0; i < g.N; i++)
        {
            x[i] = (float)((long)(Next() >> 40) - (1 << 23)) / (1 << 23);
        }
        return x;
    }

    [Theory]
    [MemberData(nameof(Types))]
    public void DotMatchesGgml(Enum typeArg)
    {
        GgmlType type = (GgmlType)typeArg;
        Golden g = s_golden.Value[type];
        Assert.True(VecDot.HasDirect(type));
        float[] x = Activations(g);
        GgmlType vdt = ActivationQuant.VecDotType(type);
        var act = new byte[ActivationQuant.RowBytes(vdt, g.N)];
        double scale = 0;
        for (int i = 0; i < g.N; i++)
        {
            scale += Math.Abs((double)g.Y[i] * x[i]);
        }
        fixed (float* px = x)
        fixed (byte* pa = act)
        fixed (byte* pw = g.Blocks)
        {
            ActivationQuant.QuantizeRow(vdt, px, pa, g.N);
            float fast = VecDot.Dot(type, pw, pa, g.N);
            float scalar = VecDot.DotScalar(type, pw, pa, g.N);
            Assert.True(Math.Abs(fast - g.Dot) <= 2e-5 * scale + 1e-6, $"{type}: {fast} vs ggml {g.Dot} (scale {scale})");
            Assert.True(Math.Abs(scalar - g.Dot) <= 2e-5 * scale + 1e-6, $"{type} scalar: {scalar} vs ggml {g.Dot} (scale {scale})");
        }
    }
}
