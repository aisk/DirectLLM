using DirectLLM.Gguf;
using DirectLLM.Quant;

namespace DirectLLM.TestSupport;

/// <summary>LoRA adapters with random pairs for a model, in llama.cpp's GGUF adapter format, and the reference the
/// runtime adapter is checked against: the model with scale · B A merged into its weights, exactly.
///
/// The merge is exact in two ways (<see cref="Prepare"/>). F32 matrices take the sum as it is. The routed experts,
/// which the GPU runs only quantized, are Q8_0 on a lattice: every block has the scale 2^-7 and a ±127 first element,
/// and the adapter's term on them is a multiple of 2^-7 that is 0 on those elements and keeps the others within ±127,
/// so the merged stack is Q8_0 with the same scales and no rounding. What remains is the quantization of the experts'
/// inputs, which the merged weights apply to the adapter's part of the product and the runtime term does not.</summary>
internal static unsafe class SyntheticLora
{
    /// <summary>The Q8_0 scale of the lattice experts.</summary>
    public const float LatticeScale = 1f / 128;

    /// <summary><paramref name="model"/> with every quantized matrix made F32 (the n-gram table of Qwen4 stays as it is),
    /// and with <paramref name="lattice"/> every routed-expert stack Q8_0 instead: the targets on the lattice, the others
    /// requantized. Written as <paramref name="name"/>.</summary>
    public static string Prepare(string model, IEnumerable<string> targets, string name, bool lattice, int seed = 21)
    {
        var set = targets.ToHashSet(StringComparer.Ordinal);
        var rng = new Random(seed);
        using GgufFile f = GgufFile.Open(model);
        string path = Path.Combine(SyntheticModels.Directory, name);
        GgufBuilder.Copy(f, t =>
        {
            if (t.Dims.Length < 2 || t.Name == "per_layer_token_embd.weight")
            {
                return null;
            }
            if (lattice && t.Name.EndsWith("_exps.weight", StringComparison.Ordinal))
            {
                return set.Contains(t.Name) ? (GgmlType.Q8_0, Lattice(t.ElementCount, rng))
                    : t.Type == GgmlType.Q8_0 ? null
                    : (GgmlType.Q8_0, Encode(GgmlType.Q8_0, Decode(f, t), (int)t.Ne(0)));
            }
            return t.Type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 ? null
                : (GgmlType.F32, Encode(GgmlType.F32, Decode(f, t), (int)t.Ne(0)));
        }).Write(path);
        return path;
    }

    /// <summary>Q8_0 blocks of scale <see cref="LatticeScale"/>: element 0 of each block ±127, the others in ±30.</summary>
    private static byte[] Lattice(long count, Random rng)
    {
        long blocks = count / 32;
        var data = new byte[blocks * 34];
        for (long blk = 0; blk < blocks; blk++)
        {
            Span<byte> b = data.AsSpan((int)(blk * 34), 34);
            BitConverter.TryWriteBytes(b, (Half)LatticeScale);
            b[2] = (byte)(sbyte)(rng.Next(2) == 0 ? 127 : -127);
            for (int i = 1; i < 32; i++)
            {
                b[2 + i] = (byte)(sbyte)rng.Next(-30, 31);
            }
        }
        return data;
    }

    /// <summary>An adapter for <paramref name="model"/> with a rank-<paramref name="rank"/> pair on each target, written
    /// as <paramref name="name"/>. The pairs are random, sized so that scale · B A has <paramref name="strength"/> times
    /// the RMS of the target's weights (with the effective scale of <paramref name="userScale"/>); on a lattice expert
    /// stack (<see cref="Prepare"/>, the effective scale a power of two) A is an integer in ±8, 0 on the first element
    /// of each block, and B 2^-7 / scale times an integer in ±3, so the term is a multiple of 2^-7 within ±96 · 2^-7.</summary>
    public static string Write(string model, string name, IEnumerable<string> targets, int rank, float alpha,
        float userScale, int seed, float strength = 0.3f, GgmlType type = GgmlType.F32, string? architecture = null,
        Action<GgufBuilder>? extra = null)
    {
        using GgufFile f = GgufFile.Open(model);
        var rng = new Random(seed);
        var b = new GgufBuilder(architecture ?? f.GetStringOrDefault("general.architecture")!, "Synthetic LoRA");
        b.Add("general.type", "adapter");
        b.Add("adapter.type", "lora");
        if (alpha != 0)
        {
            b.Add("adapter.lora.alpha", alpha);
        }
        float scale = alpha != 0 ? userScale * alpha / rank : userScale;
        foreach (string target in targets)
        {
            GgufTensor t = f.GetTensor(target);
            float rms = Rms(Decode(f, t));
            // scale · Σ_j B A has a standard deviation of scale · sqrt(rank) · a² / 3 for entries uniform in ±a.
            float a = MathF.Sqrt(3 * strength * rms / (MathF.Abs(scale) * MathF.Sqrt(rank)));
            long n0 = t.Ne(0), n1 = t.Ne(1), e = t.Ne(2);
            long[] aDims, bDims;
            if (target.EndsWith("token_embd.weight", StringComparison.Ordinal))
            {
                aDims = [rank, n1];
                bDims = [rank, n0];
            }
            else
            {
                aDims = t.Dims.Length == 3 ? [n0, rank, e] : [n0, rank];
                bDims = t.Dims.Length == 3 ? [rank, n1, e] : [rank, n1];
            }
            if (t.Dims.Length == 3 && t.Type == GgmlType.Q8_0 && rank <= 4 && IsLattice(f, t))
            {
                Assert.True(float.IsPow2(MathF.Abs(scale)), $"a lattice needs a power-of-two scale, not {scale}");
                b.Raw(target + ".lora_a", aDims, GgmlType.F32, Integers(aDims, 8, rng, zeroFirst: true, 1f));
                b.Raw(target + ".lora_b", bDims, GgmlType.F32, Integers(bDims, 3, rng, zeroFirst: false, LatticeScale / scale));
                continue;
            }
            b.Raw(target + ".lora_a", aDims, type, Random(type, aDims, a, rng));
            b.Raw(target + ".lora_b", bDims, type, Random(type, bDims, a, rng));
        }
        extra?.Invoke(b);
        string path = Path.Combine(SyntheticModels.Directory, name);
        b.Write(path);
        return path;
    }

    /// <summary><paramref name="model"/> with the pairs of <paramref name="adapter"/> at <paramref name="userScale"/>
    /// merged into the weights they target, written as <paramref name="name"/>.</summary>
    public static string Merge(string model, string adapter, float userScale, string name)
    {
        using GgufFile f = GgufFile.Open(model);
        using GgufFile lora = GgufFile.Open(adapter);
        float alpha = lora.Find("adapter.lora.alpha") is { } v ? Convert.ToSingle(v.Value) : 0f;
        string path = Path.Combine(SyntheticModels.Directory, name);
        GgufBuilder.Copy(f, t =>
        {
            if (lora.FindTensor(t.Name + ".lora_a") is not { } ta)
            {
                return null;
            }
            GgufTensor tb = lora.GetTensor(t.Name + ".lora_b");
            float[] w = Decode(f, t), a = Decode(lora, ta), bm = Decode(lora, tb);
            int rank = (int)tb.Ne(0);
            float scale = alpha != 0 ? userScale * alpha / rank : userScale;
            if (t.Name.EndsWith("token_embd.weight", StringComparison.Ordinal))
            {
                // W[tok][c] += scale · Σ_j A[tok][j] B[c][j].
                int nEmbd = (int)t.Ne(0), vocab = (int)t.Ne(1);
                for (int tok = 0; tok < vocab; tok++)
                {
                    for (int c = 0; c < nEmbd; c++)
                    {
                        double s = 0;
                        for (int j = 0; j < rank; j++)
                        {
                            s += (double)a[(long)tok * rank + j] * bm[(long)c * rank + j];
                        }
                        w[(long)tok * nEmbd + c] += (float)(scale * s);
                    }
                }
            }
            else
            {
                // Expert e: W_e[o][i] += scale · Σ_j B_e[o][j] A_e[j][i].
                int nIn = (int)t.Ne(0), nOut = (int)t.Ne(1), experts = (int)t.Ne(2);
                var tmp = new double[nIn];
                for (int e = 0; e < experts; e++)
                {
                    long a0 = (long)e * rank * nIn, b0 = (long)e * nOut * rank, w0 = (long)e * nOut * nIn;
                    for (int o = 0; o < nOut; o++)
                    {
                        Array.Clear(tmp);
                        for (int j = 0; j < rank; j++)
                        {
                            double bj = bm[b0 + (long)o * rank + j];
                            for (int i = 0; i < nIn; i++)
                            {
                                tmp[i] += bj * a[a0 + (long)j * nIn + i];
                            }
                        }
                        for (int i = 0; i < nIn; i++)
                        {
                            w[w0 + (long)o * nIn + i] += (float)(scale * tmp[i]);
                        }
                    }
                }
            }
            return (t.Type, Encode(t.Type, w, (int)t.Ne(0)));
        }).Write(path);
        return path;
    }

    /// <summary>Every element of <paramref name="t"/> as fp32.</summary>
    public static float[] Decode(GgufFile f, GgufTensor t)
    {
        int row = (int)t.Ne(0);
        long rows = t.ElementCount / row;
        var w = new float[t.ElementCount];
        byte* src = f.TensorData(t);
        fixed (float* dst = w)
        {
            for (long r = 0; r < rows; r++)
            {
                Dequant.Row(t.Type, src + r * t.RowBytes, dst + r * row, row);
            }
        }
        return w;
    }

    private static byte[] Encode(GgmlType type, float[] w, int row)
    {
        switch (type)
        {
            case GgmlType.F32:
            {
                var data = new byte[w.Length * 4];
                Buffer.BlockCopy(w, 0, data, 0, data.Length);
                return data;
            }
            case GgmlType.F16:
            {
                var data = new byte[w.Length * 2];
                for (int i = 0; i < w.Length; i++)
                {
                    BitConverter.TryWriteBytes(data.AsSpan(i * 2), (Half)w[i]);
                }
                return data;
            }
            case GgmlType.Q8_0:
            {
                long rows = w.Length / row, rowBytes = GgmlTypeInfo.RowSize(GgmlType.Q8_0, row);
                var data = new byte[rows * rowBytes];
                fixed (float* x = w)
                fixed (byte* y = data)
                {
                    for (long r = 0; r < rows; r++)
                    {
                        ActivationQuant.QuantizeQ8_0(x + r * row, y + r * rowBytes, row);
                    }
                }
                return data;
            }
            default:
                throw new NotSupportedException($"cannot write {type}");
        }
    }

    /// <summary>Whether the Q8_0 stack <paramref name="t"/> is on the lattice (its first block is).</summary>
    private static bool IsLattice(GgufFile f, GgufTensor t)
    {
        byte* p = f.TensorData(t);
        return (float)*(Half*)p == LatticeScale && Math.Abs((sbyte)p[2]) == 127;
    }

    /// <summary>F32 data of integers in ±<paramref name="max"/> times <paramref name="unit"/>, 0 on the first element of
    /// each 32-wide block of a row with <paramref name="zeroFirst"/>.</summary>
    private static byte[] Integers(long[] dims, int max, Random rng, bool zeroFirst, float unit)
    {
        long n = dims.Aggregate(1L, (x, d) => x * d);
        var w = new float[n];
        for (long i = 0; i < n; i++)
        {
            w[i] = zeroFirst && i % dims[0] % 32 == 0 ? 0 : rng.Next(-max, max + 1) * unit;
        }
        return Encode(GgmlType.F32, w, (int)dims[0]);
    }

    private static byte[] Random(GgmlType type, long[] dims, float a, Random rng)
    {
        long n = dims.Aggregate(1L, (x, d) => x * d);
        var w = new float[n];
        for (long i = 0; i < n; i++)
        {
            w[i] = (float)(rng.NextDouble() * 2 - 1) * a;
        }
        return Encode(type, w, (int)dims[0]);
    }

    private static float Rms(float[] w)
    {
        double s = 0;
        foreach (float v in w)
        {
            s += (double)v * v;
        }
        return (float)Math.Sqrt(s / Math.Max(1, w.Length));
    }
}
