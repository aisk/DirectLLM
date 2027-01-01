namespace DirectLLM.Gpu;

/// <summary>When <see cref="GpuKernels.Attention"/> runs the tiled kernel (attn_tile.hlsl). Debug key attn-tile.</summary>
internal enum TiledAttentionMode
{
    /// <summary>Never: the grouped or per-head kernels.</summary>
    Off,

    /// <summary>Shapes it covers (<see cref="AttnTileConfig.Covers"/>): batches of at least
    /// <see cref="PrefillAttention.TiledMinRows"/> tokens over <see cref="PrefillAttention.TiledMinKeys"/> keys where
    /// the grouped kernel covers the shape, of <see cref="PrefillAttention.TiledMinRowsPerHeadShapes"/> elsewhere,
    /// and decode over that many keys for groups of <see cref="PrefillAttention.TiledWideGroup"/>
    /// (<see cref="PrefillAttention.OwnKernelFor"/>).</summary>
    Auto,

    /// <summary>Every batch whose shape it covers, decode included (for tests and A/B).</summary>
    On,

    /// <summary>Never, nor the grouped kernel: attn.hlsl for every shape and batch, for a GPU where reading the K/V rows
    /// once per query head beats sharing them.</summary>
    PerHead,
}

/// <summary>How a load derives attn_tile.hlsl's tile shapes from <see cref="AttnTileConfig.Default"/> (the
/// attn-tile-shape kernel selector): the default shape with fp32 or dot2 scores, with half the tokens per tile (more
/// groups in flight, for GPUs with many compute units or few registers) or with twice the keys per tile.</summary>
internal enum AttnTileShape
{
    Fp32,
    Fp32HalfTq,
    Dot2,
    Dot2HalfTq,
    Dot2DoubleTk,
}

/// <summary>The tile shape of attn_tile.hlsl, its defines: <see cref="TQ"/> tokens per query tile (TQ x G query rows
/// per group), <see cref="TK"/> keys per staged K/V tile, <see cref="SK"/> threads per query row,
/// <see cref="DS"/> slices of the head dim in the scores (K/V are staged as fp16), and <see cref="Dot2"/>: scores
/// through packed fp16 dot products (<c>dot2add</c>, shader model 6.4 and native 16-bit ops) on the query split
/// into two fp16 halves, instead of converting every K value to fp32. <see cref="Default"/> gives the shape per head dim and GQA group; others are candidates for a measured
/// choice.</summary>
internal readonly record struct AttnTileConfig(int TQ, int TK, int SK, int DS, bool Dot2 = false)
{
    /// <summary>Head dims the kernel is built for.</summary>
    public static bool HeadDimCovered(int hd) => hd is 64 or 128 or 256;

    /// <summary>Whether the kernel covers the attention shape: head dim 64, 128 or 256 and 1 to 16 query heads per KV
    /// head (every supported family; 16 is Muse Glimmer).</summary>
    public static bool Covers(int nHead, int nKv, int hd) =>
        nKv > 0 && nHead % nKv == 0 && nHead / nKv is >= 1 and <= 16 && HeadDimCovered(hd);

    /// <summary>The tile config of <paramref name="shape"/> for the head dim and GQA group: the default config changed
    /// as the shape says, or the default itself where that change gives no valid config.</summary>
    public static AttnTileConfig For(int hd, int g, AttnTileShape shape)
    {
        bool dot2 = shape is AttnTileShape.Dot2 or AttnTileShape.Dot2HalfTq or AttnTileShape.Dot2DoubleTk;
        AttnTileConfig d = Default(hd, g, dot2: true) with { Dot2 = dot2 };
        AttnTileConfig c = shape switch
        {
            AttnTileShape.Fp32HalfTq or AttnTileShape.Dot2HalfTq => d with { TQ = Math.Max(1, d.TQ / 2) },
            AttnTileShape.Dot2DoubleTk => d with { TK = d.TK * 2 },
            _ => d,
        };
        return c.Invalid(hd, g) is null ? c : d;
    }

    /// <summary>Whether <paramref name="shape"/> needs <see cref="SupportsDot2"/>.</summary>
    public static bool NeedsDot2(AttnTileShape shape) =>
        shape is AttnTileShape.Dot2 or AttnTileShape.Dot2HalfTq or AttnTileShape.Dot2DoubleTk;

    /// <summary>The shape used until a measurement picks another: about 32 query rows per group (64 at head dim 64, 16
    /// for groups of 16 at head dim 128)
    /// and 8 threads per row (4 at head dim 64), 256 threads; 32 keys per tile (16 at head dim 256); the query dims
    /// in registers, 128 per thread at head dim 128, 64 otherwise (head dim 256 splits them in 4 slices); with
    /// <paramref name="dot2"/> (the device runs it) the dot2 scores at head dims 128 and 256.</summary>
    public static AttnTileConfig Default(int hd, int g, bool dot2 = false)
    {
        // RX 6800, 512 rows at 8K keys (GpuBench attntile): head dim 128 6.4 TFLOP/s, 6.85 with dot2 (Qwen3-8B 2.0x
        // the grouped kernel); head dim 256 best with 4 slices of 64 query dims (5.1, 5.6 with dot2); head dim 64
        // 8.5, no gain from dot2. 32 heads over 2 of 128: one token per tile beats two by 6-12% at 64 to 256 rows.
        AttnTileConfig c = hd switch
        {
            64 => new AttnTileConfig(Math.Max(1, 64 / g), 32, 4, 1),
            256 => new AttnTileConfig(Math.Max(1, 32 / g), 16, 8, 4, dot2),
            _ => new AttnTileConfig(g == 16 ? 1 : Math.Max(1, 32 / g), 32, 8, 1, dot2),
        };
        // Groups whose row count is not a power of two (G 5, 6, 7) load the K/V tile in more steps: halve the tile
        // until the registers fit.
        while (c.TK > 8 && c.Invalid(hd, g) is not null)
        {
            c = c with { TK = c.TK / 2 };
        }
        return c;
    }

    /// <summary>The default and its neighbours that compile for the shape (twice or half the dim slices, half
    /// or twice the keys per tile, the tokens per tile and the threads per row), and with <paramref name="dot2"/>
    /// each of them again with <see cref="Dot2"/>: the candidates a measured choice times.</summary>
    public static IReadOnlyList<AttnTileConfig> Candidates(int hd, int g, bool dot2 = false)
    {
        AttnTileConfig d = Default(hd, g);
        AttnTileConfig[] all =
        [
            d, d with { DS = d.DS * 2 }, d with { DS = d.DS / 2 }, d with { TK = d.TK / 2 }, d with { TK = d.TK * 2 },
            d with { TQ = d.TQ / 2 }, d with { TQ = d.TQ * 2 }, d with { SK = d.SK / 2 }, d with { SK = d.SK * 2 },
        ];
        AttnTileConfig[] valid = [.. all.Distinct().Where(c => c.Invalid(hd, g) is null)];
        return dot2 ? [.. valid, .. valid.Select(c => c with { Dot2 = true })] : valid;
    }

    /// <summary>Query rows per group.</summary>
    public int Rows(int g) => TQ * g;

    /// <summary>Threads per group.</summary>
    public int Threads(int g) => TQ * g * SK;

    /// <summary>Groupshared bytes of a group: the K/V tile, p, the row maxima and the score slices, and with
    /// <paramref name="scales"/> (q8 rows) a scale per key.</summary>
    public int GroupsharedBytes(int hd, int g, bool scales = false) => (scales ? 4 * TK : 0) +
        TK * hd * 2 + 4 * TK * Rows(g) + 4 * SK * Rows(g) + (DS > 1 ? 4 * DS * TK * Rows(g) : 0);

    /// <summary>Why the shape cannot be compiled for head dim <paramref name="hd"/> and group <paramref name="g"/>
    /// (the kernel's #error checks plus the 32 KiB groupshared limit, over q8 rows with <paramref name="scales"/>), or
    /// null.</summary>
    public string? Invalid(int hd, int g, bool scales = false)
    {
        if (TQ < 1 || TK < 1 || SK < 1 || DS < 1 || g < 1 || hd % 8 != 0)
        {
            return "every size must be positive and the head dim a multiple of 8";
        }
        if (Threads(g) > MaxThreads)
        {
            // 512-thread groups at head dim 256 gave NaN on the RX 6800 (a group's waves share a register file).
            return $"{Threads(g)} threads (at most {MaxThreads})";
        }
        if (SK % DS != 0 || TK % (SK / DS) != 0 || TK % SK != 0)
        {
            return "SK must be a multiple of DS, and TK a multiple of SK";
        }
        if (hd / DS % 8 != 0 || hd / SK % 8 != 0 || hd % DS != 0 || hd % SK != 0)
        {
            return "the head dim must split into DS and SK slices of a multiple of 8";
        }
        if (hd / DS > 128 || Registers(hd, g) > MaxRegisters)
        {
            // Shapes past the register file spill; the RX 6800's compiles of such shapes gave wrong results.
            return $"about {Registers(hd, g)} registers a thread (at most {MaxRegisters}, and 128 query dims)";
        }
        if (GroupsharedBytes(hd, g, scales) > 32768)
        {
            return $"{GroupsharedBytes(hd, g, scales)} bytes of groupshared memory (at most 32768)";
        }
        return null;
    }

    /// <summary>Registers a thread holds across a tile, estimated: the query dims, the output and its tile sum, the
    /// scores, the prefetched K and V and about 24 for addresses and the softmax.</summary>
    public int Registers(int hd, int g)
    {
        int loads = (TK * hd / 8 + Threads(g) - 1) / Threads(g);
        return hd / DS + 2 * (hd / SK) + TK / (SK / DS) + 8 * loads + 24;
    }

    /// <summary>The register estimate a shape may reach (<see cref="Registers"/>); every shape over it the kernel
    /// tests ran was wrong on the RX 6800, every one under it right.</summary>
    public const int MaxRegisters = 240;

    /// <summary>Threads a group may have.</summary>
    public const int MaxThreads = 256;

    /// <summary>One int for a kernel cache key.</summary>
    public int Pack() => TQ | TK << 8 | SK << 16 | DS << 24 | (Dot2 ? 1 << 30 : 0);

    public static AttnTileConfig Unpack(int v) =>
        new(v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0x3F, (v & (1 << 30)) != 0);

    /// <summary>The defines besides HD, G and WAVE.</summary>
    public IEnumerable<(string Key, object Value)> Defines() => Dot2
        ? [("TQ", TQ), ("TK", TK), ("SK", SK), ("DS", DS), ("DOT2", 1), (ShaderCompiler.Native16Define, 1)]
        : [("TQ", TQ), ("TK", TK), ("SK", SK), ("DS", DS)];

    /// <summary>The profile the shape compiles under without a wave pin.</summary>
    public string Profile => Dot2 ? "cs_6_4" : "cs_6_0";

    /// <summary>Whether <paramref name="caps"/> runs <see cref="Dot2"/> shapes.</summary>
    public static bool SupportsDot2(DeviceCaps caps) =>
        caps.ShaderModel >= Vortice.Direct3D12.ShaderModel.Model6_4 && caps.Native16BitShaderOps;

    public override string ToString() => $"TQ{TQ} TK{TK} SK{SK} DS{DS}{(Dot2 ? " dot2" : "")}";
}
