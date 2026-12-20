namespace DirectLLM.Gpu;

/// <summary>When <see cref="GpuKernels.Attention"/> runs the tiled kernel (attn_tile.hlsl). Debug key attn-tile.</summary>
internal enum TiledAttentionMode
{
    /// <summary>Never: the grouped or per-head kernels.</summary>
    Off,

    /// <summary>Batches of at least <see cref="GpuKernels.TiledMinRows"/> tokens whose shape it covers
    /// (<see cref="AttnTileConfig.Covers"/>).</summary>
    Auto,

    /// <summary>Every batch whose shape it covers, decode included (for tests and A/B).</summary>
    On,
}

/// <summary>The tile shape of attn_tile.hlsl, its defines: <see cref="TQ"/> tokens per query tile (TQ x G query rows
/// per group), <see cref="TK"/> keys per staged K/V tile, <see cref="SK"/> threads per query row,
/// <see cref="DS"/> slices of the head dim in the scores, and K/V staged as fp16 (<see cref="F16Kv"/>) instead of
/// fp32. <see cref="Default"/> gives the shape per head dim and GQA group; others are candidates for a measured
/// choice.</summary>
internal readonly record struct AttnTileConfig(int TQ, int TK, int SK, int DS, bool F16Kv)
{
    /// <summary>Head dims the kernel is built for.</summary>
    public static bool HeadDimCovered(int hd) => hd is 64 or 128 or 256;

    /// <summary>Whether the kernel covers the attention shape: head dim 64, 128 or 256 and 1 to 16 query heads per KV
    /// head (Qwen3 from 0.6B, Qwen3.5, Qwen4, Llama 3, Qwen2.5).</summary>
    public static bool Covers(int nHead, int nKv, int hd) =>
        nKv > 0 && nHead % nKv == 0 && nHead / nKv is >= 1 and <= 16 && HeadDimCovered(hd);

    /// <summary>The shape used until a measurement picks another: about 32 query rows per group (64 at head dim 64)
    /// and 8 threads per row (4 at head dim 64), 256 threads; 32 keys per tile (16 at head dim 256, so the fp32 tile
    /// stays at 16 KiB); the query dims in registers, 128 per thread (head dim 256 splits them in 2 slices).</summary>
    public static AttnTileConfig Default(int hd, int g) => hd switch
    {
        64 => new AttnTileConfig(Math.Max(1, 64 / g), 32, 4, 1, false),
        256 => new AttnTileConfig(Math.Max(1, 32 / g), 16, 8, 2, false),
        _ => new AttnTileConfig(Math.Max(1, 32 / g), 32, 8, 1, false),
    };

    /// <summary>The default and its neighbours that compile for the shape (fp16 staging, twice the dim slices, half
    /// or twice the keys per tile, the tokens per tile and the threads per row): the candidates a measured choice
    /// times.</summary>
    public static IReadOnlyList<AttnTileConfig> Candidates(int hd, int g)
    {
        AttnTileConfig d = Default(hd, g);
        AttnTileConfig[] all =
        [
            d, d with { F16Kv = true }, d with { DS = d.DS * 2 }, d with { TK = d.TK / 2 }, d with { TK = d.TK * 2 },
            d with { TQ = d.TQ / 2 }, d with { TQ = d.TQ * 2 }, d with { SK = d.SK / 2 }, d with { SK = d.SK * 2 },
        ];
        return [.. all.Distinct().Where(c => c.Invalid(hd, g, sparse: false) is null)];
    }

    /// <summary>Query rows per group.</summary>
    public int Rows(int g) => TQ * g;

    /// <summary>Threads per group.</summary>
    public int Threads(int g) => TQ * g * SK;

    /// <summary>Groupshared bytes of a group: the K/V tile, p, the row maxima and the score slices.</summary>
    public int GroupsharedBytes(int hd, int g) =>
        TK * hd * (F16Kv ? 2 : 4) + 4 * TK * Rows(g) + 4 * SK * Rows(g) + (DS > 1 ? 4 * DS * TK * Rows(g) : 0);

    /// <summary>Why the shape cannot be compiled for head dim <paramref name="hd"/> and group <paramref name="g"/>
    /// (the kernel's #error checks plus the 32 KiB groupshared limit), or null.</summary>
    public string? Invalid(int hd, int g, bool sparse)
    {
        if (TQ < 1 || TK < 1 || SK < 1 || DS < 1 || g < 1 || hd % 8 != 0)
        {
            return "every size must be positive and the head dim a multiple of 8";
        }
        if (Threads(g) > 1024)
        {
            return $"{Threads(g)} threads (at most 1024)";
        }
        if (SK % DS != 0 || TK % (SK / DS) != 0 || TK % SK != 0)
        {
            return "SK must be a multiple of DS, and TK a multiple of SK";
        }
        if (hd / DS % 4 != 0 || hd / SK % 4 != 0 || hd % DS != 0 || hd % SK != 0)
        {
            return "the head dim must split into DS and SK slices of a multiple of 4";
        }
        if (sparse && (TK > 32 || 32 % TK != 0))
        {
            return "a sparse tile needs TK to divide 32";
        }
        if (GroupsharedBytes(hd, g) > 32768)
        {
            return $"{GroupsharedBytes(hd, g)} bytes of groupshared memory (at most 32768)";
        }
        return null;
    }

    /// <summary>One int for a kernel cache key.</summary>
    public int Pack() => TQ | TK << 8 | SK << 16 | DS << 24 | (F16Kv ? 1 << 30 : 0);

    public static AttnTileConfig Unpack(int v) =>
        new(v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0x3F, (v & (1 << 30)) != 0);

    /// <summary>The defines besides HD, G, SPARSE and WAVE.</summary>
    public IEnumerable<(string Key, object Value)> Defines() =>
        [("TQ", TQ), ("TK", TK), ("SK", SK), ("DS", DS), ("F16KV", F16Kv ? 1 : 0)];

    public override string ToString() => $"TQ{TQ} TK{TK} SK{SK} DS{DS}{(F16Kv ? " f16" : "")}";
}
