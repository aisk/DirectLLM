namespace DirectLLM.Gpu;

// GpuKernels: tiled attention (attn_tile.hlsl): one group per (KV head, key chunk, query tile), so the query rows of
// TQ tokens x G heads share each K/V tile staged in groupshared memory; causal over the cache.
internal sealed partial class GpuKernels
{
    /// <summary>When <see cref="Attention"/> runs attn_tile.hlsl (<see cref="KernelPaths.TiledAttention"/>: off
    /// outside a load, the debug key attn-tile in one, auto by default).</summary>
    public TiledAttentionMode TiledAttention => Paths.TiledAttention;

    /// <summary>Query-key pairs (over heads) per submission of the tiled kernel: 4x <see cref="AttentionWorkBudget"/>,
    /// since it runs 2x the grouped kernel and over 8x the per-head one (2^27 pairs, 128 rows at 32K keys of
    /// Qwen3-8B, take 10.5 ms on an RX 6800). With the grouped kernel's budget a 32K-key batch of Qwen3-8B ran in
    /// slices of 32 rows, where a tile is mostly idle.</summary>
    private long TiledWorkBudget => AttentionWorkBudget > long.MaxValue / 4 ? long.MaxValue : 4 * AttentionWorkBudget;

    /// <summary>Thread groups a tiled pass aims for (KV heads x query tiles x chunks); fewer query tiles get more
    /// chunks.</summary>
    public const int TiledTargetGroups = 2048;

    /// <summary>Fewest keys per chunk of a tiled pass: shorter chunks spend more on partial results than they gain in
    /// parallelism.</summary>
    public const int TiledMinChunk = 256;

    /// <summary>Whether the own path of <see cref="Attention"/> runs <paramref name="n"/> tokens through
    /// attn_tile.hlsl (<see cref="PrefillAttention.OwnKernelFor"/>).</summary>
    public bool UsesTiledAttention(int n, int pos0, int nHead, int nKv, int hd) =>
        PrefillAttention.OwnKernelFor(nHead, nKv, hd, n, pos0 + n, TiledAttention) == PrefillAttentionKernel.Tiled;

    /// <summary>The tile config for the attention shape (<see cref="KernelPaths.AttnTileOverride"/>, else the one
    /// <see cref="KernelPaths.AttnTileShape"/> gives).</summary>
    public AttnTileConfig TileConfig(int nHead, int nKv, int hd) =>
        Paths.AttnTileOverride ?? AttnTileConfig.For(hd, nHead / nKv, Paths.AttnTileShape);

    /// <summary>The WAVE define of attn_tile.hlsl: <see cref="KernelPaths.AttentionWave"/>, else the device's wave
    /// reduction size (32 or 64) as a pin, or 0. The kernel has no wave intrinsics, so any pin is correct; it only
    /// fixes the occupancy and broadcast pattern.</summary>
    private int TiledAttentionWave => Paths.AttentionWave ?? (int)WaveReduction;

    /// <summary>Chunking of the key range [0, <paramref name="lenMax"/>) for a tiled pass of <paramref name="n"/>
    /// tokens: chunks are multiples of 32 keys (whole tiles and mask words), at least <see cref="TiledMinChunk"/>
    /// long, enough of them for <see cref="TiledTargetGroups"/> groups, and bounded so n x heads x chunks partial
    /// results fit <paramref name="maxSlots"/>.</summary>
    public static (int ChunkLen, int Chunks) TiledAttentionChunks(int lenMax, int n, int nHead, int nKv, int tq,
        int maxSlots)
    {
        const int align = 32;
        long perChunk = (long)nKv * ((n + tq - 1) / tq);
        long wanted = Math.Max(1, (TiledTargetGroups + perChunk - 1) / perChunk);
        int byLength = Math.Max(1, lenMax / TiledMinChunk);
        int byBudget = Math.Max(1, maxSlots / Math.Max(1, n * nHead));
        int chunks = (int)Math.Clamp(wanted, 1, Math.Min(Math.Min(byLength, byBudget), 65535));
        int chunkLen = (lenMax + chunks - 1) / chunks;
        chunkLen = Math.Max(align, (chunkLen + align - 1) / align * align);
        chunks = (lenMax + chunkLen - 1) / chunkLen;
        return (chunkLen, chunks);
    }

    /// <summary>attn_tile.hlsl for the shape, pinned to <paramref name="wave"/> lanes (cs_6_6) when not 0; a pin the
    /// driver rejects falls back to the unpinned kernel (it has no wave intrinsics, so the result is the same).</summary>
    private ComputeKernel TileKernelBuild(int hd, int g, int wave, AttnTileConfig config, AttentionKeys keys,
        int formats)
    {
        Dictionary<string, string> defines =
            WithRows(WithKeys(Defines([("HD", hd), ("G", g), .. config.Defines()]), keys), formats);
        return PinnedKernel("attn_tile.hlsl", defines, wave, config.Profile);
    }

    private ComputeKernel TileKernel(int hd, int g, AttnTileConfig config, AttentionKeys keys)
    {
        if (config.Dot2 && !AttnTileConfig.SupportsDot2(_gpu.Caps))
        {
            throw new NotSupportedException($"attn_tile: {_gpu.AdapterName} has no shader model 6.4 with native 16-bit ops for dot2");
        }
        if (config.Invalid(hd, g, Paths.QuantizedKv) is { } reason)
        {
            throw new ArgumentException($"attn_tile: {config} for head dim {hd}, group {g}: {reason}");
        }
        return Kernel(KernelId.AttnTile, hd, g, TiledAttentionWave, config.Pack(), (int)keys | RowFormats << 2);
    }

    /// <summary>Builds the kernels of batches that a sliding window cuts, for the shape. Only the batches past the
    /// window run them, so without this the first of those would compile them (about a second) in the middle of a
    /// prompt; every other kernel compiles with the first batch.</summary>
    public void PrepareWindowedAttention(int nHead, int nKv, int hd)
    {
        if (TiledAttention is TiledAttentionMode.Auto or TiledAttentionMode.On && AttnTileConfig.Covers(nHead, nKv, hd))
        {
            TileKernel(hd, nHead / nKv, TileConfig(nHead, nKv, hd), AttentionKeys.Window);
        }
        if (UsesGroupedAttention(nHead, nKv, hd))
        {
            GroupedKernel(hd, nHead / nKv, AttentionKeys.Window);
        }
        else
        {
            PerHeadKernel(hd, AttentionKeys.Window);
        }
    }

    /// <summary>One pass of <see cref="Attention"/> through attn_tile.hlsl. <paramref name="window"/>: the
    /// constant of the <see cref="AttentionKeys.Window"/> variant.</summary>
    private void TiledAttentionPass(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache,
        GpuBufferRange output, GpuBufferRange partials, int maxSlots, int n, int pos0, int nHead, int nKv, int hd,
        AttentionKeys keys, int window)
    {
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        int lenMax = pos0 + n, g = nHead / nKv;
        AttnTileConfig config = TileConfig(nHead, nKv, hd);
        ComputeKernel kernel = TileKernel(hd, g, config, keys);
        (int chunkLen, int chunks) = TiledAttentionChunks(lenMax, n, nHead, nKv, config.TQ, maxSlots);
        q.Require((ulong)n * qDim * 4, "attention Q");
        (ulong kRow, ulong vRow) = KvRowBytes(nKv, hd);
        kCache.Require((ulong)lenMax * kRow, "K cache");
        vCache.Require((ulong)lenMax * vRow, "V cache");
        output.Require((ulong)n * qDim * 4, "attention out");
        GpuBufferRange part = partials.Require(AttentionPartialBytes(n * nHead * chunks, hd), "attention partials")
            .Slice(0, AttentionPartialBytes(n * nHead * chunks, hd));
        float scale = 1.0f / MathF.Sqrt(hd);
        int tiles = (n + config.TQ - 1) / config.TQ;
        using GpuDevice.TimingScope region = Region("attention.tile");
        ReadOnlySpan<uint> constants = [(uint)nHead, (uint)kvDim, (uint)qDim, (uint)chunkLen, (uint)chunks,
            BitConverter.SingleToUInt32Bits(scale), (uint)n, (uint)pos0, (uint)window];
        _gpu.Dispatch(kernel, (uint)nKv, (uint)chunks, (uint)tiles, constants[..(window > 0 ? 9 : 8)],
            [q, kCache, vCache], [part]);
        _gpu.Dispatch(Kernel(KernelId.AttnCombine, hd), (uint)nHead, (uint)n, 1,
            [(uint)nHead, (uint)chunks, (uint)qDim], [part], [output]);
    }
}
