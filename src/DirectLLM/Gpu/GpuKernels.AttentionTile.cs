namespace DirectLLM.Gpu;

// GpuKernels: tiled attention (attn_tile.hlsl): one group per (KV head, key chunk, query tile), so the query rows of
// TQ tokens x G heads share each K/V tile staged in groupshared memory; causal over the cache or over a key list per
// tile with a mask per token.
internal sealed partial class GpuKernels
{
    /// <summary>When <see cref="Attention"/> runs attn_tile.hlsl: off here, a load sets the debug key attn-tile (auto
    /// by default).</summary>
    public TiledAttentionMode TiledAttention { get; set; } = TiledAttentionMode.Off;

    /// <summary>How the tile shapes derive from the default (the attn-tile-shape selector's choice); null: dot2 where
    /// the device runs it (<see cref="AttnTileConfig.SupportsDot2"/>), else fp32.</summary>
    public AttnTileVariant? TiledAttentionVariant { get; set; }

    /// <summary>The tile shape to use instead of <see cref="AttnTileConfig.Default"/> (benchmarks and tests of
    /// candidate shapes); null: the default for the head dim and group.</summary>
    public AttnTileConfig? TiledAttentionConfig { get; set; }

    /// <summary>Smallest batch <see cref="TiledAttentionMode.Auto"/> runs tiled where the grouped kernel covers the
    /// shape: below it, or below <see cref="TiledMinKeys"/> keys, the two are within about 10% of each other and the
    /// grouped kernel is ahead at head dim 256 (RX 6800, GpuBench attntile).</summary>
    public const int TiledMinRows = 64;

    /// <summary>Smallest key count (pos0 + n) <see cref="TiledAttentionMode.Auto"/> runs tiled where the grouped kernel
    /// covers the shape.</summary>
    public const int TiledMinKeys = 2048;

    /// <summary>Smallest batch <see cref="TiledAttentionMode.Auto"/> runs tiled where only the per-head kernel covers
    /// the shape (Qwen3-0.6B's GQA groups of 2, head dim 64): 3.5x it already at 16 rows and 512 keys.</summary>
    public const int TiledMinRowsPerHeadShapes = 16;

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

    /// <summary>Whether <see cref="Attention"/> runs <paramref name="n"/> tokens through attn_tile.hlsl.</summary>
    public bool UsesTiledAttention(int n, int pos0, int nHead, int nKv, int hd) => TiledAttention switch
    {
        TiledAttentionMode.On => AttnTileConfig.Covers(nHead, nKv, hd),
        TiledAttentionMode.Auto => AttnTileConfig.Covers(nHead, nKv, hd) && (UsesGroupedAttention(nHead, nKv, hd)
            ? n >= TiledMinRows && pos0 + n >= TiledMinKeys
            : n >= TiledMinRowsPerHeadShapes),
        _ => false,
    };

    /// <summary>The tile shape for the attention shape (<see cref="TiledAttentionConfig"/> or the default).</summary>
    public AttnTileConfig TileConfig(int nHead, int nKv, int hd) =>
        TiledAttentionConfig ?? AttnTileConfig.For(hd, nHead / nKv, TiledAttentionVariant ??
            (AttnTileConfig.SupportsDot2(_gpu.Caps) ? AttnTileVariant.Dot2 : AttnTileVariant.Fp32));

    /// <summary>The WAVE define of attn_tile.hlsl: the device's wave reduction size (32 or 64) as a pin, or 0. The
    /// kernel has no wave intrinsics, so any pin is correct; it only fixes the occupancy and broadcast pattern.</summary>
    private int TiledAttentionWave => WaveReduction == WaveReduction.Tree ? 0 : (int)WaveReduction;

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
    private ComputeKernel TileKernelBuild(int hd, int g, bool sparse, int wave, AttnTileConfig config)
    {
        Dictionary<string, string> defines = Defines([("HD", hd), ("G", g), ("SPARSE", sparse ? 1 : 0), .. config.Defines()]);
        if (wave != 0)
        {
            try
            {
                return _gpu.GetKernel("attn_tile.hlsl",
                    new Dictionary<string, string>(defines) { ["WAVE"] = wave.ToString(System.Globalization.CultureInfo.InvariantCulture) },
                    profile: WaveReductions.Profile);
            }
            catch (Exception e) when (e is not DeviceRemovedException && !_gpu.IsLost)
            {
                Log?.Invoke($"warning: {_gpu.AdapterName} cannot run attn_tile.hlsl with [WaveSize({wave})] " +
                            $"({e.Message.Split('\n')[0].Trim()}); using it unpinned");
            }
        }
        return _gpu.GetKernel("attn_tile.hlsl", defines, profile: config.Profile);
    }

    private ComputeKernel TileKernel(int hd, int g, bool sparse, AttnTileConfig config)
    {
        if (config.Dot2 && !AttnTileConfig.SupportsDot2(_gpu.Caps))
        {
            throw new NotSupportedException($"attn_tile: {_gpu.AdapterName} has no shader model 6.4 with native 16-bit ops for dot2");
        }
        if (config.Invalid(hd, g, sparse) is { } reason)
        {
            throw new ArgumentException($"attn_tile: {config} for head dim {hd}, group {g}: {reason}");
        }
        return Kernel(KernelId.AttnTile, hd, g, sparse ? 1 : 0, TiledAttentionWave, config.Pack());
    }

    /// <summary>One causal pass of <see cref="Attention"/> through attn_tile.hlsl.</summary>
    private void TiledAttentionPass(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache,
        GpuBufferRange output, GpuBufferRange partials, int maxSlots, int n, int pos0, int nHead, int nKv, int hd)
    {
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        int lenMax = pos0 + n, g = nHead / nKv;
        AttnTileConfig config = TileConfig(nHead, nKv, hd);
        ComputeKernel kernel = TileKernel(hd, g, sparse: false, config);
        (int chunkLen, int chunks) = TiledAttentionChunks(lenMax, n, nHead, nKv, config.TQ, maxSlots);
        q.Require((ulong)n * qDim * 4, "attention Q");
        kCache.Require((ulong)lenMax * kvDim * 2, "K cache");
        vCache.Require((ulong)lenMax * kvDim * 2, "V cache");
        output.Require((ulong)n * qDim * 4, "attention out");
        GpuBufferRange part = partials.Require(AttentionPartialBytes(n * nHead * chunks, hd), "attention partials")
            .Slice(0, AttentionPartialBytes(n * nHead * chunks, hd));
        float scale = 1.0f / MathF.Sqrt(hd);
        int tiles = (n + config.TQ - 1) / config.TQ;
        using GpuDevice.TimingScope region = Region("attention.tile");
        _gpu.Dispatch(kernel, (uint)nKv, (uint)chunks, (uint)tiles,
            [(uint)nHead, (uint)kvDim, (uint)qDim, (uint)chunkLen, (uint)chunks,
                BitConverter.SingleToUInt32Bits(scale), (uint)n, (uint)pos0, 0u],
            [q, kCache, vCache], [part]);
        _gpu.Dispatch(Kernel(KernelId.AttnCombine, hd), (uint)nHead, (uint)n, 1,
            [(uint)nHead, (uint)chunks, (uint)qDim], [part], [output]);
    }

    /// <summary>Tokens per query tile of the tiled kernel for the attention shape: the unit of
    /// <see cref="TiledSparseAttention"/>'s key lists.</summary>
    public int TiledTileTokens(int nHead, int nKv, int hd) => TileConfig(nHead, nKv, hd).TQ;

    /// <summary>GQA attention of <paramref name="n"/> rotated queries over a key list per query tile of
    /// <see cref="TiledTileTokens"/> tokens: <paramref name="list"/> = cache slots [tiles][listStride],
    /// <paramref name="lcnt"/> = entries per tile [tiles], <paramref name="mask"/> = [n][listStride / 32] words whose
    /// bit i of word w admits list entry 32 w + i for that token (each token must admit at least one). Split into
    /// chunks of the lists and merged like <see cref="Attention"/>; long batches run as several slices of whole
    /// tiles within <see cref="AttentionWorkBudget"/>.</summary>
    public void TiledSparseAttention(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache,
        GpuBufferRange list, GpuBufferRange lcnt, GpuBufferRange mask, int listStride, GpuBufferRange output,
        GpuBufferRange partials, int maxSlots, int n, int nHead, int nKv, int hd, int capacity)
    {
        if (!AttnTileConfig.Covers(nHead, nKv, hd) || n <= 0 || n > 65535 || listStride <= 0 || listStride % 32 != 0)
        {
            throw new ArgumentException(
                $"tiled sparse attention: head_dim {hd}, heads {nHead}/{nKv}, n {n}, list stride {listStride} (a multiple of 32)");
        }
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        int g = nHead / nKv;
        AttnTileConfig config = TileConfig(nHead, nKv, hd);
        ComputeKernel kernel = TileKernel(hd, g, sparse: true, config);
        int tq = config.TQ, tiles = (n + tq - 1) / tq, words = listStride / 32;
        q.Require((ulong)n * qDim * 4, "attention Q");
        kCache.Require((ulong)capacity * kvDim * 2, "K cache");
        vCache.Require((ulong)capacity * kvDim * 2, "V cache");
        list.Require((ulong)tiles * (ulong)listStride * 4, "attention LIST");
        lcnt.Require((ulong)tiles * 4, "attention LCNT");
        mask.Require((ulong)n * (ulong)words * 4, "attention MASK");
        output.Require((ulong)n * qDim * 4, "attention out");
        float scale = 1.0f / MathF.Sqrt(hd);
        long perSliceTokens = Math.Clamp(AttentionWorkBudget / Math.Max(1L, (long)listStride * nHead), 1, n);
        int perSlice = (int)Math.Max(tq, perSliceTokens / tq * tq);
        int passes = 0;
        for (int t0 = 0; t0 < n; t0 += perSlice)
        {
            int count = Math.Min(perSlice, n - t0);
            if (passes > 0)
            {
                if (Submitter is { } submit)
                {
                    submit("attention slice");
                }
                else
                {
                    _gpu.Submit("attention slice");
                }
            }
            if ((long)count * nHead > maxSlots)
            {
                throw new ArgumentException($"attention: {count} tokens x {nHead} heads exceed {maxSlots} partial slots");
            }
            (int chunkLen, int chunks) = TiledAttentionChunks(listStride, count, nHead, nKv, tq, maxSlots);
            GpuBufferRange part = partials.Require(AttentionPartialBytes(count * nHead * chunks, hd), "attention partials")
                .Slice(0, AttentionPartialBytes(count * nHead * chunks, hd));
            int tile0 = t0 / tq, sliceTiles = (count + tq - 1) / tq;
            ulong qOff = (ulong)t0 * qDim * 4;
            GpuBufferRange[] inputs =
            [
                q.Slice(qOff, (ulong)count * qDim * 4), kCache, vCache,
                list.Slice((ulong)tile0 * (ulong)listStride * 4, (ulong)sliceTiles * (ulong)listStride * 4),
                lcnt.Slice((ulong)tile0 * 4, (ulong)sliceTiles * 4),
                mask.Slice((ulong)t0 * (ulong)words * 4, (ulong)count * (ulong)words * 4),
            ];
            using (GpuDevice.TimingScope region = Region("attention.tile-sparse"))
            {
                _gpu.Dispatch(kernel, (uint)nKv, (uint)chunks, (uint)sliceTiles,
                    [(uint)nHead, (uint)kvDim, (uint)qDim, (uint)chunkLen, (uint)chunks,
                        BitConverter.SingleToUInt32Bits(scale), (uint)count, 0u, (uint)listStride],
                    inputs, [part]);
                _gpu.Dispatch(Kernel(KernelId.AttnCombine, hd), (uint)nHead, (uint)count, 1,
                    [(uint)nHead, (uint)chunks, (uint)qDim], [part], [output.Slice(qOff, (ulong)count * qDim * 4)]);
            }
            passes++;
        }
        LastAttentionPasses = passes;
    }
}
