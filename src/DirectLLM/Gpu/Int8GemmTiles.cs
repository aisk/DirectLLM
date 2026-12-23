using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

/// <summary>How the dense int8 GEMMs choose split-K parts and blocks per stage (the <c>int8-gemm-tiles</c> kernel
/// selector). The output tile is the same in all.</summary>
internal enum Int8GemmTilePath
{
    /// <summary>Split-K up to 16 groups per compute unit, two blocks of 32 per groupshared stage.</summary>
    Split16,

    /// <summary><see cref="Split16"/> with four blocks per stage (half the barriers, twice the groupshared memory, up to
    /// 31 KB) where a 64 x 128 tile walks at least <see cref="Int8GemmTiles.LongPart"/> elements of K. The same
    /// bits as <see cref="Split16"/>.</summary>
    Split16LongStages,

    /// <summary>Split-K up to 8 groups per compute unit: fewer partial sums to write and reduce. Sums the parts in
    /// another order, so the logits differ (docs/decisions.md has the accuracy).</summary>
    Split8,
}

/// <summary>The tiles of <see cref="Int8GemmTilePath"/>.</summary>
internal static class Int8GemmTiles
{
    /// <summary>Shortest part of K that <see cref="Int8GemmTilePath.Split16LongStages"/> gives four blocks per stage: on the
    /// RX 6800 parts of 1024 gain 2-3% (1-2% of a dense model's prefill), parts of 256-416 lose up to 9% (GpuBench gemmtune).</summary>
    public const int LongPart = 1024;

    /// <summary><see cref="GpuKernels.ChooseGemmTile"/> for an int8 GEMM of <paramref name="type"/> on
    /// <paramref name="path"/>.</summary>
    public static GemmTile Choose(Int8GemmTilePath path, GgmlType type, int m, int nOut, int nIn, int computeUnits,
        ulong scratchBytes)
    {
        GemmTile tile = GpuKernels.ChooseGemmTile(m, nOut, nIn, GpuKernels.RowGranularity(type), computeUnits, scratchBytes,
            groupsPerCu: path == Int8GemmTilePath.Split8 ? 8 : 16, maxBm: 64);
        return path == Int8GemmTilePath.Split16LongStages && tile is { Bm: 64, Bn: 128 } && nIn / tile.SplitK >= LongPart
            ? tile with { Nb = 4 }
            : tile;
    }
}
