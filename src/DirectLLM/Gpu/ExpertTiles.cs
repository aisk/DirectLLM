using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

/// <summary>How a prefill batch's routed pairs are cut into the tiles of the grouped expert GEMM (the
/// <c>expert-tiles</c> kernel selector). Every path computes the same sums in the same order: the results are equal
/// bit for bit.</summary>
internal enum ExpertTilePath
{
    /// <summary>One tile height per batch, from the average pairs per expert, 64 output columns and two blocks per
    /// groupshared stage: the fewest dispatches, but an expert's last tile computes its empty rows.</summary>
    Uniform,

    /// <summary>Full tiles of 64 rows and each expert's rest in the smallest tile of 16, 32, 48 or 64 rows that takes
    /// it, one dispatch per height; 128 columns from 48 rows on and four blocks per stage, up to 32 KB of groupshared
    /// memory.</summary>
    Mixed,

    /// <summary><see cref="Mixed"/> heights with <see cref="Uniform"/>'s columns and stages: half the accumulators per
    /// thread and at most a third of the groupshared memory, for GPUs those limit.</summary>
    MixedSmall,
}

/// <summary>A run of equally shaped tiles in the tile table: rows and columns per tile, blocks of 32 per groupshared
/// stage (int8 GEMMs), and the run's first tile and tile count.</summary>
internal readonly record struct ExpertTileRun(int Bm, int Bn, int Nb, int Tile0, int Tiles);

/// <summary>An expert's pairs in a pass: its slot and the range of its pair ids in the order list.</summary>
internal readonly record struct ExpertPairs(int Slot, int Start, int Count);

/// <summary>The tiles of <see cref="ExpertTilePath"/>: their shapes and how they are cut.</summary>
internal static class ExpertTiles
{
    /// <summary>Tile heights, ascending.</summary>
    public static ReadOnlySpan<int> Heights => [16, 32, 48, 64];

    /// <summary>Most runs <see cref="Cut"/> makes: one per height.</summary>
    public const int MaxRuns = 4;

    /// <summary>Uints of a tile in the table: slot, first pair, rows.</summary>
    public const int TileUints = 3;

    /// <summary>The tallest tile.</summary>
    public const int MaxRows = 64;

    /// <summary>Tile rows of the uniform path for an average number of pairs per expert.</summary>
    public static int UniformRows(double pairsPerExpert) => pairsPerExpert <= 16 ? 16 : pairsPerExpert <= 32 ? 32 : 64;

    /// <summary>Index into <see cref="Heights"/> of the smallest tile that takes <paramref name="rows"/> (1 to 64).</summary>
    public static int HeightIndex(int rows) => (rows - 1) / 16;

    /// <summary>Cuts the pairs of <paramref name="experts"/> into tiles, appended to <paramref name="table"/> behind its
    /// first <paramref name="tiles"/> tiles (updated), and returns the number of <paramref name="runs"/>: one of
    /// <paramref name="uniformRows"/> rows on the uniform path, else one per height some tile has (full tiles are the
    /// tallest, an expert's rest takes the smallest that holds it). The runs' columns and stages are left 0: they
    /// depend on the weight type (<see cref="Shape"/>).</summary>
    public static int Cut(ExpertTilePath path, int uniformRows, ReadOnlySpan<ExpertPairs> experts, Span<uint> table,
        ref int tiles, Span<ExpertTileRun> runs)
    {
        bool mixed = path != ExpertTilePath.Uniform;
        int step = mixed ? MaxRows : uniformRows, count = 0;
        foreach (int bm in mixed ? Heights : [uniformRows])
        {
            int tile0 = tiles;
            foreach (ExpertPairs e in experts)
            {
                for (int s = 0; s < e.Count; s += step)
                {
                    int rows = Math.Min(step, e.Count - s);
                    if (mixed && Heights[HeightIndex(rows)] != bm)
                    {
                        continue;
                    }
                    Span<uint> tile = table.Slice(tiles++ * TileUints, TileUints);
                    (tile[0], tile[1], tile[2]) = ((uint)e.Slot, (uint)(e.Start + s), (uint)rows);
                }
            }
            if (tiles > tile0)
            {
                runs[count++] = new ExpertTileRun(bm, 0, 0, tile0, tiles - tile0);
            }
        }
        return count;
    }

    /// <summary>Columns and blocks per stage of a tile of <paramref name="bm"/> rows (GpuBench expertgemm, RX 6800, 1024
    /// x 2048 and 2048 x 512): short tiles are bound by unpacking the weights, which four blocks per barrier pair
    /// speed up by 8-25%; from 48 rows on, 128 columns save another 3-9%. Q6_K's two scales per block make four
    /// blocks of 128 columns slower than two.</summary>
    public static (int Bn, int Nb) Shape(ExpertTilePath path, GgmlType type, int bm) => path switch
    {
        ExpertTilePath.Mixed when bm <= 32 => (64, 4),
        ExpertTilePath.Mixed => (128, type == GgmlType.Q6_K ? 2 : 4),
        _ => (64, 2),
    };
}
