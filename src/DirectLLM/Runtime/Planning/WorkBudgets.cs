namespace DirectLLM.Runtime;

/// <summary>How much GPU work one submission may hold, from the measured rates instead of constants fitted on the RX
/// 6800, so a GPU 10-20x slower (an integrated one, a low-end card) keeps its submissions short: Windows resets a GPU
/// whose submission runs for 2 s (TDR), and the desktop stutters long before that. Every budget is the RX 6800's
/// value on hardware at least as fast and only shrinks on slower hardware; the debug keys still override.</summary>
internal static class WorkBudgets
{
    /// <summary>The fp32 GEMM rate (<see cref="CostModel.GpuGemmFlops"/>) at or above which the attention budget is
    /// the RX 6800's: below what the RX 6800's calibration measures, so its budget never changes.</summary>
    public const double ReferenceGemmFlops = 4e12;

    /// <summary>The smallest attention budget (query-key pairs): 256 queries over 256 keys.</summary>
    public const long MinAttentionPairs = 1L << 16;

    /// <summary><see cref="Gpu.GpuKernels.AttentionWorkBudget"/> for a device of cost model <paramref name="m"/>:
    /// the default (about 20 ms on the RX 6800) scaled by the measured GEMM rate against
    /// <see cref="ReferenceGemmFlops"/>, never above the default. Attention's own rate is not calibrated yet; the
    /// GEMM rate stands in for it (both are the fp32 FMA rate of the same tiles). Not on a software adapter.</summary>
    public static long AttentionPairs(CostModel m, bool software = false)
    {
        long full = Gpu.GpuKernels.DefaultAttentionWorkBudget;
        if (software || !m.Calibrated || !(m.GpuGemmFlops > 0))
        {
            return full;
        }
        double scale = Math.Min(1, m.GpuGemmFlops / ReferenceGemmFlops);
        return Math.Max(MinAttentionPairs, (long)(full * scale));
    }

    /// <summary>Most seconds one layer of a prefill batch (one submission from 16 tokens on) may take.</summary>
    public const double LayerSubmissionSeconds = 0.25;

    /// <summary>The largest prefill batch whose heaviest layer's matmuls (<paramref name="flopsPerToken"/>) take at
    /// most <see cref="LayerSubmissionSeconds"/> at the measured GEMM rate of the load's path (without the planner's
    /// fitted speed-up, so on the safe side); int.MaxValue when the rate was not measured.</summary>
    public static int MaxPrefillBatch(double flopsPerToken, CostModel m)
    {
        if (!m.Calibrated || !(m.GpuGemmFlops > 0) || !(flopsPerToken > 0))
        {
            return int.MaxValue;
        }
        double tokens = LayerSubmissionSeconds * m.GpuMatmulFlops / flopsPerToken;
        return tokens >= int.MaxValue ? int.MaxValue : (int)tokens;
    }

    /// <summary>Most seconds of decode work one submission of several layers may hold.</summary>
    public const double DecodeSubmissionSeconds = 5e-3;

    /// <summary>The VRAM bandwidth (<see cref="CostModel.VramBandwidth"/>) at or above which the layers per decode
    /// submission are the table's: below what the RX 6800's calibration measures (350-450 GB/s).</summary>
    public const double ReferenceVramBandwidth = 300e9;

    /// <summary>Layers per decode submission: <paramref name="table"/> (the adapter's value, 4 on the RX 6800); on a
    /// GPU slower than <see cref="ReferenceVramBandwidth"/>, lowered so that one submission's weight reads
    /// (<paramref name="bytesPerLayer"/> at the measured VRAM bandwidth) stay within
    /// <see cref="DecodeSubmissionSeconds"/>; at least 1. Not on a software adapter.</summary>
    public static int LayersPerSubmit(int table, double bytesPerLayer, CostModel m, bool software = false)
    {
        if (software || !m.Calibrated || !(m.VramBandwidth > 0) || m.VramBandwidth >= ReferenceVramBandwidth ||
            !(bytesPerLayer > 0))
        {
            return table;
        }
        double perLayer = bytesPerLayer / m.VramBandwidth;
        int fit = (int)Math.Clamp(DecodeSubmissionSeconds / perLayer, 1, table);
        return Math.Min(table, fit);
    }
}
