namespace DirectLLM.Gpu;

// GpuKernels: LoRA terms (lora.hlsl): a matmul's, and the routed experts' per (token, expert) pair.
internal sealed partial class GpuKernels
{
    /// <summary>Outputs per thread group of lora.hlsl (its CHUNK).</summary>
    private const int LoraChunk = 2048;

    /// <summary>Y[r][yOff + o] (+)= scale · Σ_j B[o][j] (Σ_i A[j][i] X[r][i]) for the <paramref name="rows"/> rows of X
    /// (row stride <paramref name="ldx"/> floats) and Y (row stride <paramref name="ldy"/>): one adapter pair of a
    /// matrix (A [rank][n_in], B [n_out][rank], fp32), added after the matmul wrote or added its rows.</summary>
    public void Lora(GpuLoraPair pair, GpuBufferRange x, int ldx, int rows, GpuBufferRange y, int ldy, int yOff,
        bool accumulate = true)
    {
        CheckLora(pair, rows, ldx, ldy, yOff);
        x.Require(((ulong)(rows - 1) * (ulong)ldx + (ulong)pair.NIn) * 4, "lora X");
        y.Require(((ulong)(rows - 1) * (ulong)ldy + (ulong)yOff + (ulong)pair.NOut) * 4, "lora Y");
        using GpuDevice.TimingScope region = Region("lora");
        _gpu.Dispatch(Kernel(KernelId.Lora, 0, (int)WaveReduction), (uint)((pair.NOut + LoraChunk - 1) / LoraChunk), (uint)rows, 1,
            [(uint)pair.NIn, (uint)pair.NOut, (uint)pair.Rank, (uint)ldx, (uint)ldy, (uint)yOff,
                BitConverter.SingleToUInt32Bits(pair.Scale), 1u, 0u, accumulate ? 1u : 0u],
            [x, pair.A, pair.B, pair.A, pair.A], [y]);
        KeepQuantized(y);
    }

    /// <summary>The routed experts' term of one adapter pair of an expert stack: for each pair p &lt;
    /// <paramref name="pairs"/>, expert e = ids[p], Y[p][yOff + o] (+)= scale · B_e (A_e X[p / xDiv]). With a
    /// <paramref name="table"/>, pairs whose slot is <see cref="ExpertPages.Skip"/> (computed on the CPU) are left
    /// alone.</summary>
    public void LoraExperts(GpuLoraPair pair, GpuBufferRange x, int xDiv, GpuBufferRange ids, GpuBufferRange? table,
        int pairs, GpuBufferRange y, int ldy, int yOff, bool accumulate = true)
    {
        CheckLora(pair, pairs, pair.NIn, ldy, yOff);
        if (xDiv <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(xDiv));
        }
        x.Require((ulong)((pairs + xDiv - 1) / xDiv) * (ulong)pair.NIn * 4, "lora experts X");
        y.Require(((ulong)(pairs - 1) * (ulong)ldy + (ulong)yOff + (ulong)pair.NOut) * 4, "lora experts Y");
        ids.Require((ulong)pairs * 4, "lora expert ids");
        table?.Require((ulong)pairs * 4, "lora expert slots");
        using GpuDevice.TimingScope region = Region("lora_experts");
        _gpu.Dispatch(Kernel(KernelId.Lora, 1, (int)WaveReduction), (uint)((pair.NOut + LoraChunk - 1) / LoraChunk), (uint)pairs, 1,
            [(uint)pair.NIn, (uint)pair.NOut, (uint)pair.Rank, (uint)pair.NIn, (uint)ldy, (uint)yOff,
                BitConverter.SingleToUInt32Bits(pair.Scale), (uint)xDiv, table is null ? 0u : 1u, accumulate ? 1u : 0u],
            [x, pair.A, pair.B, ids, table ?? ids], [y]);
        KeepQuantized(y);
    }

    private static void CheckLora(GpuLoraPair pair, int rows, int ldx, int ldy, int yOff)
    {
        if (pair.Rank is <= 0 or > Adapters.LoraAdapter.MaxGpuRank)
        {
            throw new ArgumentException($"lora: rank {pair.Rank} (1 to {Adapters.LoraAdapter.MaxGpuRank})");
        }
        if (rows <= 0 || rows > 65535 || ldx < pair.NIn || yOff < 0 || ldy < yOff + pair.NOut)
        {
            throw new ArgumentException(
                $"lora: {rows} rows, n_in {pair.NIn} (stride {ldx}), n_out {pair.NOut} at {yOff} (stride {ldy})");
        }
    }
}
