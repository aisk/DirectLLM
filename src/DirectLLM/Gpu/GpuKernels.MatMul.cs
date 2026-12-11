using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

// GpuKernels: dense matrix products: matvec (one to a few rows), GEMM (tiles, split-K) and the choice between them.
public sealed partial class GpuKernels
{
    /// <summary>Weight types with GPU matvec/GEMM kernels.</summary>
    public static bool SupportsMatMul(GgmlType type) =>
        type is GgmlType.F32 or GgmlType.F16 or GgmlType.Q8_0 or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K
            || IsLowBit(type);

    /// <summary>The types matvec_wtype.hlsl covers (row code mv_&lt;type&gt;.hlsl): Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, the IQ2,
    /// IQ3 and IQ4 types and MXFP4.</summary>
    private static bool IsLowBit(GgmlType type) => type is GgmlType.Q4_1 or GgmlType.Q5_0 or GgmlType.Q5_1
        or GgmlType.Q2_K or GgmlType.Q3_K or GgmlType.IQ2_XXS or GgmlType.IQ2_XS or GgmlType.IQ2_S or GgmlType.IQ3_XXS
        or GgmlType.IQ3_S or GgmlType.IQ4_NL or GgmlType.IQ4_XS or GgmlType.MXFP4;

    /// <summary>Row length granularity per type (n_in must be a multiple): the block size.</summary>
    public static int RowGranularity(GgmlType type) => GgmlTypeInfo.BlockSize(type) == GgmlTypeInfo.QK_K ? 256 : 32;

    /// <summary>Tuning hook (GpuBench): overrides the matvec shape (threads per row group, rows per thread, row
    /// groups per thread group) for (type, n_in, n_out); n_in is negated for the expert matvec. Null = the
    /// built-in <see cref="MatVecShape"/>.</summary>
    public Func<GgmlType, int, int, (int Tpr, int Nr, int Rpg)?>? MatVecShapeOverride { get; set; }

    /// <summary>Tuning hook (GpuBench, tests): overrides the GEMM tile for (m, n_out, n_in). Null = the built-in
    /// <see cref="ChooseGemmTile"/>. A split-K factor above 1 needs <see cref="GemmScratch"/>.</summary>
    public Func<int, int, int, GemmTile?>? GemmTileOverride { get; set; }

    /// <summary>Scratch for split-K GEMM partial results (S x M x n_out floats); null disables split-K. The
    /// backend lends its attention partial buffer: GEMMs and attention never overlap on the queue.</summary>
    public GpuBufferRange? GemmScratch { get; set; }

    /// <summary>Compute units of the adapter, for the GEMM tile choice (CUs on AMD, SMs on NVIDIA, Xe cores on
    /// Intel). Neither D3D12 nor DXGI reports it (only vendor libraries do): the builder sets it from
    /// <see cref="AdapterDefaults"/>, or from the debug key gpu-compute-units.</summary>
    public int ComputeUnits { get; set; } = AdapterDefaults.Fallback.ComputeUnits;

    /// <summary>Most split-K parts of one GEMM (the split kernel's dispatch limit).</summary>
    public const int MaxGemmSplits = 64;

    private static readonly string[] MatVecFiles =
        ["matvec_f32.hlsl", "matvec_f16.hlsl", "matvec_q8_0.hlsl", "matvec_q4_k.hlsl", "matvec_q6_k.hlsl", "matvec_q5_k.hlsl",
            "matvec_wtype.hlsl"];

    /// <summary>The matvec file of the types without their own: its WTYPE define picks the row code.</summary>
    private const int GenericMatVecFile = 6;

    /// <summary>Matvec file (index into <see cref="MatVecFiles"/>), work unit in elements and the WTYPE id of the
    /// GEMM / expert kernels.</summary>
    private static (int File, int Unit, int WType) MatVecInfo(GgmlType type) => type switch
    {
        GgmlType.F32 => (0, 32, 0),
        GgmlType.F16 => (1, 32, 1),
        GgmlType.Q8_0 => (2, 32, 8),
        GgmlType.Q4_K => (3, 64, 12),
        GgmlType.Q6_K => (4, 64, 14),
        GgmlType.Q5_K => (5, 64, 13),
        GgmlType.Q4_0 => (-1, 32, 2), // expert kernels only
        _ when IsLowBit(type) => (GenericMatVecFile, RowGranularity(type) == 256 ? 64 : 32, (int)type),
        _ => throw new NotSupportedException($"no GPU matmul for {type}"),
    };

    /// <summary>Bytes of a weight matrix in GGUF layout (without padding).</summary>
    public static ulong WeightBytes(GgmlType type, int nIn, int nOut) =>
        (ulong)GgmlTypeInfo.RowSize(type, nIn) * (ulong)nOut;

    private static void CheckWeight(GgmlType type, GpuBufferRange w, int nIn, int nOut, string what)
    {
        if (!SupportsMatMul(type))
        {
            throw new NotSupportedException($"{what}: no GPU kernel for {type}");
        }
        if (nIn <= 0 || nOut <= 0 || nIn % RowGranularity(type) != 0)
        {
            throw new ArgumentException($"{what}: {type} {nIn}x{nOut}: n_in must be a positive multiple of {RowGranularity(type)}");
        }
        ulong bytes = WeightBytes(type, nIn, nOut);
        if (bytes >= uint.MaxValue)
        {
            throw new ArgumentException($"{what}: {bytes} bytes; a tensor must stay below 4 GiB");
        }
        if (w.Length < bytes + WeightTailPadding)
        {
            w.Require(bytes + WeightTailPadding, what + " weights (incl. tail padding)");
        }
    }

    /// <summary>Threads per row group, rows per thread and row groups per thread group of the matvec kernels for
    /// rows of <paramref name="units"/> work units (GpuBench, Qwen3-8B shapes on the RX 6800): 64 threads per row
    /// group and 4 rows per thread; Q6_K rows of 64 units are faster with 32 threads (2 units each); F16 prefers
    /// 128 threads and one row per thread (its rows are 4x the bytes of Q4_K). Short rows use fewer threads per row
    /// and several row groups.</summary>
    private static (int Tpr, int Nr, int Rpg) MatVecShape(GgmlType type, int units) => type switch
    {
        GgmlType.F16 when units >= 128 => (128, 1, 1),
        GgmlType.Q6_K when units is >= 32 and < 128 => (32, 4, 2),
        _ when units >= 64 => (64, 4, 1),
        _ when units >= 32 => (32, 4, 2),
        _ => (16, 4, 4),
    };

    /// <summary>Most activation rows <see cref="MatMul"/> runs as matvecs (<see cref="MatVec"/> with
    /// <c>m</c> &gt; 1) instead of a GEMM: the rows of a speculative verify step (the sampled token and up to 3
    /// drafts), which then get the bits of one-token decode steps.</summary>
    public const int MatVecMaxRows = 4;

    /// <summary>Y[r, o] (+)= sum_i W[o, i] X[r, i] for <paramref name="m"/> rows (one token by default). Each row runs
    /// the one-row arithmetic (several rows interleave their thread groups, so they share the weight reads in the
    /// caches): a row of a few-token batch is bit-identical to a decode step's.</summary>
    public void MatVec(GgmlType type, GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, GpuBufferRange y,
        bool accumulate = false, int m = 1)
    {
        CheckWeight(type, w, nIn, nOut, "matvec");
        if (m < 1 || m > 65535)
        {
            throw new ArgumentOutOfRangeException(nameof(m));
        }
        x.Require((ulong)m * (ulong)nIn * 4, "matvec x");
        y.Require((ulong)m * (ulong)nOut * 4, "matvec y");
        (int file, int unit, int wtype) = MatVecInfo(type);
        (int tpr, int nr, int rpg) = MatVecShape(type, nIn / unit);
        if (MatVecShapeOverride?.Invoke(type, nIn, nOut) is (int t, int n, int g))
        {
            (tpr, nr, rpg) = (t, n, g);
        }
        ComputeKernel kernel = Kernel(KernelId.MatVec, file | (file == GenericMatVecFile ? wtype << 8 : 0), tpr, nr, rpg,
            (accumulate ? 1 : 0) | (m > 1 ? 2 : 0));
        int rowsPerGroup = rpg * nr;
        uint total = (uint)((nOut + rowsPerGroup - 1) / rowsPerGroup) * (uint)m;
        uint gx = Math.Min(total, 65535u);
        uint gy = (total + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region("matvec", type);
        _gpu.Dispatch(kernel, gx, gy, 1, [(uint)nIn, (uint)nOut, gx, (uint)m], [w, x], [y]);
    }

    /// <summary>Y[m, o] (+)= sum_i X[m, i] W[o, i] for <paramref name="m"/> tokens.</summary>
    public void Gemm(GgmlType type, GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, int m, GpuBufferRange y,
        bool accumulate = false)
    {
        CheckWeight(type, w, nIn, nOut, "gemm");
        if (m <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(m));
        }
        x.Require((ulong)m * (ulong)nIn * 4, "gemm X");
        y.Require((ulong)m * (ulong)nOut * 4, "gemm Y");
        (_, _, int wtype) = MatVecInfo(type);
        GemmTile tile = GemmTileOverride?.Invoke(m, nOut, nIn) ??
                        ChooseGemmTile(m, nOut, nIn, RowGranularity(type), ComputeUnits,
                            GemmScratch?.Length ?? 0);
        (int bm, int bn, int splits) = tile;
        if (bm is not (16 or 32 or 64 or 128) || bn is not (64 or 128) || splits < 1 || splits > MaxGemmSplits)
        {
            throw new ArgumentException($"gemm: tile {tile}");
        }
        uint gx = (uint)((nOut + bn - 1) / bn);
        uint gy = (uint)((m + bm - 1) / bm);
        if (splits == 1)
        {
            ComputeKernel kernel = Kernel(KernelId.Gemm, wtype, bm, bn, accumulate ? 1 : 0);
            using GpuDevice.TimingScope region = Region("gemm", type);
            _gpu.Dispatch(kernel, gx, gy, 1, [(uint)m, (uint)nOut, (uint)nIn, (uint)nIn], [w, x], [y]);
            return;
        }
        int ks = SplitLength(nIn, splits, RowGranularity(type));
        splits = (nIn + ks - 1) / ks;
        ulong count = (ulong)m * (ulong)nOut;
        ulong partBytes = (ulong)splits * count * 4;
        if (GemmScratch is not GpuBufferRange scratch || partBytes >= uint.MaxValue)
        {
            throw new ArgumentException($"gemm: split-K {splits} needs {partBytes} bytes of GemmScratch");
        }
        GpuBufferRange parts = scratch.Require(partBytes, "gemm split-K partials").Slice(0, partBytes);
        using (GpuDevice.TimingScope region = Region("gemm", type))
        {
            _gpu.Dispatch(Kernel(KernelId.Gemm, wtype, bm, bn, 0, 1), gx, gy, (uint)splits,
                [(uint)m, (uint)nOut, (uint)nIn, (uint)ks], [w, x], [parts]);
        }
        uint total = (uint)(((count + 3) / 4 + 255) / 256);
        uint rx = Math.Min(total, 65535u);
        using (GpuDevice.TimingScope region = Region("gemm_reduce"))
        {
            _gpu.Dispatch(Kernel(KernelId.GemmReduce, accumulate ? 1 : 0), rx, (total + rx - 1) / rx, 1,
                [(uint)count, (uint)splits, rx], [parts], [y]);
        }
    }

    /// <summary>Elements of n_in per split-K part: n_in / splits rounded up to the row granularity.</summary>
    private static int SplitLength(int nIn, int splits, int granularity)
    {
        int blocks = nIn / granularity;
        return (blocks + splits - 1) / splits * granularity;
    }

    /// <summary>Built-in GEMM tile for (m, n_out, n_in) on <paramref name="computeUnits"/> CUs, with split-K
    /// limited to <paramref name="scratchBytes"/> of partial results. Measured on Qwen3 0.6B / 8B / 30B-A3B
    /// shapes (GpuBench gemmtune, RX 6800): the 128x128 tile does the most work per K step, so it is used
    /// whenever it still gives half a group per CU; smaller tiles below that. Each group walks K serially
    /// (load, barrier, 32 FMA steps, barrier), so a GPU with few groups per CU waits on memory: split-K up to
    /// <paramref name="groupsPerCu"/> groups per CU, at least <paramref name="minSplit"/> elements of K per
    /// part.</summary>
    public static GemmTile ChooseGemmTile(int m, int nOut, int nIn, int granularity, int computeUnits,
        ulong scratchBytes, int groupsPerCu = 16, int minSplit = 256)
    {
        int cus = Math.Max(1, computeUnits);
        int bm = Math.Clamp((int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)m), 16, 128);
        long Groups(int tm, int tn) => (long)((nOut + tn - 1) / tn) * ((m + tm - 1) / tm);
        if (bm == 128 && Groups(128, 128) * 2 < cus)
        {
            bm = 64;
        }
        int bn = Groups(bm, 128) * 4 < cus ? 64 : 128;
        long groups = Groups(bm, bn);
        int maxSplit = Math.Min(MaxGemmSplits, nIn / Math.Max(granularity, minSplit));
        long target = (long)groupsPerCu * cus;
        int splits = (int)Math.Clamp((target + groups - 1) / groups, 1, Math.Max(1, maxSplit));
        if (splits > 1)
        {
            // The kernel runs ceil(n_in / part) parts; keep the partials within the scratch.
            splits = (nIn + SplitLength(nIn, splits, granularity) - 1) / SplitLength(nIn, splits, granularity);
            ulong perSplit = (ulong)m * (ulong)nOut * 4;
            while (splits > 1 && (ulong)splits * perSplit > scratchBytes)
            {
                splits = (nIn + SplitLength(nIn, splits - 1, granularity) - 1) / SplitLength(nIn, splits - 1, granularity);
            }
        }
        return new GemmTile(bm, bn, splits);
    }

    /// <summary>Matvecs for up to <see cref="MatVecMaxRows"/> tokens, GEMM otherwise.</summary>
    public void MatMul(GgmlType type, GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, int m,
        GpuBufferRange y, bool accumulate = false)
    {
        if (m <= MatVecMaxRows)
        {
            MatVec(type, w, nIn, nOut, x, y, accumulate, m);
        }
        else
        {
            Gemm(type, w, nIn, nOut, x, m, y, accumulate);
        }
    }
}
