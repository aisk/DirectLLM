using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

// GpuKernels: dense matrix products: matvec (one to a few rows), GEMM (tiles, split-K) and the choice between them.
internal sealed partial class GpuKernels
{
    /// <summary>Weight types with GPU matvec/GEMM kernels.</summary>
    public static bool SupportsMatMul(GgmlType type) =>
        type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 or GgmlType.Q8_0 or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K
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

    /// <summary>Compute units of the adapter, for the GEMM tile choice (<see cref="KernelPaths.ComputeUnits"/>).</summary>
    public int ComputeUnits => Paths.ComputeUnits;

    /// <summary>Most split-K parts of one GEMM (the split kernel's dispatch limit).</summary>
    public const int MaxGemmSplits = 64;

    /// <summary>Whether any class runs its prefill GEMMs as int8 GEMMs (gemm_q8.hlsl, gemm_q8_expert.hlsl): the
    /// <see cref="SupportsInt8Gemm"/> types of <see cref="KernelPaths.Int8Classes"/>, with the activations quantized as
    /// llama.cpp's CPU path does for the weight type (<see cref="ActivationBlock"/>; quant_q8_1.hlsl, into
    /// <see cref="QuantScratch"/>) and packed int8 dot products. Without a <see cref="QuantScratch"/>, or for a GEMM
    /// whose activations do not fit it, the fp32 dequant GEMMs run.</summary>
    public bool Int8Gemm => Paths.Int8Classes != Int8GemmClass.None;

    /// <summary>The int8 GEMM class of <paramref name="type"/>, or <see cref="Int8GemmClass.None"/> when the int8
    /// GEMMs do not cover it: the K-quants with a min (Q4_K, Q5_K: activations per 256), Q6_K (per 256, no min), the
    /// blocks of 32 (Q8_0, Q4_0, IQ4_NL: activations per 32).</summary>
    public static Int8GemmClass ClassOf(GgmlType type) => type switch
    {
        GgmlType.Q4_K or GgmlType.Q5_K => Int8GemmClass.KQuant,
        GgmlType.Q6_K => Int8GemmClass.Q6K,
        GgmlType.Q8_0 or GgmlType.Q4_0 or GgmlType.IQ4_NL => Int8GemmClass.Block32,
        _ => Int8GemmClass.None,
    };

    /// <summary>Scratch for the int8 GEMMs' quantized activations (<see cref="QuantizedActivationBytes"/>); null runs
    /// the fp32 GEMMs. Its own buffer: a split-K GEMM writes its partials to <see cref="GemmScratch"/> while it reads
    /// these.</summary>
    public GpuBufferRange? QuantScratch
    {
        get => _quantScratch;
        set
        {
            _quantScratch = value;
            _xqSource = null;
        }
    }

    private GpuBufferRange? _quantScratch;

    /// <summary>Shader profile of the int8 kernels (dot4add_i8packed).</summary>
    private const string Int8Profile = "cs_6_4";

    /// <summary>Weight types the int8 GEMMs cover: blocks of 32 (or 256 in sub-blocks of 32) with one scale per 32
    /// or 16 elements and at most a min per 32.</summary>
    public static bool SupportsInt8Gemm(GgmlType type) =>
        type is GgmlType.Q4_0 or GgmlType.Q8_0 or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K or GgmlType.IQ4_NL;

    // The X the quantized activations in QuantScratch come from, and the device's command count after the
    // last GEMM that read them: the next GEMM over the same X reuses them while nothing has been recorded since (the
    // q/k/v and gate/up projections of one input run back to back).
    private GpuBuffer? _xqSource;
    private ulong _xqOffset, _xqStamp;
    private int _xqRows, _xqIn, _xqBlock;

    /// <summary>Values per activation scale for the int8 GEMM of <paramref name="type"/>, as ggml's vec_dot_type: 256
    /// (Q8_K) for the K-quants, 32 (Q8_0) for the others. Matching it keeps the rounding llama.cpp's reference
    /// logits saw: per-32 scales on Granite 4.2 3B Q4_K_M moved the mean KL against llama.cpp from about 9e-3 (fp32) to
    /// 1.4e-2, these to 6e-3.</summary>
    internal static int ActivationBlock(GgmlType type) =>
        type is GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K ? 256 : 32;

    /// <summary>Bytes of the quantized copy of X [rows][nIn]: the int8 values, then a (scale, scaled sum) float pair
    /// per 32, rounded up to 256.</summary>
    public static ulong QuantizedActivationBytes(int rows, int nIn)
    {
        ulong q = (ulong)rows * (ulong)nIn;
        return (q + q / 4 + 255) & ~255UL;
    }

    /// <summary>The quantized copy of X [rows][nIn] (int8 values, then the block scales from byte
    /// <paramref name="dsOff"/>) in <see cref="QuantScratch"/>. Reused when the previous int8 GEMM read the same X
    /// and nothing has been recorded (or dropped) since; false when the int8 GEMMs are off or the copy does not
    /// fit.</summary>
    private bool QuantizeActivations(GpuBufferRange x, int rows, int nIn, GgmlType type, out GpuBufferRange xq,
        out uint dsOff)
    {
        xq = default;
        dsOff = 0;
        int block = ActivationBlock(type);
        if ((Paths.Int8Classes & ClassOf(type)) == 0 || _quantScratch is not GpuBufferRange scratch ||
            nIn % block != 0)
        {
            return false;
        }
        ulong bytes = QuantizedActivationBytes(rows, nIn);
        if (bytes > scratch.Length)
        {
            return false;
        }
        xq = scratch.Slice(0, bytes);
        dsOff = (uint)((ulong)rows * (ulong)nIn);
        if (ReferenceEquals(_xqSource, x.Buffer) && _xqOffset == x.Offset && _xqRows == rows && _xqIn == nIn &&
            _xqBlock == block && _xqStamp == _gpu.CommandCount)
        {
            return true;
        }
        RecordQuantize(x, rows, nIn, block, xq, dsOff);
        // Device buffers change only through recorded commands; host-visible ones the CPU may write at any time.
        _xqSource = x.Buffer.Kind == GpuBufferKind.Device ? x.Buffer : null;
        _xqOffset = x.Offset;
        _xqRows = rows;
        _xqIn = nIn;
        _xqBlock = block;
        return true;
    }

    private void RecordQuantize(GpuBufferRange x, int rows, int nIn, int block, GpuBufferRange xq, uint dsOff)
    {
        uint blocks = (uint)((ulong)rows * (ulong)nIn / 32);
        uint groups = (blocks + 63) / 64;
        uint gx = Math.Min(groups, 65535u);
        using GpuDevice.TimingScope region = Region("quant_q8");
        _gpu.Dispatch(Kernel(KernelId.QuantQ8, block), gx, (groups + gx - 1) / gx, 1, [blocks, dsOff, gx], [x], [xq]);
    }

    /// <summary>After an int8 GEMM that wrote <paramref name="y"/>: keeps the quantized X for the next GEMM unless
    /// Y overlaps the X it came from.</summary>
    private void KeepQuantized(GpuBufferRange y)
    {
        if (_xqSource is null)
        {
            return;
        }
        ulong xEnd = _xqOffset + (ulong)_xqRows * (ulong)_xqIn * 4;
        if (ReferenceEquals(y.Buffer, _xqSource) && y.Offset < xEnd && _xqOffset < y.Offset + y.Length)
        {
            _xqSource = null;
            return;
        }
        _xqStamp = _gpu.CommandCount;
    }

    private static readonly string[] MatVecFiles =
        ["matvec_f32.hlsl", "matvec_f16.hlsl", "matvec_q8_0.hlsl", "matvec_q4_k.hlsl", "matvec_q6_k.hlsl", "matvec_q5_k.hlsl",
            "matvec_wtype.hlsl", "matvec_bf16.hlsl", "matvec_q4_0p.hlsl", "matvec_q4_k_sliced.hlsl"];

    /// <summary>The matvec file of Q4_K and the one <see cref="MatVecShapeKind.Sliced"/> runs in its place.</summary>
    private const int Q4KMatVecFile = 3, Q4KSlicedMatVecFile = 9;

    /// <summary>The matvec file of planar Q4_0 weights (<see cref="MatVecQ4Planar"/>).</summary>
    private const int Q4PlanarMatVecFile = 8;

    /// <summary>The matvec file of the types without their own: its WTYPE define picks the row code.</summary>
    private const int GenericMatVecFile = 6;

    /// <summary>Matvec file (index into <see cref="MatVecFiles"/>), work unit in elements and the WTYPE id of the
    /// GEMM / expert kernels.</summary>
    private static (int File, int Unit, int WType) MatVecInfo(GgmlType type) => type switch
    {
        GgmlType.F32 => (0, 32, 0),
        GgmlType.F16 => (1, 32, 1),
        GgmlType.BF16 => (7, 32, 30),
        GgmlType.Q8_0 => (2, 32, 8),
        GgmlType.Q4_K => (Q4KMatVecFile, 64, 12),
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
    /// group and 4 rows per thread; Q6_K rows of 64 units are faster with 32 threads (2 units each); F16 (and BF16) prefers
    /// 128 threads and one row per thread (its rows are 4x the bytes of Q4_K). Short rows use fewer threads per row
    /// and several row groups.</summary>
    private static (int Tpr, int Nr, int Rpg) MatVecShape(GgmlType type, int units) => type switch
    {
        GgmlType.F16 or GgmlType.BF16 when units >= 128 => (128, 1, 1),
        GgmlType.Q6_K when units is >= 32 and < 128 => (32, 4, 2),
        _ when units >= 64 => (64, 4, 1),
        _ when units >= 32 => (32, 4, 2),
        _ => (16, 4, 4),
    };

    /// <summary>The dense matvec shape of <paramref name="kind"/> (<see cref="KernelPaths.MatVecShape"/>): the built-in
    /// one, changed for the quantized types only (F32, F16 and BF16 rows are 4-8 times the bytes and keep theirs). The
    /// expert matvec keeps the built-in shapes.</summary>
    internal static (int Tpr, int Nr, int Rpg) MatVecShape(MatVecShapeKind kind, GgmlType type, int units)
    {
        (int tpr, int nr, int rpg) = MatVecShape(type, units);
        return type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 ? (tpr, nr, rpg) : kind switch
        {
            MatVecShapeKind.Rows2 => (tpr, 2, rpg),
            MatVecShapeKind.Lanes32 when tpr > 32 => (32, nr, 2),
            MatVecShapeKind.Lanes16Rows2 => (16, 2, 4),
            MatVecShapeKind.Sliced when type == GgmlType.Q4_K => (16, 4, 4),
            _ => (tpr, nr, rpg),
        };
    }

    /// <summary>The defines of a matvec kernel besides its wave pin; <paramref name="fileKey"/> = file index | WTYPE
    /// &lt;&lt; 8 (<see cref="MatVecFileKey"/>).</summary>
    private static Dictionary<string, string> MatVecDefines(int fileKey, int tpr, int nr, int rpg, bool accumulate, bool rows)
    {
        Dictionary<string, string> d = Defines(("TPR", tpr), ("NR", nr), ("RPG", rpg), ("ACC", accumulate ? 1 : 0),
            ("MC", rows ? 1 : 0));
        if ((fileKey & 0xFF) == GenericMatVecFile)
        {
            d["WTYPE"] = (fileKey >> 8).ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        return d;
    }

    /// <summary>The file key a dense matvec compiles on <paramref name="kind"/>.</summary>
    private static int DenseFileKey(int fileKey, MatVecShapeKind kind) =>
        kind == MatVecShapeKind.Sliced && fileKey == Q4KMatVecFile ? Q4KSlicedMatVecFile : fileKey;

    private static int MatVecFileKey(int file, int wtype) => file | (file == GenericMatVecFile ? wtype << 8 : 0);

    /// <summary>The kernel a one-row <see cref="MatVec"/> of <paramref name="type"/> compiles on
    /// <paramref name="kind"/> pinned to <paramref name="wave"/> lanes (0: unpinned), for
    /// <see cref="ShaderCompiler.Precompile"/>.</summary>
    internal static KernelSpec MatVecKernelSpec(GgmlType type, int nIn, MatVecShapeKind kind, int wave)
    {
        (int file, int unit, int wtype) = MatVecInfo(type);
        return MatVecKernelSpec(MatVecFileKey(file, wtype), type, unit, nIn, kind, wave);
    }

    /// <summary><see cref="MatVecKernelSpec(GgmlType, int, MatVecShapeKind, int)"/> of <see cref="MatVecQ4Planar"/>.</summary>
    internal static KernelSpec MatVecQ4PlanarKernelSpec(int nIn, MatVecShapeKind kind, int wave) =>
        MatVecKernelSpec(Q4PlanarMatVecFile, GgmlType.Q4_0, 32, nIn, kind, wave);

    private static KernelSpec MatVecKernelSpec(int fileKey, GgmlType type, int unit, int nIn, MatVecShapeKind kind, int wave)
    {
        (int tpr, int nr, int rpg) = MatVecShape(kind, type, nIn / unit);
        fileKey = DenseFileKey(fileKey, kind);
        return PinnedSpec(MatVecFiles[fileKey & 0xFF], MatVecDefines(fileKey, tpr, nr, rpg, false, false), wave);
    }

    /// <summary>The dense matvec kernel of <see cref="KernelPaths.MatVecShape"/> (or <see cref="MatVecShapeOverride"/>)
    /// and <see cref="KernelPaths.MatVecWave"/>, and the output rows of one of its thread groups.</summary>
    private (ComputeKernel Kernel, int RowsPerGroup) MatVecKernel(int fileKey, GgmlType type, int unit, int nIn, int nOut,
        bool accumulate, int m)
    {
        (int tpr, int nr, int rpg) = MatVecShapeOverride?.Invoke(type, nIn, nOut) ??
                                     MatVecShape(Paths.MatVecShape, type, nIn / unit);
        return (Kernel(KernelId.MatVec, DenseFileKey(fileKey, Paths.MatVecShape), tpr, nr, rpg,
            (accumulate ? 1 : 0) | (m > 1 ? 2 : 0) | Paths.MatVecWave << 8), rpg * nr);
    }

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
        (ComputeKernel kernel, int rowsPerGroup) = MatVecKernel(MatVecFileKey(file, wtype), type, unit, nIn, nOut,
            accumulate, m);
        uint total = (uint)((nOut + rowsPerGroup - 1) / rowsPerGroup) * (uint)m;
        uint gx = Math.Min(total, 65535u);
        uint gy = (total + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region("matvec", type);
        _gpu.Dispatch(kernel, gx, gy, 1, [(uint)nIn, (uint)nOut, gx, (uint)m], [w, x], [y]);
    }

    /// <summary>Y[m, o] (+)= sum_i X[m, i] W[o, i] for <paramref name="m"/> tokens. <paramref name="dml"/>: the matrix
    /// may take the DirectML GEMM where <see cref="DenseGemmPath"/> chose it (a layer matrix,
    /// <see cref="GpuWeight.DmlDenseEligible"/>); other callers stay on the own kernels.</summary>
    public void Gemm(GgmlType type, GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, int m, GpuBufferRange y,
        bool accumulate = false, bool dml = false)
    {
        CheckWeight(type, w, nIn, nOut, "gemm");
        if (m <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(m));
        }
        x.Require((ulong)m * (ulong)nIn * 4, "gemm X");
        y.Require((ulong)m * (ulong)nOut * 4, "gemm Y");
        int done = dml ? TryDenseDmlGemm(type, w, nIn, nOut, x, m, y, accumulate) : 0;
        if (!dml)
        {
            LastGemmUsedDml = false;
        }
        if (done > 0)
        {
            if (done < m)
            {
                // DirectML failed after some chunks: the own GEMM takes the rest.
                Gemm(type, w, nIn, nOut, RowsFrom(x, done, nIn), m - done, RowsFrom(y, done, nOut), accumulate);
            }
            return;
        }
        (_, _, int wtype) = MatVecInfo(type);
        GpuBufferRange xq = default;
        uint dsOff = 0;
        bool int8 = SupportsInt8Gemm(type) && QuantizeActivations(x, m, nIn, type, out xq, out dsOff);
        if (!int8 && Paths.Fp32GemmTiles == Fp32GemmTilePath.Wave16 && GemmTileOverride is null && TakesWaveGemm(type, m))
        {
            using GpuDevice.TimingScope region = Region("gemm", type);
            _gpu.Dispatch(Kernel(KernelId.GemmWave16, wtype, accumulate ? 1 : 0), (uint)((nOut + 15) / 16),
                (uint)((m + WaveGemmRows - 1) / WaveGemmRows), 1, [(uint)m, (uint)nOut, (uint)nIn, 0u], [w, x], [y]);
            return;
        }
        ulong splitBytes = GemmScratch?.Length ?? 0;
        GemmTile tile = GemmTileOverride?.Invoke(m, nOut, nIn) ??
                        (int8 ? Int8GemmTiles.Choose(Paths.Int8GemmTiles, type, m, nOut, nIn, ComputeUnits, splitBytes)
                            : ChooseGemmTile(m, nOut, nIn, RowGranularity(type), ComputeUnits, splitBytes));
        (int bm, int bn, int splits, int nb) = tile;
        if (bm is not (16 or 32 or 64 or 128) || bn is not (64 or 128) || splits < 1 || splits > MaxGemmSplits)
        {
            throw new ArgumentException($"gemm: tile {tile}");
        }
        uint gx = (uint)((nOut + bn - 1) / bn);
        uint gy = (uint)((m + bm - 1) / bm);
        // A last tile of at most 64 columns runs as a tile of 64: Qwen4's 256 + 4 hyper-connection rows.
        int tail = int8 && bn == 128 && nOut > 128 && GemmNarrowTail && nOut % 128 is > 0 and <= 64 ? nOut % 128 : 0;
        KernelId id = int8 ? KernelId.GemmQ8 : KernelId.Gemm;
        GpuBufferRange input = int8 ? xq : x;
        if (splits == 1)
        {
            ComputeKernel kernel = Kernel(id, wtype, bm, bn, accumulate ? 1 : 0, int8 ? nb << 1 : 0);
            using (GpuDevice.TimingScope region = Region(int8 ? "gemm_q8" : "gemm", type))
            {
                if (int8)
                {
                    DispatchInt8(kernel, 1, nIn, y);
                }
                else
                {
                    _gpu.Dispatch(kernel, gx, gy, 1, [(uint)m, (uint)nOut, (uint)nIn, (uint)nIn], [w, input], [y]);
                }
            }
            if (int8)
            {
                KeepQuantized(y);
            }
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
        using (GpuDevice.TimingScope region = Region(int8 ? "gemm_q8" : "gemm", type))
        {
            if (int8)
            {
                DispatchInt8(Kernel(id, wtype, bm, bn, 0, nb << 1 | 1), splits, ks, parts);
            }
            else
            {
                _gpu.Dispatch(Kernel(id, wtype, bm, bn, 0, 1), gx, gy, (uint)splits,
                    [(uint)m, (uint)nOut, (uint)nIn, (uint)ks], [w, input], [parts]);
            }
        }
        uint total = (uint)(((count + 3) / 4 + 255) / 256);
        uint rx = Math.Min(total, 65535u);
        using (GpuDevice.TimingScope region = Region("gemm_reduce"))
        {
            _gpu.Dispatch(Kernel(KernelId.GemmReduce, accumulate ? 1 : 0), rx, (total + rx - 1) / rx, 1,
                [(uint)count, (uint)splits, rx], [parts], [y]);
        }
        if (int8)
        {
            KeepQuantized(y);
        }

        void DispatchInt8(ComputeKernel kernel, int parts, int partLength, GpuBufferRange to)
        {
            if (tail == 0)
            {
                _gpu.Dispatch(kernel, gx, gy, (uint)parts,
                    [(uint)m, (uint)nOut, (uint)nIn, (uint)partLength, dsOff, (uint)nOut], [w, input], [to]);
                return;
            }
            int head = nOut - tail;
            using GpuDevice.DisjointWriteScope scope = _gpu.DisjointWrites(to);
            _gpu.Dispatch(kernel, gx - 1, gy, (uint)parts,
                [(uint)m, (uint)head, (uint)nIn, (uint)partLength, dsOff, (uint)nOut], [w, input], [to]);
            ComputeKernel narrow = Kernel(id, wtype, bm, 64, parts == 1 && accumulate ? 1 : 0, nb << 1 | (parts > 1 ? 1 : 0));
            ulong rows = WeightBytes(type, nIn, head);
            _gpu.Dispatch(narrow, 1, gy, (uint)parts,
                [(uint)m, (uint)tail, (uint)nIn, (uint)partLength, dsOff, (uint)nOut],
                [w.Slice(rows, w.Length - rows), input], [to.Slice((ulong)head * 4, to.Length - (ulong)head * 4)]);
        }
    }

    private const string WaveGemmFile = "gemm_wave16.hlsl";

    /// <summary>Rows of X one group of gemm_wave16.hlsl computes: 16 fit an Intel lane's registers, 20 and more spill (UHD
    /// Graphics 630, GpuBench gemmwave).</summary>
    private const int WaveGemmRows = 16;

    /// <summary>The weight types <see cref="Fp32GemmTilePath.Wave16"/> covers: those its known-answer check runs. The
    /// others stay on gemm.hlsl.</summary>
    internal static IReadOnlyList<GgmlType> WaveGemmTypes { get; } =
        [GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K, GgmlType.Q8_0];

    /// <summary>Whether a GEMM of <paramref name="m"/> rows runs on gemm_wave16.hlsl on that path. Q6_K up to 32 rows only:
    /// each group unpacks its weights anew, which costs most for Q6_K, and from there the tiles win (UHD Graphics 630,
    /// GFLOP/s: 84 against 63 at 32 rows, 80 against 127 at 256).</summary>
    internal static bool TakesWaveGemm(GgmlType type, int m) =>
        WaveGemmTypes.Contains(type) && (type != GgmlType.Q6_K || m <= 32);

    private static Dictionary<string, string> WaveGemmDefines(int wtype, bool accumulate) =>
        Defines(("WTYPE", wtype), ("ACC", accumulate ? 1 : 0), ("MR", WaveGemmRows));

    /// <summary>The kernel <see cref="Gemm"/> compiles for <paramref name="type"/> on
    /// <see cref="Fp32GemmTilePath.Wave16"/>.</summary>
    internal static KernelSpec WaveGemmSpec(GgmlType type, bool accumulate) =>
        new(WaveGemmFile, WaveGemmDefines(MatVecInfo(type).WType, accumulate));

    /// <summary>Tuning hook (GpuBench): false runs an int8 GEMM's last tile of at most 64 columns as a full
    /// tile.</summary>
    public bool GemmNarrowTail { get; set; } = true;

    /// <summary>The kernels <see cref="Gemm"/> compiles for (m, n_out, n_in) of <paramref name="type"/> with the
    /// built-in tile on <paramref name="computeUnits"/> units and <paramref name="scratchBytes"/> of split-K scratch,
    /// on the int8 path (with its <paramref name="tiles"/>) or the fp32 one (for
    /// <see cref="ShaderCompiler.Precompile"/>).</summary>
    internal static IEnumerable<KernelSpec> GemmKernelSpecs(GgmlType type, int m, int nOut, int nIn, int computeUnits,
        ulong scratchBytes, bool int8, Int8GemmTilePath tiles = Int8GemmTilePath.Split16)
    {
        (int bm, int bn, int splits, int nb) = int8
            ? Int8GemmTiles.Choose(tiles, type, m, nOut, nIn, computeUnits, scratchBytes)
            : ChooseGemmTile(m, nOut, nIn, RowGranularity(type), computeUnits, scratchBytes);
        string wtype = MatVecInfo(type).WType.ToString(System.Globalization.CultureInfo.InvariantCulture);
        var defines = new Dictionary<string, string>
        {
            ["WTYPE"] = wtype, ["BM"] = bm.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ["BN"] = bn.ToString(System.Globalization.CultureInfo.InvariantCulture), ["ACC"] = "0",
            ["SPLITK"] = splits > 1 ? "1" : "0",
        };
        if (int8)
        {
            defines["NB"] = nb.ToString(System.Globalization.CultureInfo.InvariantCulture);
        }
        // Compile time grows with the tile: about 1.5, 0.7 and 0.45 s for 128 x 128, 64 x 128 and 64 x 64 fp32 tiles.
        yield return int8
            ? new KernelSpec("gemm_q8.hlsl", defines, Int8Profile, CompileCost: bm * bn / 8192.0)
            : new KernelSpec("gemm.hlsl", defines, CompileCost: bm * bn / 4096.0);
        if (int8)
        {
            yield return new KernelSpec("quant_q8_1.hlsl", new Dictionary<string, string>
            {
                ["QK"] = ActivationBlock(type).ToString(System.Globalization.CultureInfo.InvariantCulture),
            });
        }
        if (splits > 1)
        {
            yield return new KernelSpec("gemm_reduce.hlsl", new Dictionary<string, string> { ["ACC"] = "0" });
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
    /// part. The int8 GEMMs cap the rows at <paramref name="maxBm"/> = 64: their 128x128 tile keeps 64 integer
    /// sums per thread beside the 64 accumulators, leaves one group per CU and ran at 15-18 TOPS against 19-22 for
    /// 64x128 on the 8B shapes.</summary>
    public static GemmTile ChooseGemmTile(int m, int nOut, int nIn, int granularity, int computeUnits,
        ulong scratchBytes, int groupsPerCu = 16, int minSplit = 256, int maxBm = 128)
    {
        int cus = Math.Max(1, computeUnits);
        int bm = Math.Clamp((int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)m), 16, maxBm);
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

    /// <summary>Matvecs for up to <see cref="MatVecMaxRows"/> tokens, GEMM otherwise (<paramref name="dml"/>: see
    /// <see cref="Gemm"/>).</summary>
    public void MatMul(GgmlType type, GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, int m,
        GpuBufferRange y, bool accumulate = false, bool dml = false)
    {
        if (m <= MatVecMaxRows)
        {
            MatVec(type, w, nIn, nOut, x, y, accumulate, m);
        }
        else
        {
            Gemm(type, w, nIn, nOut, x, m, y, accumulate, dml);
        }
    }
}

/// <summary>How the dense quantized matvecs split rows over threads (selector <c>matvec-shape</c>): variations of
/// GpuKernels.MatVecShape's built-in shapes.</summary>
internal enum MatVecShapeKind
{
    /// <summary>The built-in shapes: 4 rows a thread, 64 threads per row group on long rows (fitted on the RX 6800).</summary>
    Rows4,

    /// <summary>The built-in thread counts with 2 rows a thread: fewer live registers, twice the activation loads.</summary>
    Rows2,

    /// <summary>At most 32 threads per row group, two row groups a thread group: one group of rows per 32-lane wave.</summary>
    Lanes32,

    /// <summary>16 threads per row group, 4 row groups, 2 rows a thread: one group of rows per SIMD16 thread, with the
    /// registers of <see cref="Rows2"/>.</summary>
    Lanes16Rows2,

    /// <summary>Q4_K in matvec_q4_k_sliced.hlsl, which loads a unit in small pieces, with 16 threads per row group, 4 row
    /// groups and 4 rows a thread; the other types as <see cref="Rows4"/>.</summary>
    Sliced,
}

/// <summary>How the dense fp32 GEMMs of quantized weights hold their operands (selector <c>fp32-gemm-tiles</c>).</summary>
internal enum Fp32GemmTilePath
{
    /// <summary>gemm.hlsl: groups of 256 threads that stage tiles of both operands in groupshared memory.</summary>
    Groupshared,

    /// <summary>gemm_wave16.hlsl: groups of one wave of exactly 16 lanes that read each other's registers. Wrong on any
    /// other wave size.</summary>
    Wave16,
}

/// <summary>The weight classes the int8 GEMMs are chosen for separately (<see cref="GpuKernels.ClassOf"/>).</summary>
[Flags]
internal enum Int8GemmClass
{
    None = 0,
    KQuant = 1,
    Q6K = 2,
    Block32 = 4,
    All = KQuant | Q6K | Block32,
}
