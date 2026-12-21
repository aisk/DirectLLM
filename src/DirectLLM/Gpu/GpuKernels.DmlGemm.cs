using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

/// <summary>How the prefill GEMMs of a weight class run: the own kernels, or DirectML with or without the driver's
/// metacommands (the <c>dml-gemm</c> and <c>dml-gemm-q4</c> kernel paths).</summary>
internal enum DmlGemmPath
{
    Own,
    Dml,
    DmlNoMetaCommands,
}

// GpuKernels: the DirectML GEMM path (DmlGemm) for F16 / F32 weights and planar Q4_0 weights, and the planar Q4_0
// matvec.
internal sealed partial class GpuKernels
{
    /// <summary>The DirectML GEMMs (null = own kernels only). Set by the model builder when a
    /// <see cref="DmlGemmPath"/> below chose DirectML (wiring: the paths say which GEMMs use it).</summary>
    public DmlGemm? DmlGemm { get; set; }

    /// <summary>The prefill GEMMs of F16 and F32 weights (<see cref="KernelPaths.DenseGemm"/>); DirectML from
    /// <see cref="DmlDenseMinRows"/> rows when <see cref="DmlGemm"/> is set.</summary>
    public DmlGemmPath DenseGemmPath => Paths.DenseGemm;

    /// <summary>The GEMMs of planar Q4_0 weights (<see cref="KernelPaths.Q4Gemm"/>, which is what makes the upload
    /// store Q4_0 planar instead of widened to Q8_0).</summary>
    public DmlGemmPath Q4GemmPath => Paths.Q4Gemm;

    /// <summary>With a DirectML path, also the layers' output projections (<see cref="GpuWeight.DmlDenseEligible"/>;
    /// <see cref="KernelPaths.DmlGemmOutputs"/>).</summary>
    public bool DmlGemmOutputs => Paths.DmlGemmOutputs;

    /// <summary>Fewest rows an F16 or F32 GEMM sends to DirectML: the selector times 64, 256 and 512 rows; below 64
    /// the own GEMM keeps them (DirectML's per-shape graphs win little there and cost a compile each).</summary>
    public const int DmlDenseMinRows = 64;

    private bool _planarFallbackWarned;

    /// <summary>Whether the last <see cref="Gemm"/> or <see cref="MatMulQ4Planar"/> ran through DirectML (tests).</summary>
    public bool LastGemmUsedDml { get; private set; }

    /// <summary>Byte offset of the scales in a planar Q4_0 matrix: the nibbles (n_out x n_in / 2 bytes) rounded up to
    /// 256.</summary>
    public static ulong Q4PlanarScaleOffset(int nIn, int nOut) => ((ulong)nOut * (ulong)(nIn / 2) + 255) & ~255UL;

    /// <summary>Bytes of a planar Q4_0 matrix: the nibbles, element 2i of a row in the low nibble of byte i (DirectML's
    /// uint4 packing, rows one after the other), then from <see cref="Q4PlanarScaleOffset"/> the fp16 scale of every
    /// block of 32, row-major. The same bits as the GGUF blocks (9/16 byte per element, against 17/16 for the Q8_0 the
    /// own path widens Q4_0 to), in the layout DirectML's Dequantize reads.</summary>
    public static ulong Q4PlanarBytes(int nIn, int nOut) => Q4PlanarScaleOffset(nIn, nOut) + (ulong)nOut * (ulong)(nIn / 32) * 2;

    /// <summary>Converts <paramref name="rows"/> rows of Q4_0 blocks (GGUF: {half d; uint8 qs[16]}, element j &lt; 16
    /// in the low nibble of qs[j], element j + 16 in its high nibble) of <paramref name="nIn"/> elements, starting at
    /// row <paramref name="row0"/> of an <paramref name="nOut"/>-row matrix, into the planar layout
    /// (<see cref="Q4PlanarBytes"/>) of <paramref name="dst"/>. Exact.</summary>
    public static unsafe void Q4_0ToPlanar(byte* src, byte* dst, int nIn, int nOut, int row0, int rows)
    {
        int nb = nIn / 32;
        ulong scales = Q4PlanarScaleOffset(nIn, nOut);
        for (long r = row0; r < row0 + rows; r++)
        {
            byte* s = src + (r - row0) * nb * 18;
            for (int b = 0; b < nb; b++, s += 18)
            {
                long block = r * nb + b;
                byte* q = dst + block * 16;
                for (int t = 0; t < 16; t++)
                {
                    // Elements 2t and 2t + 1 of the block, each from the low (j < 16) or high nibble of qs[j % 16].
                    int j0 = 2 * t, j1 = 2 * t + 1;
                    int v0 = j0 < 16 ? s[2 + j0] & 0xF : s[2 + j0 - 16] >> 4;
                    int v1 = j1 < 16 ? s[2 + j1] & 0xF : s[2 + j1 - 16] >> 4;
                    q[t] = (byte)(v0 | (v1 << 4));
                }
                dst[(long)scales + block * 2] = s[0];
                dst[(long)scales + block * 2 + 1] = s[1];
            }
        }
    }

    /// <summary>Y[m, o] (+)= sum_i X[m, i] W[o, i] over a planar Q4_0 matrix (<see cref="Q4PlanarBytes"/>): matvecs up to
    /// <see cref="MatVecMaxRows"/> rows, DirectML GEMMs above when <see cref="DmlGemm"/> runs, else matvecs over every
    /// row (correct, slow: the own kernels have no planar GEMM, and the planar layout is stored only where the
    /// <c>dml-gemm-q4</c> path chose DirectML).</summary>
    public void MatMulQ4Planar(GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, int m, GpuBufferRange y,
        bool accumulate = false)
    {
        LastGemmUsedDml = false;
        int done = m > MatVecMaxRows && Q4GemmPath != DmlGemmPath.Own
            ? TryDmlGemm(DmlWeightFormat.Uint4Block32, Q4GemmPath, w, nIn, nOut, x, m, y, accumulate)
            : 0;
        if (done < m && m - done >= Gpu.DmlGemm.MinRows && !_planarFallbackWarned)
        {
            _planarFallbackWarned = true;
            Log?.Invoke($"warning: a planar Q4_0 GEMM ({m} x {nIn} -> {nOut}) runs as matvecs (" +
                (DmlGemm?.DisabledReason is { } why ? $"DirectML disabled: {why}" : "DirectML did not run it") +
                "); prefill is much slower than on the own Q8_0 GEMM (warned once)");
        }
        if (done < m)
        {
            MatVecQ4Planar(w, nIn, nOut, RowsFrom(x, done, nIn), RowsFrom(y, done, nOut), accumulate, m - done);
        }
    }

    /// <summary>Rows from <paramref name="row"/> on of an fp32 matrix of rows of <paramref name="width"/>.</summary>
    private static GpuBufferRange RowsFrom(GpuBufferRange range, int row, int width) =>
        row == 0 ? range : range.Slice((ulong)row * (ulong)width * 4, range.Length - (ulong)row * (ulong)width * 4);

    /// <summary>The matvec of <see cref="MatMulQ4Planar"/> for <paramref name="m"/> rows (each row the one-row
    /// arithmetic, as <see cref="MatVec"/>).</summary>
    public void MatVecQ4Planar(GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, GpuBufferRange y,
        bool accumulate = false, int m = 1)
    {
        if (nIn <= 0 || nOut <= 0 || nIn % 32 != 0)
        {
            throw new ArgumentException($"planar Q4_0 matvec: {nIn}x{nOut}: n_in must be a positive multiple of 32");
        }
        if (m < 1 || m > 65535)
        {
            throw new ArgumentOutOfRangeException(nameof(m));
        }
        w.Require(Q4PlanarBytes(nIn, nOut), "planar Q4_0 weights");
        x.Require((ulong)m * (ulong)nIn * 4, "matvec x");
        y.Require((ulong)m * (ulong)nOut * 4, "matvec y");
        (int tpr, int nr, int rpg) = MatVecShape(GgmlType.Q4_0, nIn / 32);
        if (MatVecShapeOverride?.Invoke(GgmlType.Q4_0, nIn, nOut) is (int t, int n, int g))
        {
            (tpr, nr, rpg) = (t, n, g);
        }
        ComputeKernel kernel = Kernel(KernelId.MatVec, Q4PlanarMatVecFile, tpr, nr, rpg,
            (accumulate ? 1 : 0) | (m > 1 ? 2 : 0));
        int rowsPerGroup = rpg * nr;
        uint total = (uint)((nOut + rowsPerGroup - 1) / rowsPerGroup) * (uint)m;
        uint gx = Math.Min(total, 65535u);
        uint gy = (total + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region("matvec.Q4_0p");
        _gpu.Dispatch(kernel, gx, gy, 1, [(uint)nIn, (uint)nOut, gx, (uint)m], [w, x], [y]);
    }

    /// <summary>The DirectML format of a GGUF weight type the dense GEMM path covers, or null.</summary>
    private static DmlWeightFormat? DenseDmlFormat(GgmlType type) => type switch
    {
        GgmlType.F16 => DmlWeightFormat.F16,
        GgmlType.F32 => DmlWeightFormat.F32,
        _ => null,
    };

    /// <summary>The F16 / F32 GEMM through DirectML when <see cref="DenseGemmPath"/> chose it and it applies: the rows
    /// it recorded (from the first; the caller runs the rest on the own kernels).</summary>
    private int TryDenseDmlGemm(GgmlType type, GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, int m,
        GpuBufferRange y, bool accumulate)
    {
        LastGemmUsedDml = false;
        return DenseGemmPath != DmlGemmPath.Own && m >= DmlDenseMinRows && DenseDmlFormat(type) is { } format
            ? TryDmlGemm(format, DenseGemmPath, w, nIn, nOut, x, m, y, accumulate)
            : 0;
    }

    /// <summary>Records the GEMM through <see cref="DmlGemm"/> in chunks of at most <see cref="Gpu.DmlGemm.MaxRows"/>
    /// rows, each copied (or added) into Y by gemm_reduce.hlsl. Returns the rows recorded from the first: m, or 0 when
    /// it does not apply (no DirectML, a shape it does not take), or the chunks recorded before DirectML failed (which
    /// disables it with one warning); the caller runs the rest on the own kernels.</summary>
    private int TryDmlGemm(DmlWeightFormat format, DmlGemmPath path, GpuBufferRange w, int nIn, int nOut,
        GpuBufferRange x, int m, GpuBufferRange y, bool accumulate)
    {
        if (DmlGemm is not { } dml || !dml.Applies(m, nIn, nOut, w, x))
        {
            return 0;
        }
        x.Require((ulong)m * (ulong)nIn * 4, "gemm X");
        y.Require((ulong)m * (ulong)nOut * 4, "gemm Y");
        int done = 0;
        try
        {
            foreach ((int row0, int rows) in Gpu.DmlGemm.Chunks(m))
            {
                GpuBufferRange part;
                using (GpuDevice.TimingScope region = Region("gemm_dml." + format))
                {
                    part = dml.Record(format, path == DmlGemmPath.Dml, w, nIn, nOut,
                        x.Slice((ulong)row0 * (ulong)nIn * 4, (ulong)rows * (ulong)nIn * 4), rows);
                }
                ulong count = (ulong)rows * (ulong)nOut;
                uint total = (uint)(((count + 3) / 4 + 255) / 256);
                uint rx = Math.Min(total, 65535u);
                using (GpuDevice.TimingScope region = Region("gemm_reduce"))
                {
                    _gpu.Dispatch(Kernel(KernelId.GemmReduce, accumulate ? 1 : 0), rx, (total + rx - 1) / rx, 1,
                        [(uint)count, 1u, rx], [part], [y.Slice((ulong)row0 * (ulong)nOut * 4, count * 4)]);
                }
                done = row0 + rows;
            }
        }
        catch (DmlGemmException e)
        {
            if (!e.Transient)
            {
                dml.Disable(e, format);
            }
            return done;
        }
        LastGemmUsedDml = true;
        return m;
    }
}
