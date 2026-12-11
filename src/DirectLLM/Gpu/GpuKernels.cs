using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Typed entry points for the engine's HLSL kernels: each validates
/// shapes and the byte ranges the kernel will touch, picks its variant and
/// dispatch geometry, and records it into the device's open list. Weights stay
/// in the GGUF block layout. All activations are fp32, the KV cache fp16.</summary>
public sealed partial class GpuKernels
{
    /// <summary>Bytes some kernels read past the last quant block (dword loads of
    /// 2-byte aligned Q8_0/Q6_K blocks): weight ranges must include them.</summary>
    public const ulong WeightTailPadding = 4;

    /// <summary>Key slots per attention partial-result buffer entry, see
    /// <see cref="AttentionPartialBytes"/>.</summary>
    public const int AttentionTile = 128;

    private readonly GpuDevice _gpu;

    public GpuKernels(GpuDevice gpu)
    {
        _gpu = gpu;
    }

    public GpuDevice Device => _gpu;

    /// <summary>Submits the open list when a kernel must split its work over several submissions (attention
    /// slices). The owner (<see cref="GpuBackend"/>) routes it through its own submit so its submission policy
    /// counters stay right; defaults to <see cref="GpuDevice.Submit"/>.</summary>
    public Func<string, ulong>? Submitter { get; set; }

    /// <summary>Wrap every dispatch in a timestamp region named after the kernel
    /// (adds global UAV barriers; for profiling only).</summary>
    public bool Profile { get; set; }

    private GpuDevice.TimingScope Region(string name) => Profile ? _gpu.Time(name) : default;

    private GpuDevice.TimingScope Region(string prefix, GgmlType type) =>
        Profile ? _gpu.Time(prefix + "." + type) : default;

    // ------------------------------------------------------------ kernel cache

    /// <summary>Kernels of this class, cached per (kernel, parameters) so a dispatch does not build define
    /// dictionaries or string keys (hundreds of dispatches per decoded token).</summary>
    private enum KernelId
    {
        MatVec, Gemm, RmsNorm, QkNormRope, Attn, AttnCombine, SiluMul, MoeTopK, MatVecExpert, GemmExpert, MoeSwiglu,
        MoeCombine, MoeMap, AttnMask, GemmReduce, Zero, GdnConv, GdnPrep, GdnRecurrent, GdnNormGate,
        GatedQkNormRope, SigmoidGate, ShexpScale, HcLo, HcMix, HcCombine, QsaStore, QsaPool, QsaQuery, QsaScore,
        QsaSelect, PleGate, PleConv, HcPre, HcMixFused, MoeCombineHc, AttnGroup, VitNorm, VitBias, VitAttn, VitQ8,
    }

    private readonly record struct KernelKey(KernelId Id, int A, int B, int C, int D, int E);

    private readonly Dictionary<KernelKey, ComputeKernel> _kernels = new();

    private ComputeKernel Kernel(KernelId id, int a = 0, int b = 0, int c = 0, int d = 0, int e = 0)
    {
        var key = new KernelKey(id, a, b, c, d, e);
        if (!_kernels.TryGetValue(key, out ComputeKernel? kernel))
        {
            kernel = Build(key);
            _kernels[key] = kernel;
        }
        return kernel;
    }

    private ComputeKernel Build(KernelKey k) => k.Id switch
    {
        // A = file index (MatVecInfo) | WTYPE << 8, B = TPR, C = NR, D = RPG, E = flags
        KernelId.MatVec => (k.A & 0xFF) == GenericMatVecFile
            ? _gpu.GetKernel(MatVecFiles[GenericMatVecFile], Defines(("WTYPE", k.A >> 8), ("TPR", k.B), ("NR", k.C),
                ("RPG", k.D), ("ACC", k.E & 1), ("MC", k.E >> 1)))
            : _gpu.GetKernel(MatVecFiles[k.A & 0xFF], Defines(("TPR", k.B), ("NR", k.C), ("RPG", k.D),
                ("ACC", k.E & 1), ("MC", k.E >> 1))),
        KernelId.Gemm => _gpu.GetKernel("gemm.hlsl", Defines(("WTYPE", k.A), ("BM", k.B), ("BN", k.C),
            ("ACC", k.D), ("SPLITK", k.E))),
        KernelId.GemmReduce => _gpu.GetKernel("gemm_reduce.hlsl", Defines(("ACC", k.A))),
        KernelId.RmsNorm => k.A > 1 ? _gpu.GetKernel("rmsnorm.hlsl", Defines(("GROUPS", k.A))) : _gpu.GetKernel("rmsnorm.hlsl"),
        KernelId.QkNormRope => _gpu.GetKernel("qk_norm_rope.hlsl", QkNormRopeDefines(k.A, k.B)),
        KernelId.Attn => _gpu.GetKernel("attn.hlsl", k.B != 0 ? Defines(("HD", k.A), ("SPARSE", 1)) : Defines(("HD", k.A))),
        KernelId.AttnCombine => _gpu.GetKernel("attn_combine.hlsl", Defines(("HD", k.A))),
        KernelId.SiluMul => _gpu.GetKernel("silu_mul.hlsl"),
        KernelId.MoeTopK => _gpu.GetKernel("moe_topk.hlsl"),
        KernelId.MatVecExpert => _gpu.GetKernel("matvec_expert.hlsl", Defines(("WTYPE", k.A), ("TPR", k.B),
            ("NR", k.C), ("RPG", k.D))),
        KernelId.GemmExpert => _gpu.GetKernel("gemm_expert.hlsl", Defines(("WTYPE", k.A), ("BM", k.B),
            ("BN", k.C))),
        KernelId.MoeSwiglu => _gpu.GetKernel("moe_swiglu.hlsl", Defines(("SPLIT", k.A))),
        KernelId.MoeCombine => _gpu.GetKernel("moe_combine.hlsl"),
        KernelId.MoeMap => _gpu.GetKernel("moe_map.hlsl"),
        KernelId.AttnMask => _gpu.GetKernel("attn_mask.hlsl"),
        KernelId.Zero => _gpu.GetKernel("zero.hlsl"),
        _ => BuildQwen35(k),
    };

    private ComputeKernel BuildQwen35(KernelKey k) => k.Id switch
    {
        KernelId.GdnConv => _gpu.GetKernel("gdn_conv.hlsl", Defines(("KERNEL", k.A))),
        KernelId.GdnPrep => _gpu.GetKernel("gdn_prep.hlsl", Defines(("D", k.A))),
        KernelId.GdnRecurrent => _gpu.GetKernel("gdn_recurrent.hlsl", Defines(("D", k.A), ("LANES", k.B))),
        KernelId.ShexpScale => k.A != 0 ? _gpu.GetKernel("shexp_scale.hlsl", Defines(("SWIGLU", 1)))
            : _gpu.GetKernel("shexp_scale.hlsl"),
        KernelId.GdnNormGate => _gpu.GetKernel("gdn_norm_gate.hlsl",
            k.B != 0 ? Defines(("D", k.A), ("SIGMOID", 1)) : Defines(("D", k.A))),
        KernelId.GatedQkNormRope => _gpu.GetKernel("gated_qk_norm_rope.hlsl", Defines(("HD", k.A), ("ROPE", k.B))),
        KernelId.SigmoidGate => _gpu.GetKernel("sigmoid_gate.hlsl"),
        _ => BuildQwen4(k),
    };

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

    private static Dictionary<string, string> Defines(params (string Key, object Value)[] pairs) =>
        pairs.ToDictionary(p => p.Key, p => p.Value.ToString()!);

    /// <summary>qk_norm_rope's defines for head dim <paramref name="hd"/> and the variant flags.</summary>
    private static Dictionary<string, string> QkNormRopeDefines(int hd, int flags)
    {
        Dictionary<string, string> d = Defines(("HD", hd));
        foreach ((int flag, string name) in (ReadOnlySpan<(int, string)>)
                 [(QkQIn, "QIN"), (QkNoNorm, "NONORM"), (QkBias, "BIAS"), (QkInterleaved, "INTERLEAVED")])
        {
            if ((flags & flag) != 0)
            {
                d[name] = "1";
            }
        }
        return d;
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

    /// <summary>Y[r] = rms_norm(X[row0 + r]) * w for r in [0, rows).</summary>
    public void RmsNorm(GpuBufferRange x, GpuBufferRange w, GpuBufferRange y, int rows, int dim, float eps,
        int row0 = 0) => RmsNormGrouped(x, w, y, rows, dim, eps, row0, groups: 1);

    /// <summary>Y[r] = rms_norm(X[row0 + r]) * w[(row0 + r) % groups] for r in [0, rows): Qwen4's per-stream norm of
    /// the hyper-connection residual (w is [groups][dim]).</summary>
    public void RmsNormGrouped(GpuBufferRange x, GpuBufferRange w, GpuBufferRange y, int rows, int dim, float eps,
        int row0, int groups)
    {
        if (dim % 4 != 0 || rows <= 0 || rows > 65535 || row0 < 0)
        {
            throw new ArgumentException($"rmsnorm: rows {rows}, dim {dim} (multiple of 4), row0 {row0}");
        }
        x.Require((ulong)(row0 + rows) * (ulong)dim * 4, "rmsnorm X");
        if (groups < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(groups));
        }
        w.Require((ulong)groups * (ulong)dim * 4, "rmsnorm w");
        y.Require((ulong)rows * (ulong)dim * 4, "rmsnorm Y");
        using GpuDevice.TimingScope region = Region(groups > 1 ? "hc_norm" : "rmsnorm");
        _gpu.Dispatch(Kernel(KernelId.RmsNorm, groups), (uint)rows, 1, 1,
            [(uint)dim, BitConverter.SingleToUInt32Bits(eps), (uint)row0], [x, w], [y]);
    }

    /// <summary>Per-head QK RMSNorm + NEOX RoPE for Q (in place, optionally
    /// rounded to fp16) and K, and the fp16 KV-cache store of K and V at slots
    /// [pos0, pos0 + n). <paramref name="norms"/> holds q_norm then k_norm
    /// (head_dim floats each); <paramref name="rope"/> is the [slot][head_dim]
    /// cos/sin table. <paramref name="style"/> (default Qwen3's) picks the
    /// variant: without QK norm <paramref name="norms"/> is not read; with
    /// biases <paramref name="bias"/> holds the q bias [q_dim] and the k | v
    /// bias [2][kv_dim]; interleaved RoPE; the query scale.</summary>
    public void QkNormRope(GpuBufferRange q, GpuBufferRange k, GpuBufferRange v, GpuBufferRange norms,
        GpuBufferRange rope, GpuBufferRange kCache, GpuBufferRange vCache, int n, int pos0, int nHead, int nKv,
        int hd, float eps, bool roundQ, GpuBufferRange? qIn = null, AttentionStyle? style = null,
        (GpuBufferRange Q, GpuBufferRange Kv)? bias = null)
    {
        style ??= AttentionStyle.Qwen3;
        if (style.Bias != bias.HasValue)
        {
            throw new ArgumentException("qk_norm_rope: the biases must be given exactly when the style has them");
        }
        // HD/4 threads per head and a tree reduction over them: HD/4 must be a power of two.
        if (hd < 8 || hd > 512 || !System.Numerics.BitOperations.IsPow2(hd) || n <= 0 || n > 65535 || pos0 < 0)
        {
            throw new ArgumentException(
                $"qk_norm_rope: head_dim {hd} (a power of two from 8 to 512), n {n}, pos0 {pos0}");
        }
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        ulong slots = (ulong)(pos0 + n);
        q.Require((ulong)n * qDim * 4, "Q");
        k.Require((ulong)n * kvDim * 4, "K");
        v.Require((ulong)n * kvDim * 4, "V");
        if (style.QkNorm)
        {
            norms.Require((ulong)hd * 8, "q/k norm weights");
        }
        rope.Require(slots * (ulong)hd * 4, "rope table");
        kCache.Require(slots * kvDim * 2, "K cache");
        vCache.Require(slots * kvDim * 2, "V cache");
        qIn?.Require((ulong)n * qDim * 4, "Q in");
        bias?.Q.Require(qDim * 4, "q bias");
        bias?.Kv.Require(kvDim * 8, "k/v bias");
        int flags = (qIn is null ? 0 : QkQIn) | (style.QkNorm ? 0 : QkNoNorm) | (style.Bias ? QkBias : 0)
            | (style.Interleaved ? QkInterleaved : 0);
        ComputeKernel kernel = Kernel(KernelId.QkNormRope, hd, flags);
        using GpuDevice.TimingScope region = Region("qk_norm_rope");
        ReadOnlySpan<uint> constants =
        [
            (uint)nHead, (uint)nKv, (uint)pos0, BitConverter.SingleToUInt32Bits(eps), roundQ ? 1u : 0u,
            (uint)qDim, (uint)kvDim, BitConverter.SingleToUInt32Bits(style.QueryScale),
        ];
        (uint gx, uint gy) = ((uint)(nHead + 2 * nKv), (uint)n);
        switch (qIn, bias)
        {
            case ({ } qi, { } bb):
                _gpu.Dispatch(kernel, gx, gy, 1, constants, [k, v, norms, rope, qi, bb.Q, bb.Kv], [q, kCache, vCache]);
                break;
            case ({ } qi, null):
                _gpu.Dispatch(kernel, gx, gy, 1, constants, [k, v, norms, rope, qi], [q, kCache, vCache]);
                break;
            case (null, { } bb):
                _gpu.Dispatch(kernel, gx, gy, 1, constants, [k, v, norms, rope, bb.Q, bb.Kv], [q, kCache, vCache]);
                break;
            default:
                _gpu.Dispatch(kernel, gx, gy, 1, constants, [k, v, norms, rope], [q, kCache, vCache]);
                break;
        }
    }

    /// <summary>qk_norm_rope variant flags (the kernel key's second field).</summary>
    private const int QkQIn = 1, QkNoNorm = 2, QkBias = 4, QkInterleaved = 8;

    /// <summary>Chunking of the attention key range for <paramref name="n"/>
    /// queries ending at slot <paramref name="lenMax"/>: enough chunks for
    /// parallelism in decode, bounded so n * heads * chunks partial results fit
    /// <paramref name="maxSlots"/>.</summary>
    public static (int ChunkLen, int Chunks) AttentionChunks(int lenMax, int n, int nHead, int maxSlots)
    {
        // Decode has only n_head groups per chunk: one 128-key tile per chunk keeps the GPU busy (each tile is a
        // serial chain of reductions). Batches have parallelism from their tokens.
        int byLength = n < 16 ? (lenMax + AttentionTile - 1) / AttentionTile : (lenMax + 255) / 256;
        int byBudget = Math.Max(1, maxSlots / Math.Max(1, n * nHead));
        int chunks = Math.Clamp(byLength, 1, Math.Min(byBudget, 65535));
        int chunkLen = (lenMax + chunks - 1) / chunks;
        chunkLen = (chunkLen + AttentionTile - 1) / AttentionTile * AttentionTile;
        chunks = (lenMax + chunkLen - 1) / chunkLen;
        return (chunkLen, chunks);
    }

    /// <summary>Whether <see cref="Attention"/> runs the own kernel per GQA group (attn_group.hlsl: one thread group
    /// per KV head reads each K/V row once for its 4 or 8 query heads) rather than per query head (attn.hlsl, which
    /// reads every row once per head): head_dim 128 or 256 and 4 or 8 query heads per KV head.</summary>
    public bool UsesGroupedAttention(int nHead, int nKv, int hd) => GroupedAttention && GroupedShape(nHead, nKv, hd);

    /// <summary>Whether attn_group.hlsl covers the shape: head_dim 128 or 256, 4 or 8 query heads per KV head.</summary>
    public static bool GroupedShape(int nHead, int nKv, int hd) =>
        nKv > 0 && nHead % nKv == 0 && (nHead / nKv) is 4 or 8 && hd is 128 or 256;

    /// <summary>Run <see cref="Attention"/> per GQA group where the shape allows (<see cref="UsesGroupedAttention"/>);
    /// off: per query head everywhere (for tests and A/B).</summary>
    public bool GroupedAttention { get; set; } = true;

    /// <summary>Thread groups (KV heads x chunks) a grouped decode aims for: fewer leave the GPU's compute units
    /// idle while the key range is short.</summary>
    public const int GroupedDecodeGroups = 256;

    /// <summary>Keys per chunk of a grouped decode once the context is long enough for <see cref="GroupedDecodeGroups"/>.</summary>
    public const int GroupedDecodeChunk = 512;

    /// <summary>Chunking of the key range for attn_group.hlsl: chunks are multiples of its 32-key tile. Decode
    /// (under 16 tokens) has one group per KV head and chunk, so short ranges are cut finer, down to one tile per
    /// chunk, to keep <see cref="GroupedDecodeGroups"/> groups in flight; long ones use
    /// <see cref="GroupedDecodeChunk"/> keys per chunk. Batches chunk as <see cref="AttentionChunks"/>.</summary>
    public static (int ChunkLen, int Chunks) GroupedAttentionChunks(int lenMax, int n, int nHead, int nKv,
        int maxSlots)
    {
        if (n >= 16)
        {
            return AttentionChunks(lenMax, n, nHead, maxSlots);
        }
        const int tile = 32;
        int wanted = Math.Max((lenMax + GroupedDecodeChunk - 1) / GroupedDecodeChunk,
            (GroupedDecodeGroups + nKv - 1) / nKv);
        int byBudget = Math.Max(1, maxSlots / Math.Max(1, n * nHead));
        int chunks = Math.Clamp(wanted, 1, Math.Min(byBudget, 65535));
        int chunkLen = (lenMax + chunks - 1) / chunks;
        chunkLen = Math.Max(tile, (chunkLen + tile - 1) / tile * tile);
        chunks = (lenMax + chunkLen - 1) / chunkLen;
        return (chunkLen, chunks);
    }

    /// <summary>Bytes of the attention partial-result buffer for a number of
    /// (token, head, chunk) slots.</summary>
    public static ulong AttentionPartialBytes(int slots, int hd) => (ulong)slots * (ulong)(hd + 2) * 4;

    /// <summary>Default <see cref="AttentionWorkBudget"/>: query-key pairs (summed over heads) per attention
    /// submission: 2^25 pairs take about 20 ms at head_dim 128 on an RX 6800 (measured: 8.3M pairs in 5.3 ms).</summary>
    public const long DefaultAttentionWorkBudget = 1L << 25;

    /// <summary>Query-key pairs (tokens x keys x heads) one attention submission may cover. Longer causal batches
    /// (long-context prefill) are split by tokens into several dispatches with a submission in between, so no
    /// single command list runs long enough to trip TDR or stall the desktop.</summary>
    public long AttentionWorkBudget { get; set; } = DefaultAttentionWorkBudget;

    /// <summary>Number of attention passes the last <see cref="Attention"/> call recorded (for tests).</summary>
    public int LastAttentionPasses { get; private set; }

    /// <summary>Token slices [t0, t0 + count) of an <paramref name="n"/>-token causal batch at
    /// <paramref name="pos0"/> such that each slice covers at most <paramref name="budget"/> query-key pairs over
    /// <paramref name="nHead"/> heads (at least one token per slice).</summary>
    public static IEnumerable<(int T0, int Count)> AttentionSlices(int n, int pos0, int nHead, long budget)
    {
        for (int t0 = 0; t0 < n;)
        {
            int count = 0;
            long work = 0;
            while (t0 + count < n)
            {
                long next = (long)(pos0 + t0 + count + 1) * nHead;
                if (count > 0 && work + next > budget)
                {
                    break;
                }
                work += next;
                count++;
            }
            yield return (t0, count);
            t0 += count;
        }
    }

    /// <summary>Causal GQA attention of <paramref name="n"/> rotated queries at
    /// positions [pos0, pos0 + n) over the fp16 cache: out[t, h] =
    /// softmax(q k^T * scale) v. <paramref name="partials"/> is scratch of
    /// <see cref="AttentionPartialBytes"/> for <paramref name="maxSlots"/> slots.
    /// Batches over <see cref="AttentionWorkBudget"/> run as several token slices, each submitted on its own (the
    /// open list is submitted after every slice but the last).</summary>
    public void Attention(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache, GpuBufferRange output,
        GpuBufferRange partials, int maxSlots, int n, int pos0, int nHead, int nKv, int hd)
    {
        if (n <= 0 || nHead <= 0 || pos0 < 0)
        {
            throw new ArgumentException($"attention: n {n}, heads {nHead}, pos0 {pos0}");
        }
        if (TryDmlAttention(q, kCache, vCache, output, n, pos0, nHead, nKv, hd))
        {
            return;
        }
        ulong qBytes = (ulong)nHead * (ulong)hd * 4;
        int passes = 0;
        foreach ((int t0, int count) in AttentionSlices(n, pos0, nHead, AttentionWorkBudget))
        {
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
            // A slice is the same causal problem with its queries and outputs offset by t0 tokens.
            AttentionPass(q.Slice((ulong)t0 * qBytes, (ulong)count * qBytes), kCache, vCache,
                output.Slice((ulong)t0 * qBytes, (ulong)count * qBytes), partials, maxSlots, count, pos0 + t0, nHead,
                nKv, hd);
            passes++;
        }
        LastAttentionPasses = passes;
    }

    private void AttentionPass(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache, GpuBufferRange output,
        GpuBufferRange partials, int maxSlots, int n, int pos0, int nHead, int nKv, int hd)
    {
        if (hd is not (64 or 128 or 256) || nHead % nKv != 0 || n <= 0 || n > 65535 || pos0 < 0)
        {
            throw new ArgumentException($"attention: head_dim {hd} (64/128/256), heads {nHead}/{nKv}, n {n}");
        }
        if ((long)n * nHead > maxSlots)
        {
            throw new ArgumentException($"attention: {n} tokens x {nHead} heads exceed {maxSlots} partial slots");
        }
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        int lenMax = pos0 + n;
        bool grouped = UsesGroupedAttention(nHead, nKv, hd);
        (int chunkLen, int chunks) = grouped
            ? GroupedAttentionChunks(lenMax, n, nHead, nKv, maxSlots)
            : AttentionChunks(lenMax, n, nHead, maxSlots);
        q.Require((ulong)n * qDim * 4, "attention Q");
        kCache.Require((ulong)lenMax * kvDim * 2, "K cache");
        vCache.Require((ulong)lenMax * kvDim * 2, "V cache");
        output.Require((ulong)n * qDim * 4, "attention out");
        GpuBufferRange part = partials.Require(AttentionPartialBytes(n * nHead * chunks, hd), "attention partials")
            .Slice(0, AttentionPartialBytes(n * nHead * chunks, hd));
        float scale = 1.0f / MathF.Sqrt(hd);
        using GpuDevice.TimingScope region = Region("attention");
        if (grouped)
        {
            _gpu.Dispatch(Kernel(KernelId.AttnGroup, hd, nHead / nKv, 0), (uint)nKv, (uint)chunks, (uint)n,
                [(uint)nHead, (uint)kvDim, (uint)qDim, (uint)chunkLen, (uint)chunks,
                    BitConverter.SingleToUInt32Bits(scale), 0u, (uint)pos0],
                [q, kCache, vCache], [part]);
        }
        else
        {
            _gpu.Dispatch(Kernel(KernelId.Attn, hd), (uint)nHead, (uint)chunks, (uint)n,
                [(uint)nHead, (uint)(nHead / nKv), (uint)pos0, (uint)kvDim, (uint)qDim, (uint)chunkLen, (uint)chunks,
                    BitConverter.SingleToUInt32Bits(scale), 0u],
                [q, kCache, vCache], [part]);
        }
        _gpu.Dispatch(Kernel(KernelId.AttnCombine, hd), (uint)nHead, (uint)n, 1,
            [(uint)nHead, (uint)chunks, (uint)qDim], [part], [output]);
    }

    /// <summary>g = silu(g) * u over <paramref name="count"/> floats.</summary>
    public void SiluMul(GpuBufferRange g, GpuBufferRange u, int count)
    {
        if (count <= 0 || count % 4 != 0)
        {
            throw new ArgumentException($"silu_mul: count {count} must be a positive multiple of 4");
        }
        g.Require((ulong)count * 4, "silu_mul G");
        u.Require((ulong)count * 4, "silu_mul U");
        uint groups = (uint)((count / 4 + 255) / 256);
        uint gx = Math.Min(groups, 65535u);
        uint gy = (groups + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region("silu_mul");
        _gpu.Dispatch(Kernel(KernelId.SiluMul), gx, gy, 1, [(uint)count, gx], [u], [g]);
    }

    // ------------------------------------------------------------------ MoE

    /// <summary>Weight types with routed-expert kernels (matvec_expert / gemm_expert). Q4_0 has only these (Qwen4's
    /// MTP layer); its dense matrices are widened to Q8_0 on upload (<see cref="GpuWeight.Upload"/>).</summary>
    public static bool SupportsExperts(GgmlType type) =>
        type is GgmlType.Q4_0 or GgmlType.Q8_0 or GgmlType.Q4_K or GgmlType.Q5_K or GgmlType.Q6_K || IsLowBit(type);

    /// <summary>Router softmax + top-k per token: ids [n x k] (uint) and renormalized weights [n x k]. A NaN or
    /// infinite logit sets the uint at word <paramref name="statusWord"/> of <paramref name="status"/> to 1 (the ids
    /// stay distinct and in range).</summary>
    public void MoeTopK(GpuBufferRange logits, GpuBufferRange ids, GpuBufferRange weights, int n, int nExp, int k,
        GpuBufferRange status, int statusWord = 0)
    {
        if (nExp <= 0 || nExp > 256 || k <= 0 || k > 32 || k > nExp || n <= 0 || n > 65535)
        {
            throw new ArgumentException($"moe_topk: {n} tokens, top-{k} of {nExp} (at most 256 experts, k <= 32)");
        }
        logits.Require((ulong)n * (ulong)nExp * 4, "router logits");
        ids.Require((ulong)n * (ulong)k * 4, "expert ids");
        weights.Require((ulong)n * (ulong)k * 4, "expert weights");
        if (statusWord < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(statusWord));
        }
        status.Require((ulong)(statusWord + 1) * 4, "top-k status");
        using GpuDevice.TimingScope region = Region("moe_topk");
        _gpu.Dispatch(Kernel(KernelId.MoeTopK), (uint)n, 1, 1, [(uint)nExp, (uint)k, (uint)statusWord], [logits],
            [ids, weights, status]);
    }

    /// <summary>T[p] = map[mapBase + ids[p]] for p in [0, pairs): the expert kernels' slot table from routed ids
    /// and a per-(layer, expert) slot map (<see cref="ExpertPages.Skip"/> = not cached).</summary>
    public void MoeMap(GpuBufferRange ids, GpuBufferRange map, int mapBase, int nExp, GpuBufferRange table, int pairs)
    {
        if (pairs <= 0 || pairs > 65535 * 64 || mapBase < 0)
        {
            throw new ArgumentException($"moe_map: {pairs} pairs, map base {mapBase}");
        }
        ids.Require((ulong)pairs * 4, "moe_map ids");
        map.Require((ulong)(mapBase + nExp) * 4, "moe_map map");
        table.Require((ulong)pairs * 4, "moe_map table");
        using GpuDevice.TimingScope region = Region("moe_map");
        _gpu.Dispatch(Kernel(KernelId.MoeMap), (uint)((pairs + 63) / 64), 1, 1, [(uint)pairs, (uint)mapBase],
            [ids, map], [table]);
    }

    private static void CheckExpertMatrix(GgmlType type, ExpertPages pages, ulong offset, int nIn, int nOut, string what)
    {
        if (!SupportsExperts(type))
        {
            throw new NotSupportedException($"{what}: no expert kernel for {type}");
        }
        if (nIn <= 0 || nOut <= 0 || nIn % RowGranularity(type) != 0 || offset % 4 != 0)
        {
            throw new ArgumentException($"{what}: {type} {nIn}x{nOut} at slot offset {offset}");
        }
        if (offset + WeightBytes(type, nIn, nOut) + WeightTailPadding > pages.SlotStride)
        {
            throw new ArgumentException($"{what}: matrix at {offset} does not fit a {pages.SlotStride}-byte slot");
        }
    }

    /// <summary>One matvec per (token, expert) pair: Y[p] = W_slot(T[p]) · X[p / xDiv] for p in [0, pairs). The
    /// matrix sits at <paramref name="offset"/> inside each slot. T[p] = <see cref="ExpertPages.Skip"/> zeroes Y[p].</summary>
    public void MatVecExpert(GgmlType type, ExpertPages pages, ulong offset, int nIn, int nOut, GpuBufferRange x,
        int xDiv, GpuBufferRange table, int pairs, GpuBufferRange y)
    {
        CheckExpertMatrix(type, pages, offset, nIn, nOut, "matvec_expert");
        if (pairs <= 0 || pairs > 65535 || xDiv <= 0)
        {
            throw new ArgumentException($"matvec_expert: {pairs} pairs, x_div {xDiv}");
        }
        x.Require((ulong)((pairs + xDiv - 1) / xDiv) * (ulong)nIn * 4, "matvec_expert X");
        table.Require((ulong)pairs * 4, "matvec_expert slot table");
        y.Require((ulong)pairs * (ulong)nOut * 4, "matvec_expert Y");
        (_, int unit, int wtype) = MatVecInfo(type);
        (int tpr, int nr, int rpg) = MatVecShape(type, nIn / unit);
        if (MatVecShapeOverride?.Invoke(type, -nIn, nOut) is (int t, int n, int g))
        {
            (tpr, nr, rpg) = (t, n, g);
        }
        ComputeKernel kernel = Kernel(KernelId.MatVecExpert, wtype, tpr, nr, rpg);
        int rowsPerGroup = rpg * nr;
        uint total = (uint)((nOut + rowsPerGroup - 1) / rowsPerGroup);
        using GpuDevice.TimingScope region = Region("matvec_expert", type);
        _gpu.Dispatch(kernel, total, 1, (uint)pairs,
            [(uint)nIn, (uint)nOut, total, 0u, (uint)pages.SlotStride, (uint)offset, (uint)pages.SlotsPerPage,
                (uint)xDiv, 0u],
            ExpertSrvs(pages, x, table), [y]);
    }

    // SRVs of the expert kernels: the slot pages at t0..t(MaxPages - 1), then X and the slot table.
    private readonly GpuBufferRange[] _expertSrvs = new GpuBufferRange[ExpertPages.MaxPages + 2];

    private GpuBufferRange[] ExpertSrvs(ExpertPages pages, GpuBufferRange x, GpuBufferRange table)
    {
        for (int i = 0; i < ExpertPages.MaxPages; i++)
        {
            _expertSrvs[i] = pages.Page(i);
        }
        _expertSrvs[ExpertPages.MaxPages] = x;
        _expertSrvs[ExpertPages.MaxPages + 1] = table;
        return _expertSrvs;
    }

    /// <summary>Tile rows of the grouped expert GEMM for an average number of pairs per expert.</summary>
    public static int ExpertGemmTile(double pairsPerExpert) => pairsPerExpert <= 16 ? 16 : pairsPerExpert <= 32 ? 32 : 64;

    /// <summary>Grouped expert GEMM: for each tile {slot, start, count} of the table (12 bytes each, at the start of
    /// <paramref name="table"/>), Y[order[start + r]] = W_slot · X[order[start + r] / xDiv] for r &lt; count
    /// (count &lt;= <paramref name="bm"/>). order[] (uint pair ids) starts at byte <paramref name="orderOffset"/>.</summary>
    public void GemmExpert(GgmlType type, ExpertPages pages, ulong offset, int nIn, int nOut, GpuBufferRange x,
        int xRows, int xDiv, GpuBufferRange table, ulong orderOffset, int orderCount, int tiles, int bm, int pairs,
        GpuBufferRange y, int tile0 = 0)
    {
        CheckExpertMatrix(type, pages, offset, nIn, nOut, "gemm_expert");
        if (tiles <= 0 || tiles > 65535 || bm is not (16 or 32 or 64) || xDiv <= 0 || orderOffset % 4 != 0)
        {
            throw new ArgumentException($"gemm_expert: {tiles} tiles, BM {bm}, x_div {xDiv}");
        }
        x.Require((ulong)xRows * (ulong)nIn * 4, "gemm_expert X");
        table.Require(Math.Max((ulong)(tile0 + tiles) * 12, orderOffset + (ulong)orderCount * 4), "gemm_expert tiles");
        y.Require((ulong)pairs * (ulong)nOut * 4, "gemm_expert Y");
        (_, _, int wtype) = MatVecInfo(type);
        int bn = 64;
        ComputeKernel kernel = Kernel(KernelId.GemmExpert, wtype, bm, bn);
        uint gx = (uint)((nOut + bn - 1) / bn);
        using GpuDevice.TimingScope region = Region("gemm_expert", type);
        _gpu.Dispatch(kernel, gx, (uint)tiles, 1,
            [(uint)pairs, (uint)nOut, (uint)nIn, (uint)pages.SlotStride, (uint)offset, (uint)pages.SlotsPerPage,
                (uint)xDiv, (uint)orderOffset, (uint)tile0],
            ExpertSrvs(pages, x, table), [y]);
    }

    /// <summary>A[p] = silu(GU[p][0, nff)) * GU[p][nff, 2 nff) for <paramref name="pairs"/> rows; with
    /// <paramref name="split"/>, GU holds all gate rows [pairs][nff] followed by all up rows [pairs][nff].</summary>
    public void MoeSwiglu(GpuBufferRange gu, GpuBufferRange a, int pairs, int nff, bool split = false)
    {
        if (pairs <= 0 || nff <= 0 || nff % 4 != 0)
        {
            throw new ArgumentException($"moe_swiglu: {pairs} pairs, nff {nff}");
        }
        ulong count = (ulong)pairs * (ulong)nff;
        gu.Require(count * 8, "moe_swiglu GU");
        a.Require(count * 4, "moe_swiglu A");
        uint groups = (uint)((count / 4 + 255) / 256);
        uint gx = Math.Min(groups, 65535u);
        uint gy = (groups + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region("moe_swiglu");
        _gpu.Dispatch(Kernel(KernelId.MoeSwiglu, split ? 1 : 0), gx, gy, 1, [(uint)nff, (uint)count, gx], [gu], [a]);
    }

    /// <summary>H[t] += sum_j w[t k + j] D[t k + j] (+ E[t]) over pairs whose slot is not
    /// <see cref="ExpertPages.Skip"/>.</summary>
    public void MoeCombine(GpuBufferRange d, GpuBufferRange weights, GpuBufferRange table, GpuBufferRange? extra,
        GpuBufferRange hidden, int n, int nEmbd, int k)
    {
        if (n <= 0 || n > 65535 || nEmbd % 4 != 0 || k <= 0)
        {
            throw new ArgumentException($"moe_combine: n {n}, n_embd {nEmbd}, k {k}");
        }
        ulong pairs = (ulong)n * (ulong)k;
        d.Require(pairs * (ulong)nEmbd * 4, "moe_combine D");
        weights.Require(pairs * 4, "moe_combine weights");
        table.Require(pairs * 4, "moe_combine slots");
        hidden.Require((ulong)n * (ulong)nEmbd * 4, "moe_combine H");
        extra?.Require((ulong)n * (ulong)nEmbd * 4, "moe_combine E");
        using GpuDevice.TimingScope region = Region("moe_combine");
        _gpu.Dispatch(Kernel(KernelId.MoeCombine), (uint)((nEmbd / 4 + 255) / 256), (uint)n, 1,
            [(uint)nEmbd, (uint)k, extra is null ? 0u : 1u], [d, weights, table, extra ?? weights], [hidden]);
    }
}

/// <summary>Where routed experts live in VRAM for the expert kernels: up to <see cref="MaxPages"/> page buffers of
/// fixed-size slots; slot s is page s / <see cref="SlotsPerPage"/> at byte (s % SlotsPerPage) * SlotStride. Unused
/// page bindings repeat the last page.</summary>
public readonly record struct ExpertPages
{
    /// <summary>Page bindings of the expert kernels (t0..t15). Pages stay small (<see cref="GpuMoeOptions.MaxPageBytes"/>)
    /// because Windows places each buffer whole: large ones may not find room in VRAM another process fragments, and
    /// then the whole buffer lives in system memory.</summary>
    public const int MaxPages = 16;

    /// <summary>Slot-table value of a pair the GPU skips (computed on the CPU).</summary>
    public const uint Skip = 0xFFFFFFFFu;

    private readonly GpuBufferRange[] _pages;

    public ExpertPages(IReadOnlyList<GpuBufferRange> pages, ulong slotStride, int slotsPerPage)
    {
        if (pages.Count is 0 or > MaxPages)
        {
            throw new ArgumentException($"{pages.Count} expert pages; 1 to {MaxPages} are bound", nameof(pages));
        }
        _pages = pages.ToArray();
        SlotStride = slotStride;
        SlotsPerPage = slotsPerPage;
    }

    public ulong SlotStride { get; }
    public int SlotsPerPage { get; }

    /// <summary>Pages actually backed by distinct buffers.</summary>
    public int Count => _pages.Length;

    /// <summary>One page holding every slot (resident experts of one layer).</summary>
    public static ExpertPages Single(GpuBufferRange page, ulong slotStride) => new([page], slotStride, int.MaxValue);

    /// <summary>The buffer bound at page <paramref name="i"/> (the last page past <see cref="Count"/>).</summary>
    public GpuBufferRange Page(int i) => _pages[Math.Min(i, _pages.Length - 1)];
}

/// <summary>GEMM dispatch shape: BM x BN output tile per thread group and the split-K factor (1 = none).</summary>
public readonly record struct GemmTile(int Bm, int Bn, int SplitK = 1);
