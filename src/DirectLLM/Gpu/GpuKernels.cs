using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

/// <summary>Typed entry points for the engine's HLSL kernels: each validates
/// shapes and the byte ranges the kernel will touch, picks its variant and
/// dispatch geometry, and records it into the device's open list. Weights stay
/// in the GGUF block layout. All activations are fp32, the KV cache fp16.</summary>
public sealed class GpuKernels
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

    /// <summary>Wrap every dispatch in a timestamp region named after the kernel
    /// (adds global UAV barriers; for profiling only).</summary>
    public bool Profile { get; set; }

    private GpuDevice.TimingScope Region(string name) => Profile ? _gpu.Time(name) : default;

    /// <summary>Weight types with GPU matvec/GEMM kernels.</summary>
    public static bool SupportsMatMul(GgmlType type) =>
        type is GgmlType.F32 or GgmlType.F16 or GgmlType.Q8_0 or GgmlType.Q4_K or GgmlType.Q6_K;

    /// <summary>Row length granularity per type (n_in must be a multiple).</summary>
    public static int RowGranularity(GgmlType type) => type switch
    {
        GgmlType.Q4_K or GgmlType.Q6_K => 256,
        _ => 32,
    };

    private static (string File, int Unit, int WType) MatVecInfo(GgmlType type) => type switch
    {
        GgmlType.F32 => ("matvec_f32.hlsl", 32, 0),
        GgmlType.F16 => ("matvec_f16.hlsl", 32, 1),
        GgmlType.Q8_0 => ("matvec_q8_0.hlsl", 32, 8),
        GgmlType.Q4_K => ("matvec_q4_k.hlsl", 64, 12),
        GgmlType.Q6_K => ("matvec_q6_k.hlsl", 64, 14),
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
        w.Require(bytes + WeightTailPadding, what + " weights (incl. tail padding)");
    }

    private static Dictionary<string, string> Defines(params (string Key, object Value)[] pairs) =>
        pairs.ToDictionary(p => p.Key, p => p.Value.ToString()!);

    /// <summary>y[o] (+)= sum_i W[o, i] x[i] for one token.</summary>
    public void MatVec(GgmlType type, GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, GpuBufferRange y,
        bool accumulate = false)
    {
        CheckWeight(type, w, nIn, nOut, "matvec");
        x.Require((ulong)nIn * 4, "matvec x");
        y.Require((ulong)nOut * 4, "matvec y");
        (string file, int unit, _) = MatVecInfo(type);
        int units = nIn / unit;
        // Spike defaults: 64 threads per row group, 4 rows per thread; short rows
        // (few work units) use fewer threads per row and several row groups.
        int tpr = units >= 64 ? 64 : units >= 32 ? 32 : 16;
        int rpg = 64 / tpr * (tpr < 64 ? 2 : 1);
        const int nr = 4;
        ComputeKernel kernel = _gpu.GetKernel(file, Defines(("TPR", tpr), ("NR", nr), ("RPG", rpg),
            ("ACC", accumulate ? 1 : 0)));
        int rowsPerGroup = rpg * nr;
        uint total = (uint)((nOut + rowsPerGroup - 1) / rowsPerGroup);
        uint gx = Math.Min(total, 65535u);
        uint gy = (total + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region($"matvec.{type}");
        _gpu.Dispatch(kernel, gx, gy, 1, [(uint)nIn, (uint)nOut, gx, 0u], [w, x], [y]);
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
        int bm = m <= 16 ? 16 : m <= 32 ? 32 : 64;
        int bn = m <= 32 ? 64 : 128;
        ComputeKernel kernel = _gpu.GetKernel("gemm.hlsl", Defines(("WTYPE", wtype), ("BM", bm), ("BN", bn),
            ("ACC", accumulate ? 1 : 0)));
        uint gx = (uint)((nOut + bn - 1) / bn);
        uint gy = (uint)((m + bm - 1) / bm);
        using GpuDevice.TimingScope region = Region($"gemm.{type}");
        _gpu.Dispatch(kernel, gx, gy, 1, [(uint)m, (uint)nOut, (uint)nIn], [w, x], [y]);
    }

    /// <summary>Matvec for one token, GEMM otherwise.</summary>
    public void MatMul(GgmlType type, GpuBufferRange w, int nIn, int nOut, GpuBufferRange x, int m,
        GpuBufferRange y, bool accumulate = false)
    {
        if (m == 1)
        {
            MatVec(type, w, nIn, nOut, x, y, accumulate);
        }
        else
        {
            Gemm(type, w, nIn, nOut, x, m, y, accumulate);
        }
    }

    /// <summary>Y[r] = rms_norm(X[row0 + r]) * w for r in [0, rows).</summary>
    public void RmsNorm(GpuBufferRange x, GpuBufferRange w, GpuBufferRange y, int rows, int dim, float eps,
        int row0 = 0)
    {
        if (dim % 4 != 0 || rows <= 0 || rows > 65535 || row0 < 0)
        {
            throw new ArgumentException($"rmsnorm: rows {rows}, dim {dim} (multiple of 4), row0 {row0}");
        }
        x.Require((ulong)(row0 + rows) * (ulong)dim * 4, "rmsnorm X");
        w.Require((ulong)dim * 4, "rmsnorm w");
        y.Require((ulong)rows * (ulong)dim * 4, "rmsnorm Y");
        using GpuDevice.TimingScope region = Region("rmsnorm");
        _gpu.Dispatch(_gpu.GetKernel("rmsnorm.hlsl"), (uint)rows, 1, 1,
            [(uint)dim, BitConverter.SingleToUInt32Bits(eps), (uint)row0], [x, w], [y]);
    }

    /// <summary>Per-head QK RMSNorm + NEOX RoPE for Q (in place, optionally
    /// rounded to fp16) and K, and the fp16 KV-cache store of K and V at slots
    /// [pos0, pos0 + n). <paramref name="norms"/> holds q_norm then k_norm
    /// (head_dim floats each); <paramref name="rope"/> is the [slot][head_dim]
    /// cos/sin table.</summary>
    public void QkNormRope(GpuBufferRange q, GpuBufferRange k, GpuBufferRange v, GpuBufferRange norms,
        GpuBufferRange rope, GpuBufferRange kCache, GpuBufferRange vCache, int n, int pos0, int nHead, int nKv,
        int hd, float eps, bool roundQ)
    {
        if (hd % 8 != 0 || hd > 512 || n <= 0 || n > 65535 || pos0 < 0)
        {
            throw new ArgumentException($"qk_norm_rope: head_dim {hd}, n {n}, pos0 {pos0}");
        }
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        ulong slots = (ulong)(pos0 + n);
        q.Require((ulong)n * qDim * 4, "Q");
        k.Require((ulong)n * kvDim * 4, "K");
        v.Require((ulong)n * kvDim * 4, "V");
        norms.Require((ulong)hd * 8, "q/k norm weights");
        rope.Require(slots * (ulong)hd * 4, "rope table");
        kCache.Require(slots * kvDim * 2, "K cache");
        vCache.Require(slots * kvDim * 2, "V cache");
        ComputeKernel kernel = _gpu.GetKernel("qk_norm_rope.hlsl", Defines(("HD", hd)));
        using GpuDevice.TimingScope region = Region("qk_norm_rope");
        _gpu.Dispatch(kernel, (uint)(nHead + 2 * nKv), (uint)n, 1,
            [(uint)nHead, (uint)nKv, (uint)pos0, BitConverter.SingleToUInt32Bits(eps), roundQ ? 1u : 0u,
                (uint)qDim, (uint)kvDim],
            [k, v, norms, rope], [q, kCache, vCache]);
    }

    /// <summary>Chunking of the attention key range for <paramref name="n"/>
    /// queries ending at slot <paramref name="lenMax"/>: enough chunks for
    /// parallelism in decode, bounded so n * heads * chunks partial results fit
    /// <paramref name="maxSlots"/>.</summary>
    public static (int ChunkLen, int Chunks) AttentionChunks(int lenMax, int n, int nHead, int maxSlots)
    {
        int byLength = (lenMax + 255) / 256;
        int byBudget = Math.Max(1, maxSlots / Math.Max(1, n * nHead));
        int chunks = Math.Clamp(byLength, 1, Math.Min(byBudget, 65535));
        int chunkLen = (lenMax + chunks - 1) / chunks;
        chunkLen = (chunkLen + AttentionTile - 1) / AttentionTile * AttentionTile;
        chunks = (lenMax + chunkLen - 1) / chunkLen;
        return (chunkLen, chunks);
    }

    /// <summary>Bytes of the attention partial-result buffer for a number of
    /// (token, head, chunk) slots.</summary>
    public static ulong AttentionPartialBytes(int slots, int hd) => (ulong)slots * (ulong)(hd + 2) * 4;

    /// <summary>Causal GQA attention of <paramref name="n"/> rotated queries at
    /// positions [pos0, pos0 + n) over the fp16 cache: out[t, h] =
    /// softmax(q k^T * scale) v. <paramref name="partials"/> is scratch of
    /// <see cref="AttentionPartialBytes"/> for <paramref name="maxSlots"/> slots.</summary>
    public void Attention(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache, GpuBufferRange output,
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
        (int chunkLen, int chunks) = AttentionChunks(lenMax, n, nHead, maxSlots);
        q.Require((ulong)n * qDim * 4, "attention Q");
        kCache.Require((ulong)lenMax * kvDim * 2, "K cache");
        vCache.Require((ulong)lenMax * kvDim * 2, "V cache");
        output.Require((ulong)n * qDim * 4, "attention out");
        GpuBufferRange part = partials.Require(AttentionPartialBytes(n * nHead * chunks, hd), "attention partials")
            .Slice(0, AttentionPartialBytes(n * nHead * chunks, hd));
        var defines = Defines(("HD", hd));
        float scale = 1.0f / MathF.Sqrt(hd);
        using GpuDevice.TimingScope region = Region("attention");
        _gpu.Dispatch(_gpu.GetKernel("attn.hlsl", defines), (uint)nHead, (uint)chunks, (uint)n,
            [(uint)nHead, (uint)(nHead / nKv), (uint)pos0, (uint)kvDim, (uint)qDim, (uint)chunkLen, (uint)chunks,
                BitConverter.SingleToUInt32Bits(scale)],
            [q, kCache, vCache], [part]);
        _gpu.Dispatch(_gpu.GetKernel("attn_combine.hlsl", defines), (uint)nHead, (uint)n, 1,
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
        _gpu.Dispatch(_gpu.GetKernel("silu_mul.hlsl"), gx, gy, 1, [(uint)count, gx], [u], [g]);
    }
}
