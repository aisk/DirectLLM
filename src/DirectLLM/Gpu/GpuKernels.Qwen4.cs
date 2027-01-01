using DirectLLM.Gguf;

namespace DirectLLM.Gpu;

/// <summary>A hyper-connection combine R[t][s] += Y[t] * 2 sigmoid(INJ[t * InjStride + InjOffset + s] / hc) that a
/// block of layer <see cref="Layer"/> left for the next fused mixer (<see cref="GpuKernels.HcPre"/>,
/// <see cref="GpuKernels.HcMixFused"/>) instead of running <see cref="GpuKernels.HcCombine"/> on its own.</summary>
internal sealed record HcPendingCombine(GpuBufferRange Y, GpuBufferRange Inject, int InjStride, int InjOffset, int Layer,
    int Tokens) : IPendingResidual
{
    /// <summary>Runs the combine on its own (<see cref="GpuKernels.HcCombine"/>) into the backend's residual.</summary>
    public void Apply(GpuBackend b) =>
        b.Kernels.HcCombine(Y, Inject, InjStride, InjOffset, b.Hidden, Tokens, b.Config.EmbeddingLength,
            b.Config.Qwen4!.HcCount);

    internal void Check(int n, int nEmbd, int hc)
    {
        if (n != Tokens || InjOffset < 0 || InjStride < InjOffset + hc)
        {
            throw new ArgumentException($"pending combine of {Tokens} tokens (inject {InjOffset}/{InjStride}) for {n}");
        }
        Y.Require((ulong)n * (ulong)nEmbd * 4, "pending combine Y");
        Inject.Require(((ulong)(n - 1) * (ulong)InjStride + (ulong)(InjOffset + hc)) * 4, "pending combine INJ");
    }
}

// GpuKernels: Qwen4 (qwen4exp) kernels: the hyper-connection mixer and combine, the QSA indexer (raw keys, pooled keys,
// queries, scores, selection) and sparse attention, and the PLE n-gram embedding's gate and dilated conv.
internal sealed partial class GpuKernels
{
    private ComputeKernel BuildQwen4(KernelKey k) => k.Id switch
    {
        KernelId.HcLo => _gpu.GetKernel("hc_lo.hlsl"),
        KernelId.HcMix => _gpu.GetKernel("hc_mix.hlsl"),
        KernelId.HcCombine => _gpu.GetKernel("hc_combine.hlsl"),
        // E = WAVE (0, 32 or 64)
        KernelId.HcPre => WaveKernel("hc_pre.hlsl", Defines(("WQ8", k.A), ("HC", k.B), ("BPT", k.C),
            ("RPG", HcPreRowsPerGroup), ("PENDING", k.D)), k.E),
        KernelId.HcMixFused => _gpu.GetKernel("hc_mixf.hlsl", Defines(("WQ8", k.A), ("HC", k.B), ("TPR", k.C),
            ("PENDING", k.D))),
        KernelId.MoeCombineHc => _gpu.GetKernel("moe_combine.hlsl", Defines(("HC", k.A))),
        KernelId.QsaStore => _gpu.GetKernel("qsa_store.hlsl", Defines(("D", k.A))),
        KernelId.QsaPool => _gpu.GetKernel("qsa_pool.hlsl", Defines(("D", k.A), ("ROPE", k.B))),
        KernelId.QsaQuery => _gpu.GetKernel("qsa_query.hlsl", Defines(("D", k.A), ("ROPE", k.B))),
        KernelId.QsaScore => _gpu.GetKernel("qsa_score.hlsl", Defines(("D", k.A), ("H", k.B), ("TT", k.C),
            ("PT", k.D))),
        KernelId.QsaSelect => _gpu.GetKernel("qsa_select.hlsl"),
        KernelId.PleGate => _gpu.GetKernel("ple_gate.hlsl"),
        KernelId.PleConv => _gpu.GetKernel("ple_conv.hlsl", Defines(("K", k.A), ("DIL", k.B), ("ROUND", k.C))),
        _ => BuildVision(k),
    };

    private static uint Bits(float f) => BitConverter.SingleToUInt32Bits(f);

    /// <summary>Shape limits of the QSA kernels (qsa_*.hlsl): power-of-two indexer head dims in
    /// [<see cref="QsaMinIndexerDim"/>, <see cref="QsaMaxIndexerDim"/>], at most <see cref="QsaMaxIndexerHeads"/>
    /// indexer heads (qsa_score keeps one score per head in registers).</summary>
    public const int QsaMinIndexerDim = 32, QsaMaxIndexerDim = 512, QsaMaxIndexerHeads = 8;

    /// <summary>Shape limits of ple_conv.hlsl: 2 to <see cref="PleMaxConvKernel"/> taps and a history of at most
    /// <see cref="PleMaxConvHistory"/> inputs per channel.</summary>
    public const int PleMaxConvKernel = 8, PleMaxConvHistory = 64;

    /// <summary>Whether the QSA kernels cover an indexer head dim.</summary>
    public static bool QsaSupportsIndexerDim(int d) =>
        d >= QsaMinIndexerDim && d <= QsaMaxIndexerDim && System.Numerics.BitOperations.IsPow2(d);

    // ------------------------------------------------------------ hyper-connections

    /// <summary>LO[t][j] = silu(D[t * dStride + j] / hc) for <paramref name="n"/> tokens and j &lt; lr.</summary>
    public void HcLo(GpuBufferRange d, int dStride, GpuBufferRange lo, int n, int lr, int hc)
    {
        if (n <= 0 || lr <= 0 || dStride < lr || hc <= 0)
        {
            throw new ArgumentException($"hc_lo: n {n}, lr {lr}, stride {dStride}, hc {hc}");
        }
        d.Require(((ulong)(n - 1) * (ulong)dStride + (ulong)lr) * 4, "hc_lo D");
        lo.Require((ulong)n * (ulong)lr * 4, "hc_lo LO");
        uint count = (uint)(n * lr);
        (uint gx, uint gy) = Grid2((count + 255) / 256);
        using GpuDevice.TimingScope region = Region("hc_lo");
        _gpu.Dispatch(Kernel(KernelId.HcLo), gx, gy, 1, [count, (uint)lr, (uint)dStride, Bits(1.0f / hc), gx], [d],
            [lo]);
    }

    /// <summary>M[t][i] = mean_s XN[t][s][i] * sigmoid(G[t][s][i]): the mixed block input of <paramref name="n"/>
    /// tokens.</summary>
    public void HcMix(GpuBufferRange xn, GpuBufferRange g, GpuBufferRange m, int n, int nEmbd, int hc)
    {
        if (n <= 0 || nEmbd % 4 != 0 || hc <= 0)
        {
            throw new ArgumentException($"hc_mix: n {n}, n_embd {nEmbd}, hc {hc}");
        }
        ulong wide = (ulong)n * (ulong)hc * (ulong)nEmbd * 4;
        xn.Require(wide, "hc_mix XN");
        g.Require(wide, "hc_mix G");
        m.Require((ulong)n * (ulong)nEmbd * 4, "hc_mix M");
        uint count = (uint)(n * nEmbd);
        (uint gx, uint gy) = Grid2((count / 4 + 255) / 256);
        using GpuDevice.TimingScope region = Region("hc_mix");
        _gpu.Dispatch(Kernel(KernelId.HcMix), gx, gy, 1, [count, (uint)nEmbd, (uint)hc, Bits(1.0f / hc), gx], [xn, g],
            [m]);
    }

    /// <summary>R[t][s] += Y[t] * 2 sigmoid(INJ[t * injStride + injOffset + s] / hc) for <paramref name="n"/>
    /// tokens.</summary>
    public void HcCombine(GpuBufferRange y, GpuBufferRange inj, int injStride, int injOffset, GpuBufferRange r, int n,
        int nEmbd, int hc)
    {
        if (n <= 0 || n > 65535 || nEmbd % 4 != 0 || hc <= 0 || injOffset < 0 || injStride < injOffset + hc)
        {
            throw new ArgumentException($"hc_combine: n {n}, n_embd {nEmbd}, hc {hc}, inject {injOffset}/{injStride}");
        }
        y.Require((ulong)n * (ulong)nEmbd * 4, "hc_combine Y");
        inj.Require(((ulong)(n - 1) * (ulong)injStride + (ulong)(injOffset + hc)) * 4, "hc_combine INJ");
        r.Require((ulong)n * (ulong)hc * (ulong)nEmbd * 4, "hc_combine R");
        using GpuDevice.TimingScope region = Region("hc_combine");
        _gpu.Dispatch(Kernel(KernelId.HcCombine), (uint)((nEmbd / 4 + 255) / 256), (uint)n, 1,
            [(uint)nEmbd, (uint)hc, (uint)injStride, (uint)injOffset, Bits(1.0f / hc)], [y, inj], [r]);
    }

    /// <summary>Rows of the merged down + inject matrix per group of hc_pre.hlsl. Each group reads its token's
    /// residual and the norm weights from L2, so fewer, larger groups read less: on Qwen4-35B-A3B's mixer (260 x 8192
    /// Q8_0) 8 rows beat 4 and 16 (RX 6800, cold weights: 10.0, 11.3 and 14.6 us with the timing region).</summary>
    private const int HcPreRowsPerGroup = 8;

    /// <summary>Most streams the fused mixer kernels take (hc_pre keeps one sum of squares per stream).</summary>
    public const int HcFusedMaxStreams = 8;

    /// <summary>Whether the fused mixer kernels (<see cref="HcPre"/>, <see cref="HcMixFused"/>) cover a mixer: F32
    /// or Q8_0 matrices (Qwen4-35B-A3B's are Q8_0), rows of a multiple of 32, a low rank of at most 1024 in multiples
    /// of 32 whose up rows split evenly over a group, and at most <see cref="HcFusedMaxStreams"/> streams.</summary>
    public static bool HcFusedSupports(GgmlType down, GgmlType up, int nEmbd, int hc, int lr)
    {
        if (down is not (GgmlType.F32 or GgmlType.Q8_0) || up is not (GgmlType.F32 or GgmlType.Q8_0) ||
            nEmbd % 32 != 0 || hc < 1 || hc > HcFusedMaxStreams || lr < 32 || lr % 32 != 0 || lr > 1024)
        {
            return false;
        }
        int rows = 256 / HcMixThreadsPerRow(lr);
        return rows % hc == 0 && nEmbd % (rows / hc) == 0;
    }

    /// <summary>Threads per up row of hc_mixf.hlsl: one per 32-wide block, at most 8.</summary>
    private static int HcMixThreadsPerRow(int lr) =>
        Math.Min(8, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)(lr / 32)));

    /// <summary>The fused front half of the mixer (hc_pre.hlsl): the per-stream RMSNorm of the residual
    /// <paramref name="r"/> and the merged down + inject projection into D [n][rows], and the per-stream norm scales
    /// into SCALE [n][hc]. With <paramref name="pending"/> the residual is first combined with the previous block's
    /// output, as <see cref="HcCombine"/> would (<see cref="HcMixFused"/> stores the combined residual).</summary>
    public void HcPre(GpuBufferRange r, GpuBufferRange gamma, GgmlType type, GpuBufferRange w, int rows,
        GpuBufferRange d, GpuBufferRange scale, int n, int nEmbd, int hc, float eps, HcPendingCombine? pending)
    {
        if (n <= 0 || n > 65535 || nEmbd % 32 != 0 || hc < 1 || hc > HcFusedMaxStreams || rows <= 0 ||
            type is not (GgmlType.F32 or GgmlType.Q8_0))
        {
            throw new ArgumentException($"hc_pre: n {n}, n_embd {nEmbd}, hc {hc}, rows {rows}, {type}");
        }
        int width = hc * nEmbd;
        CheckWeight(type, w, width, rows, "hc_pre");
        r.Require((ulong)n * (ulong)width * 4, "hc_pre R");
        gamma.Require((ulong)width * 4, "hc_pre gamma");
        d.Require((ulong)n * (ulong)rows * 4, "hc_pre D");
        scale.Require((ulong)n * (ulong)hc * 4, "hc_pre SCALE");
        pending?.Check(n, nEmbd, hc);
        int bpt = (width / 32 + 255) / 256;
        using GpuDevice.TimingScope region = Region("hc_pre");
        _gpu.Dispatch(Kernel(KernelId.HcPre, type == GgmlType.Q8_0 ? 1 : 0, hc, bpt, pending is null ? 0 : 1,
            (int)WaveReduction),
            (uint)((rows + HcPreRowsPerGroup - 1) / HcPreRowsPerGroup), (uint)n, 1,
            [(uint)nEmbd, (uint)rows, Bits(eps), Bits(1.0f / hc), (uint)(pending?.InjStride ?? 0),
                (uint)(pending?.InjOffset ?? 0)],
            [r, gamma, w, pending?.Y ?? r, pending?.Inject ?? r], [d, scale]);
    }

    /// <summary>The fused back half of the mixer (hc_mixf.hlsl): lo = silu(D / hc), the up projection, and the mix
    /// M[t] = mean_s xn[t][s] * sigmoid(W_up[s] . lo[t]) with xn formed from <paramref name="r"/> and the scales of
    /// <see cref="HcPre"/>. With <paramref name="pending"/> it stores the combined residual back into
    /// <paramref name="r"/>.</summary>
    public void HcMixFused(GpuBufferRange d, int dStride, GgmlType type, GpuBufferRange up, GpuBufferRange gamma,
        GpuBufferRange scale, GpuBufferRange m, GpuBufferRange r, int n, int nEmbd, int hc, int lr,
        HcPendingCombine? pending)
    {
        if (n <= 0 || n > 65535 || !HcFusedSupports(type, type, nEmbd, hc, lr) || dStride < lr)
        {
            throw new ArgumentException($"hc_mixf: n {n}, n_embd {nEmbd}, hc {hc}, lr {lr}, stride {dStride}, {type}");
        }
        int width = hc * nEmbd, tpr = HcMixThreadsPerRow(lr), dpg = 256 / tpr / hc;
        CheckWeight(type, up, lr, width, "hc_mixf");
        d.Require(((ulong)(n - 1) * (ulong)dStride + (ulong)lr) * 4, "hc_mixf D");
        gamma.Require((ulong)width * 4, "hc_mixf gamma");
        scale.Require((ulong)n * (ulong)hc * 4, "hc_mixf SCALE");
        m.Require((ulong)n * (ulong)nEmbd * 4, "hc_mixf M");
        r.Require((ulong)n * (ulong)width * 4, "hc_mixf R");
        pending?.Check(n, nEmbd, hc);
        using GpuDevice.TimingScope region = Region("hc_mixf");
        _gpu.Dispatch(Kernel(KernelId.HcMixFused, type == GgmlType.Q8_0 ? 1 : 0, hc, tpr, pending is null ? 0 : 1),
            (uint)(nEmbd / dpg), (uint)n, 1,
            [(uint)nEmbd, (uint)lr, (uint)dStride, Bits(1.0f / hc), (uint)(pending?.InjStride ?? 0),
                (uint)(pending?.InjOffset ?? 0)],
            [d, up, gamma, scale, pending?.Y ?? gamma, pending?.Inject ?? gamma], [m, r]);
    }

    /// <summary><see cref="MoeCombine"/> with the hyper-connection combine fused in (ds4 moe_reduce):
    /// R[t][s] += (Y[t] + sum_j w D (+ E[t])) * 2 sigmoid(INJ[t * injStride + injOffset + s] / hc). Y (the shared
    /// expert's output, or zeros) is read, not written.</summary>
    public void MoeCombineHc(GpuBufferRange d, GpuBufferRange weights, GpuBufferRange table, GpuBufferRange? extra,
        GpuBufferRange y, GpuBufferRange inj, int injStride, int injOffset, GpuBufferRange r, int n, int nEmbd, int k,
        int hc)
    {
        if (n <= 0 || n > 65535 || nEmbd % 4 != 0 || k <= 0 || hc < 1 || hc > HcFusedMaxStreams || injOffset < 0 ||
            injStride < injOffset + hc)
        {
            throw new ArgumentException($"moe_combine hc: n {n}, n_embd {nEmbd}, k {k}, hc {hc}");
        }
        ulong pairs = (ulong)n * (ulong)k;
        d.Require(pairs * (ulong)nEmbd * 4, "moe_combine D");
        weights.Require(pairs * 4, "moe_combine weights");
        table.Require(pairs * 4, "moe_combine slots");
        extra?.Require((ulong)n * (ulong)nEmbd * 4, "moe_combine E");
        y.Require((ulong)n * (ulong)nEmbd * 4, "moe_combine Y");
        inj.Require(((ulong)(n - 1) * (ulong)injStride + (ulong)(injOffset + hc)) * 4, "moe_combine INJ");
        r.Require((ulong)n * (ulong)hc * (ulong)nEmbd * 4, "moe_combine R");
        using GpuDevice.TimingScope region = Region("moe_combine");
        _gpu.Dispatch(Kernel(KernelId.MoeCombineHc, hc), (uint)((nEmbd / 4 + 255) / 256), (uint)n, 1,
            [(uint)nEmbd, (uint)k, extra is null ? 0u : 1u, (uint)injStride, (uint)injOffset, Bits(1.0f / hc)],
            [d, weights, table, extra ?? weights, y, inj], [r]);
    }

    // ------------------------------------------------------------ QSA indexer

    private static void CheckIndexerDim(int d, int ropeDims)
    {
        if (!QsaSupportsIndexerDim(d) || ropeDims < 2 || ropeDims > d ||
            ropeDims % 2 != 0)
        {
            throw new ArgumentException(
                $"QSA indexer: head dim {d} (a power of two from {QsaMinIndexerDim} to {QsaMaxIndexerDim}), rope {ropeDims}");
        }
    }

    /// <summary>RAW[pos0 + t] = fp16(K[t]) for <paramref name="n"/> tokens (raw indexer keys).</summary>
    public void QsaStore(GpuBufferRange k, GpuBufferRange raw, int n, int pos0, int d)
    {
        CheckIndexerDim(d, 2);
        if (n <= 0 || n > 65535 || pos0 < 0)
        {
            throw new ArgumentException($"qsa_store: n {n}, pos0 {pos0}");
        }
        k.Require((ulong)n * (ulong)d * 4, "qsa_store K");
        raw.Require((ulong)(pos0 + n) * (ulong)d * 2, "qsa_store RAW");
        using GpuDevice.TimingScope region = Region("qsa_store");
        _gpu.Dispatch(Kernel(KernelId.QsaStore, d), (uint)n, 1, 1, [(uint)pos0], [k], [raw]);
    }

    /// <summary>The pooled keys of pools [pool0, pool0 + count): fp16(rope(rms_norm(mean of the pool's raw keys) *
    /// kNorm, the pool's first position)).</summary>
    public void QsaPool(GpuBufferRange raw, GpuBufferRange kNorm, GpuBufferRange rope, GpuBufferRange pooled,
        int pool0, int count, int ratio, int d, int ropeDims, float eps)
    {
        CheckIndexerDim(d, ropeDims);
        if (count <= 0 || count > 65535 || pool0 < 0 || ratio < 1)
        {
            throw new ArgumentException($"qsa_pool: pools {pool0}+{count}, ratio {ratio}");
        }
        ulong end = (ulong)(pool0 + count);
        raw.Require(end * (ulong)ratio * (ulong)d * 2, "qsa_pool RAW");
        kNorm.Require((ulong)d * 4, "qsa_pool k_norm");
        rope.Require(((end - 1) * (ulong)ratio + 1) * (ulong)ropeDims * 4, "qsa_pool rope");
        pooled.Require(end * (ulong)d * 2, "qsa_pool POOLED");
        using GpuDevice.TimingScope region = Region("qsa_pool");
        _gpu.Dispatch(Kernel(KernelId.QsaPool, d, ropeDims), (uint)count, 1, 1, [(uint)pool0, (uint)ratio, Bits(eps)],
            [raw, kNorm, rope], [pooled]);
    }

    /// <summary>Indexer queries in place: Q[t][h] = rope(rms_norm(Q[t][h]) * qNorm, pos0 + t).</summary>
    public void QsaQuery(GpuBufferRange q, GpuBufferRange qNorm, GpuBufferRange rope, int n, int pos0, int heads,
        int d, int ropeDims, float eps)
    {
        CheckIndexerDim(d, ropeDims);
        if (n <= 0 || n > 65535 || heads <= 0 || heads > 65535 || pos0 < 0)
        {
            throw new ArgumentException($"qsa_query: n {n}, heads {heads}, pos0 {pos0}");
        }
        q.Require((ulong)n * (ulong)heads * (ulong)d * 4, "qsa_query Q");
        qNorm.Require((ulong)d * 4, "qsa_query q_norm");
        rope.Require((ulong)(pos0 + n) * (ulong)ropeDims * 4, "qsa_query rope");
        using GpuDevice.TimingScope region = Region("qsa_query");
        _gpu.Dispatch(Kernel(KernelId.QsaQuery, d, ropeDims), (uint)heads, (uint)n, 1,
            [(uint)heads, (uint)pos0, Bits(eps)], [qNorm, rope], [q]);
    }

    /// <summary>S[t][p] = sum_h relu(Q[t][h] . POOLED[p]) * scale for the pools token t sees
    /// (p &lt; (pos0 + t + 1) / ratio); S rows are <paramref name="stride"/> floats.</summary>
    public void QsaScore(GpuBufferRange q, GpuBufferRange pooled, GpuBufferRange s, int n, int pos0, int ratio,
        int heads, int d, int stride, float scale)
    {
        CheckIndexerDim(d, 2);
        int maxVisible = (pos0 + n) / ratio;
        if (n <= 0 || n > 65535 || heads <= 0 || heads > QsaMaxIndexerHeads || ratio < 1 || stride < maxVisible || maxVisible <= 0)
        {
            throw new ArgumentException($"qsa_score: n {n}, heads {heads}, ratio {ratio}, stride {stride}");
        }
        q.Require((ulong)n * (ulong)heads * (ulong)d * 4, "qsa_score Q");
        pooled.Require((ulong)maxVisible * (ulong)d * 2, "qsa_score POOLED");
        s.Require((ulong)n * (ulong)stride * 4, "qsa_score S");
        (int tt, int pt) = QsaScoreTile(n, heads);
        int pools = 64 * pt;
        using GpuDevice.TimingScope region = Region("qsa_score");
        _gpu.Dispatch(Kernel(KernelId.QsaScore, d, heads, tt, pt), (uint)((maxVisible + pools - 1) / pools),
            (uint)((n + tt - 1) / tt), 1, [(uint)pos0, (uint)ratio, (uint)stride, Bits(scale), (uint)n], [q, pooled],
            [s]);
    }

    /// <summary>Tokens per group and pools per thread of qsa_score.hlsl: each pooled key a thread loads serves TT
    /// tokens, and a thread keeps PT x TT x heads dot products (at most 128) in registers. A batch of fewer tokens
    /// than a tile (decode) scores a token per group. 4 x 2 at Qwen4's 4 heads of 128: 2.8 ms for 1024 tokens over
    /// 25K pools on the RX 6800 (9.4 TFLOP/s), against 7.0 ms a token and a pool per thread (8.9 ms with the queries
    /// in groupshared memory); 8 x 2 and 8 x 3 3.2 ms, 8 x 4 3.4 ms, 8 x 1 4.3 ms, 4 x 4 5.2 ms.</summary>
    internal (int Tokens, int Pools) QsaScoreTile(int n, int heads)
    {
        int tt = Math.Clamp(QsaScoreTokens, 1, Math.Max(1, 32 / heads));
        int pt = Math.Clamp(QsaScorePools, 1, Math.Max(1, 128 / (tt * heads)));
        return n < tt ? (1, 1) : (tt, pt);
    }

    /// <summary>Requested tokens per group of qsa_score.hlsl (tests try other tiles).</summary>
    internal int QsaScoreTokens { get; set; } = 4;

    /// <summary>Requested pools per thread of qsa_score.hlsl.</summary>
    internal int QsaScorePools { get; set; } = 2;

    /// <summary>Cells per token of a QSA selection: <paramref name="top"/> pools of <paramref name="ratio"/> plus the
    /// incomplete pool (at most ratio - 1 cells).</summary>
    public static int QsaSelectionStride(int top, int ratio) => top * ratio + ratio - 1;

    /// <summary>Per token, the cells it attends to into SEL [n][selStride] (ascending) and their count into CNT [n]:
    /// all of [0, pos] while it sees at most <paramref name="top"/> pools, else the top pools by score (ties keep the
    /// lower pool) expanded to their cells, then the incomplete pool. Reads the scores of
    /// <see cref="QsaScore"/>.</summary>
    public void QsaSelect(GpuBufferRange s, GpuBufferRange sel, GpuBufferRange cnt, int n, int pos0, int ratio,
        int top, int stride, int selStride)
    {
        // A dense token writes pos + 1 <= (top + 1) * ratio - 1 cells, which is the selection stride; a sparse one
        // reads the scores of its (pos + 1) / ratio pools.
        bool sparse = (pos0 + n) / ratio > top;
        if (n <= 0 || n > 65535 || ratio < 1 || top < 1 || pos0 < 0 || selStride < QsaSelectionStride(top, ratio) ||
            (sparse && stride < (pos0 + n) / ratio))
        {
            throw new ArgumentException($"qsa_select: n {n}, ratio {ratio}, top {top}, strides {stride}/{selStride}");
        }
        s.Require((ulong)n * (ulong)Math.Max(1, stride) * 4, "qsa_select S");
        sel.Require((ulong)n * (ulong)selStride * 4, "qsa_select SEL");
        cnt.Require((ulong)n * 4, "qsa_select CNT");
        using GpuDevice.TimingScope region = Region("qsa_select");
        _gpu.Dispatch(Kernel(KernelId.QsaSelect), (uint)n, 1, 1,
            [(uint)pos0, (uint)ratio, (uint)top, (uint)stride, (uint)selStride], [s], [sel, cnt]);
    }

    /// <summary>Whether <see cref="SparseAttention"/> runs through attn_group.hlsl SPARSE (one group per KV head:
    /// each selected K/V row read once for its query heads; 4 or 8 query heads per KV head, head_dim 128 or 256)
    /// rather than attn.hlsl SPARSE (one group per query head, and always over quantized rows). Off: for tests.</summary>
    public bool SparseGroupAttention { get; set; } = true;

    /// <summary>GQA attention of <paramref name="n"/> rotated queries over the cells each one selected
    /// (<see cref="QsaSelect"/>: SEL [n][selStride], CNT [n]), split into chunks of the selection and merged like
    /// <see cref="Attention"/>. Long batches run as several token slices within <see cref="AttentionWorkBudget"/>.</summary>
    public void SparseAttention(GpuBufferRange q, GpuBufferRange kCache, GpuBufferRange vCache, GpuBufferRange sel,
        GpuBufferRange cnt, int selStride, GpuBufferRange output, GpuBufferRange partials, int maxSlots, int n,
        int nHead, int nKv, int hd, int capacity)
    {
        if (hd is not (64 or 128 or 256) || nHead % nKv != 0 || n <= 0 || n > 65535 || selStride <= 0)
        {
            throw new ArgumentException($"sparse attention: head_dim {hd} (64/128/256), heads {nHead}/{nKv}, n {n}");
        }
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        q.Require((ulong)n * qDim * 4, "attention Q");
        (ulong kRow, ulong vRow) = KvRowBytes(nKv, hd);
        kCache.Require((ulong)capacity * kRow, "K cache");
        vCache.Require((ulong)capacity * vRow, "V cache");
        sel.Require((ulong)n * (ulong)selStride * 4, "attention SEL");
        cnt.Require((ulong)n * 4, "attention CNT");
        output.Require((ulong)n * qDim * 4, "attention out");
        float scale = 1.0f / MathF.Sqrt(hd);
        // Per GQA group (attn_group.hlsl); decode cuts the selection into finer chunks for parallelism
        // (GroupedAttentionChunks).
        bool grouped = SparseGroupAttention && !Paths.QuantizedKv && GroupedShape(nHead, nKv, hd);
        int perSlice = (int)Math.Clamp(AttentionWorkBudget / Math.Max(1L, (long)selStride * nHead), 1, n);
        int passes = 0;
        RotateHeads(Paths.Kv.K, q, n, nHead, hd);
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
            (int chunkLen, int chunks) = grouped
                ? GroupedAttentionChunks(selStride, count, nHead, nKv, maxSlots)
                : AttentionChunks(selStride, count, nHead, maxSlots);
            if ((long)count * nHead > maxSlots)
            {
                throw new ArgumentException($"attention: {count} tokens x {nHead} heads exceed {maxSlots} partial slots");
            }
            GpuBufferRange part = partials.Require(AttentionPartialBytes(count * nHead * chunks, hd), "attention partials")
                .Slice(0, AttentionPartialBytes(count * nHead * chunks, hd));
            ulong qOff = (ulong)t0 * qDim * 4;
            GpuBufferRange[] inputs =
            [
                q.Slice(qOff, (ulong)count * qDim * 4), kCache, vCache,
                sel.Slice((ulong)t0 * (ulong)selStride * 4, (ulong)count * (ulong)selStride * 4),
                cnt.Slice((ulong)t0 * 4, (ulong)count * 4),
            ];
            using (GpuDevice.TimingScope region = Region("attention.sparse"))
            {
                if (grouped)
                {
                    _gpu.Dispatch(GroupedKernel(hd, nHead / nKv, AttentionKeys.Sparse), (uint)nKv, (uint)chunks,
                        (uint)count,
                        [(uint)nHead, (uint)kvDim, (uint)qDim, (uint)chunkLen, (uint)chunks, Bits(scale),
                            (uint)selStride, 0u], inputs, [part]);
                }
                else
                {
                    _gpu.Dispatch(PerHeadKernel(hd, AttentionKeys.Sparse), (uint)nHead, (uint)chunks, (uint)count,
                        [(uint)nHead, (uint)(nHead / nKv), 0u, (uint)kvDim, (uint)qDim, (uint)chunkLen,
                            (uint)chunks, Bits(scale), (uint)selStride], inputs, [part]);
                }
                _gpu.Dispatch(Kernel(KernelId.AttnCombine, hd), (uint)nHead, (uint)count, 1,
                    [(uint)nHead, (uint)chunks, (uint)qDim], [part], [output.Slice(qOff, (ulong)count * qDim * 4)]);
            }
            passes++;
        }
        LastAttentionPasses = passes;
        RotateHeads(Paths.Kv.V, output, n, nHead, hd);
    }

    // ------------------------------------------------------------ PLE n-gram embedding

    /// <summary>The PLE gate per (stream, token): GATED = VALUE * gate(KEY, R), NORMED = rms_norm(GATED) * g_conv
    /// (<paramref name="gammas"/> = [key | query | conv] norms, [3][hc][n_embd]).</summary>
    public void PleGate(GpuBufferRange r, GpuBufferRange key, GpuBufferRange value, GpuBufferRange gammas,
        GpuBufferRange gated, GpuBufferRange normed, int n, int nEmbd, int hc, float eps)
    {
        if (n <= 0 || n > 65535 || nEmbd % 4 != 0 || hc <= 0 || hc > 65535)
        {
            throw new ArgumentException($"ple_gate: n {n}, n_embd {nEmbd}, hc {hc}");
        }
        ulong wide = (ulong)n * (ulong)hc * (ulong)nEmbd * 4;
        r.Require(wide, "ple_gate R");
        key.Require(wide, "ple_gate KEY");
        value.Require((ulong)n * (ulong)nEmbd * 4, "ple_gate VALUE");
        gammas.Require(3UL * (ulong)hc * (ulong)nEmbd * 4, "ple_gate gammas");
        gated.Require(wide, "ple_gate GATED");
        normed.Require(wide, "ple_gate NORMED");
        using GpuDevice.TimingScope region = Region("ple_gate");
        _gpu.Dispatch(Kernel(KernelId.PleGate), (uint)hc, (uint)n, 1, [(uint)nEmbd, (uint)hc, Bits(eps)],
            [r, key, value, gammas], [gated, normed]);
    }

    /// <summary>The dilated PLE conv over <paramref name="n"/> tokens and the residual add:
    /// R[t][c] += GATED[t][c] + silu(conv(NORMED)[t][c]), with the history [(kernel - 1) x dilation][channels] moved
    /// on in place. <paramref name="roundInputs"/>: an F16 kernel, whose inputs llama.cpp rounds to fp16.</summary>
    public void PleConv(GpuBufferRange normed, GpuBufferRange gated, GpuBufferRange taps, GpuBufferRange r,
        GpuBufferRange history, int n, int channels, int kernel, int dilation, bool roundInputs)
    {
        if (n <= 0 || channels <= 0 || kernel < 2 || kernel > PleMaxConvKernel || dilation < 1 ||
            (kernel - 1) * dilation > PleMaxConvHistory)
        {
            throw new ArgumentException($"ple_conv: n {n}, channels {channels}, kernel {kernel}, dilation {dilation}");
        }
        ulong rows = (ulong)n * (ulong)channels * 4;
        normed.Require(rows, "ple_conv NORMED");
        gated.Require(rows, "ple_conv GATED");
        taps.Require((ulong)channels * (ulong)kernel * 4, "ple_conv taps");
        r.Require(rows, "ple_conv R");
        history.Require((ulong)(kernel - 1) * (ulong)dilation * (ulong)channels * 4, "ple_conv history");
        (uint gx, uint gy) = Grid2((uint)((channels + 63) / 64));
        using GpuDevice.TimingScope region = Region("ple_conv");
        _gpu.Dispatch(Kernel(KernelId.PleConv, kernel, dilation, roundInputs ? 1 : 0), gx, gy, 1,
            [(uint)channels, (uint)n, gx], [normed, gated, taps], [r, history]);
    }
}
