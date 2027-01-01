namespace DirectLLM.Gpu;

// GpuKernels: Qwen3.5 (qwen35) kernels: the Gated DeltaNet layer (conv, prologue, delta rule, gated norm) and the
// gated full-attention prologue and output gate.
internal sealed partial class GpuKernels
{
    /// <summary>Threads per state column of the recurrent delta-rule kernel (gdn_recurrent.hlsl LANES;
    /// <see cref="KernelPaths.GdnLanes"/>). A head dim the value does not divide runs with 4.</summary>
    public int GdnLanes => Paths.GdnLanes;

    private static bool LanesFit(int lanes, int d) =>
        lanes is 1 or 2 or 4 or 8 or 16 && d % (4 * lanes) == 0 && d % (128 / lanes) == 0;

    private static (uint X, uint Y) Grid2(uint groups)
    {
        uint gx = Math.Min(groups, 65535u);
        return (gx, (groups + gx - 1) / gx);
    }

    /// <summary>Zeroes <paramref name="range"/> (a multiple of 16 bytes).</summary>
    public void Zero(GpuBufferRange range)
    {
        using GpuDevice.TimingScope region = Region("zero");
        ZeroFill(range);
    }

    /// <summary>Causal depthwise conv1d + SiLU of <paramref name="n"/> tokens over <paramref name="channels"/>
    /// channels (X rows <paramref name="xStride"/> floats apart, channel c at c), with the rolling history
    /// [(kernel - 1) x channels] updated in place; Y = [n x channels].</summary>
    public void GdnConv(GpuBufferRange x, int xStride, GpuBufferRange taps, GpuBufferRange history, GpuBufferRange y,
        int n, int channels, int kernel)
    {
        if (n <= 0 || channels <= 0 || kernel is < 2 or > 8 || xStride < channels)
        {
            throw new ArgumentException($"gdn_conv: n {n}, channels {channels}, kernel {kernel}, stride {xStride}");
        }
        x.Require(((ulong)(n - 1) * (ulong)xStride + (ulong)channels) * 4, "gdn_conv X");
        taps.Require((ulong)channels * (ulong)kernel * 4, "gdn_conv taps");
        history.Require((ulong)(kernel - 1) * (ulong)channels * 4, "gdn_conv history");
        y.Require((ulong)n * (ulong)channels * 4, "gdn_conv Y");
        (uint gx, uint gy) = Grid2((uint)((channels + 63) / 64));
        using GpuDevice.TimingScope region = Region("gdn_conv");
        _gpu.Dispatch(Kernel(KernelId.GdnConv, kernel), gx, gy, 1, [(uint)n, (uint)channels, (uint)xStride, gx],
            [x, taps], [history, y]);
    }

    /// <summary>L2 norm of the q and k heads of the conv output (in place) and the gates of every value head:
    /// GB = [n x hv] g, then [n x hv] beta, from BA (fused rows [beta | alpha], or [n x hv] beta then alpha) and
    /// <paramref name="parameters"/> = [dt_bias (hv) | ssm_a (hv)].</summary>
    public void GdnPrep(GpuBufferRange ba, bool fused, GpuBufferRange parameters, GpuBufferRange conv,
        GpuBufferRange gb, int n, int hk, int hv, int d, int channels, float eps)
    {
        if (n <= 0 || n > 65535 || hk <= 0 || hv <= 0 || d <= 0 || d % 4 != 0 || channels < 2 * hk * d)
        {
            throw new ArgumentException($"gdn_prep: n {n}, heads {hk}/{hv}, d {d}, channels {channels}");
        }
        ba.Require((ulong)n * (ulong)hv * 8, "gdn_prep BA");
        parameters.Require((ulong)hv * 8, "gdn_prep parameters");
        conv.Require(((ulong)(n - 1) * (ulong)channels + 2UL * (ulong)hk * (ulong)d) * 4, "gdn_prep conv");
        gb.Require((ulong)n * (ulong)hv * 8, "gdn_prep GB");
        using GpuDevice.TimingScope region = Region("gdn_prep");
        _gpu.Dispatch(Kernel(KernelId.GdnPrep, d), (uint)(2 * hk + 1), (uint)n, 1,
            [(uint)n, (uint)hk, (uint)hv, (uint)channels, BitConverter.SingleToUInt32Bits(eps), fused ? 1u : 0u],
            [ba, parameters], [conv, gb]);
    }

    /// <summary>The gated delta rule over <paramref name="n"/> tokens, token by token, for every value head:
    /// reads q | k | v from the conv output rows and g / beta from GB (<see cref="GdnPrep"/>), updates the state
    /// [hv x d x d] (row j = S[:, j]) in place and writes O = [n x hv * d] (scaled by 1/sqrt(d)).
    /// <paramref name="betaOffset"/>: floats from <paramref name="gb"/> to the first token's beta, when the tokens are
    /// a part of the batch GB was computed for (default n * hv).</summary>
    public void GdnRecurrent(GpuBufferRange conv, GpuBufferRange gb, GpuBufferRange state, GpuBufferRange o, int n,
        int hk, int hv, int d, int channels, int betaOffset = -1)
    {
        if (betaOffset < 0)
        {
            betaOffset = n * hv;
        }
        int lanes = LanesFit(GdnLanes, d) ? GdnLanes : 4;
        int cols = 128 / lanes;
        if (n <= 0 || hk <= 0 || hv <= 0 || hv % hk != 0 || lanes is not (1 or 2 or 4 or 8 or 16) ||
            d % (4 * lanes) != 0 || d % cols != 0 || channels < 2 * hk * d + hv * d)
        {
            throw new ArgumentException($"gdn_recurrent: n {n}, heads {hk}/{hv}, d {d}, lanes {lanes}, channels {channels}");
        }
        int keyDim = hk * d, valueDim = hv * d;
        conv.Require((ulong)n * (ulong)channels * 4, "gdn_recurrent conv");
        gb.Require(((ulong)betaOffset + (ulong)n * (ulong)hv) * 4, "gdn_recurrent GB");
        state.Require((ulong)hv * (ulong)d * (ulong)d * 4, "gdn_recurrent state");
        o.Require((ulong)n * (ulong)valueDim * 4, "gdn_recurrent O");
        using GpuDevice.TimingScope region = Region("gdn_recurrent");
        _gpu.Dispatch(Kernel(KernelId.GdnRecurrent, d, lanes), (uint)hv, (uint)(d / cols), 1,
            [(uint)n, (uint)hk, (uint)hv, (uint)channels, (uint)keyDim, (uint)valueDim,
                BitConverter.SingleToUInt32Bits(1.0f / MathF.Sqrt(d)), (uint)betaOffset],
            [conv, gb], [state, o]);
    }

    /// <summary>Gated RMSNorm in place: O[t, h] = rms_norm(O[t, h]) * norm * silu(Z[zOffset + t * zStride + h * d ..])
    /// (<paramref name="sigmoid"/>: Qwen4's sigmoid(Z) instead).</summary>
    public void GdnNormGate(GpuBufferRange z, int zStride, int zOffset, GpuBufferRange norm, GpuBufferRange o, int n,
        int hv, int d, float eps, bool sigmoid = false)
    {
        if (n <= 0 || n > 65535 || hv <= 0 || d < 16 || d > 1024 || !System.Numerics.BitOperations.IsPow2(d) ||
            zStride < hv * d || zOffset < 0)
        {
            throw new ArgumentException($"gdn_norm_gate: n {n}, hv {hv}, d {d} (a power of two), z stride {zStride}");
        }
        z.Require(((ulong)zOffset + (ulong)(n - 1) * (ulong)zStride + (ulong)hv * (ulong)d) * 4, "gdn_norm_gate Z");
        norm.Require((ulong)d * 4, "gdn_norm_gate norm");
        o.Require((ulong)n * (ulong)hv * (ulong)d * 4, "gdn_norm_gate O");
        using GpuDevice.TimingScope region = Region("gdn_norm_gate");
        _gpu.Dispatch(Kernel(KernelId.GdnNormGate, d, sigmoid ? 1 : 0), (uint)hv, (uint)n, 1,
            [(uint)(hv * d), (uint)zStride, (uint)zOffset, BitConverter.SingleToUInt32Bits(eps)], [z, norm], [o]);
    }

    /// <summary>Qwen3.5 gated attention prologue: Q from the [q | gate] projection, per-head QK RMSNorm, NEOX RoPE
    /// over the first <paramref name="ropeDims"/> dims of each head (<paramref name="rope"/> is the
    /// [slot][ropeDims] table), Q written to <paramref name="q"/>, K and V stored
    /// in the cache at slots [pos0, pos0 + n).</summary>
    public void GatedQkNormRope(GpuBufferRange qg, GpuBufferRange q, GpuBufferRange k, GpuBufferRange v,
        GpuBufferRange norms, GpuBufferRange rope, GpuBufferRange kCache, GpuBufferRange vCache, int n, int pos0,
        int nHead, int nKv, int hd, int ropeDims, float eps)
    {
        if (hd < 16 || hd > 1024 || !System.Numerics.BitOperations.IsPow2(hd) || ropeDims < 2 || ropeDims > hd ||
            ropeDims % 2 != 0 || n <= 0 || n > 65535 || pos0 < 0)
        {
            throw new ArgumentException(
                $"gated_qk_norm_rope: head_dim {hd} (a power of two from 16 to 1024), rope {ropeDims}, n {n}, pos0 {pos0}");
        }
        ulong qDim = (ulong)nHead * (ulong)hd, kvDim = (ulong)nKv * (ulong)hd;
        ulong slots = (ulong)(pos0 + n);
        qg.Require((ulong)n * qDim * 8, "QG");
        q.Require((ulong)n * qDim * 4, "Q");
        k.Require((ulong)n * kvDim * 4, "K");
        v.Require((ulong)n * kvDim * 4, "V");
        norms.Require((ulong)hd * 8, "q/k norm weights");
        rope.Require(slots * (ulong)ropeDims * 4, "rope table");
        (ulong kRow, ulong vRow) = KvRowBytes(nKv, hd);
        kCache.Require(slots * kRow, "K cache");
        vCache.Require(slots * vRow, "V cache");
        (GpuBufferRange kRows, GpuBufferRange vRows, rope, int slot) = PrologueRows(kCache, vCache, rope, ropeDims, n, pos0, nKv, hd);
        using GpuDevice.TimingScope region = Region("gated_qk_norm_rope");
        _gpu.Dispatch(Kernel(KernelId.GatedQkNormRope, hd, ropeDims), (uint)(nHead + 2 * nKv), (uint)n, 1,
            [(uint)nHead, (uint)nKv, (uint)slot, BitConverter.SingleToUInt32Bits(eps),
                (uint)qDim, (uint)kvDim],
            [qg, k, v, norms, rope], [q, kRows, vRows]);
        StoreKvRows(kRows, vRows, kCache, vCache, n, pos0, nKv, hd);
    }

    /// <summary>A[t, h * hd + j] *= sigmoid(QG[t, h * 2 hd + hd + j]) for <paramref name="n"/> tokens;
    /// <paramref name="separate"/>: the gate is a projection of its own, A[t, i] *= sigmoid(QG[t, i]).</summary>
    public void SigmoidGate(GpuBufferRange qg, GpuBufferRange a, int n, int qDim, int hd, bool separate = false)
    {
        if (n <= 0 || hd <= 0 || hd % 4 != 0 || qDim % hd != 0)
        {
            throw new ArgumentException($"sigmoid_gate: n {n}, q_dim {qDim}, head_dim {hd}");
        }
        ulong count = (ulong)n * (ulong)qDim;
        qg.Require(count * (separate ? 4u : 8u), "sigmoid_gate QG");
        a.Require(count * 4, "sigmoid_gate A");
        (uint gx, uint gy) = Grid2((uint)((count / 4 + 255) / 256));
        using GpuDevice.TimingScope region = Region("sigmoid_gate");
        _gpu.Dispatch(Kernel(KernelId.SigmoidGate, separate ? 1 : 0), gx, gy, 1, [(uint)count, (uint)qDim, (uint)hd, gx], [qg], [a]);
    }

    /// <summary>Shared-expert gate of Qwen3.5 MoE: g[t] *= sigmoid(x[t] . w) for the <paramref name="n"/> rows of
    /// <paramref name="cols"/> floats in <paramref name="g"/> (the SwiGLU output, so the down projection comes out
    /// gated).</summary>
    /// <summary>G[t][j] = silu(GU[t][j]) * GU[t][cols + j] * sigmoid(dot(X[t], W)): the shared expert's SwiGLU and
    /// gate over its stacked [gate | up] projection, with the arithmetic of <see cref="SiluMul"/> then
    /// <see cref="ShexpScale"/> (the same bits).</summary>
    public void ShexpSwiglu(GpuBufferRange x, GpuBufferRange w, GpuBufferRange gu, GpuBufferRange g, int n, int dim,
        int cols)
    {
        if (n <= 0 || n > 65535 || dim % 4 != 0 || cols % 4 != 0)
        {
            throw new ArgumentException($"shexp_swiglu: n {n}, dim {dim}, cols {cols}");
        }
        x.Require((ulong)n * (ulong)dim * 4, "shexp_swiglu X");
        w.Require((ulong)dim * 4, "shexp_swiglu W");
        gu.Require((ulong)n * (ulong)cols * 8, "shexp_swiglu GU");
        g.Require((ulong)n * (ulong)cols * 4, "shexp_swiglu G");
        using GpuDevice.TimingScope region = Region("shexp_swiglu");
        _gpu.Dispatch(Kernel(KernelId.ShexpScale, 1), (uint)n, 1, 1, [(uint)dim, (uint)cols], [x, w, gu], [g]);
    }

    public void ShexpScale(GpuBufferRange x, GpuBufferRange w, GpuBufferRange g, int n, int dim, int cols)
    {
        if (n <= 0 || n > 65535 || dim % 4 != 0 || cols % 4 != 0)
        {
            throw new ArgumentException($"shexp_scale: n {n}, dim {dim}, cols {cols}");
        }
        x.Require((ulong)n * (ulong)dim * 4, "shexp_scale X");
        w.Require((ulong)dim * 4, "shexp_scale W");
        g.Require((ulong)n * (ulong)cols * 4, "shexp_scale G");
        using GpuDevice.TimingScope region = Region("shexp_scale");
        _gpu.Dispatch(Kernel(KernelId.ShexpScale), (uint)n, 1, 1, [(uint)dim, (uint)cols], [x, w], [g]);
    }
}
