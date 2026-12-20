using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>One hyper-connection mixer on the GPU (see <see cref="CpuHcMixer"/>): per-stream RMSNorm (grouped
/// rmsnorm.hlsl), the down (+ inject) projection, lo = silu(down / hc) (hc_lo.hlsl), gate = W_up · lo, and the mixed
/// input mean_s(xn_s * sigmoid(gate_s)) (hc_mix.hlsl). <see cref="Combine"/> adds a block output into every stream with
/// the weights 2 sigmoid(inject / hc) (hc_combine.hlsl). Scratch: <see cref="Scratch"/>.
///
/// Fused (<see cref="CanFuse"/>, decode-sized batches): <see cref="MixFused"/> runs the same math in two dispatches,
/// hc_pre.hlsl (norm + down + inject) and hc_mixf.hlsl (lo + up + mix), and can apply a combine a previous block left
/// pending (<see cref="HcPendingCombine"/>) on the way.</summary>
internal sealed class GpuHcMixer
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _gamma;
    private readonly GpuWeight _down, _up, _inject;
    private readonly bool _merged, _hasInject, _fusable;
    private readonly int _hc, _lr, _nEmbd;
    private readonly GpuBuffer _xn, _gate, _downOut, _lo, _scale;

    /// <summary>Most tokens of a batch the fused kernels take: they read the mixer's matrices once per token, which
    /// only pays in decode-sized batches (prefill runs the down and up projections as GEMMs).</summary>
    public const int FusedMaxTokens = 4;

    /// <summary><paramref name="prefix"/>: "blk.N.hc_attn_", "blk.N.hc_ffn_" or "output_hc_" (no inject).
    /// <paramref name="downScratch"/>: the scratch that keeps the down / inject rows until <see cref="Combine"/>
    /// (the FFN mixers use their own, so an attention block's pending combine survives the FFN mixer).</summary>
    public GpuHcMixer(GpuBackend backend, GgufFile f, string prefix, bool inject, string downScratch = ScratchNames.HcDown)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        Qwen4Config q = c.Qwen4!;
        _hc = q.HcCount;
        _lr = q.HcLowRank;
        _nEmbd = c.EmbeddingLength;
        int hcDim = c.HiddenWidth;
        _hasInject = inject;
        _gamma = backend.UploadVectors(f, prefix + "norm", hcDim, prefix + "norm.weight");
        if (inject && f.FindTensor(prefix + "down_inject.weight") is not null)
        {
            _merged = true;
            _down = GpuWeight.Upload(backend, f, prefix + "down_inject.weight", hcDim, _lr + _hc);
        }
        else
        {
            _down = GpuWeight.Upload(backend, f, prefix + "down.weight", hcDim, _lr);
            if (inject)
            {
                _inject = GpuWeight.Upload(backend, f, prefix + "inject.weight", hcDim, _hc);
            }
        }
        _up = GpuWeight.Upload(backend, f, prefix + "up.weight", _lr, hcDim);
        // The fused kernels compute the matrices themselves: a LoRA on them takes the unfused path.
        _fusable = _merged && GpuKernels.HcFusedSupports(_down.Type, _up.Type, _nEmbd, _hc, _lr) &&
                   _down.Lora is null && _up.Lora is null;
        _xn = backend.Scratch[ScratchNames.HcXn];
        _gate = backend.Scratch[ScratchNames.HcGate];
        _downOut = backend.Scratch[downScratch];
        _lo = backend.Scratch[ScratchNames.HcLo];
        _scale = backend.Scratch[ScratchNames.HcScale];
    }

    /// <summary>Whether the fused kernels cover the mixer of <paramref name="prefix"/> (a merged down + inject
    /// matrix of a type they read, see <see cref="GpuKernels.HcFusedSupports"/>).</summary>
    public static bool Fusable(GgufFile f, ModelConfig c, string prefix, bool inject)
    {
        if (!inject || f.FindTensor(prefix + "down_inject.weight") is not { } down ||
            f.FindTensor(prefix + "up.weight") is not { } up)
        {
            return false;
        }
        return GpuKernels.HcFusedSupports(GpuWeight.StoredType(down.Type), GpuWeight.StoredType(up.Type),
            c.EmbeddingLength, c.Qwen4!.HcCount, c.Qwen4.HcLowRank);
    }

    /// <summary>A mixer's manifest: its weights in upload order (norm, down + inject merged or split, up) and its
    /// decode kernels (the fused hc_pre and hc_mixf, or grouped norm, down, [inject], lo, up, mix).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, string prefix, bool inject)
    {
        var weights = new List<WeightSpec> { WeightSpec.Vectors(c.HiddenWidth, prefix + "norm.weight") };
        if (inject && f.FindTensor(prefix + "down_inject.weight") is not null)
        {
            weights.Add(WeightSpec.Matrix(f, prefix + "down_inject.weight"));
        }
        else
        {
            weights.Add(WeightSpec.Matrix(f, prefix + "down.weight"));
            if (inject)
            {
                weights.Add(WeightSpec.Matrix(f, prefix + "inject.weight"));
            }
        }
        weights.Add(WeightSpec.Matrix(f, prefix + "up.weight"));
        return BlockManifest.Of(Fusable(f, c, prefix, inject) ? 2 : weights.Count + 2, weights);
    }

    /// <summary>Scratch: the per-stream normalized residual and the gate [hc x n_embd], the down / inject projection
    /// of the attention and the FFN mixers, the low-rank activation and the fused kernels' per-stream norm
    /// scales.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c)
    {
        Qwen4Config q = c.Qwen4!;
        return
        [
            ScratchBuffer.PerToken(ScratchNames.HcXn, c.HiddenWidth),
            ScratchBuffer.PerToken(ScratchNames.HcGate, c.HiddenWidth),
            ScratchBuffer.PerToken(ScratchNames.HcDown, q.HcLowRank + q.HcCount),
            ScratchBuffer.PerToken(ScratchNames.HcDownFfn, q.HcLowRank + q.HcCount),
            ScratchBuffer.PerToken(ScratchNames.HcLo, q.HcLowRank),
            ScratchBuffer.PerToken(ScratchNames.HcScale, q.HcCount),
        ];
    }

    /// <summary>Whether <see cref="MixFused"/> takes a batch of <paramref name="n"/> tokens.</summary>
    public bool CanFuse(int n) => _fusable && n <= FusedMaxTokens && _b.FuseHyperConnections;

    /// <summary>Normalizes the streams of <paramref name="count"/> tokens of <paramref name="r"/> from token
    /// <paramref name="token"/> on into the backend's HcXn at token <paramref name="dst"/>.</summary>
    public void Normalize(GpuBufferRange r, int token, int count, int dst)
    {
        ModelConfig c = _b.Config;
        ulong row = (ulong)c.HiddenWidth * 4;
        _b.Kernels.RmsNormGrouped(r, _gamma, _xn.Slice((ulong)dst * row, (ulong)count * row), count * _hc,
            _nEmbd, c.RmsEps, row0: token * _hc, groups: _hc);
    }

    /// <summary>The mixed input of the <paramref name="n"/> normalized tokens in HcXn, into
    /// <paramref name="mixed"/> [n x n_embd]; with an inject matrix, also the combine weights (kept in HcDown until
    /// <see cref="Combine"/>).</summary>
    public void MixNormalized(int n, GpuBufferRange mixed)
    {
        GpuBackend b = _b;
        GpuKernels k = b.Kernels;
        _down.MatMul(k, _xn, n, _downOut);
        if (_hasInject && !_merged)
        {
            _inject.MatMul(k, _xn, n, _downOut.Slice((ulong)n * (ulong)_lr * 4));
        }
        k.HcLo(_downOut, _merged ? _lr + _hc : _lr, _lo, n, _lr, _hc);
        _up.MatMul(k, _lo, n, _gate);
        k.HcMix(_xn, _gate, mixed, n, _nEmbd, _hc);
    }

    /// <summary>Mixes the residual <paramref name="r"/> of <paramref name="n"/> tokens into <paramref name="mixed"/>.</summary>
    public void Mix(GpuBufferRange r, int n, GpuBufferRange mixed)
    {
        Normalize(r, 0, n, 0);
        MixNormalized(n, mixed);
    }

    /// <summary><see cref="Mix"/> in the two fused dispatches (<see cref="CanFuse"/>). With <paramref name="pending"/>,
    /// the residual is first combined with that block's output (stored back into <paramref name="r"/>), as
    /// <see cref="Combine"/> would have done.</summary>
    public void MixFused(GpuBufferRange r, int n, GpuBufferRange mixed, HcPendingCombine? pending)
    {
        if (!_fusable)
        {
            throw new InvalidOperationException("This mixer has no fused kernels (split down / inject or its types)");
        }
        GpuKernels k = _b.Kernels;
        int rows = _lr + _hc;
        (GgmlType downType, GpuBufferRange down) = _down.Direct;
        (GgmlType upType, GpuBufferRange up) = _up.Direct;
        k.HcPre(r, _gamma, downType, down, rows, _downOut, _scale, n, _nEmbd, _hc, _b.Config.RmsEps, pending);
        k.HcMixFused(_downOut, rows, upType, up, _gamma, _scale, mixed, r, n, _nEmbd, _hc, _lr, pending);
    }

    /// <summary>Where the combine weights of the last mix are: the inject rows, their stride and offset.</summary>
    private (GpuBufferRange Inject, int Stride, int Offset) InjectRows(int n)
    {
        if (!_hasInject)
        {
            throw new InvalidOperationException("The head mixer has no inject weights");
        }
        return _merged ? (_downOut, _lr + _hc, _lr) : (_downOut.Slice((ulong)n * (ulong)_lr * 4), _hc, 0);
    }

    /// <summary>R[t, s] += y[t] * 2 sigmoid(inject[t, s] / hc), with the inject rows of the last <see cref="Mix"/>.</summary>
    public void Combine(GpuBufferRange y, int n, GpuBufferRange r)
    {
        (GpuBufferRange inj, int stride, int offset) = InjectRows(n);
        _b.Kernels.HcCombine(y, inj, stride, offset, r, n, _nEmbd, _hc);
    }

    /// <summary>The combine of block output <paramref name="y"/> with the inject rows of the last mix, left for the
    /// next fused mixer (<see cref="GpuBackend.PendingResidual"/>).</summary>
    public HcPendingCombine Pending(GpuBufferRange y, int n, int layer)
    {
        (GpuBufferRange inj, int stride, int offset) = InjectRows(n);
        return new HcPendingCombine(y, inj, stride, offset, layer, n);
    }

    /// <summary>The routed experts' combine with this mixer's combine fused in (moe_combine.hlsl HC): R[t][s] +=
    /// (y[t] + the weighted experts) * 2 sigmoid(inject[t][s] / hc).</summary>
    public void CombineExperts(GpuKernels k, GpuBufferRange down, GpuBufferRange weights, GpuBufferRange table,
        GpuBufferRange? extra, GpuBufferRange y, GpuBufferRange r, int n, int expertsPerToken)
    {
        (GpuBufferRange inj, int stride, int offset) = InjectRows(n);
        k.MoeCombineHc(down, weights, table, extra, y, inj, stride, offset, r, n, _nEmbd, expertsPerToken, _hc);
    }
}
