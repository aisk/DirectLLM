using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>One hyper-connection mixer on the GPU (see <see cref="CpuHcMixer"/>): per-stream RMSNorm (grouped
/// rmsnorm.hlsl), the down (+ inject) projection, lo = silu(down / hc) (hc_lo.hlsl), gate = W_up · lo, and the mixed
/// input mean_s(xn_s * sigmoid(gate_s)) (hc_mix.hlsl). <see cref="Combine"/> adds a block output into every stream with
/// the weights 2 sigmoid(inject / hc) (hc_combine.hlsl). Scratch: <see cref="Scratch"/>.</summary>
public sealed class GpuHcMixer
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _gamma;
    private readonly GpuWeight _down, _up, _inject;
    private readonly bool _merged, _hasInject;
    private readonly int _hc, _lr, _nEmbd;
    private readonly GpuBuffer _xn, _gate, _downOut, _lo;

    /// <summary><paramref name="prefix"/>: "blk.N.hc_attn_", "blk.N.hc_ffn_" or "output_hc_" (no inject).</summary>
    public GpuHcMixer(GpuBackend backend, GgufFile f, string prefix, bool inject)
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
        _xn = backend.Scratch[ScratchNames.HcXn];
        _gate = backend.Scratch[ScratchNames.HcGate];
        _downOut = backend.Scratch[ScratchNames.HcDown];
        _lo = backend.Scratch[ScratchNames.HcLo];
    }

    /// <summary>A mixer's manifest: its weights in upload order (norm, down + inject merged or split, up) and its
    /// decode kernels (grouped norm, down, [inject], lo, up, mix).</summary>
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
        return BlockManifest.Of(weights.Count + 2, weights);
    }

    /// <summary>Scratch: the per-stream normalized residual and the gate [hc x n_embd], the down / inject projection
    /// and the low-rank activation.</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c)
    {
        Qwen4Config q = c.Qwen4!;
        return
        [
            ScratchBuffer.PerToken(ScratchNames.HcXn, c.HiddenWidth),
            ScratchBuffer.PerToken(ScratchNames.HcGate, c.HiddenWidth),
            ScratchBuffer.PerToken(ScratchNames.HcDown, q.HcLowRank + q.HcCount),
            ScratchBuffer.PerToken(ScratchNames.HcLo, q.HcLowRank),
        ];
    }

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

    /// <summary>R[t, s] += y[t] * 2 sigmoid(inject[t, s] / hc), with the inject rows of the last <see cref="Mix"/>.</summary>
    public void Combine(GpuBufferRange y, int n, GpuBufferRange r)
    {
        if (!_hasInject)
        {
            throw new InvalidOperationException("The head mixer has no inject weights");
        }
        if (_merged)
        {
            _b.Kernels.HcCombine(y, _downOut, _lr + _hc, _lr, r, n, _nEmbd, _hc);
        }
        else
        {
            _b.Kernels.HcCombine(y, _downOut.Slice((ulong)n * (ulong)_lr * 4), _hc, 0, r, n, _nEmbd, _hc);
        }
    }
}
