using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>One hyper-connection mixer on the GPU (see <see cref="CpuHcMixer"/>): per-stream RMSNorm (grouped
/// rmsnorm.hlsl), the down (+ inject) projection, lo = silu(down / hc) (hc_lo.hlsl), gate = W_up · lo, and the mixed
/// input mean_s(xn_s * sigmoid(gate_s)) (hc_mix.hlsl). <see cref="Combine"/> adds a block output into every stream with
/// the weights 2 sigmoid(inject / hc) (hc_combine.hlsl). Scratch: the backend's HcXn, HcDown, HcLo and HcGate.</summary>
public sealed class GpuHcMixer
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _gamma;
    private readonly GpuWeight _down, _up, _inject;
    private readonly bool _merged, _hasInject;
    private readonly int _hc, _lr, _nEmbd;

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
    }

    /// <summary>Weight-arena requests of a mixer in upload order.</summary>
    public static IEnumerable<ulong> ArenaRequests(GgufFile f, ModelConfig c, string prefix, bool inject)
    {
        yield return (ulong)c.HiddenWidth * 4;
        if (inject && f.FindTensor(prefix + "down_inject.weight") is { } merged)
        {
            yield return GpuWeight.UploadBytes(merged);
        }
        else
        {
            yield return GpuWeight.UploadBytes(f.GetTensor(prefix + "down.weight"));
            if (inject)
            {
                yield return GpuWeight.UploadBytes(f.GetTensor(prefix + "inject.weight"));
            }
        }
        yield return GpuWeight.UploadBytes(f.GetTensor(prefix + "up.weight"));
    }

    /// <summary>Normalizes the streams of <paramref name="count"/> tokens of <paramref name="r"/> from token
    /// <paramref name="token"/> on into the backend's HcXn at token <paramref name="dst"/>.</summary>
    public void Normalize(GpuBufferRange r, int token, int count, int dst)
    {
        ModelConfig c = _b.Config;
        ulong row = (ulong)c.HiddenWidth * 4;
        _b.Kernels.RmsNormGrouped(r, _gamma, _b.HcXn!.Slice((ulong)dst * row, (ulong)count * row), count * _hc,
            _nEmbd, c.RmsEps, row0: token * _hc, groups: _hc);
    }

    /// <summary>The mixed input of the <paramref name="n"/> normalized tokens in HcXn, into
    /// <paramref name="mixed"/> [n x n_embd]; with an inject matrix, also the combine weights (kept in HcDown until
    /// <see cref="Combine"/>).</summary>
    public void MixNormalized(int n, GpuBufferRange mixed)
    {
        GpuBackend b = _b;
        GpuKernels k = b.Kernels;
        _down.MatMul(k, b.HcXn!, n, b.HcDown!);
        if (_hasInject && !_merged)
        {
            _inject.MatMul(k, b.HcXn!, n, b.HcDown!.Slice((ulong)n * (ulong)_lr * 4));
        }
        k.HcLo(b.HcDown!, _merged ? _lr + _hc : _lr, b.HcLo!, n, _lr, _hc);
        _up.MatMul(k, b.HcLo!, n, b.HcGate!);
        k.HcMix(b.HcXn!, b.HcGate!, mixed, n, _nEmbd, _hc);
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
            _b.Kernels.HcCombine(y, _b.HcDown!, _lr + _hc, _lr, r, n, _nEmbd, _hc);
        }
        else
        {
            _b.Kernels.HcCombine(y, _b.HcDown!.Slice((ulong)n * (ulong)_lr * 4), _hc, 0, r, n, _nEmbd, _hc);
        }
    }
}
