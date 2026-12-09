using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>One hyper-connection mixer (llama.cpp build_hc_mix): per stream RMSNorm times gamma (the converter stored
/// 1 + w), then a low-rank gate over the flattened streams, lo = silu(W_down · xn / hc), gate = W_up · lo; the block
/// input is mean_s(xn_s * sigmoid(gate_s)). With an inject matrix it also gives the write weights of
/// <see cref="Combine"/>: inject = W_inject · xn / hc (W_down and W_inject are usually one merged matrix,
/// <c>*_down_inject</c>, rows lr then hc).</summary>
internal sealed unsafe class CpuHcMixer
{
    private readonly CpuBackend _b;
    private readonly float* _gamma;
    private readonly WeightRef _down, _up, _inject;
    private readonly bool _merged, _hasInject;
    private readonly int _hc, _lr, _nEmbd;

    /// <summary><paramref name="prefix"/>: "blk.N.hc_attn_", "blk.N.hc_ffn_" or "output_hc_" (no inject).</summary>
    public CpuHcMixer(CpuBackend backend, GgufFile f, string prefix, bool inject)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        Qwen4Config q = c.Qwen4!;
        _hc = q.HcCount;
        _lr = q.HcLowRank;
        _nEmbd = c.EmbeddingLength;
        int hcDim = _hc * _nEmbd;
        _gamma = CpuBlockUtil.F32Vector(f, prefix + "norm.weight", hcDim);
        _hasInject = inject;
        if (inject && f.FindTensor(prefix + "down_inject.weight") is not null)
        {
            _merged = true;
            _down = CpuBlockUtil.Weight(f, prefix + "down_inject.weight");
            CpuBlockUtil.Check(_down, hcDim, _lr + _hc);
        }
        else
        {
            _down = CpuBlockUtil.Weight(f, prefix + "down.weight");
            CpuBlockUtil.Check(_down, hcDim, _lr);
            if (inject)
            {
                _inject = CpuBlockUtil.Weight(f, prefix + "inject.weight");
                CpuBlockUtil.Check(_inject, hcDim, _hc);
            }
        }
        _up = CpuBlockUtil.Weight(f, prefix + "up.weight");
        CpuBlockUtil.Check(_up, _lr, hcDim);
    }

    /// <summary>Mixes the residual <paramref name="r"/> [n x hc x n_embd] into <paramref name="mixed"/> [n x n_embd]
    /// and, when the mixer has one, the write weights <paramref name="inject"/> [n x hc] (already 2 * sigmoid).</summary>
    public void Mix(float* r, int n, float* mixed, float* inject)
    {
        int hc = _hc, lr = _lr, nEmbd = _nEmbd, hcDim = hc * nEmbd;
        int downRows = _merged ? lr + hc : lr;
        CpuThreadPool pool = _b.Pool;
        float* xn = _b.Scratch("hc.xn", (long)n * hcDim);
        float* down = _b.Scratch("hc.down", (long)n * downRows);
        float* lo = _b.Scratch("hc.lo", (long)n * lr);
        float* gate = _b.Scratch("hc.gate", (long)n * hcDim);
        float* inj = _hasInject && !_merged ? _b.Scratch("hc.inj", (long)n * hc) : null;
        float eps = _b.Config.RmsEps;

        long t0 = CpuProfiler.Start();
        float* gamma = _gamma;
        pool.For(n * hc, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                int st = i % hc;
                CpuOps.RmsNorm(r + (long)i * nEmbd, gamma + (long)st * nEmbd, xn + (long)i * nEmbd, nEmbd, eps);
            }
        });
        if (inj is not null)
        {
            CpuBlockUtil.MatMulShared(_b.MatMul, xn, n, (_down, (IntPtr)down), (_inject, (IntPtr)inj));
        }
        else
        {
            _b.MatMul.Run(_down, xn, n, down);
        }
        float inv = 1.0f / hc;
        for (int t = 0; t < n; t++)
        {
            float* dr = down + (long)t * downRows;
            float* lr0 = lo + (long)t * lr;
            for (int j = 0; j < lr; j++)
            {
                float v = dr[j] * inv;
                lr0[j] = v / (1.0f + MathF.Exp(-v));
            }
            if (inject is not null)
            {
                float* src = _merged ? dr + lr : inj + (long)t * hc;
                for (int st = 0; st < hc; st++)
                {
                    inject[(long)t * hc + st] = 2.0f / (1.0f + MathF.Exp(-(src[st] * inv)));
                }
            }
        }
        _b.MatMul.Run(_up, lo, n, gate);
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                float* x = xn + (long)t * hcDim;
                float* g = gate + (long)t * hcDim;
                float* m = mixed + (long)t * nEmbd;
                for (int i = 0; i < nEmbd; i++)
                {
                    float acc = 0;
                    for (int st = 0; st < hc; st++)
                    {
                        long k = (long)st * nEmbd + i;
                        acc += x[k] / (1.0f + MathF.Exp(-g[k]));
                    }
                    m[i] = acc * inv;
                }
            }
        });
        CpuProfiler.Stop("hc.mix", t0);
    }

    /// <summary>r[t, s] += y[t] * inject[t, s] (llama.cpp build_hc_combine, the weights already 2 * sigmoid).</summary>
    public static void Combine(CpuThreadPool pool, float* r, float* y, float* inject, int n, int hc, int nEmbd)
    {
        pool.For(n * hc, (s, e) =>
        {
            for (int i = s; i < e; i++)
            {
                int t = i / hc;
                float w = inject[i];
                float* dst = r + (long)i * nEmbd;
                float* src = y + (long)t * nEmbd;
                for (int k = 0; k < nEmbd; k++)
                {
                    dst[k] += src[k] * w;
                }
            }
        });
    }
}
