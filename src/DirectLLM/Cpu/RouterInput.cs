using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>Predicts a MoE layer's router input from the residual of an earlier point of the same token, for the
/// decode-time expert lookahead (<see cref="ExpertWarmer"/>, <c>ExpertStore.Lookahead</c>): what each family's FFN
/// does to its residual before the router, or a cheap approximation of it. The lookahead applies the layer's router to
/// the result and ranks the experts; only the ranking is used, so the scale of the input does not matter. A wrong
/// prediction costs idle bandwidth only. The model's architecture supplies it (<c>IModelArchitecture</c>).</summary>
internal unsafe interface IRouterInput
{
    /// <summary>Floats per token of the residual <see cref="Predict"/> reads (the width of the hidden state).</summary>
    int Width { get; }

    /// <summary>Whether a block output the host computed can be added to the residual to advance it (a pre-norm
    /// residual); false when blocks add their output through weights the host does not see (hyper-connections).</summary>
    bool AddsBlockOutput { get; }

    /// <summary>Whether <see cref="Predict"/> covers <paramref name="layer"/> (its weights are in the file).</summary>
    bool Covers(int layer);

    /// <summary>Writes the predicted router input of <paramref name="layer"/> [n_embd] into <paramref name="x"/>
    /// from one token's <paramref name="residual"/> [<see cref="Width"/>].</summary>
    void Predict(int layer, float* residual, float* x);
}

/// <summary>Qwen3 and Qwen3.5: the router reads the layer's FFN norm (RMSNorm) of the residual.</summary>
internal sealed unsafe class FfnNormRouterInput : IRouterInput
{
    private readonly ModelConfig _c;
    private readonly nint[] _norms;

    /// <summary>The FFN norms (<see cref="ModelConfig.FfnNormName"/>) of the layers that have one.</summary>
    public FfnNormRouterInput(GgufFile f, ModelConfig c)
    {
        _c = c;
        _norms = new nint[c.LayerCount];
        for (int l = 0; l < c.LayerCount; l++)
        {
            if (f.FindTensor($"blk.{l}.{c.FfnNormName}") is { } t && GgufFile.IsFloatType(t.Type) &&
                t.ElementCount == c.EmbeddingLength)
            {
                _norms[l] = (nint)f.F32Data(t);
            }
        }
    }

    public int Width => _c.EmbeddingLength;
    public bool AddsBlockOutput => true;
    public bool Covers(int layer) => layer < _norms.Length && _norms[layer] != 0;

    public void Predict(int layer, float* residual, float* x) =>
        CpuOps.RmsNorm(residual, (float*)_norms[layer], x, _c.EmbeddingLength, _c.RmsEps);
}

/// <summary>Qwen4: the router reads the FFN hyper-connection mixer's output, mean_s(norm_s(R_s) * gamma_s *
/// sigmoid(gate_s)) over the hc streams of the residual R (<see cref="CpuHcMixer"/>). The prediction keeps the
/// per-stream RMSNorm with the layer's gamma and drops the gate: the sum of the normalized streams (the mean up to a
/// scale the ranking ignores). On Qwen4-35B-A3B decode it covered 66% of the next layer's top-8 in its own top-8 (82%
/// in its top-16), against 59% for the current layer's mixed input, 37% for stream 0 alone and 75% for the full mixer,
/// whose 4.3 MB of low-rank projections per layer cost more CPU time than the better guesses saved.</summary>
internal sealed unsafe class HcStreamMeanRouterInput : IRouterInput
{
    private readonly ModelConfig _c;
    private readonly nint[] _gammas;
    private readonly int _hc;

    /// <summary>The FFN mixers' norms (<c>blk.N.hc_ffn_norm.weight</c>, [hc x n_embd]).</summary>
    public HcStreamMeanRouterInput(GgufFile f, ModelConfig c)
    {
        _c = c;
        _hc = c.Qwen4?.HcCount ?? throw new ArgumentException("The model has no hyper-connections", nameof(c));
        _gammas = new nint[c.LayerCount];
        for (int l = 0; l < c.LayerCount; l++)
        {
            if (f.FindTensor($"blk.{l}.hc_ffn_norm.weight") is { } t && GgufFile.IsFloatType(t.Type) &&
                t.ElementCount == c.HiddenWidth)
            {
                _gammas[l] = (nint)f.F32Data(t);
            }
        }
    }

    public int Width => _c.HiddenWidth;
    public bool AddsBlockOutput => false;
    public bool Covers(int layer) => layer < _gammas.Length && _gammas[layer] != 0;

    public void Predict(int layer, float* residual, float* x)
    {
        int nEmbd = _c.EmbeddingLength;
        float* gamma = (float*)_gammas[layer];
        float* stream = stackalloc float[nEmbd];
        CpuOps.RmsNorm(residual, gamma, x, nEmbd, _c.RmsEps);
        for (int s = 1; s < _hc; s++)
        {
            CpuOps.RmsNorm(residual + (long)s * nEmbd, gamma + (long)s * nEmbd, stream, nEmbd, _c.RmsEps);
            for (int i = 0; i < nEmbd; i++)
            {
                x[i] += stream[i];
            }
        }
    }
}
