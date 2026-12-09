using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>Predicts a MoE layer's router input from the residual of an earlier point of the same token, for the
/// decode-time expert lookahead (<see cref="ExpertWarmer"/>, <c>ExpertStore.Lookahead</c>): what each family's FFN
/// does to its residual before the router, or a cheap approximation of it. The lookahead applies the layer's router to
/// the result and ranks the experts; only the ranking is used, so the scale of the input does not matter. A wrong
/// prediction costs idle bandwidth only. The model's architecture supplies it (<c>IModelArchitecture</c>).</summary>
public unsafe interface IRouterInput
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
public sealed unsafe class FfnNormRouterInput : IRouterInput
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
            if (f.FindTensor($"blk.{l}.{c.FfnNormName}") is { Type: GgmlType.F32 } t &&
                t.ElementCount == c.EmbeddingLength)
            {
                _norms[l] = (nint)f.TensorData(t);
            }
        }
    }

    public int Width => _c.EmbeddingLength;
    public bool AddsBlockOutput => true;
    public bool Covers(int layer) => layer < _norms.Length && _norms[layer] != 0;

    public void Predict(int layer, float* residual, float* x) =>
        CpuOps.RmsNorm(residual, (float*)_norms[layer], x, _c.EmbeddingLength, _c.RmsEps);
}
