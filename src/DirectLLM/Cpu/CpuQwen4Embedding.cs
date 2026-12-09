using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>Qwen4 embedding: the token_embd row, copied into every hyper-connection stream.</summary>
public sealed unsafe class CpuQwen4Embedding : IEmbedding
{
    private readonly WeightRef _w;
    private readonly int _hc;

    public CpuQwen4Embedding(GgufFile f, ModelConfig config)
    {
        _w = CpuBlockUtil.Weight(f, "token_embd.weight");
        _hc = config.Qwen4!.HcCount;
        if (!Dequant.IsSupported(_w.Type))
        {
            throw new NotSupportedException($"token_embd type {_w.Type} is not supported");
        }
        if (_w.Cols * _hc != config.HiddenWidth)
        {
            throw new InvalidDataException($"token_embd has {_w.Cols} columns, n_embd is {config.EmbeddingLength}");
        }
    }

    public void Lookup(ReadOnlySpan<int> tokens, HiddenState hidden)
    {
        hidden.Resize(tokens.Length);
        float* x = hidden.Pointer;
        int nEmbd = _w.Cols;
        for (int t = 0; t < tokens.Length; t++)
        {
            int id = tokens[t];
            if ((uint)id >= (uint)_w.Rows)
            {
                throw new ArgumentOutOfRangeException(nameof(tokens), $"Token id {id} out of range [0, {_w.Rows})");
            }
            float* row = x + (long)t * _hc * nEmbd;
            Dequant.Row(_w.Type, _w.Row(id), row, nEmbd);
            for (int s = 1; s < _hc; s++)
            {
                Buffer.MemoryCopy(row, row + (long)s * nEmbd, nEmbd * sizeof(float), nEmbd * sizeof(float));
            }
        }
    }
}
