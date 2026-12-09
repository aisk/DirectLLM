using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>Qwen4 output head: the final hyper-connection mixer (output_hc_*, in place of output_norm), then the
/// output projection (token_embd when output.weight is absent).</summary>
public sealed unsafe class CpuQwen4Head : IOutputHead
{
    private readonly CpuBackend _b;
    private readonly CpuHcMixer _mix;
    private readonly WeightRef _w;

    public CpuQwen4Head(CpuBackend backend, GgufFile f)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        _mix = new CpuHcMixer(backend, f, "output_hc_", inject: false);
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        _w = WeightRef.From(f, t);
        CpuBlockUtil.Check(_w, c.EmbeddingLength, _w.Rows);
        if (_w.Rows < c.VocabSize)
        {
            throw new InvalidDataException($"{t.Name} has {_w.Rows} rows, vocabulary has {c.VocabSize}");
        }
    }

    public void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits)
    {
        ModelConfig c = _b.Config;
        int width = hidden.NEmbd, nEmbd = c.EmbeddingLength;
        int m = rows.Length, vocab = c.VocabSize, stride = _w.Rows;
        if (logits.Length < (long)m * vocab)
        {
            throw new ArgumentException($"Logits buffer too small: {logits.Length} < {m} x {vocab}");
        }
        float* x = hidden.Pointer;
        float* picked = _b.Scratch("head_rows", (long)m * width);
        for (int i = 0; i < m; i++)
        {
            Buffer.MemoryCopy(x + (long)rows[i] * width, picked + (long)i * width, width * sizeof(float),
                width * sizeof(float));
        }
        float* mixed = _b.Scratch("head_norm", (long)m * nEmbd);
        _mix.Mix(picked, m, mixed, null);
        float* full = stride == vocab ? null : _b.Scratch("head_logits", (long)m * stride);
        fixed (float* y = logits)
        {
            _b.MatMul.Run(_w, mixed, m, full is null ? y : full);
        }
        if (full is not null)
        {
            for (int i = 0; i < m; i++)
            {
                new ReadOnlySpan<float>(full + (long)i * stride, vocab).CopyTo(logits.Slice(i * vocab, vocab));
            }
        }
    }

    public void Dispose()
    {
    }
}
