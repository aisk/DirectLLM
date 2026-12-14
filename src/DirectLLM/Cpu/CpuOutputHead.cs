using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Cpu;

/// <summary>How the CPU output head normalizes the rows it projects: the final RMSNorm (<see cref="CpuRmsHeadNorm"/>,
/// Qwen3/3.5) or Qwen4's final hyper-connection mixer (<see cref="CpuHcHeadNorm"/>), as <see cref="Gpu.IGpuHeadNorm"/>
/// on the GPU.</summary>
internal unsafe interface ICpuHeadNorm
{
    /// <summary>Normalizes rows <paramref name="rows"/> of <paramref name="hidden"/> (rows of <paramref name="width"/>
    /// floats) into <paramref name="normed"/> [rows.Length x n_embd].</summary>
    void Rows(float* hidden, int width, ReadOnlySpan<int> rows, float* normed);
}

/// <summary>output_norm: RMSNorm of each requested row.</summary>
internal sealed unsafe class CpuRmsHeadNorm : ICpuHeadNorm
{
    private readonly ModelConfig _c;
    private readonly float* _norm;

    /// <param name="name">The norm's weight: output_norm, or the MTP head's nextn.shared_head_norm.</param>
    public CpuRmsHeadNorm(CpuBackend backend, GgufFile f, string name = "output_norm.weight")
    {
        _c = backend.Config;
        _norm = CpuBlockUtil.F32Vector(f, name, _c.EmbeddingLength);
    }

    public void Rows(float* hidden, int width, ReadOnlySpan<int> rows, float* normed)
    {
        int nEmbd = _c.EmbeddingLength;
        for (int i = 0; i < rows.Length; i++)
        {
            CpuOps.RmsNorm(hidden + (long)rows[i] * width, _norm, normed + (long)i * nEmbd, nEmbd, _c.RmsEps);
        }
    }
}

/// <summary>Qwen4's output_hc_ mixer (no inject, in place of output_norm): the requested rows' streams are gathered,
/// then mixed into one row each.</summary>
internal sealed unsafe class CpuHcHeadNorm : ICpuHeadNorm
{
    private readonly CpuBackend _b;
    private readonly CpuHcMixer _mix;

    /// <param name="prefix">The mixer's tensors: output_hc_, or the MTP head's blk.N.nextn.hc_head_.</param>
    public CpuHcHeadNorm(CpuBackend backend, GgufFile f, string prefix = "output_hc_")
    {
        _b = backend;
        _mix = new CpuHcMixer(backend, f, prefix, inject: false);
    }

    public void Rows(float* hidden, int width, ReadOnlySpan<int> rows, float* normed)
    {
        int m = rows.Length;
        float* picked = _b.Scratch("head_rows", (long)m * width);
        for (int i = 0; i < m; i++)
        {
            Buffer.MemoryCopy(hidden + (long)rows[i] * width, picked + (long)i * width, width * sizeof(float),
                width * sizeof(float));
        }
        _mix.Mix(picked, m, normed, null);
    }
}

/// <summary>The output head on the CPU: the head norm (<see cref="ICpuHeadNorm"/>), then the output projection, only
/// for the requested rows. Uses token_embd when output.weight is absent (tied).</summary>
internal sealed unsafe class CpuOutputHead : IOutputHead
{
    private readonly CpuBackend _b;
    private readonly ICpuHeadNorm _headNorm;
    private readonly WeightRef _w;

    /// <summary>Qwen3/3.5's head: output_norm, then the projection.</summary>
    public CpuOutputHead(CpuBackend backend, GgufFile f) : this(backend, f, new CpuRmsHeadNorm(backend, f))
    {
    }

    public CpuOutputHead(CpuBackend backend, GgufFile f, ICpuHeadNorm headNorm)
    {
        _b = backend;
        _headNorm = headNorm;
        ModelConfig c = backend.Config;
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        _w = WeightRef.From(f, t);
        CpuBlockUtil.Check(_w, c.EmbeddingLength, _w.Rows);
        if (_w.Rows < c.VocabSize)
        {
            throw new InvalidDataException($"{t.Name} has {_w.Rows} rows, vocabulary has {c.VocabSize}");
        }
    }

    /// <summary>Qwen4's head: the final hyper-connection mixer, then the projection.</summary>
    public static CpuOutputHead HyperConnection(CpuBackend backend, GgufFile f) =>
        new(backend, f, new CpuHcHeadNorm(backend, f));

    public bool Tied => _w.Name == "token_embd.weight";

    /// <summary>Writes logits [rows.Length x vocab]. A head matrix with more rows than the vocabulary (padded output
    /// tensors) computes them all; only the first <see cref="ModelConfig.VocabSize"/> of each row are copied
    /// out.</summary>
    public void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits)
    {
        int m = rows.Length;
        int vocab = _b.Config.VocabSize;
        int stride = _w.Rows;
        if (logits.Length < (long)m * vocab)
        {
            throw new ArgumentException($"Logits buffer too small: {logits.Length} < {m} x {vocab}");
        }
        float* normed = _b.Scratch("head_norm", (long)m * _b.Config.EmbeddingLength);
        _headNorm.Rows(hidden.Pointer, hidden.NEmbd, rows, normed);
        if (stride == vocab)
        {
            fixed (float* y = logits)
            {
                _b.MatMul.Run(_w, normed, m, y);
            }
            return;
        }
        float* full = _b.Scratch("head_logits", (long)m * stride);
        _b.MatMul.Run(_w, normed, m, full);
        for (int i = 0; i < m; i++)
        {
            new ReadOnlySpan<float>(full + (long)i * stride, vocab).CopyTo(logits.Slice(i * vocab, vocab));
        }
    }

    public void Dispose()
    {
    }
}
