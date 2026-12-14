using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>How the output head normalizes the rows it projects: the final RMSNorm (<see cref="GpuRmsHeadNorm"/>,
/// Qwen3/3.5) or Qwen4's final hyper-connection mixer (<see cref="GpuHcHeadNorm"/>). The head's wrapper, as a block's
/// is <see cref="GpuPreNormBlock"/> or <see cref="GpuHyperConnectionBlock"/>.</summary>
internal interface IGpuHeadNorm
{
    /// <summary>Normalizes <paramref name="count"/> consecutive rows of <paramref name="hidden"/> from
    /// <paramref name="row"/> on into rows [<paramref name="dst"/>, dst + count) of the pass.</summary>
    void Rows(GpuBufferRange hidden, int row, int count, int dst, GpuBuffer normed);

    /// <summary>Called once the pass's <paramref name="count"/> rows are in: leaves them in <paramref name="normed"/>
    /// [count x n_embd].</summary>
    void Finish(int count, GpuBuffer normed);
}

/// <summary>output_norm: RMSNorm of each row straight into the head's input.</summary>
internal sealed class GpuRmsHeadNorm : IGpuHeadNorm
{
    private readonly GpuBackend _b;
    private readonly GpuBufferRange _norm;

    /// <param name="tensor">The norm's weight: output_norm, or the MTP head's nextn.shared_head_norm.</param>
    public GpuRmsHeadNorm(GpuBackend backend, GgufFile f, string tensor = "output_norm.weight")
    {
        _b = backend;
        _norm = backend.UploadVectors(f, tensor[..tensor.LastIndexOf('.')], backend.Config.EmbeddingLength, tensor);
    }

    public void Rows(GpuBufferRange hidden, int row, int count, int dst, GpuBuffer normed)
    {
        ModelConfig c = _b.Config;
        _b.Kernels.RmsNorm(hidden, _norm, normed.Slice((ulong)dst * (ulong)c.EmbeddingLength * 4), count,
            c.EmbeddingLength, c.RmsEps, row);
    }

    public void Finish(int count, GpuBuffer normed)
    {
    }
}

/// <summary>Qwen4's output_hc_ mixer (no inject): the rows' streams are normalized into the backend's HcXn, then
/// mixed into the head's input. <paramref name="prefix"/>: output_hc_, or the MTP head's blk.N.nextn.hc_head_.</summary>
internal sealed class GpuHcHeadNorm(GpuBackend backend, GgufFile f, string prefix = "output_hc_") : IGpuHeadNorm
{
    private readonly GpuHcMixer _mix = new(backend, f, prefix, inject: false);

    public void Rows(GpuBufferRange hidden, int row, int count, int dst, GpuBuffer normed) =>
        _mix.Normalize(hidden, row, count, dst);

    public void Finish(int count, GpuBuffer normed) => _mix.MixNormalized(count, normed);
}

/// <summary>The output head on the GPU: the head norm (<see cref="IGpuHeadNorm"/>) and the output projection, only for
/// the requested rows (the last token during prefill), in passes of <see cref="RowsPerPass"/>. Uses token_embd when
/// output.weight is absent (tied). Waits for the logits.</summary>
internal sealed unsafe class GpuOutputHead : IOutputHead
{
    /// <summary>Rows normalized and projected per pass (the planner sizes the head's buffers with it).</summary>
    public const int RowsPerPass = 32;

    private readonly GpuBackend _b;
    private readonly IGpuHeadNorm _headNorm;
    private readonly GpuWeight _w;
    private readonly GpuBuffer _normed;
    private readonly GpuBuffer _logits;
    private readonly GpuBuffer _readback;

    /// <summary>Qwen3/3.5's head: output_norm, then the projection.</summary>
    public GpuOutputHead(GpuBackend backend, GgufFile f) : this(backend, f, new GpuRmsHeadNorm(backend, f))
    {
    }

    /// <summary>A head over <paramref name="headNorm"/>, which is created (and uploads) before the projection matrix,
    /// in arena request order.</summary>
    public GpuOutputHead(GpuBackend backend, GgufFile f, IGpuHeadNorm headNorm)
    {
        _b = backend;
        _headNorm = headNorm;
        ModelConfig c = backend.Config;
        GgufTensor t = Matrix(f);
        _w = GpuWeight.Upload(backend, f, t.Name, c.EmbeddingLength, checked((int)t.Ne(1)));
        if (_w.Rows < c.VocabSize)
        {
            throw new InvalidDataException($"{t.Name} has {_w.Rows} rows, vocabulary has {c.VocabSize}");
        }
        int rows = Math.Min(RowsPerPass, backend.MaxBatch);
        _normed = backend.Device.CreateBuffer((ulong)rows * (ulong)c.EmbeddingLength * 4, GpuBufferKind.Device, "head-norm");
        _logits = backend.Device.CreateBuffer((ulong)rows * (ulong)_w.Rows * 4, GpuBufferKind.Device, "logits");
        _readback = backend.Device.CreateBuffer((ulong)rows * (ulong)_w.Rows * 4, GpuBufferKind.Readback, "logits-readback");
    }

    /// <summary>Qwen4's head: the final hyper-connection mixer, then the projection.</summary>
    public static GpuOutputHead HyperConnection(GpuBackend backend, GgufFile f) =>
        new(backend, f, new GpuHcHeadNorm(backend, f));

    public IGpuHeadNorm HeadNorm => _headNorm;

    /// <summary>The projection matrix in VRAM (the MTP draft projection shares it).</summary>
    public GpuWeight Weight => _w;

    /// <summary>The head matrix: output.weight, or token_embd when tied.</summary>
    public static GgufTensor Matrix(GgufFile f) => f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");

    /// <summary>Qwen3/3.5's head manifest: output_norm, then the matrix; kernels: norm, projection.</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c) =>
        BlockManifest.Of(1, [WeightSpec.Vectors(c.EmbeddingLength, "output_norm.weight")])
            .Then(MatrixManifest(f, c)).As(WeightRole.Head);

    /// <summary>Qwen4's head manifest: the output_hc_ mixer (no inject), then the matrix.</summary>
    public static BlockManifest HyperConnectionManifest(GgufFile f, ModelConfig c) =>
        GpuHcMixer.Manifest(f, c, "output_hc_", inject: false).Then(MatrixManifest(f, c)).As(WeightRole.Head);

    private static BlockManifest MatrixManifest(GgufFile f, ModelConfig c)
    {
        GgufTensor t = Matrix(f);
        return BlockManifest.Of(1, [WeightSpec.Matrix(f, t.Name)], () =>
        {
            if (t.Ne(0) != c.EmbeddingLength)
            {
                throw new NotSupportedException($"{t.Name}: rows of {t.Ne(0)}, n_embd is {c.EmbeddingLength}");
            }
            if (t.Ne(1) < c.VocabSize)
            {
                throw new InvalidDataException($"{t.Name} has {t.Ne(1)} rows, vocabulary has {c.VocabSize}");
            }
        }).As(WeightRole.Head);
    }

    public bool Tied => _w.Name == "token_embd.weight";

    /// <summary>Writes logits [rows.Length x vocab]. A head matrix with more rows than the vocabulary (padded
    /// output tensors) computes them all; only the first <see cref="ModelConfig.VocabSize"/> of each row are
    /// copied out.</summary>
    public void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits)
    {
        ModelConfig c = _b.Config;
        int stride = _w.Rows;
        int vocab = c.VocabSize;
        int m = rows.Length;
        if (logits.Length < (long)m * vocab)
        {
            throw new ArgumentException($"Logits buffer too small: {logits.Length} < {m} x {vocab}");
        }
        _b.EnsureOnGpu(hidden);
        _b.FlushPendingResidual();
        GpuKernels k = _b.Kernels;
        int perPass = (int)(_normed.Size / ((ulong)c.EmbeddingLength * 4));
        for (int done = 0; done < m;)
        {
            int count = Math.Min(perPass, m - done);
            // Normalize the requested rows into a dense [count x n_embd] block (one dispatch per contiguous run).
            for (int i = 0; i < count;)
            {
                int run = 1;
                while (i + run < count && rows[done + i + run] == rows[done + i] + run)
                {
                    run++;
                }
                int row = rows[done + i];
                if ((uint)row >= (uint)hidden.NTokens)
                {
                    throw new ArgumentOutOfRangeException(nameof(rows), $"row {row} of {hidden.NTokens}");
                }
                _headNorm.Rows(_b.Hidden, row, run, i, _normed);
                i += run;
            }
            _headNorm.Finish(count, _normed);
            _w.MatMul(k, _normed, count, _logits);
            ulong bytes = (ulong)count * (ulong)stride * 4;
            _b.Device.Copy(_readback.Slice(0, bytes), _logits.Slice(0, bytes));
            long t0 = Cpu.CpuProfiler.Start();
            _b.WaitSpin(_b.Submit("logits"));
            Cpu.CpuProfiler.Stop("gpu.wait-logits", t0);
            if (stride == vocab)
            {
                new ReadOnlySpan<float>(_readback.MappedPointer, count * vocab)
                    .CopyTo(logits.Slice(done * vocab, count * vocab));
            }
            else
            {
                for (int r = 0; r < count; r++)
                {
                    new ReadOnlySpan<float>((float*)_readback.MappedPointer + (long)r * stride, vocab)
                        .CopyTo(logits.Slice((done + r) * vocab, vocab));
                }
            }
            done += count;
        }
    }

    public void Dispose()
    {
        _normed.Dispose();
        _logits.Dispose();
        _readback.Dispose();
    }
}
