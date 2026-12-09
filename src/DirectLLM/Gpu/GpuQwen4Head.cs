using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>Qwen4's output head on the GPU: the final hyper-connection mixer (in place of output_norm) for the
/// requested rows, then the output projection; logits are read back like <see cref="GpuOutputHead"/>.</summary>
public sealed unsafe class GpuQwen4Head : IOutputHead
{
    private const int MaxRowsPerPass = 32;

    private readonly GpuBackend _b;
    private readonly GpuHcMixer _mix;
    private readonly GpuWeight _w;
    private readonly GpuBuffer _mixed;
    private readonly GpuBuffer _logits;
    private readonly GpuBuffer _readback;

    public GpuQwen4Head(GpuBackend backend, GgufFile f)
    {
        _b = backend;
        ModelConfig c = backend.Config;
        _mix = new GpuHcMixer(backend, f, "output_hc_", inject: false);
        GgufTensor t = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        _w = GpuWeight.Upload(backend, f, t.Name, c.EmbeddingLength, checked((int)t.Ne(1)));
        if (_w.Rows < c.VocabSize)
        {
            throw new InvalidDataException($"{t.Name} has {_w.Rows} rows, vocabulary has {c.VocabSize}");
        }
        int rows = Math.Min(MaxRowsPerPass, backend.MaxBatch);
        _mixed = backend.Device.CreateBuffer((ulong)rows * (ulong)c.EmbeddingLength * 4, GpuBufferKind.Device, "head-mixed");
        _logits = backend.Device.CreateBuffer((ulong)rows * (ulong)_w.Rows * 4, GpuBufferKind.Device, "logits");
        _readback = backend.Device.CreateBuffer((ulong)rows * (ulong)_w.Rows * 4, GpuBufferKind.Readback, "logits-readback");
    }

    public void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits)
    {
        ModelConfig c = _b.Config;
        int stride = _w.Rows, vocab = c.VocabSize, m = rows.Length;
        if (logits.Length < (long)m * vocab)
        {
            throw new ArgumentException($"Logits buffer too small: {logits.Length} < {m} x {vocab}");
        }
        _b.EnsureOnGpu(hidden);
        GpuKernels k = _b.Kernels;
        int perPass = (int)(_mixed.Size / ((ulong)c.EmbeddingLength * 4));
        for (int done = 0; done < m;)
        {
            int count = Math.Min(perPass, m - done);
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
                _mix.Normalize(_b.Hidden, row, run, i);
                i += run;
            }
            _mix.MixNormalized(count, _mixed);
            _w.MatMul(k, _mixed, count, _logits);
            ulong bytes = (ulong)count * (ulong)stride * 4;
            _b.Device.Copy(_readback.Slice(0, bytes), _logits.Slice(0, bytes));
            long t0 = CpuProfiler.Start();
            _b.WaitSpin(_b.Submit("logits"));
            CpuProfiler.Stop("gpu.wait-logits", t0);
            for (int r = 0; r < count; r++)
            {
                new ReadOnlySpan<float>((float*)_readback.MappedPointer + (long)r * stride, vocab)
                    .CopyTo(logits.Slice((done + r) * vocab, vocab));
            }
            done += count;
        }
    }

    public void Dispose()
    {
        _mixed.Dispose();
        _logits.Dispose();
        _readback.Dispose();
    }
}
