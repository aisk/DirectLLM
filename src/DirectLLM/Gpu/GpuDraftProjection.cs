using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The MTP draft projection on the GPU, over the output head's matrix in VRAM (<see cref="GpuOutputHead.Weight"/>):
/// the normalized row is uploaded, the first <see cref="Rows"/> logits computed and read back, the argmax taken on the
/// CPU. Its own buffers: the row and the logits (<see cref="VramBytes"/>).</summary>
internal sealed unsafe class GpuDraftProjection : IDraftProjection
{
    private readonly GpuBackend _b;
    private readonly GpuWeight _w;
    private readonly GpuBuffer _xUpload, _x, _y, _readback;
    private readonly int _vocab;

    /// <param name="rows">Vocabulary rows to pick from; 0 or more than the vocabulary: all of it.</param>
    public GpuDraftProjection(GpuBackend backend, GpuOutputHead head, int rows)
    {
        _b = backend;
        _w = head.Weight;
        int vocab = backend.Config.VocabSize;
        Rows = rows > 0 ? Math.Min(rows, vocab) : vocab;
        _vocab = vocab;
        ulong rowBytes = (ulong)_w.Cols * 4;
        GpuDevice d = backend.Device;
        try
        {
            _xUpload = d.CreateBuffer(rowBytes, GpuBufferKind.Upload, "draft-x-upload");
            _x = d.CreateBuffer(rowBytes, GpuBufferKind.Device, "draft-x");
            _y = d.CreateBuffer((ulong)vocab * 4, GpuBufferKind.Device, "draft-logits");
            _readback = d.CreateBuffer((ulong)vocab * 4, GpuBufferKind.Readback, "draft-logits-readback");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public int Rows { get; }

    public bool WholeVocabulary { get; set; }

    /// <summary>VRAM of the projection's own buffers for n_embd inputs and a vocabulary of <paramref name="rows"/>
    /// (the logits buffer holds the whole vocabulary, <see cref="WholeVocabulary"/>).</summary>
    public static ulong VramBytes(int nEmbd, int rows) => (ulong)nEmbd * 4 + (ulong)rows * 4;

    public int Argmax(float* x)
    {
        ulong rowBytes = (ulong)_w.Cols * 4;
        Buffer.MemoryCopy(x, _xUpload.MappedPointer, (long)rowBytes, (long)rowBytes);
        _b.Device.Copy(_x.Slice(0, rowBytes), _xUpload.Slice(0, rowBytes));
        return Argmax(_x.Slice(0, rowBytes));
    }

    /// <summary>The draft for the normalized row <paramref name="x"/> [n_embd] in VRAM (<see cref="GpuMtpHead"/>):
    /// records the projection after the work that wrote the row, submits and waits for the logits.</summary>
    public int Argmax(GpuBufferRange x)
    {
        int rows = WholeVocabulary ? _vocab : Rows;
        ulong bytes = (ulong)rows * 4;
        (GgmlType type, GpuBufferRange w) = _w.Direct;
        _b.Kernels.MatVec(type, w, _w.Cols, rows, x, _y.Slice(0, bytes));
        _b.Device.Copy(_readback.Slice(0, bytes), _y.Slice(0, bytes));
        long t0 = Cpu.CpuProfiler.Start();
        _b.WaitSpin(_b.Submit("draft"));
        Cpu.CpuProfiler.Stop("gpu.wait-draft", t0);
        return Cpu.CpuOps.Argmax((float*)_readback.MappedPointer, rows);
    }

    public void Dispose()
    {
        _xUpload?.Dispose();
        _x?.Dispose();
        _y?.Dispose();
        _readback?.Dispose();
    }
}
