using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The MTP draft projection on the GPU, over the output head's matrix in VRAM (<see cref="GpuOutputHead.Weight"/>):
/// the normalized row is uploaded, the first <see cref="Rows"/> logits computed and read back, the argmax taken on the
/// CPU. Its own buffers: the row and the logits (<see cref="VramBytes"/>).</summary>
public sealed unsafe class GpuDraftProjection : IDraftProjection
{
    private readonly GpuBackend _b;
    private readonly GpuWeight _w;
    private readonly GpuBuffer _xUpload, _x, _y, _readback;

    /// <param name="rows">Vocabulary rows to pick from; 0 or more than the vocabulary: all of it.</param>
    public GpuDraftProjection(GpuBackend backend, GpuOutputHead head, int rows)
    {
        _b = backend;
        _w = head.Weight;
        int vocab = backend.Config.VocabSize;
        Rows = rows > 0 ? Math.Min(rows, vocab) : vocab;
        ulong rowBytes = (ulong)_w.Cols * 4;
        GpuDevice d = backend.Device;
        try
        {
            _xUpload = d.CreateBuffer(rowBytes, GpuBufferKind.Upload, "draft-x-upload");
            _x = d.CreateBuffer(rowBytes, GpuBufferKind.Device, "draft-x");
            _y = d.CreateBuffer((ulong)Rows * 4, GpuBufferKind.Device, "draft-logits");
            _readback = d.CreateBuffer((ulong)Rows * 4, GpuBufferKind.Readback, "draft-logits-readback");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public int Rows { get; }

    /// <summary>VRAM of the projection's own buffers for <paramref name="rows"/> draft rows of n_embd inputs.</summary>
    public static ulong VramBytes(int nEmbd, int rows) => (ulong)nEmbd * 4 + (ulong)rows * 4;

    public int Argmax(float* x)
    {
        ulong rowBytes = (ulong)_w.Cols * 4;
        Buffer.MemoryCopy(x, _xUpload.MappedPointer, (long)rowBytes, (long)rowBytes);
        GpuDevice d = _b.Device;
        d.Copy(_x.Slice(0, rowBytes), _xUpload.Slice(0, rowBytes));
        _b.Kernels.MatVec(_w.Type, _w.Range, _w.Cols, Rows, _x.Slice(0, rowBytes), _y.Slice(0, (ulong)Rows * 4));
        d.Copy(_readback.Slice(0, (ulong)Rows * 4), _y.Slice(0, (ulong)Rows * 4));
        long t0 = Cpu.CpuProfiler.Start();
        _b.WaitSpin(_b.Submit("draft"));
        Cpu.CpuProfiler.Stop("gpu.wait-draft", t0);
        return Cpu.CpuOps.Argmax((float*)_readback.MappedPointer, Rows);
    }

    public void Dispose()
    {
        _xUpload?.Dispose();
        _x?.Dispose();
        _y?.Dispose();
        _readback?.Dispose();
    }
}
