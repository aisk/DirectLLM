using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Gpu;

/// <summary>Qwen4's n-gram embedding (PLE) on the GPU (see <see cref="CpuPle"/>). The host hashes each token's rows
/// and dequantizes just those rows of the n-gram table from the mmap (16 rows of 128 for Qwen4-35B-A3B: 88 bytes each in
/// Q5_0), then uploads them through a staging buffer: the table itself never reaches VRAM. The GPU computes the key
/// and value projections, the per-stream gate (ple_gate.hlsl) and the dilated conv with the residual add
/// (ple_conv.hlsl). The conv history lives in VRAM after the layer's DeltaNet state and the last token ids on the host
/// side of it (<see cref="GpuDeltaNetStateLayer.Extra"/>, <see cref="GpuDeltaNetStateLayer.Host"/>), so both follow
/// its checkpoints.</summary>
public sealed unsafe class GpuPle : IDisposable
{
    private readonly GpuBackend _b;
    private readonly Qwen4Config _q;
    private readonly GgufTensor _table;
    private readonly byte* _tableData;
    private readonly long _tableRowBytes;
    private readonly float _tableScale;
    private readonly GpuWeight _wKey, _wValue;
    private readonly GpuBufferRange _gammas, _taps;
    private readonly bool _roundInputs;
    private readonly GpuBuffer _emb, _normed, _key, _value, _gated;
    private readonly GpuBuffer[] _staging = new GpuBuffer[2];
    private int _stagingIndex;
    private readonly int _layer;

    public GpuPle(GpuBackend backend, GgufFile f, int layer)
    {
        _b = backend;
        _layer = layer;
        ModelConfig c = backend.Config;
        _q = c.Qwen4!;
        Qwen4Config q = _q;
        int nEmbd = c.EmbeddingLength, hcDim = c.HiddenWidth, embDim = q.PleEmbedDim;
        string p = $"blk.{layer}.";
        CheckShapes(c);
        _table = f.GetTensor("per_layer_token_embd.weight");
        if (_table.Ne(0) != q.PleHeadDim || !Dequant.IsSupported(_table.Type))
        {
            throw new NotSupportedException($"per_layer_token_embd: {_table} (expected rows of {q.PleHeadDim})");
        }
        long tableRows = _table.Ne(1);
        for (int h = 0; h < q.PleHeads; h++)
        {
            if (q.PleHeadOffsets[h] + q.PleHeadVocab[h] > (ulong)tableRows)
            {
                throw new InvalidDataException($"PLE head {h} reaches past the {tableRows} table rows");
            }
        }
        _tableData = f.TensorData(_table);
        _tableRowBytes = _table.ByteSize / tableRows;
        _tableScale = f.FindTensor("per_layer_token_embd.scale") is { } scale
            ? *(float*)f.TensorData(scale)
            : 1.0f;
        _wKey = GpuWeight.Upload(backend, f, p + "ple_key.weight", embDim, hcDim);
        _wValue = GpuWeight.Upload(backend, f, p + "ple_value.weight", embDim, nEmbd);
        _gammas = backend.UploadVectors(f, p + "ple_norms", hcDim, p + "ple_norm_key.weight",
            p + "ple_norm_query.weight", p + "ple_norm_conv.weight");
        GgufTensor conv = f.GetTensor(p + "ple_conv1d.weight");
        if (conv.ElementCount != (long)hcDim * q.PleConvKernel || conv.Ne(0) != q.PleConvKernel ||
            conv.Type is not (GgmlType.F32 or GgmlType.F16))
        {
            throw new InvalidDataException($"{conv.Name}: expected F32/F16 [{q.PleConvKernel} x {hcDim}], got {conv}");
        }
        _taps = backend.UploadAsF32(f, conv);
        _roundInputs = conv.Type == GgmlType.F16;
        _emb = backend.Scratch[EmbScratch];
        _normed = backend.Scratch[NormedScratch];
        _key = backend.Scratch[ScratchNames.HcXn];
        _value = backend.Scratch[ScratchNames.Y];
        _gated = backend.Scratch[ScratchNames.HcGate];
        ulong b = (ulong)backend.MaxBatch * 4;
        var created = new List<GpuBuffer>();
        try
        {
            for (int i = 0; i < _staging.Length; i++)
            {
                _staging[i] = Track(backend.Device.CreateBuffer(b * (ulong)embDim, GpuBufferKind.HostVisible, $"ple-in-{i}"));
            }
        }
        catch
        {
            foreach (GpuBuffer x in created)
            {
                x.Dispose();
            }
            throw;
        }

        GpuBuffer Track(GpuBuffer x)
        {
            created.Add(x);
            return x;
        }
    }

    /// <summary>Throws when the GPU kernels do not cover the n-gram embedding's shapes.</summary>
    public static void CheckShapes(ModelConfig c)
    {
        Qwen4Config q = c.Qwen4!;
        if (q.PleConvKernel < 2 || q.PleConvKernel > GpuKernels.PleMaxConvKernel ||
            q.PleConvHistory > GpuKernels.PleMaxConvHistory || q.PleEmbedDim % 32 != 0 || c.EmbeddingLength % 4 != 0)
        {
            throw new NotSupportedException(
                $"GPU n-gram embedding: conv kernel {q.PleConvKernel} (2-{GpuKernels.PleMaxConvKernel}), history " +
                $"{q.PleConvHistory} (at most {GpuKernels.PleMaxConvHistory}), embedding {q.PleEmbedDim} (a multiple of 32)");
        }
    }

    private const string EmbScratch = "ple-emb", NormedScratch = "ple-normed";

    /// <summary>The n-gram embedding's manifest on its layer: its weights in upload order (key, value, the three
    /// norms, the conv taps widened to F32) and its decode kernels (key, value, gate, conv). The table itself stays
    /// in the mmap (<see cref="TableManifest"/>).</summary>
    public static BlockManifest Manifest(GgufFile f, ModelConfig c, int layer)
    {
        string p = $"blk.{layer}.";
        return BlockManifest.Of(4,
        [
            WeightSpec.Matrix(f, p + "ple_key.weight"),
            WeightSpec.Matrix(f, p + "ple_value.weight"),
            WeightSpec.Vectors(c.HiddenWidth, p + "ple_norm_key.weight", p + "ple_norm_query.weight",
                p + "ple_norm_conv.weight"),
            WeightSpec.WidenedF32(f, p + "ple_conv1d.weight"),
        ], () => CheckShapes(c));
    }

    /// <summary>The n-gram table: read on the host, only the rows a token hashes to.</summary>
    public static WeightSpec TableManifest => WeightSpec.Host(WeightRole.Ngram, "per_layer_token_embd.weight");

    /// <summary>Scratch: the gathered embedding and the conv input (the staging is host memory), and the
    /// hyper-connection buffers it borrows for the key, value and gate (<see cref="GpuHcMixer.Scratch"/>).</summary>
    public static IEnumerable<ScratchBuffer> Scratch(ModelConfig c) =>
    [
        ScratchBuffer.PerToken(EmbScratch, c.Qwen4!.PleEmbedDim),
        ScratchBuffer.PerToken(NormedScratch, c.HiddenWidth),
        ScratchBuffer.PerToken(ScratchNames.HcXn, c.HiddenWidth),
        ScratchBuffer.PerToken(ScratchNames.HcGate, c.HiddenWidth),
        ScratchBuffer.PerToken(ScratchNames.Y, c.EmbeddingLength),
    ];

    /// <summary>Records the n-gram embedding of <paramref name="tokens"/> into the residual (Hidden) and moves the
    /// state on by n tokens.</summary>
    public void Record(ReadOnlySpan<int> tokens, GpuDeltaNetStateLayer st)
    {
        int n = tokens.Length;
        if (n == 0)
        {
            throw new InvalidOperationException($"Layer {_layer}: the n-gram embedding needs the batch's token ids");
        }
        GpuBackend b = _b;
        ModelConfig c = b.Config;
        Qwen4Config q = _q;
        GpuKernels k = b.Kernels;
        int heads = q.PleHeads, headDim = q.PleHeadDim, embDim = q.PleEmbedDim, nPrev = q.PleNgramSize - 1;
        long t0 = CpuProfiler.Start();
        Span<int> host = st.Host;
        Span<int> prev = stackalloc int[nPrev];
        for (int i = 0; i < nPrev; i++)
        {
            prev[i] = host[i] - 1;
        }
        int[] rows = new int[n * heads];
        CpuPle.HashRows(q, tokens, prev, rows);

        // Gather the rows on the host straight into a staging buffer, then copy them in on the queue.
        GpuBuffer staging = _staging[_stagingIndex];
        _stagingIndex = (_stagingIndex + 1) % _staging.Length;
        if (staging.Epoch == b.Device.OpenEpoch)
        {
            b.Submit("ple upload");
        }
        if (!b.Device.IsComplete(staging.LastUseFence))
        {
            b.Device.Wait(staging.LastUseFence);
        }
        float* dst = (float*)staging.MappedPointer;
        byte* table = _tableData;
        long rowBytes = _tableRowBytes;
        GgmlType type = _table.Type;
        float scale = _tableScale;
        void Gather(int i)
        {
            float* d = dst + (long)i * headDim;
            if (scale == 1.0f)
            {
                Dequant.Row(type, table + rows[i] * rowBytes, d, headDim);
                return;
            }
            float* tmp = stackalloc float[headDim];
            Dequant.Row(type, table + rows[i] * rowBytes, tmp, headDim);
            for (int j = 0; j < headDim; j++)
            {
                d[j] = tmp[j] * scale;
            }
        }
        if (rows.Length >= 256)
        {
            Parallel.For(0, rows.Length, Gather);
        }
        else
        {
            for (int i = 0; i < rows.Length; i++)
            {
                Gather(i);
            }
        }
        ulong bytes = (ulong)n * (ulong)embDim * 4;
        b.Device.Copy(_emb.Slice(0, bytes), staging.Slice(0, bytes));
        CpuProfiler.Stop("ple.gather", t0);

        _wKey.MatMul(k, _emb, n, _key);
        _wValue.MatMul(k, _emb, n, _value);
        k.PleGate(b.Hidden, _key, _value, _gammas, _gated, _normed, n, c.EmbeddingLength, q.HcCount, c.RmsEps);
        k.PleConv(_normed, _gated, _taps, b.Hidden, st.Extra, n, c.HiddenWidth, q.PleConvKernel, q.PleNgramSize,
            _roundInputs);

        // The last token ids move on with the state.
        for (int i = 0; i < nPrev; i++)
        {
            int back = n - nPrev + i;
            prev[i] = back >= 0 ? tokens[back] + 1 : host[i + n];
        }
        prev.CopyTo(host);
    }

    public void Dispose()
    {
        foreach (GpuBuffer s in _staging)
        {
            s.Dispose();
        }
    }
}
