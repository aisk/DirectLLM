using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Vision;

/// <summary>Runs a <see cref="VisionModel"/> on the GPU: the same graph as <see cref="CpuVisionEncoder"/> over the
/// engine's GEMM (F32 patch kernel, F16 / Q8_0 matrices with fp32 activations) and the vision kernels of
/// <see cref="GpuKernels"/> (LayerNorm, bias + GELU, full attention with the 2D RoPE fused in). The host computes the
/// position embedding and the RoPE table of each image and uploads them with the patches; the merger's output is read
/// back. Weights and the activations of the largest image (<see cref="ImageTokenLimits.MaxTokens"/>) are allocated
/// once, when it is built.
///
/// A feed-forward width that is not a multiple of the down matrix's block (Qwen4's 4304) is padded with zero rows of
/// the up matrix and zero columns of the down matrix, so the GEMM sees whole blocks and the padding adds nothing.</summary>
internal sealed unsafe class GpuVisionEncoder : IDisposable
{
    private readonly VisionModel _m;
    private readonly GpuDevice _gpu;
    private readonly GpuKernels _k;
    private readonly GpuArena _weights;
    private readonly List<GpuBuffer> _buffers = new();
    private readonly int _maxPatches, _ffp;

    private sealed record Matrix(GgmlType Type, GpuBufferRange W, int NIn, int NOut, GpuBufferRange B);

    private sealed record Layer(GpuBufferRange Ln1W, GpuBufferRange Ln1B, GpuBufferRange Ln2W, GpuBufferRange Ln2B,
        Matrix Qkv, Matrix Out, Matrix Up, Matrix Down);

    private readonly Matrix _patch, _merge0, _merge2;
    private readonly Layer[] _layers;
    private readonly GpuBufferRange _postW, _postB;

    // Activations: residual, normed, attention output, QKV, the MLP (and patches, and the merger's hidden), rope, out.
    private readonly GpuBuffer _x, _h, _att, _qkv, _u, _rope, _out;

    /// <summary>Builds the encoder on <paramref name="gpu"/> for images of at most <paramref name="limits"/>.MaxTokens
    /// tokens, running the load's <paramref name="paths"/> (the language model's: the choices its calibration made,
    /// the compute units for the GEMM tiles). Throws
    /// <see cref="NotSupportedException"/> when a matrix has no GPU kernel and <see cref="OutOfVideoMemoryException"/>
    /// when the buffers do not fit.</summary>
    public GpuVisionEncoder(VisionModel model, GpuDevice gpu, ImageTokenLimits limits, KernelPaths paths)
    {
        if (Unsupported(model) is { } why)
        {
            throw new NotSupportedException(why);
        }
        _m = model;
        _gpu = gpu;
        _k = new GpuKernels(gpu, paths);
        VisionConfig c = model.Config;
        _ffp = PaddedFeedForward(c, model.Layers[0].Down.Type);
        _maxPatches = limits.MaxTokens * c.MergeSize * c.MergeSize;
        _weights = new GpuArena(gpu, "vision");
        try
        {
            _weights.ExpectedBytes = WeightRequests(model).Aggregate(0UL, (sum, r) => sum + GpuArena.Footprint(r));
            int d = c.Width;
            _patch = Upload(model.Patch, model.PatchBias, d, 0);
            _layers = model.Layers.Select(l => new Layer(
                Vector(l.Ln1W, d), Vector(l.Ln1B, d), Vector(l.Ln2W, d), Vector(l.Ln2B, d),
                Upload(l.Qkv, l.QkvB, 3 * d, 0), Upload(l.Out, l.OutB, d, 0),
                Upload(l.Up, l.UpB, c.FeedForward, _ffp - c.FeedForward), UploadDown(l.Down, l.DownB, d))).ToArray();
            _postW = Vector(model.PostLnW, d);
            _postB = Vector(model.PostLnB, d);
            _merge0 = Upload(model.Merge0, model.Merge0B, 4 * d, 0);
            _merge2 = Upload(model.Merge2, model.Merge2B, c.ProjectionDim, 0);

            long p = _maxPatches;
            _x = Buffer(p * d, "vision-x");
            _h = Buffer(p * d, "vision-h");
            _att = Buffer(p * d, "vision-att");
            _qkv = Buffer(p * 3 * d, "vision-qkv");
            _u = Buffer(p * Math.Max(Math.Max(_ffp, d), c.PatchElements), "vision-ffn");
            _rope = Buffer(p * c.HeadDim, "vision-rope");
            _out = Buffer(p / 4 * c.ProjectionDim, "vision-out");
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Why the GPU kernels cannot run the encoder of <paramref name="model"/>, or null.</summary>
    public static string? Unsupported(VisionModel model) => Unsupported(model.File);

    /// <summary>Why the GPU kernels cannot run the encoder of the mmproj <paramref name="file"/> (header only), or
    /// null. The patch kernel is widened to F32 on load (<see cref="VisionModel.Patch"/>), so only the block matrices
    /// and the merger count.</summary>
    public static string? Unsupported(GgufFile file)
    {
        VisionConfig c = VisionConfig.FromGguf(file);
        if (c.HeadDim > 128 || c.Width % 4 != 0 || c.ProjectionDim % 4 != 0)
        {
            return $"head_dim {c.HeadDim}, width {c.Width}, projection {c.ProjectionDim}";
        }
        string[] names =
        [
            "v.blk.0.attn_qkv.weight", "v.blk.0.attn_out.weight", "v.blk.0.ffn_up.weight", "mm.0.weight", "mm.2.weight",
            "v.blk.0.ffn_down.weight",
        ];
        foreach (string name in names)
        {
            GgufTensor t = file.GetTensor(name);
            if (!GpuKernels.SupportsMatMul(t.Type))
            {
                return $"{name}: no GPU kernel for {t.Type}";
            }
            if (name != "v.blk.0.ffn_down.weight" && t.Ne(0) % GpuKernels.RowGranularity(t.Type) != 0)
            {
                return $"{name}: {t.Ne(0)} columns are not whole {t.Type} blocks";
            }
        }
        GgmlType down = file.GetTensor("v.blk.0.ffn_down.weight").Type;
        if (PaddedFeedForward(c, down) != c.FeedForward && down is not (GgmlType.F16 or GgmlType.BF16 or GgmlType.F32))
        {
            return $"v.blk.0.ffn_down.weight: {c.FeedForward} columns of {down} cannot be padded";
        }
        return null;
    }

    /// <summary>The feed-forward width rounded up to whole blocks of the down matrix's type.</summary>
    private static int PaddedFeedForward(VisionConfig c, GgmlType down)
    {
        int g = GpuKernels.RowGranularity(down);
        return (c.FeedForward + g - 1) / g * g;
    }

    /// <summary>The weight arena's requests in bytes (the planner's <see cref="VramBytes"/> sums their footprints).</summary>
    private static IEnumerable<ulong> WeightRequests(VisionModel m) => WeightRequests(m.Config, m.Layers[0].Up.Type,
        m.Layers[0].Down.Type, m.Layers[0].Qkv.Type, m.Layers[0].Out.Type, m.Merge0.Type, m.Merge2.Type);

    private static IEnumerable<ulong> WeightRequests(VisionConfig c, GgmlType up, GgmlType down, GgmlType qkv,
        GgmlType outType, GgmlType merge0, GgmlType merge2)
    {
        int d = c.Width, ffp = PaddedFeedForward(c, down);
        ulong M(GgmlType t, int nIn, int nOut) => GpuKernels.WeightBytes(t, nIn, nOut) + GpuKernels.WeightTailPadding;
        ulong V(int n) => (ulong)n * 4;
        yield return M(GgmlType.F32, c.PatchElements, d);
        yield return V(d);
        for (int i = 0; i < c.Layers; i++)
        {
            yield return V(d);
            yield return V(d);
            yield return V(d);
            yield return V(d);
            yield return M(qkv, d, 3 * d);
            yield return V(3 * d);
            yield return M(outType, d, d);
            yield return V(d);
            yield return M(up, d, ffp);
            yield return V(ffp);
            yield return M(down, ffp, d);
            yield return V(d);
        }
        yield return V(d);
        yield return V(d);
        yield return M(merge0, 4 * d, 4 * d);
        yield return V(4 * d);
        yield return M(merge2, 4 * d, c.ProjectionDim);
        yield return V(c.ProjectionDim);
    }

    /// <summary>The activations of an image of <paramref name="patches"/> patches (see the fields), in bytes.</summary>
    public static ulong ActivationBytes(VisionConfig c, int ffp, long patches)
    {
        long d = c.Width;
        long floats = patches * (d * 6 + Math.Max(Math.Max(ffp, d), c.PatchElements) + c.HeadDim) +
                      patches / 4 * c.ProjectionDim;
        return (ulong)floats * 4;
    }

    /// <summary>VRAM of a GPU encoder for the mmproj <paramref name="file"/> (header only) and images of at most
    /// <paramref name="limits"/>: the weight arena and the activations; 0 when the GPU kernels do not cover it
    /// (<see cref="Unsupported(GgufFile)"/>).</summary>
    public static ulong VramBytes(GgufFile file, ImageTokenLimits limits)
    {
        if (Unsupported(file) is not null)
        {
            return 0;
        }
        VisionConfig c = VisionConfig.FromGguf(file);
        GgmlType T(string name) => file.GetTensor(name).Type;
        IEnumerable<ulong> requests = WeightRequests(c, T("v.blk.0.ffn_up.weight"), T("v.blk.0.ffn_down.weight"),
            T("v.blk.0.attn_qkv.weight"), T("v.blk.0.attn_out.weight"), T("mm.0.weight"), T("mm.2.weight"));
        int ffp = PaddedFeedForward(c, T("v.blk.0.ffn_down.weight"));
        long patches = (long)limits.MaxTokens * c.MergeSize * c.MergeSize;
        return GpuArena.Simulate(requests) + ActivationBytes(c, ffp, patches);
    }

    /// <summary>VRAM the encoder holds (weights and activations).</summary>
    public ulong AllocatedBytes => _weights.ReservedBytes + (ulong)_buffers.Sum(b => (long)b.Size);

    private GpuBuffer Buffer(long floats, string name)
    {
        GpuBuffer b = _gpu.CreateBuffer((ulong)Math.Max(16, floats * 4), GpuBufferKind.Device, name);
        _buffers.Add(b);
        return b;
    }

    private GpuBufferRange Vector(float* v, int n, int pad = 0)
    {
        GpuBufferRange r = _weights.Allocate((ulong)(n + pad) * 4, "vector");
        if (pad > 0)
        {
            float[] padded = new float[n + pad];
            new ReadOnlySpan<float>(v, n).CopyTo(padded);
            _gpu.Upload<float>(r.Buffer, padded, r.Offset);
        }
        else
        {
            _gpu.Upload(r, (byte*)v, (ulong)n * 4);
        }
        return r;
    }

    /// <summary>Uploads a matrix in its GGUF layout, with <paramref name="padRows"/> zero rows (and bias entries) after
    /// it, and its bias.</summary>
    private Matrix Upload(in WeightRef w, float* bias, int nOut, int padRows)
    {
        ulong bytes = GpuKernels.WeightBytes(w.Type, w.Cols, w.Rows);
        ulong total = GpuKernels.WeightBytes(w.Type, w.Cols, w.Rows + padRows) + GpuKernels.WeightTailPadding;
        GpuBufferRange r = _weights.Allocate(total, w.Name);
        _gpu.Upload(r, w.Data, bytes);
        if (total > bytes)
        {
            _gpu.Upload(r.Buffer, new byte[total - bytes], r.Offset + bytes);
        }
        return new Matrix(w.Type, r, w.Cols, w.Rows + padRows, Vector(bias, nOut, padRows));
    }

    /// <summary>Uploads the down matrix with its columns padded to <see cref="_ffp"/> (zeros), and its bias.</summary>
    private Matrix UploadDown(in WeightRef w, float* bias, int nOut)
    {
        if (_ffp == w.Cols)
        {
            return Upload(w, bias, nOut, 0);
        }
        int src = (int)GgmlTypeInfo.RowSize(w.Type, w.Cols), dst = (int)GgmlTypeInfo.RowSize(w.Type, _ffp);
        ulong bytes = (ulong)dst * (ulong)w.Rows;
        GpuBufferRange r = _weights.Allocate(bytes + GpuKernels.WeightTailPadding, w.Name);
        byte[] padded = new byte[bytes + GpuKernels.WeightTailPadding];
        for (int row = 0; row < w.Rows; row++)
        {
            new ReadOnlySpan<byte>(w.Data + (long)row * src, src).CopyTo(padded.AsSpan((int)((long)row * dst)));
        }
        _gpu.Upload<byte>(r.Buffer, padded, r.Offset);
        return new Matrix(w.Type, r, _ffp, w.Rows, Vector(bias, nOut));
    }

    /// <summary>y (+)= x · Wᵀ + b for n rows, then GELU when <paramref name="gelu"/>. x is consumed: for Q8_0-family
    /// weights it is first rounded in place to its Q8_0 quantization, as the CPU encoder and ggml quantize the
    /// activations of those matrices (without it the Q8_0 mmproj's output moves away from both: mean cosine 0.991
    /// against mtmd on vision_stripes.png instead of 0.995).</summary>
    private void Linear(Matrix m, GpuBuffer x, int n, GpuBuffer y, bool accumulate = false, bool gelu = false)
    {
        if (Quant.ActivationQuant.VecDotType(m.Type) == GgmlType.Q8_0)
        {
            _k.RoundToQ8(x.Slice(0, (ulong)n * (ulong)m.NIn * 4), (long)n * m.NIn);
        }
        GpuBufferRange yr = y.Slice(0, (ulong)n * (ulong)m.NOut * 4);
        if (accumulate)
        {
            // y += b, then y += x · Wᵀ.
            _k.BiasAdd(yr, m.B, n, m.NOut);
            _k.Gemm(m.Type, m.W, m.NIn, m.NOut, x.Slice(0, (ulong)n * (ulong)m.NIn * 4), n, yr, accumulate: true);
            return;
        }
        _k.Gemm(m.Type, m.W, m.NIn, m.NOut, x.Slice(0, (ulong)n * (ulong)m.NIn * 4), n, yr);
        _k.BiasAdd(yr, m.B, n, m.NOut, gelu);
    }

    /// <summary>Encodes one image; returns [TokenCount][ProjectionDim] in token order, like
    /// <see cref="CpuVisionEncoder.Encode"/>. Records into the device's open list and submits after every block
    /// through <paramref name="submit"/> (default <see cref="GpuDevice.Submit"/>: a GPU backend passes its own), so
    /// no submission runs long; waits for the result. The caller serializes calls with every other use of the
    /// device. The host-side work runs on <paramref name="pool"/> (serial without one).</summary>
    public float[] Encode(PreprocessedImage image, Func<string, ulong>? submit = null, CpuThreadPool? pool = null)
    {
        VisionConfig c = _m.Config;
        if (image.PatchSize != c.PatchSize || image.Patches.Length != (long)image.PatchCount * c.PatchElements)
        {
            throw new ArgumentException("image was preprocessed for another patch size", nameof(image));
        }
        int n = image.PatchCount, d = c.Width;
        if (n > _maxPatches)
        {
            throw new ArgumentException($"{image.TokenCount} image tokens exceed the encoder's {_maxPatches / 4}");
        }
        submit ??= what => _gpu.Submit(what);

        // Host side: the patch bias plus the position embedding is the residual the patch GEMM accumulates into.
        float[] x0 = _m.PositionEmbeddings(image.PatchesX, image.PatchesY, pool);
        float* bias = _m.PatchBias;
        VisionParallel.For(pool, n, (t0, t1) =>
        {
            for (int t = t0; t < t1; t++)
            {
                Span<float> row = x0.AsSpan(t * d, d);
                for (int i = 0; i < d; i++)
                {
                    row[i] += bias[i];
                }
            }
        });
        float[] rope = _m.RopeTable(image.PatchesX, image.PatchesY);
        try
        {
            _gpu.Upload<float>(_x, x0);
            _gpu.Upload<float>(_rope, rope);
            _gpu.Upload<float>(_u, image.Patches);

            _k.Gemm(GgmlType.F32, _patch.W, _patch.NIn, _patch.NOut, _u.Slice(0, (ulong)n * (ulong)_patch.NIn * 4), n,
                _x.Slice(0, (ulong)n * (ulong)d * 4), accumulate: true);
            GpuBufferRange xr = _x.Slice(0, (ulong)n * (ulong)d * 4), hr = _h.Slice(0, xr.Length);
            float eps = c.Eps;
            foreach (Layer l in _layers)
            {
                _k.LayerNorm(xr, l.Ln1W, l.Ln1B, hr, n, d, eps);
                Linear(l.Qkv, _h, n, _qkv);
                _k.VisionAttention(_qkv.Slice(0, (ulong)n * (ulong)d * 12), _rope.Slice(0, (ulong)n * (ulong)c.HeadDim * 4),
                    _att.Slice(0, xr.Length), n, c.Heads, c.HeadDim);
                Linear(l.Out, _att, n, _x, accumulate: true);
                _k.LayerNorm(xr, l.Ln2W, l.Ln2B, hr, n, d, eps);
                Linear(l.Up, _h, n, _u, gelu: true);
                Linear(l.Down, _u, n, _x, accumulate: true);
                submit("vision block");
            }
            _k.LayerNorm(xr, _postW, _postB, hr, n, d, eps);
            // Merger: the 4 patches of a token are consecutive rows, so h is already [n/4][4d].
            int tokens = n / 4;
            Linear(_merge0, _h, tokens, _u, gelu: true);
            Linear(_merge2, _u, tokens, _out);
            submit("vision merger");
            float[] output = new float[(long)tokens * c.ProjectionDim];
            _gpu.Readback<float>(_out, output);
            return output;
        }
        catch
        {
            // Leave no recorded work that uses these buffers behind (the next upload into them would throw).
            if (!_gpu.IsLost && _gpu.HasPendingWork)
            {
                try
                {
                    submit("aborted vision encode");
                }
                catch (Exception)
                {
                    _gpu.DiscardPendingWork();
                }
            }
            throw;
        }
    }

    public void Dispose()
    {
        foreach (GpuBuffer b in _buffers)
        {
            b.Dispose();
        }
        _buffers.Clear();
        _weights.Dispose();
    }
}
