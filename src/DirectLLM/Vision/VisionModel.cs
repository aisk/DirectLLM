using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Vision;

/// <summary>One ViT block's weights.</summary>
internal sealed unsafe class VisionLayer
{
    public required float* Ln1W, Ln1B, Ln2W, Ln2B;
    public required WeightRef Qkv, Out, Up, Down;
    public required float* QkvB, OutB, UpB, DownB;
}

/// <summary>A loaded mmproj GGUF (Qwen3-VL vision tower, see <see cref="VisionConfig"/>): the memory-mapped file and
/// the weights, which the CPU encoder reads in place and the GPU encoder uploads. The two temporal halves of the
/// patch kernel are summed once here (a still image feeds both).</summary>
internal sealed unsafe class VisionModel : IDisposable
{
    public GgufFile File { get; }
    public VisionConfig Config { get; }

    /// <summary>W0 + W1 as F32 [Width rows x 3·p·p], owned.</summary>
    public WeightRef Patch { get; }
    public float* PatchBias { get; }

    /// <summary>[grid·grid][Width] F32, row-major (y, x).</summary>
    public float* PositionTable { get; }

    public IReadOnlyList<VisionLayer> Layers { get; }
    public float* PostLnW { get; }
    public float* PostLnB { get; }

    /// <summary>The merger: [4·Width → 4·Width], GELU, [4·Width → ProjectionDim].</summary>
    public WeightRef Merge0 { get; }
    public float* Merge0B { get; }
    public WeightRef Merge2 { get; }
    public float* Merge2B { get; }

    /// <summary>Bytes of the encoder's weights in the file (what the GPU uploads, patch kernel counted once).</summary>
    public long WeightBytes { get; }

    private float* _patch;

    private VisionModel(GgufFile file)
    {
        File = file;
        VisionConfig c = Config = VisionConfig.FromGguf(file);
        int d = c.Width, pe = c.PatchElements;
        long bytes = 0;

        float* Vec(string name, int n)
        {
            GgufTensor t = file.GetTensor(name);
            if (!GgufFile.IsFloatType(t.Type) || t.ElementCount != n)
            {
                throw new InvalidDataException($"{name}: expected F32[{n}], got {t}");
            }
            bytes += t.ByteSize;
            return file.F32Data(t);
        }

        WeightRef Mat(string name, int cols, int rows)
        {
            GgufTensor t = file.GetTensor(name);
            WeightRef w = WeightRef.From(file, t);
            if (w.Cols != cols || w.Rows != rows)
            {
                throw new InvalidDataException($"{name}: expected {cols}x{rows}, got {w.Cols}x{w.Rows}");
            }
            if (!VecDot.HasDirect(w.Type))
            {
                throw new NotSupportedException($"{name}: weight type {w.Type} is not supported");
            }
            bytes += t.ByteSize;
            return w;
        }

        // Patch kernels: ggml [p, p, 3, d] = d rows of (channel, row, column).
        GgufTensor p0 = file.GetTensor("v.patch_embd.weight");
        GgufTensor p1 = file.GetTensor("v.patch_embd.weight.1");
        foreach (GgufTensor t in new[] { p0, p1 })
        {
            if (!GgufFile.IsFloatType(t.Type) || t.ElementCount != (long)pe * d || t.Ne(0) != c.PatchSize ||
                t.Ne(2) != 3)
            {
                throw new InvalidDataException($"{t.Name}: expected F32, F16 or BF16 [{c.PatchSize}, {c.PatchSize}, 3, {d}], got {t}");
            }
        }
        _patch = (float*)NativeMemory.AlignedAlloc((nuint)((long)pe * d * sizeof(float)), 64);
        float[] row = new float[pe];
        foreach (GgufTensor t in new[] { p0, p1 })
        {
            // An F16 or BF16 kernel (unsloth's mmproj-F16, -BF16) is widened: the sum of the two halves is kept in
            // F32 either way.
            byte* src = file.TensorData(t);
            long rowBytes = t.ByteSize / d;
            for (int r = 0; r < d; r++)
            {
                fixed (float* dst = row)
                {
                    Quant.Dequant.Row(t.Type, src + r * rowBytes, dst, pe);
                }
                float* acc = _patch + (long)r * pe;
                for (int i = 0; i < pe; i++)
                {
                    acc[i] = t == p0 ? row[i] : acc[i] + row[i];
                }
            }
        }
        Patch = new WeightRef("v.patch_embd.weight", GgmlType.F32, pe, d, (byte*)_patch);
        bytes += p0.ByteSize;
        PatchBias = Vec("v.patch_embd.bias", d);
        PositionTable = Vec("v.position_embd.weight", c.PositionGrid * c.PositionGrid * d);

        var layers = new VisionLayer[c.Layers];
        for (int l = 0; l < c.Layers; l++)
        {
            string p = $"v.blk.{l}.";
            layers[l] = new VisionLayer
            {
                Ln1W = Vec(p + "ln1.weight", d), Ln1B = Vec(p + "ln1.bias", d),
                Ln2W = Vec(p + "ln2.weight", d), Ln2B = Vec(p + "ln2.bias", d),
                Qkv = Mat(p + "attn_qkv.weight", d, 3 * d), QkvB = Vec(p + "attn_qkv.bias", 3 * d),
                Out = Mat(p + "attn_out.weight", d, d), OutB = Vec(p + "attn_out.bias", d),
                Up = Mat(p + "ffn_up.weight", d, c.FeedForward), UpB = Vec(p + "ffn_up.bias", c.FeedForward),
                Down = Mat(p + "ffn_down.weight", c.FeedForward, d), DownB = Vec(p + "ffn_down.bias", d),
            };
        }
        Layers = layers;
        PostLnW = Vec("v.post_ln.weight", d);
        PostLnB = Vec("v.post_ln.bias", d);
        Merge0 = Mat("mm.0.weight", 4 * d, 4 * d);
        Merge0B = Vec("mm.0.bias", 4 * d);
        Merge2 = Mat("mm.2.weight", 4 * d, c.ProjectionDim);
        Merge2B = Vec("mm.2.bias", c.ProjectionDim);
        WeightBytes = bytes;
    }

    /// <summary>Host memory of encoding with the mmproj <paramref name="file"/> (header only): its tensors, the summed
    /// F32 patch kernel, and the CPU encoder's activations for the largest image <paramref name="limits"/> allow on
    /// <paramref name="threads"/> threads (<see cref="CpuVisionEncoder.ScratchBytes"/>).</summary>
    public static ulong PlanBytes(GgufFile file, ImageTokenLimits limits, int threads)
    {
        VisionConfig c = VisionConfig.FromGguf(file);
        ulong weights = 0;
        foreach (GgufTensor t in file.Tensors)
        {
            weights += (ulong)t.ByteSize;
        }
        weights += (ulong)c.PatchElements * (ulong)c.Width * 4;
        int patches = limits.MaxTokens * c.MergeSize * c.MergeSize;
        return weights + (ulong)CpuVisionEncoder.ScratchBytes(c, patches, threads);
    }

    /// <summary>Opens and checks an mmproj GGUF.</summary>
    public static VisionModel Load(string path)
    {
        GgufFile file = GgufFile.Open(path);
        try
        {
            return new VisionModel(file);
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    /// <summary>The position embedding of every patch of a <paramref name="px"/> x <paramref name="py"/> patch grid,
    /// in merge order ([patch][Width]): the learned grid resized bilinearly with aligned corners (ggml_interpolate)
    /// when the patch grid differs from it. Runs on <paramref name="pool"/> (serial without one).</summary>
    public float[] PositionEmbeddings(int px, int py, CpuThreadPool? pool = null)
    {
        int d = Config.Width, g = Config.PositionGrid;
        float[] grid = new float[(long)px * py * d];
        if (px == g && py == g)
        {
            new ReadOnlySpan<float>(PositionTable, g * g * d).CopyTo(grid);
        }
        else
        {
            // ggml_compute_forward_upscale_f32, bilinear, GGML_SCALE_FLAG_ALIGN_CORNERS (pixel offset 0).
            float sf0 = px > 1 && g > 1 ? (float)(px - 1) / (g - 1) : (float)px / g;
            float sf1 = py > 1 && g > 1 ? (float)(py - 1) / (g - 1) : (float)py / g;
            float* table = PositionTable;
            VisionParallel.For(pool, py, (r0, r1) =>
            {
                for (int i1 = r0; i1 < r1; i1++)
                {
                    float y = i1 / sf1;
                    int y0 = (int)MathF.Floor(y), y1 = y0 + 1;
                    y0 = Math.Clamp(y0, 0, g - 1);
                    y1 = Math.Clamp(y1, 0, g - 1);
                    float dy = Math.Clamp(y - y0, 0f, 1f);
                    for (int i0 = 0; i0 < px; i0++)
                    {
                        float x = i0 / sf0;
                        int x0 = (int)MathF.Floor(x), x1 = x0 + 1;
                        x0 = Math.Clamp(x0, 0, g - 1);
                        x1 = Math.Clamp(x1, 0, g - 1);
                        float dx = Math.Clamp(x - x0, 0f, 1f);
                        float* ra = table + (long)(y0 * g + x0) * d, rb = table + (long)(y0 * g + x1) * d;
                        float* rc = table + (long)(y1 * g + x0) * d, rd = table + (long)(y1 * g + x1) * d;
                        Span<float> dst = grid.AsSpan((i1 * px + i0) * d, d);
                        for (int e = 0; e < d; e++)
                        {
                            dst[e] = ra[e] * (1 - dx) * (1 - dy) + rb[e] * dx * (1 - dy) + rc[e] * (1 - dx) * dy + rd[e] * dx * dy;
                        }
                    }
                }
            });
        }
        // Row-major (y, x) to merge order.
        float[] ordered = new float[grid.Length];
        int index = 0;
        foreach ((int y, int x) in MergeOrder(px, py))
        {
            grid.AsSpan((y * px + x) * d, d).CopyTo(ordered.AsSpan(index++ * d, d));
        }
        return ordered;
    }

    /// <summary>The patch coordinates (row, column) in merge order: token (ty, tx), then its 2 x 2 patches (dy, dx).</summary>
    public static IEnumerable<(int Y, int X)> MergeOrder(int px, int py)
    {
        for (int ty = 0; ty < py / 2; ty++)
        {
            for (int tx = 0; tx < px / 2; tx++)
            {
                for (int dy = 0; dy < 2; dy++)
                {
                    for (int dx = 0; dx < 2; dx++)
                    {
                        yield return (2 * ty + dy, 2 * tx + dx);
                    }
                }
            }
        }
    }

    /// <summary>The 2D RoPE table of every patch in merge order: [patch][HeadDim] (cos, sin of pair i at 2i, 2i+1).
    /// Pairs i &lt; d/4 rotate by the row, the others by the column, each section's theta restarting at the base
    /// (ggml_rope_multi with GGML_ROPE_TYPE_VISION, base 10000, computed the same iterative way).</summary>
    public float[] RopeTable(int px, int py)
    {
        int d = Config.HeadDim, half = d / 2, section = d / 4;
        float thetaScale = MathF.Pow(10000f, -2.0f / half);
        float[] table = new float[(long)px * py * d];
        int index = 0;
        foreach ((int y, int x) in MergeOrder(px, py))
        {
            float thetaT = y, thetaH = x;
            Span<float> row = table.AsSpan(index++ * d, d);
            for (int i = 0; i < half; i++)
            {
                if (i == 0)
                {
                    thetaT = y;
                }
                else if (i == section)
                {
                    thetaH = x;
                }
                float theta = i >= section ? thetaH : thetaT;
                row[2 * i] = MathF.Cos(theta);
                row[2 * i + 1] = MathF.Sin(theta);
                thetaT *= thetaScale;
                thetaH *= thetaScale;
            }
        }
        return table;
    }

    public void Dispose()
    {
        if (_patch != null)
        {
            NativeMemory.AlignedFree(_patch);
            _patch = null;
        }
        File.Dispose();
    }
}
