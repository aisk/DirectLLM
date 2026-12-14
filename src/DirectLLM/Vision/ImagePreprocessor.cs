using DirectLLM.Cpu;

namespace DirectLLM.Vision;

/// <summary>Limits on the token count of one image (merged tokens of 32 x 32 pixels for Qwen). The image is resized
/// so its token count lies between them, keeping the aspect ratio.</summary>
public sealed record ImageTokenLimits
{
    /// <summary>Fewer tokens than this are scaled up. 256: Qwen3.5-0.8B misreads small text below it (llama.cpp's
    /// default of 8 and transformers' 64 both lost "HELLO 123" in the test image, 256 read it).</summary>
    public int MinTokens { get; init; } = 256;

    /// <summary>More tokens than this are scaled down. 2116 (46 x 46) is llama.cpp's default cap: the encoder's
    /// attention grows with the square of the patches.</summary>
    public int MaxTokens { get; init; } = 2116;
}

/// <summary>An image resized and cut into patches for the encoder.</summary>
/// <param name="Width">Resized width in pixels (a multiple of patch x merge).</param>
/// <param name="Height">Resized height in pixels.</param>
/// <param name="Patches">[patch][3 * p * p] normalized values (channel, row, column), patches in merge order: token
/// (ty, tx) then its 2 x 2 patches (dy, dx), i.e. patch (2ty + dy, 2tx + dx).</param>
internal sealed record PreprocessedImage(int Width, int Height, float[] Patches, int PatchSize)
{
    public int PatchesX => Width / PatchSize;
    public int PatchesY => Height / PatchSize;
    public int PatchCount => PatchesX * PatchesY;

    /// <summary>Merged token grid (2 x 2 patches per token).</summary>
    public int TokensX => PatchesX / 2;
    public int TokensY => PatchesY / 2;
    public int TokenCount => TokensX * TokensY;
}

/// <summary>Qwen3-VL image preprocessing as llama.cpp's mtmd does it (<c>mtmd_image_preprocessor_qwen3vl</c>):
/// <see cref="TargetSize"/> (transformers' smart_resize, in double), Pillow's bicubic resampling (<see cref="Resize"/>), then
/// normalization and patchify (<see cref="Preprocess"/>).</summary>
internal static class ImagePreprocessor
{
    /// <summary>The resized size: each side rounded to a multiple of <paramref name="factor"/> (half to even, as
    /// Python's round), then scaled down to at most <paramref name="maxPixels"/> or up to at least
    /// <paramref name="minPixels"/> keeping the aspect ratio (llama.cpp <c>smart_resize</c>, in double).</summary>
    public static (int Width, int Height) TargetSize(int width, int height, int factor, long minPixels, long maxPixels)
    {
        if (width <= 0 || height <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(width), $"image size {width}x{height}");
        }
        int RoundBy(double x) => (int)Math.Round(x / factor, MidpointRounding.ToEven) * factor;
        int CeilBy(double x) => (int)Math.Ceiling(x / factor) * factor;
        int FloorBy(double x) => (int)Math.Floor(x / factor) * factor;

        // The checks see the rounded sides (an edge may round to 0); the result is at least one factor per side.
        int w = RoundBy(width);
        int h = RoundBy(height);
        if (maxPixels > 0 && (long)h * w > maxPixels)
        {
            double beta = Math.Sqrt((double)height * width / maxPixels);
            h = FloorBy(height / beta);
            w = FloorBy(width / beta);
        }
        else if (minPixels > 0 && (long)h * w < minPixels)
        {
            double beta = Math.Sqrt(minPixels / ((double)height * width));
            h = CeilBy(height * beta);
            w = CeilBy(width * beta);
        }
        return (Math.Max(factor, w), Math.Max(factor, h));
    }

    /// <summary>The resized size for <paramref name="config"/> and <paramref name="limits"/> (pixels = tokens x
    /// factor²).</summary>
    public static (int Width, int Height) TargetSize(int width, int height, VisionConfig config, ImageTokenLimits limits)
    {
        long area = (long)config.Factor * config.Factor;
        long min = limits.MinTokens * area, max = limits.MaxTokens * area;
        if (limits.MinTokens < 1 || limits.MaxTokens < limits.MinTokens)
        {
            throw new ArgumentOutOfRangeException(nameof(limits), $"image tokens {limits.MinTokens}..{limits.MaxTokens}");
        }
        return TargetSize(width, height, config.Factor, min, max);
    }

    /// <summary>Resizes, normalizes and patchifies <paramref name="image"/>; the resize runs on
    /// <paramref name="pool"/> (serial without one).</summary>
    public static PreprocessedImage Preprocess(ImageData image, VisionConfig config, ImageTokenLimits limits,
        CpuThreadPool? pool = null)
    {
        (int w, int h) = TargetSize(image.Width, image.Height, config, limits);
        byte[] rgb = Resize(image.Rgb, image.Width, image.Height, w, h, pool);
        return Patchify(rgb, w, h, config);
    }

    /// <summary>Normalizes [h][w][3] RGB and cuts it into patches in merge order (see <see cref="PreprocessedImage"/>).</summary>
    public static PreprocessedImage Patchify(byte[] rgb, int w, int h, VisionConfig config)
    {
        int p = config.PatchSize;
        if (w % (2 * p) != 0 || h % (2 * p) != 0)
        {
            throw new ArgumentException($"size {w}x{h} is not a multiple of {2 * p}");
        }
        int px = w / p, py = h / p;
        int elems = 3 * p * p;
        float[] patches = new float[(long)px * py * elems];
        // llama.cpp: v / 255 then (v - mean) / std, in float.
        Span<float> table = stackalloc float[256 * 3];
        for (int c = 0; c < 3; c++)
        {
            for (int v = 0; v < 256; v++)
            {
                table[c * 256 + v] = (v / 255.0f - config.Mean[c]) / config.Std[c];
            }
        }
        int index = 0;
        for (int ty = 0; ty < py / 2; ty++)
        {
            for (int tx = 0; tx < px / 2; tx++)
            {
                for (int dy = 0; dy < 2; dy++)
                {
                    for (int dx = 0; dx < 2; dx++)
                    {
                        int y0 = (2 * ty + dy) * p, x0 = (2 * tx + dx) * p;
                        Span<float> dst = patches.AsSpan(index * elems, elems);
                        for (int c = 0; c < 3; c++)
                        {
                            for (int ky = 0; ky < p; ky++)
                            {
                                int row = ((y0 + ky) * w + x0) * 3 + c;
                                int o = (c * p + ky) * p;
                                for (int kx = 0; kx < p; kx++)
                                {
                                    dst[o + kx] = table[c * 256 + rgb[row + kx * 3]];
                                }
                            }
                        }
                        index++;
                    }
                }
            }
        }
        return new PreprocessedImage(w, h, patches, p);
    }

    /// <summary>Pillow's separable bicubic resampling (a = -0.5, the filter widened when downsampling, 22-bit
    /// fixed-point weights, the horizontal pass first, each pass rounded and clamped to 8 bits), as llama.cpp's
    /// <c>resize_pillow</c>. Returns [th][tw][3] RGB. Runs on <paramref name="pool"/> (serial without one).</summary>
    public static byte[] Resize(byte[] rgb, int w, int h, int tw, int th, CpuThreadPool? pool = null)
    {
        if (tw == w && th == h)
        {
            return (byte[])rgb.Clone();
        }
        byte[] src = rgb;
        if (tw != w)
        {
            (int[] bounds, int[] weights, int k) = Weights(w, tw);
            src = Horizontal(pool, src, w, h, tw, bounds, weights, k);
        }
        if (th != h)
        {
            (int[] bounds, int[] weights, int k) = Weights(h, th);
            src = Vertical(pool, src, tw, th, bounds, weights, k);
        }
        return src;
    }

    private const int PrecisionBits = 32 - 8 - 2;

    private static double Bicubic(double x)
    {
        const double a = -0.5;
        x = Math.Abs(x);
        if (x < 1.0)
        {
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
        }
        if (x < 2.0)
        {
            return (((x - 5) * x + 8) * x - 4) * a;
        }
        return 0.0;
    }

    /// <summary>Per output pixel: the first input index and count, and the fixed-point weights (ksize per pixel).</summary>
    private static (int[] Bounds, int[] Weights, int KSize) Weights(int inSize, int outSize)
    {
        double scale = (double)inSize / outSize;
        double filterscale = Math.Max(1.0, scale);
        double support = 2.0 * filterscale;
        int ksize = (int)Math.Ceiling(support) * 2 + 1;
        double[] pre = new double[(long)outSize * ksize];
        int[] bounds = new int[outSize * 2];
        for (int xx = 0; xx < outSize; xx++)
        {
            double center = (xx + 0.5) * scale;
            double ww = 0.0, ss = 1.0 / filterscale;
            int xmin = Math.Max(0, (int)(center - support + 0.5));
            int xmax = Math.Min(inSize, (int)(center + support + 0.5)) - xmin;
            for (int x = 0; x < xmax; x++)
            {
                double wv = Bicubic((x + xmin - center + 0.5) * ss);
                pre[xx * ksize + x] = wv;
                ww += wv;
            }
            for (int x = 0; x < xmax; x++)
            {
                if (ww != 0.0)
                {
                    pre[xx * ksize + x] /= ww;
                }
            }
            bounds[xx * 2] = xmin;
            bounds[xx * 2 + 1] = xmax;
        }
        int[] weights = new int[pre.Length];
        double fxp = Math.ScaleB(1.0, PrecisionBits);
        for (int i = 0; i < pre.Length; i++)
        {
            // Pillow adds +/- 0.5 and truncates toward zero.
            weights[i] = (int)(pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5));
        }
        return (bounds, weights, ksize);
    }

    private static byte Clip8(int v) => v < 0 ? (byte)0 : v > 255 ? (byte)255 : (byte)v;

    private static byte[] Horizontal(CpuThreadPool? pool, byte[] src, int inW, int h, int outW, int[] bounds,
        int[] weights, int ksize)
    {
        byte[] dst = new byte[(long)outW * h * 3];
        VisionParallel.For(pool, h, (y0, y1) =>
        {
            for (int y = y0; y < y1; y++)
            {
                HorizontalRow(src, dst, y, inW, outW, bounds, weights, ksize);
            }
        });
        return dst;
    }

    private static void HorizontalRow(byte[] src, byte[] dst, int y, int inW, int outW, int[] bounds, int[] weights,
        int ksize)
    {
        int srcRow = y * inW * 3, dstRow = y * outW * 3;
        for (int xx = 0; xx < outW; xx++)
        {
            int xmin = bounds[xx * 2], xcnt = bounds[xx * 2 + 1];
            int k = xx * ksize;
            int s0 = 1 << (PrecisionBits - 1), s1 = s0, s2 = s0;
            int p = srcRow + xmin * 3;
            for (int x = 0; x < xcnt; x++, p += 3)
            {
                int wv = weights[k + x];
                s0 += src[p] * wv;
                s1 += src[p + 1] * wv;
                s2 += src[p + 2] * wv;
            }
            dst[dstRow + xx * 3] = Clip8(s0 >> PrecisionBits);
            dst[dstRow + xx * 3 + 1] = Clip8(s1 >> PrecisionBits);
            dst[dstRow + xx * 3 + 2] = Clip8(s2 >> PrecisionBits);
        }
    }

    private static byte[] Vertical(CpuThreadPool? pool, byte[] src, int w, int outH, int[] bounds, int[] weights,
        int ksize)
    {
        int rowElems = w * 3;
        byte[] dst = new byte[(long)rowElems * outH];
        VisionParallel.For(pool, outH, (y0, y1) =>
        {
            for (int yy = y0; yy < y1; yy++)
            {
                VerticalRow(src, dst, yy, rowElems, bounds, weights, ksize);
            }
        });
        return dst;
    }

    private static void VerticalRow(byte[] src, byte[] dst, int yy, int rowElems, int[] bounds, int[] weights, int ksize)
    {
        int ymin = bounds[yy * 2], ycnt = bounds[yy * 2 + 1];
        int k = yy * ksize;
        int dstRow = yy * rowElems;
        for (int i = 0; i < rowElems; i++)
        {
            int acc = 1 << (PrecisionBits - 1);
            for (int y = 0; y < ycnt; y++)
            {
                acc += src[(ymin + y) * rowElems + i] * weights[k + y];
            }
            dst[dstRow + i] = Clip8(acc >> PrecisionBits);
        }
    }
}
