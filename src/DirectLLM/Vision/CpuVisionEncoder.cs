using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Vision;

/// <summary>Runs a <see cref="VisionModel"/> on the CPU (the reference the GPU encoder is checked against): patch
/// embedding, the ViT blocks (LayerNorm, fused QKV, 2D RoPE, full attention, GELU MLP) and the 2 x 2 merger, on the
/// engine's thread pool and the CPU matmul kernels (activations quantized to Q8 for Q8_0 weights, as ggml does).</summary>
internal sealed unsafe class CpuVisionEncoder : IDisposable
{
    private readonly VisionModel _m;
    private readonly NativeBuffer _x = new(), _h = new(), _qkv = new(), _att = new(), _ffn = new(), _rope = new();
    private readonly NativeBuffer _k = new(), _v = new(), _scores = new();

    public CpuVisionEncoder(VisionModel model)
    {
        _m = model;
    }

    /// <summary>The activations of an image of <paramref name="patches"/> patches: the residual, normed, QKV, attention,
    /// K, V and MLP rows, the RoPE and position tables, the scores of each thread, the Q8 copy of the widest
    /// activation and the output.</summary>
    public static long ScratchBytes(VisionConfig c, int patches, int threads)
    {
        long n = patches, d = c.Width, ff = Math.Max(c.FeedForward, 4 * d);
        long floats = n * d * 9 + n * ff + n * c.HeadDim + (long)Math.Max(1, threads) * n + n / 4 * c.ProjectionDim;
        return floats * 4 + n * ff * 9 / 8;
    }

    /// <summary>Encodes one image; returns [TokenCount][ProjectionDim] in token order (row-major over the merged
    /// grid). Runs on <paramref name="pool"/>; the caller serializes calls.</summary>
    public float[] Encode(PreprocessedImage image, CpuThreadPool pool)
    {
        VisionConfig c = _m.Config;
        if (image.PatchSize != c.PatchSize || image.Patches.Length != (long)image.PatchCount * c.PatchElements)
        {
            throw new ArgumentException("image was preprocessed for another patch size", nameof(image));
        }
        using var matmul = new CpuMatMul(pool);
        int n = image.PatchCount, d = c.Width, ff = c.FeedForward, hd = c.HeadDim;
        float* x = (float*)_x.EnsureCapacity((long)n * d * 4);
        float* h = (float*)_h.EnsureCapacity((long)n * d * 4);
        float* qkv = (float*)_qkv.EnsureCapacity((long)n * 3 * d * 4);
        float* att = (float*)_att.EnsureCapacity((long)n * d * 4);
        float* u = (float*)_ffn.EnsureCapacity((long)n * Math.Max(ff, d) * 4);
        float* rope = (float*)_rope.EnsureCapacity((long)n * hd * 4);

        // Patch embedding (both temporal kernels summed), bias, position embedding.
        fixed (float* patches = image.Patches)
        {
            matmul.Run(_m.Patch, patches, n, x);
        }
        float[] pos = _m.PositionEmbeddings(image.PatchesX, image.PatchesY, pool);
        float* bias = _m.PatchBias;
        fixed (float* pp = pos)
        {
            float* pe = pp;
            pool.For(n, (s, e) =>
            {
                for (int t = s; t < e; t++)
                {
                    float* row = x + (long)t * d;
                    CpuOps.Add(row, bias, d);
                    CpuOps.Add(row, pe + (long)t * d, d);
                }
            });
        }
        _m.RopeTable(image.PatchesX, image.PatchesY).AsSpan().CopyTo(new Span<float>(rope, n * hd));

        float eps = c.Eps;
        foreach (VisionLayer l in _m.Layers)
        {
            LayerNormRows(pool, x, l.Ln1W, l.Ln1B, h, n, d, eps);
            Linear(matmul, pool, l.Qkv, l.QkvB, h, n, qkv);
            Attention(pool, qkv, rope, att, n);
            Linear(matmul, pool, l.Out, l.OutB, att, n, h);
            AddRows(pool, x, h, n, d);

            LayerNormRows(pool, x, l.Ln2W, l.Ln2B, h, n, d, eps);
            Linear(matmul, pool, l.Up, l.UpB, h, n, u);
            Gelu(pool, u, (long)n * ff);
            Linear(matmul, pool, l.Down, l.DownB, u, n, h);
            AddRows(pool, x, h, n, d);
        }
        LayerNormRows(pool, x, _m.PostLnW, _m.PostLnB, x, n, d, eps);

        // Merger: the 4 patches of a token are consecutive rows, so x is already [n/4][4d].
        int tokens = n / 4;
        Linear(matmul, pool, _m.Merge0, _m.Merge0B, x, tokens, u);
        Gelu(pool, u, (long)tokens * 4 * d);
        float[] output = new float[(long)tokens * c.ProjectionDim];
        fixed (float* o = output)
        {
            Linear(matmul, pool, _m.Merge2, _m.Merge2B, u, tokens, o);
        }
        return output;
    }

    /// <summary>y = x · Wᵀ + b for n rows.</summary>
    private static void Linear(CpuMatMul matmul, CpuThreadPool pool, in WeightRef w, float* b, float* x, int n, float* y)
    {
        matmul.Run(w, x, n, y);
        int rows = w.Rows;
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                CpuOps.Add(y + (long)t * rows, b, rows);
            }
        });
    }

    private static void AddRows(CpuThreadPool pool, float* x, float* y, int n, int d) =>
        pool.For(n, (s, e) => CpuOps.Add(x + (long)s * d, y + (long)s * d, (long)(e - s) * d));

    /// <summary>LayerNorm per row (ggml_norm: mean and variance summed in double), then weight and bias; y may be x.</summary>
    internal static void LayerNormRows(CpuThreadPool pool, float* x, float* w, float* b, float* y, int n, int d, float eps) =>
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                LayerNorm(x + (long)t * d, w, b, y + (long)t * d, d, eps);
            }
        });

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void LayerNorm(float* x, float* w, float* b, float* y, int d, float eps)
    {
        double sum = 0;
        for (int i = 0; i < d; i++)
        {
            sum += x[i];
        }
        float mean = (float)(sum / d);
        double sq = 0;
        for (int i = 0; i < d; i++)
        {
            float v = x[i] - mean;
            sq += v * v;
        }
        float scale = 1.0f / MathF.Sqrt((float)(sq / d) + eps);
        for (int i = 0; i < d; i++)
        {
            y[i] = (x[i] - mean) * scale * w[i] + b[i];
        }
    }

    /// <summary>GELU, tanh form (ggml_gelu / gelu_pytorch_tanh), in place.</summary>
    internal static void Gelu(CpuThreadPool pool, float* x, long count)
    {
        const int Grain = 1 << 14;
        int chunks = (int)((count + Grain - 1) / Grain);
        pool.For(chunks, (s, e) =>
        {
            long end = Math.Min(count, (long)e * Grain);
            for (long i = (long)s * Grain; i < end; i++)
            {
                x[i] = Gelu(x[i]);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Gelu(float v) => 0.5f * v * (1.0f + MathF.Tanh(0.7978845608028654f * v * (1.0f + 0.044715f * v * v)));

    /// <summary>Full (non-causal) multi-head attention over the n patches: per head, the roped q and k and v are
    /// copied out of the fused projection, then each query row's scores are softmaxed and applied to v.</summary>
    private void Attention(CpuThreadPool pool, float* qkv, float* rope, float* att, int n)
    {
        VisionConfig c = _m.Config;
        int d = c.Width, heads = c.Heads, hd = c.HeadDim;
        float scale = 1.0f / MathF.Sqrt(hd);
        // RoPE on q and k in place.
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                float* row = qkv + (long)t * 3 * d;
                float* r = rope + (long)t * hd;
                for (int head = 0; head < heads; head++)
                {
                    CpuOps.RopeNeox(row + head * hd, r, hd);
                    CpuOps.RopeNeox(row + d + head * hd, r, hd);
                }
            }
        });
        // Per head contiguous K and V: [head][n][hd].
        float* k = (float*)_k.EnsureCapacity((long)n * d * 4);
        float* v = (float*)_v.EnsureCapacity((long)n * d * 4);
        pool.For(n, (s, e) =>
        {
            for (int t = s; t < e; t++)
            {
                float* row = qkv + (long)t * 3 * d;
                for (int head = 0; head < heads; head++)
                {
                    long dst = ((long)head * n + t) * hd;
                    Buffer.MemoryCopy(row + d + head * hd, k + dst, hd * 4, hd * 4);
                    Buffer.MemoryCopy(row + 2 * d + head * hd, v + dst, hd * 4, hd * 4);
                }
            }
        });
        float* scores = (float*)_scores.EnsureCapacity((long)pool.Threads * n * 4);
        const int Block = 8;
        int blocks = (n + Block - 1) / Block;
        pool.ForDynamic(heads * blocks, 1, (item, worker) =>
        {
            int head = item / blocks, t0 = item % blocks * Block, t1 = Math.Min(n, t0 + Block);
            float* sc = scores + (long)worker * n;
            float* kh = k + (long)head * n * hd, vh = v + (long)head * n * hd;
            for (int t = t0; t < t1; t++)
            {
                float* q = qkv + (long)t * 3 * d + head * hd;
                var qs = new ReadOnlySpan<float>(q, hd);
                float max = float.NegativeInfinity;
                for (int j = 0; j < n; j++)
                {
                    float s = TensorPrimitives.Dot(qs, new ReadOnlySpan<float>(kh + (long)j * hd, hd)) * scale;
                    sc[j] = s;
                    max = MathF.Max(max, s);
                }
                float sum = 0;
                for (int j = 0; j < n; j++)
                {
                    float e = MathF.Exp(sc[j] - max);
                    sc[j] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                float* o = att + (long)t * d + head * hd;
                WeightedSum(sc, vh, n, hd, inv, o);
            }
        });
    }

    /// <summary>o = inv · Σ_j p[j] · v[j] (v rows of <paramref name="hd"/> floats, hd a multiple of 8).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void WeightedSum(float* p, float* v, int n, int hd, float inv, float* o)
    {
        if (hd % 8 != 0)
        {
            new Span<float>(o, hd).Clear();
            for (int j = 0; j < n; j++)
            {
                for (int i = 0; i < hd; i++)
                {
                    o[i] += p[j] * v[(long)j * hd + i];
                }
            }
            TensorPrimitives.Multiply(new ReadOnlySpan<float>(o, hd), inv, new Span<float>(o, hd));
            return;
        }
        int lanes = hd / 8;
        Span<Vector256<float>> acc = stackalloc Vector256<float>[lanes];
        acc.Clear();
        for (int j = 0; j < n; j++)
        {
            var pj = Vector256.Create(p[j]);
            float* vr = v + (long)j * hd;
            for (int i = 0; i < lanes; i++)
            {
                acc[i] = Vector256.FusedMultiplyAdd(pj, Vector256.Load(vr + i * 8), acc[i]);
            }
        }
        var s = Vector256.Create(inv);
        for (int i = 0; i < lanes; i++)
        {
            (acc[i] * s).Store(o + i * 8);
        }
    }

    public void Dispose()
    {
        foreach (NativeBuffer b in new[] { _x, _h, _qkv, _att, _ffn, _rope, _k, _v, _scores })
        {
            b.Dispose();
        }
    }
}
