using System.Numerics.Tensors;
using DirectLLM.Adapters;

namespace DirectLLM.Cpu;

/// <summary>LoRA terms on the CPU, in fp32 (llama.cpp's build_lora_mm: y += scale · B (A x), the product scaled, then
/// added): the matmul term (<see cref="AddMatmul"/>), the routed experts' term per (token, expert) pair
/// (<see cref="AddExpert"/>) and the token embedding's (<see cref="AddLookup"/>). Small terms run on the calling
/// thread; large ones (prefill, the output head) on the pool.</summary>
internal static unsafe class CpuLora
{
    /// <summary>Multiply-adds below which a term runs on the calling thread.</summary>
    private const long ParallelWork = 1 << 18;

    /// <summary>y[t, o] += scale · Σ_j B[o, j] (Σ_i A[j, i] x[t, i]) for the <paramref name="n"/> rows of x (row
    /// stride <paramref name="ldx"/>), outputs o in [<paramref name="rowStart"/>, <paramref name="rowEnd"/>) of y
    /// (row stride <paramref name="ldy"/>), every pair of <paramref name="pairs"/> in order. <paramref name="scratch"/>
    /// holds A x.</summary>
    public static void AddMatmul(CpuThreadPool pool, ReadOnlySpan<LoraTensor> pairs, float* x, int n, int ldx,
        float* y, int ldy, int rowStart, int rowEnd, NativeBuffer scratch)
    {
        foreach (LoraTensor p in pairs)
        {
            int r = p.Rank;
            float* t = (float*)scratch.EnsureCapacity((long)n * r * 4);
            Project(pool, p, 0, x, n, ldx, t);
            Expand(pool, p, 0, t, n, y, ldy, rowStart, rowEnd, 1f);
        }
    }

    /// <summary>T[t, j] = Σ_i A_e[j, i] x[t, i].</summary>
    private static void Project(CpuThreadPool pool, LoraTensor p, int e, float* x, int n, int ldx, float* t)
    {
        int r = p.Rank, nIn = p.NIn;
        float* a = p.A(e);
        if ((long)n * r * nIn < ParallelWork)
        {
            for (int i = 0; i < n * r; i++)
            {
                t[i] = Dot(a + (long)(i % r) * nIn, x + (long)(i / r) * ldx, nIn);
            }
            return;
        }
        pool.For(n * r, (s, end) =>
        {
            for (int i = s; i < end; i++)
            {
                t[i] = Dot(a + (long)(i % r) * nIn, x + (long)(i / r) * ldx, nIn);
            }
        });
    }

    /// <summary>y[t, o] += <paramref name="weight"/> · (scale · Σ_j B_e[o, j] T[t, j]).</summary>
    private static void Expand(CpuThreadPool pool, LoraTensor p, int e, float* t, int n, float* y, int ldy,
        int rowStart, int rowEnd, float weight)
    {
        int r = p.Rank;
        float scale = p.Scale;
        float* b = p.B(e);
        int rows = rowEnd - rowStart;
        if (rows <= 0)
        {
            return;
        }
        if ((long)n * rows * r < ParallelWork)
        {
            ExpandRows(b, r, scale, weight, t, n, y, ldy, rowStart, rowEnd);
            return;
        }
        pool.For(rows, (s, end) => ExpandRows(b, r, scale, weight, t, n, y, ldy, rowStart + s, rowStart + end));
    }

    private static void ExpandRows(float* b, int r, float scale, float weight, float* t, int n, float* y, int ldy,
        int o0, int o1)
    {
        for (int tok = 0; tok < n; tok++)
        {
            float* tt = t + (long)tok * r;
            float* yt = y + (long)tok * ldy;
            for (int o = o0; o < o1; o++)
            {
                float* bo = b + (long)o * r;
                float acc = 0;
                for (int j = 0; j < r; j++)
                {
                    acc += bo[j] * tt[j];
                }
                yt[o] += weight * (scale * acc);
            }
        }
    }

    /// <summary>One routed expert's term for one pair: y[o] += weight · scale · Σ_j B_e[o, j] (A_e x)[j] for every pair
    /// of <paramref name="pairs"/> (the layer's stack for one matrix), x of the matrix's input width. Runs on the calling
    /// thread (a pool worker); <paramref name="t"/> holds at least the largest rank floats.</summary>
    public static void AddExpert(ReadOnlySpan<LoraTensor> pairs, int expert, float* x, float* y, float weight,
        float* t)
    {
        foreach (LoraTensor p in pairs)
        {
            int r = p.Rank, nIn = p.NIn;
            float* a = p.A(expert);
            for (int j = 0; j < r; j++)
            {
                t[j] = Dot(a + (long)j * nIn, x, nIn);
            }
            ExpandRows(p.B(expert), r, p.Scale, weight, t, 1, y, 0, 0, p.NOut);
        }
    }

    /// <summary>The token embedding's term for the <paramref name="tokens"/> rows of <paramref name="x"/> (row stride
    /// <paramref name="ldx"/>): x[t] += scale · B · A[token t].</summary>
    public static void AddLookup(ReadOnlySpan<LoraTensor> pairs, ReadOnlySpan<int> tokens, float* x, long ldx)
    {
        foreach (LoraTensor p in pairs)
        {
            int r = p.Rank;
            for (int t = 0; t < tokens.Length; t++)
            {
                ExpandRows(p.B(), r, p.Scale, 1f, p.A() + (long)tokens[t] * r, 1, x + t * ldx, 0, 0, p.NOut);
            }
        }
    }

    /// <summary>The largest rank among <paramref name="pairs"/>.</summary>
    public static int MaxRank(ReadOnlySpan<LoraTensor> pairs)
    {
        int r = 0;
        foreach (LoraTensor p in pairs)
        {
            r = Math.Max(r, p.Rank);
        }
        return r;
    }

    private static float Dot(float* a, float* b, int n) =>
        TensorPrimitives.Dot(new ReadOnlySpan<float>(a, n), new ReadOnlySpan<float>(b, n));
}
