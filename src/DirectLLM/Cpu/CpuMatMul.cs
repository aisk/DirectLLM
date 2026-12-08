using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>y[t, o] = sum_i W[o, i] x[t, i] with the dequantization fused into the dot product.
/// Activations are quantized once (Q8_0 or Q8_K, like ggml-cpu) and reused for every weight row; work is split
/// over output rows, contiguous per worker. Prefill walks small blocks of weight rows (kept in L1/L2) against all tokens.</summary>
public sealed unsafe class CpuMatMul : IDisposable
{
    private const int RowBlock = 16;

    private readonly CpuThreadPool _pool;
    private readonly NativeBuffer _act = new();

    public CpuMatMul(CpuThreadPool pool)
    {
        _pool = pool;
    }

    public CpuThreadPool Pool => _pool;

    /// <summary>Output is [nTokens x w.Rows], row-major.</summary>
    public void Run(in WeightRef w, float* x, int nTokens, float* y) => Run(w, x, nTokens, y, 0, w.Rows);

    /// <summary>Computes only output rows [rowStart, rowEnd); output is still [nTokens x w.Rows].</summary>
    public void Run(in WeightRef w, float* x, int nTokens, float* y, int rowStart, int rowEnd)
    {
        if (!VecDot.HasDirect(w.Type))
        {
            throw new NotSupportedException($"{w.Name}: matmul for {w.Type} is not supported");
        }
        byte* act = Quantize(w.Type, x, nTokens, w.Cols, out long actRowBytes);
        Compute(w, act, actRowBytes, nTokens, y, w.Rows, rowStart, rowEnd);
    }

    /// <summary>Quantizes activations into the internal buffer for a weight type; returns the buffer.</summary>
    public byte* Quantize(GgmlType weightType, float* x, int nTokens, int cols, out long actRowBytes)
    {
        GgmlType vdt = ActivationQuant.VecDotType(weightType);
        actRowBytes = ActivationQuant.RowBytes(vdt, cols);
        if (vdt == GgmlType.F32)
        {
            return (byte*)x;
        }
        byte* act = _act.EnsureCapacity(actRowBytes * nTokens);
        long arb = actRowBytes;
        if (nTokens == 1)
        {
            ActivationQuant.QuantizeRow(vdt, x, act, cols);
        }
        else
        {
            _pool.For(nTokens, (s, e) =>
            {
                for (int t = s; t < e; t++)
                {
                    ActivationQuant.QuantizeRow(vdt, x + (long)t * cols, act + t * arb, cols);
                }
            });
        }
        return act;
    }

    /// <summary>Matmul against already quantized activations (see <see cref="Quantize"/>). Output stride is <paramref name="ldy"/>.</summary>
    public void Compute(WeightRef w, byte* act, long actRowBytes, int nTokens, float* y, int ldy, int rowStart, int rowEnd)
    {
        int rows = rowEnd - rowStart;
        if (rows <= 0)
        {
            return;
        }
        GgmlType type = w.Type;
        int cols = w.Cols;
        if (nTokens == 1)
        {
            _pool.For(rows, (s, e) =>
            {
                for (int o = rowStart + s; o < rowStart + e; o++)
                {
                    y[o] = VecDot.Dot(type, w.Row(o), act, cols);
                }
            });
            return;
        }
        bool x4 = VecDotX4.Supports(type);
        _pool.For(rows, (s, e) =>
        {
            float* tmp = stackalloc float[4];
            for (int r0 = rowStart + s; r0 < rowStart + e; r0 += RowBlock)
            {
                int r1 = Math.Min(r0 + RowBlock, rowStart + e);
                int t = 0;
                if (x4)
                {
                    for (; t + 4 <= nTokens; t += 4)
                    {
                        byte* a = act + t * actRowBytes;
                        float* yt = y + (long)t * ldy;
                        for (int o = r0; o < r1; o++)
                        {
                            VecDotX4.Dot(type, w.Row(o), a, actRowBytes, cols, tmp);
                            yt[o] = tmp[0];
                            yt[ldy + o] = tmp[1];
                            yt[2 * ldy + o] = tmp[2];
                            yt[3 * ldy + o] = tmp[3];
                        }
                    }
                }
                for (; t < nTokens; t++)
                {
                    byte* a = act + t * actRowBytes;
                    float* yt = y + (long)t * ldy;
                    for (int o = r0; o < r1; o++)
                    {
                        yt[o] = VecDot.Dot(type, w.Row(o), a, cols);
                    }
                }
            }
        });
    }

    public void Dispose() => _act.Dispose();
}
