using DirectLLM.Adapters;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>y[t, o] = sum_i W[o, i] x[t, i] with the dequantization fused into the dot product.
/// Activations are quantized once (Q8_0 or Q8_K, like ggml-cpu) and reused for every weight row; work is split
/// over output rows, contiguous per worker. Prefill walks small blocks of weight rows (kept in L1/L2) against all tokens.</summary>
internal sealed unsafe class CpuMatMul : IDisposable
{
    private const int RowBlock = 16;

    private readonly CpuThreadPool _pool;
    private readonly NativeBuffer _act = new();
    private readonly NativeBuffer _lora = new();

    public CpuMatMul(CpuThreadPool pool)
    {
        _pool = pool;
    }

    public CpuThreadPool Pool => _pool;

    /// <summary>The model's LoRA adapters: <see cref="Run"/> adds their terms to the matrices they target (by the
    /// weight's tensor name); the fused paths (<see cref="Compute"/>, <see cref="ComputeOne"/>) leave that to their
    /// callers (<see cref="AddLora"/>). Null: none.</summary>
    public LoraSet? Lora { get; set; }

    /// <summary>The adapters' pairs for the matrix <paramref name="w"/> (empty without any).</summary>
    public LoraTensor[] LoraOf(in WeightRef w) => Lora?.Matmul(w.Name) ?? [];

    /// <summary>Adds the adapters' terms of <paramref name="w"/> to rows [<paramref name="rowStart"/>,
    /// <paramref name="rowEnd"/>) of y [n x <paramref name="ldy"/>] for the input x [n x w.Cols].</summary>
    public void AddLora(in WeightRef w, float* x, int nTokens, float* y, int ldy, int rowStart, int rowEnd)
    {
        if (Lora is { } set && set.Matmul(w.Name) is { Length: > 0 } pairs)
        {
            CpuLora.AddMatmul(_pool, pairs, x, nTokens, w.Cols, y, ldy, rowStart, rowEnd, _lora);
        }
    }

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
        AddLora(w, x, nTokens, y, w.Rows, rowStart, rowEnd);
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

    /// <summary>Rows [<paramref name="r0"/>, <paramref name="r1"/>) of one matrix against <paramref name="n"/>
    /// quantized activation rows that lie anywhere: y[t][r] = dot(w_r, a[t]), four activations at a time where the
    /// type has a <see cref="VecDotX4"/> kernel (a remainder of three too: a fourth lane costs less than three single
    /// products). The caller keeps the rows and activations small enough for the caches.</summary>
    public static void Block(GgmlType type, byte* w, long rowBytes, int r0, int r1, int cols, byte** a, float** y, int n)
    {
        int t = 0;
        if (VecDotX4.Supports(type))
        {
            float* tmp = stackalloc float[4];
            for (; t + 3 <= n; t += 4)
            {
                byte* a0 = a[t], a1 = a[t + 1], a2 = a[t + 2];
                float* y0 = y[t], y1 = y[t + 1], y2 = y[t + 2];
                bool four = t + 3 < n;
                byte* a3 = four ? a[t + 3] : a2;
                float* y3 = four ? y[t + 3] : y2;
                byte* wr = w + r0 * rowBytes;
                for (int r = r0; r < r1; r++, wr += rowBytes)
                {
                    VecDotX4.Dot(type, wr, a0, a1, a2, a3, cols, tmp);
                    y0[r] = tmp[0];
                    y1[r] = tmp[1];
                    y2[r] = tmp[2];
                    y3[r] = tmp[3];
                }
            }
        }
        for (; t < n; t++)
        {
            byte* wr = w + r0 * rowBytes;
            for (int r = r0; r < r1; r++, wr += rowBytes)
            {
                y[t][r] = VecDot.Dot(type, wr, a[t], cols);
            }
        }
    }

    // State of the running ComputeOne call, read by the cached job.
    private readonly WeightRef[] _mW = new WeightRef[8];
    private readonly nint[] _mY = new nint[8];
    private int _mCount, _mRows;
    private byte* _mAct;
    private CpuThreadPool.Job? _manyJob;

    /// <summary>One token through up to eight weights with the same activation format (e.g. q, k and v), in one
    /// parallel region: their rows are concatenated and each worker computes one contiguous range, so there is
    /// one barrier instead of one per weight. <paramref name="act"/> is the quantized activation row.</summary>
    public void ComputeOne(ReadOnlySpan<(WeightRef W, IntPtr Y)> items, byte* act)
    {
        if (items.Length > _mW.Length)
        {
            throw new ArgumentException($"at most {_mW.Length} weights", nameof(items));
        }
        _mRows = 0;
        for (int i = 0; i < items.Length; i++)
        {
            _mW[i] = items[i].W;
            _mY[i] = items[i].Y;
            _mRows += items[i].W.Rows;
        }
        _mCount = items.Length;
        _mAct = act;
        _manyJob ??= ComputeOneWorker;
        _pool.Run(_manyJob);
    }

    private void ComputeOneWorker(int w, int n)
    {
        (int a0, int a1) = CpuThreadPool.Split(_mRows, w, n);
        int base0 = 0;
        for (int i = 0; i < _mCount && a0 < a1; i++)
        {
            WeightRef wt = _mW[i];
            int rows = wt.Rows;
            int r0 = Math.Max(a0 - base0, 0), r1 = Math.Min(a1 - base0, rows);
            if (r0 < r1)
            {
                float* y = (float*)_mY[i];
                GgmlType type = wt.Type;
                int cols = wt.Cols;
                for (int r = r0; r < r1; r++)
                {
                    y[r] = VecDot.Dot(type, wt.Row(r), _mAct, cols);
                }
            }
            base0 += rows;
        }
    }

    // State of the running GateUpSilu call, read by the cached job.
    private WeightRef _fGate, _fUp;
    private byte* _fActGate, _fActUp, _fActDown;
    private float* _fH, _fU;
    private GgmlType _fDownAct;
    private long _fDownBlockBytes;
    private readonly NativeBuffer _actUp = new(), _actDown = new();
    private CpuThreadPool.Job? _gateUpSiluJob;

    /// <summary>One token: h = SiLU(gate · x) * (up · x), quantized for a dot product with
    /// <paramref name="downType"/> rows, in one parallel region: each worker computes the same rows of gate and up
    /// (whole activation blocks), applies SiLU * up to them and quantizes them, so the down matmul needs no other
    /// pass. The result is what the separate gate, up, SiLU and quantize steps give. Returns the quantized
    /// activations (valid until the next call), or null when the shapes do not allow it (rows not a multiple of
    /// 256); <paramref name="h"/> and <paramref name="u"/> are [gate.Rows] scratch.</summary>
    public byte* GateUpSilu(in WeightRef gate, in WeightRef up, float* x, float* h, float* u, GgmlType downType,
        out long actRowBytes)
    {
        int rows = gate.Rows;
        GgmlType downAct = ActivationQuant.VecDotType(downType);
        actRowBytes = ActivationQuant.RowBytes(downAct, rows);
        if (rows % 256 != 0 || up.Rows != rows || up.Cols != gate.Cols || downAct == GgmlType.F32 ||
            !VecDot.HasDirect(gate.Type) || !VecDot.HasDirect(up.Type) || LoraOf(gate).Length > 0 ||
            LoraOf(up).Length > 0)
        {
            return null;
        }
        GgmlType gateAct = ActivationQuant.VecDotType(gate.Type), upAct = ActivationQuant.VecDotType(up.Type);
        if (gateAct != upAct)
        {
            byte* q = Quantize(up.Type, x, 1, up.Cols, out long arb);
            byte* copy = _actUp.EnsureCapacity(arb);
            Buffer.MemoryCopy(q, copy, arb, arb);
            _fActUp = upAct == GgmlType.F32 ? (byte*)x : copy;
            _fActGate = Quantize(gate.Type, x, 1, gate.Cols, out _);
        }
        else
        {
            _fActGate = _fActUp = Quantize(gate.Type, x, 1, gate.Cols, out _);
        }
        _fActDown = _actDown.EnsureCapacity(actRowBytes);
        _fGate = gate;
        _fUp = up;
        _fH = h;
        _fU = u;
        _fDownAct = downAct;
        _fDownBlockBytes = ActivationQuant.RowBytes(downAct, 256);
        _gateUpSiluJob ??= GateUpSiluWorker;
        _pool.Run(_gateUpSiluJob);
        return _fActDown;
    }

    private void GateUpSiluWorker(int w, int n)
    {
        (int b0, int b1) = CpuThreadPool.Split(_fGate.Rows / 256, w, n);
        if (b0 >= b1)
        {
            return;
        }
        int r0 = b0 * 256, r1 = b1 * 256, cols = _fGate.Cols;
        GgmlType gt = _fGate.Type, ut = _fUp.Type;
        for (int r = r0; r < r1; r++)
        {
            _fH[r] = VecDot.Dot(gt, _fGate.Row(r), _fActGate, cols);
        }
        for (int r = r0; r < r1; r++)
        {
            _fU[r] = VecDot.Dot(ut, _fUp.Row(r), _fActUp, cols);
        }
        CpuOps.SiluMul(_fH + r0, _fU + r0, r1 - r0);
        ActivationQuant.QuantizeRow(_fDownAct, _fH + r0, _fActDown + b0 * _fDownBlockBytes, r1 - r0);
    }

    public void Dispose()
    {
        _act.Dispose();
        _lora.Dispose();
        _actUp.Dispose();
        _actDown.Dispose();
    }
}
