using DirectLLM.Cpu;
using DirectLLM.Gpu;
using DirectLLM.Model;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>Causal attention of n queries at positions [pos0, pos0 + n) over an fp16 cache of pos0 + n rows: the
/// check and workload of the attention selectors (<c>wave-reduction</c>'s grouped kernel, <c>attn-tile-shape</c>,
/// <c>attn-prefill</c>), judged by <see cref="Reference.Attention"/>. The data comes from the given generator in one
/// order (q, k, v: <see cref="CheckData.Floats"/>, the cache rounded to fp16), so a case is the same for every
/// candidate. <see cref="KvRowCheck"/> gives it a cache of quantized rows, and a window.</summary>
internal sealed class AttentionCase : IDisposable
{
    private readonly GpuDevice _d;
    private readonly int _n, _pos0, _maxSlots;
    private readonly float[] _q, _k, _v;
    private readonly GpuBuffer _qB, _kB, _vB, _oB, _partB;
    private readonly bool _rotated;
    private GpuBuffer? _selection, _selected;

    /// <param name="slotsPerHead">Attention partial-result slots per query and head (<see cref="GpuKernels.Attention"/>'s
    /// maxSlots over n x heads).</param>
    /// <param name="amplitude">Factor on every other query row (from the first): with a large one their scores reach
    /// about +-100, so a wrong running maximum makes exp overflow instead of cancelling out.</param>
    /// <param name="rows">The formats of the cache's rows; null: fp16.</param>
    /// <param name="keyScale">Factor on the keys.</param>
    public AttentionCase(GpuDevice d, int n, int pos0, int heads, int kv, int hd, Random rng, int slotsPerHead = 64,
        float amplitude = 1f, KvFormats? rows = null, float keyScale = 1f)
    {
        (_d, _n, _pos0, Heads, KvHeads, HeadDim) = (d, n, pos0, heads, kv, hd);
        int len = pos0 + n;
        _q = Floats(n * heads * hd, rng);
        if (amplitude != 1f)
        {
            for (int t = 0; t < n; t += 2)
            {
                for (int i = 0; i < heads * hd; i++)
                {
                    _q[t * heads * hd + i] *= amplitude;
                }
            }
        }
        // The reference takes the values the cache holds.
        rows ??= KvFormats.F16;
        _rotated = rows.K.RotationBlock(hd) > 0;
        (_k, byte[] kRows) = Rows([.. Floats(len * kv * hd, rng).Select(x => x * keyScale)], rows.K, hd);
        (_v, byte[] vRows) = Rows(Floats(len * kv * hd, rng), rows.V, hd);
        _qB = Buffer<float>(d, _q, "calib-attn-q");
        _kB = Buffer<byte>(d, kRows, "calib-attn-k");
        _vB = Buffer<byte>(d, vRows, "calib-attn-v");
        _oB = d.CreateBuffer((ulong)n * (ulong)heads * (ulong)hd * 4 + 64, GpuBufferKind.Device, "calib-attn-o");
        _maxSlots = n * heads * slotsPerHead;
        _partB = d.CreateBuffer(GpuKernels.AttentionPartialBytes(_maxSlots, hd), GpuBufferKind.Device, "calib-attn-part");
    }

    public int HeadDim { get; }

    public int Heads { get; }

    public int KvHeads { get; }

    public int Group => Heads / KvHeads;

    /// <summary>Whether <see cref="Run"/> must take the grouped kernel (attn_group.hlsl) and throws otherwise.</summary>
    public bool RequireGrouped { get; init; }

    /// <summary>Most keys a query reads (0: all up to its own).</summary>
    public int Window { get; init; }

    /// <summary>Whether <see cref="Run"/> names every key a query reads, as Qwen4's QSA layers do
    /// (<see cref="GpuKernels.SparseAttention"/>); the result is the same.</summary>
    public bool Sparse { get; set; }

    private static unsafe (float[] Values, byte[] Rows) Rows(float[] x, KvFormat format, int hd)
    {
        if (format.Coding == KvCoding.F16)
        {
            (float[] values, ushort[] half) = ToHalf(x);
            return (values, System.Runtime.InteropServices.MemoryMarshal.AsBytes<ushort>(half).ToArray());
        }
        int headBytes = format.HeadBytes(hd);
        var rows = new byte[x.Length / hd * headBytes];
        fixed (float* px = x)
        fixed (byte* pr = rows)
        {
            for (int head = 0; head < x.Length / hd; head++)
            {
                KvRows.PackScalar(px + head * hd, pr + head * headBytes, hd, format);
                KvRows.UnpackScalar(pr + head * headBytes, px + head * hd, hd, format);
            }
        }
        return (x, rows);
    }

    public void Run(GpuKernels k)
    {
        if (RequireGrouped && !k.UsesGroupedAttention(Heads, KvHeads, HeadDim))
        {
            throw new InvalidOperationException($"attention {Heads}/{KvHeads}x{HeadDim} does not take the grouped kernel");
        }
        if (_rotated)
        {
            _d.Upload<float>(_qB, _q); // the last run rotated it in place
        }
        if (!Sparse)
        {
            k.Attention(_qB, _kB, _vB, _oB, _partB, _maxSlots, _n, _pos0, Heads, KvHeads, HeadDim, Window);
            return;
        }
        int keys = _pos0 + _n;
        if (_selection is null)
        {
            var cells = new uint[_n * keys];
            var counts = new uint[_n];
            for (int t = 0; t < _n; t++)
            {
                int last = _pos0 + t, first = KvWindow.FirstKey(last, Window);
                counts[t] = (uint)(last - first + 1);
                for (int i = first; i <= last; i++)
                {
                    cells[t * keys + i - first] = (uint)i;
                }
            }
            _selection = Buffer<uint>(_d, cells, "calib-attn-sel");
            _selected = Buffer<uint>(_d, counts, "calib-attn-cnt");
        }
        k.SparseAttention(_qB, _kB, _vB, _selection, _selected!, keys, _oB, _partB, _maxSlots, _n, Heads, KvHeads, HeadDim, keys);
    }

    /// <summary>The fp64 reference of the case (<see cref="Reference.Attention"/>).</summary>
    public double[] Expected() => Reference.Attention(_q, _k, _v, _n, _pos0, Heads, KvHeads, HeadDim,
        window: Window);

    /// <summary>Runs the case on <paramref name="k"/> and compares with <paramref name="expected"/> (the case's
    /// <see cref="Expected"/>, possibly kept from an earlier candidate: <see cref="CalibrationContext.CachedReference"/>)
    /// within <paramref name="tolerance"/>.</summary>
    public CheckResult Check(GpuKernels k, double[] expected, double tolerance, string what)
    {
        Run(k);
        float[] o = Read(_d, _oB, _n * Heads * HeadDim);
        return CheckResult.Within(RelError(o, expected), tolerance, what);
    }

    public void Dispose()
    {
        _d.Flush("calibration");
        _qB.Dispose();
        _kB.Dispose();
        _vB.Dispose();
        _oB.Dispose();
        _partB.Dispose();
        _selection?.Dispose();
        _selected?.Dispose();
    }
}
