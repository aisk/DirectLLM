using DirectLLM.Gpu;
using static DirectLLM.Runtime.Selection.CheckData;

namespace DirectLLM.Runtime.Selection;

/// <summary>Causal attention of n queries at positions [pos0, pos0 + n) over an fp16 cache of pos0 + n rows: the
/// check and workload of the attention selectors (<c>wave-reduction</c>'s grouped kernel, <c>attn-tile-shape</c>,
/// <c>attn-prefill</c>), judged by <see cref="Reference.Attention"/>. The data comes from the given generator in one
/// order (q, k, v: <see cref="CheckData.Floats"/>, the cache rounded to fp16), so a case is the same for every
/// candidate.</summary>
internal sealed class AttentionCase : IDisposable
{
    private readonly GpuDevice _d;
    private readonly int _n, _pos0, _maxSlots;
    private readonly float[] _q, _k, _v;
    private readonly GpuBuffer _qB, _kB, _vB, _oB, _partB;

    /// <param name="slotsPerHead">Attention partial-result slots per query and head (<see cref="GpuKernels.Attention"/>'s
    /// maxSlots over n x heads).</param>
    /// <param name="amplitude">Factor on every other query row (from the first): with a large one their scores reach
    /// about +-100, so a wrong running maximum makes exp overflow instead of cancelling out.</param>
    public AttentionCase(GpuDevice d, int n, int pos0, int heads, int kv, int hd, Random rng, int slotsPerHead = 64,
        float amplitude = 1f)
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
        // The cache holds fp16: the reference takes the rounded values.
        (_k, ushort[] kHalf) = HalfFloats(len * kv * hd, rng);
        (_v, ushort[] vHalf) = HalfFloats(len * kv * hd, rng);
        _qB = Buffer<float>(d, _q, "calib-attn-q");
        _kB = Buffer<ushort>(d, kHalf, "calib-attn-k");
        _vB = Buffer<ushort>(d, vHalf, "calib-attn-v");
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

    public void Run(GpuKernels k)
    {
        if (RequireGrouped && !k.UsesGroupedAttention(Heads, KvHeads, HeadDim))
        {
            throw new InvalidOperationException($"attention {Heads}/{KvHeads}x{HeadDim} does not take the grouped kernel");
        }
        k.Attention(_qB, _kB, _vB, _oB, _partB, _maxSlots, _n, _pos0, Heads, KvHeads, HeadDim);
    }

    /// <summary>The fp64 reference of the case (<see cref="Reference.Attention"/>).</summary>
    public double[] Expected() => Reference.Attention(_q, _k, _v, _n, _pos0, Heads, KvHeads, HeadDim);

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
    }
}
