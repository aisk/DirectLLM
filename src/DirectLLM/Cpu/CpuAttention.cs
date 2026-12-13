using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>KV storage of one layer in host memory: K and V as fp16, [capacity x n_kv_head x head_dim] each.</summary>
public sealed unsafe class CpuKvLayer : IKvLayer
{
    private readonly NativeBuffer _k;
    private readonly NativeBuffer _v;

    public int Capacity { get; }
    public int KvDim { get; }
    public string Device => "cpu";
    public long Bytes => _k.Bytes + _v.Bytes;

    public CpuKvLayer(int capacity, int kvDim)
    {
        Capacity = capacity;
        KvDim = kvDim;
        _k = new NativeBuffer((long)capacity * kvDim * 2);
        _v = new NativeBuffer((long)capacity * kvDim * 2);
    }

    public ushort* K => (ushort*)_k.Pointer;
    public ushort* V => (ushort*)_v.Pointer;

    public KvRowLayout Layout => new(KvLayerKind.Kv, KvDim * 2, KvDim * 2);

    public KvLayerState Save(int length)
    {
        int bytes = checked(length * KvDim * 2);
        return new KvLayerState
        {
            Length = length,
            K = new ReadOnlySpan<byte>(_k.Pointer, bytes).ToArray(),
            V = new ReadOnlySpan<byte>(_v.Pointer, bytes).ToArray(),
        };
    }

    public void Load(KvLayerState state)
    {
        if (state.K is not { } k || state.V is not { } v || state.Length > Capacity)
        {
            throw new InvalidOperationException("Not the state of a KV layer of this capacity");
        }
        KvLayerState.Check("K", k.Length, (long)state.Length * KvDim * 2);
        KvLayerState.Check("V", v.Length, (long)state.Length * KvDim * 2);
        k.CopyTo(new Span<byte>(_k.Pointer, k.Length));
        v.CopyTo(new Span<byte>(_v.Pointer, v.Length));
    }

    public void Dispose()
    {
        _k.Dispose();
        _v.Dispose();
    }
}

/// <summary>Causal grouped-query attention over an fp16 KV cache.</summary>
public static unsafe class CpuAttention
{
    /// <summary>q: [n x nHead x hd] (rotated), out: [n x nHead x hd]. Token t sits at position pos0 + t and attends
    /// to cache slots [0, pos0 + t]. <paramref name="scores"/> is [workers x <see cref="ScratchPerWorker"/>] scratch.
    /// <paramref name="roundQueryToF16"/>: batches under <see cref="AttentionNumerics.RoundQueryBelow"/> tokens round
    /// the queries to fp16 (<see cref="AttentionTuning.RoundQueryToF16"/>). <paramref name="groupedDecode"/>: one-token
    /// attention at head_dim 128 takes the grouped path: each K and V row is converted from fp16 once per group of heads
    /// instead of once per head, with the same arithmetic per head (false: per head, for comparison).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Run(CpuThreadPool pool, CpuKvLayer kv, float* q, float* output, int n, int pos0,
        int nHead, int nHeadKv, int hd, float* scores, bool roundQueryToF16, bool groupedDecode)
    {
        int group = nHead / nHeadKv;
        int kvDim = nHeadKv * hd;
        int qDim = nHead * hd;
        int capacity = kv.Capacity;
        float scale = 1.0f / MathF.Sqrt(hd);
        ushort* kCache = kv.K;
        ushort* vCache = kv.V;
        bool roundQ = roundQueryToF16 && n < AttentionNumerics.RoundQueryBelow;
        if (n == 1 && hd == 128 && groupedDecode)
        {
            RunDecodeGrouped(pool, kv, q, output, pos0, nHead, nHeadKv, scores, roundQ);
            return;
        }
        pool.ForDynamic(n * nHead, n == 1 ? 1 : 4, (item, worker) =>
        {
            int t = item / nHead;
            int h = item % nHead;
            int kvh = h / group;
            int len = pos0 + t + 1;
            float* qh = q + (long)t * qDim + h * hd;
            float* sc = scores + (long)worker * capacity;
            ushort* kb = kCache + kvh * hd;
            if (roundQ)
            {
                for (int d = 0; d < hd; d++)
                {
                    qh[d] = (float)(Half)qh[d];
                }
            }
            for (int j = 0; j < len; j++)
            {
                sc[j] = DotF16(kb + (long)j * kvDim, qh, hd) * scale;
            }
            CpuOps.Softmax(sc, len);
            float* o = output + (long)t * qDim + h * hd;
            WeightedSumF16(vCache + kvh * hd, kvDim, sc, len, o, hd);
        });
    }

    /// <summary>Scratch floats per worker that <see cref="Run"/> needs for <paramref name="capacity"/> cache slots.</summary>
    public static long ScratchPerWorker(int capacity, int nHead, int nHeadKv) =>
        (long)capacity * Math.Max(1, nHead / nHeadKv) + 2L * GroupTile * 128;

    /// <summary>The <paramref name="scores"/> scratch of <see cref="Run"/> on a pool of <paramref name="workers"/>.</summary>
    public static long ScratchFloats(int workers, int capacity, int nHead, int nHeadKv) =>
        workers * ScratchPerWorker(capacity, nHead, nHeadKv);

    private const int GroupTile = 32;

    /// <summary>One-token attention with the query heads of a KV head together (head_dim 128): each K and V row is
    /// converted from fp16 once per group of heads instead of once per head. The arithmetic per head is the same as
    /// the per-head path.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunDecodeGrouped(CpuThreadPool pool, CpuKvLayer kv, float* q, float* output, int pos0,
        int nHead, int nHeadKv, float* scores, bool roundQ)
    {
        const int hd = 128;
        int group = nHead / nHeadKv;
        int kvDim = nHeadKv * hd;
        int capacity = kv.Capacity;
        float scale = 1.0f / MathF.Sqrt(hd);
        ushort* kCache = kv.K;
        ushort* vCache = kv.V;
        // Split each group so there are about as many items as workers.
        int split = 1;
        while (nHeadKv * split < pool.Threads && split < group && group % (split * 2) == 0)
        {
            split *= 2;
        }
        int m = group / split;
        int len = pos0 + 1;
        long perWorker = ScratchPerWorker(capacity, nHead, nHeadKv);
        pool.ForDynamic(nHeadKv * split, 1, (item, worker) =>
        {
            int kvh = item / split;
            int h0 = kvh * group + item % split * m;
            float* sc = scores + worker * perWorker;
            float* tile = sc + (long)capacity * group;
            ushort* kb = kCache + kvh * hd;
            ushort* vb = vCache + kvh * hd;
            if (roundQ)
            {
                for (int i = 0; i < m; i++)
                {
                    float* qh = q + (h0 + i) * hd;
                    for (int d = 0; d < hd; d++)
                    {
                        qh[d] = (float)(Half)qh[d];
                    }
                }
            }

            // Scores, a tile of K rows at a time (the same sums as DotF16).
            for (int j0 = 0; j0 < len; j0 += GroupTile)
            {
                int j1 = Math.Min(j0 + GroupTile, len);
                for (int j = j0; j < j1; j++)
                {
                    Fp16.ToFloat(kb + (long)j * kvDim, tile + (j - j0) * hd, hd);
                }
                for (int i = 0; i < m; i++)
                {
                    float* qh = q + (h0 + i) * hd;
                    float* si = sc + (long)i * capacity;
                    for (int j = j0; j < j1; j++)
                    {
                        float* kr = tile + (j - j0) * hd;
                        Vector256<float> acc0 = default, acc1 = default;
                        for (int d = 0; d < hd; d += 16)
                        {
                            acc0 = Fma.MultiplyAdd(Vector256.Load(kr + d), Vector256.Load(qh + d), acc0);
                            acc1 = Fma.MultiplyAdd(Vector256.Load(kr + d + 8), Vector256.Load(qh + d + 8), acc1);
                        }
                        si[j] = VecDot.HSum(acc0 + acc1) * scale;
                    }
                }
            }
            for (int i = 0; i < m; i++)
            {
                CpuOps.Softmax(sc + (long)i * capacity, len);
                new Span<float>(output + (h0 + i) * hd, hd).Clear();
            }

            // Weighted sum of V, a tile at a time; per output element the same sequence of FMAs as WeightedSumF16.
            for (int j0 = 0; j0 < len; j0 += GroupTile)
            {
                int j1 = Math.Min(j0 + GroupTile, len);
                for (int j = j0; j < j1; j++)
                {
                    Fp16.ToFloat(vb + (long)j * kvDim, tile + (j - j0) * hd, hd);
                }
                for (int i = 0; i < m; i++)
                {
                    float* w = sc + (long)i * capacity;
                    float* o = output + (h0 + i) * hd;
                    for (int half = 0; half < hd; half += 64)
                    {
                        float* oh = o + half;
                        Vector256<float> a0 = Vector256.Load(oh), a1 = Vector256.Load(oh + 8);
                        Vector256<float> a2 = Vector256.Load(oh + 16), a3 = Vector256.Load(oh + 24);
                        Vector256<float> a4 = Vector256.Load(oh + 32), a5 = Vector256.Load(oh + 40);
                        Vector256<float> a6 = Vector256.Load(oh + 48), a7 = Vector256.Load(oh + 56);
                        for (int j = j0; j < j1; j++)
                        {
                            float* vr = tile + (j - j0) * hd + half;
                            var s = Vector256.Create(w[j]);
                            a0 = Fma.MultiplyAdd(Vector256.Load(vr), s, a0);
                            a1 = Fma.MultiplyAdd(Vector256.Load(vr + 8), s, a1);
                            a2 = Fma.MultiplyAdd(Vector256.Load(vr + 16), s, a2);
                            a3 = Fma.MultiplyAdd(Vector256.Load(vr + 24), s, a3);
                            a4 = Fma.MultiplyAdd(Vector256.Load(vr + 32), s, a4);
                            a5 = Fma.MultiplyAdd(Vector256.Load(vr + 40), s, a5);
                            a6 = Fma.MultiplyAdd(Vector256.Load(vr + 48), s, a6);
                            a7 = Fma.MultiplyAdd(Vector256.Load(vr + 56), s, a7);
                        }
                        a0.Store(oh); a1.Store(oh + 8); a2.Store(oh + 16); a3.Store(oh + 24);
                        a4.Store(oh + 32); a5.Store(oh + 40); a6.Store(oh + 48); a7.Store(oh + 56);
                    }
                }
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float DotF16(ushort* k, float* q, int hd)
    {
        Vector256<float> acc0 = default, acc1 = default;
        int d = 0;
        for (; d + 16 <= hd; d += 16)
        {
            acc0 = Fma.MultiplyAdd(Fp16.Load8(k + d), Vector256.Load(q + d), acc0);
            acc1 = Fma.MultiplyAdd(Fp16.Load8(k + d + 8), Vector256.Load(q + d + 8), acc1);
        }
        for (; d + 8 <= hd; d += 8)
        {
            acc0 = Fma.MultiplyAdd(Fp16.Load8(k + d), Vector256.Load(q + d), acc0);
        }
        return VecDot.HSum(acc0 + acc1);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void WeightedSumF16(ushort* v, int stride, float* w, int len, float* o, int hd)
    {
        if (hd == 128)
        {
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default, a4 = default, a5 = default, a6 = default, a7 = default;
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = Vector256<float>.Zero;
            for (int j = 0; j < len; j++)
            {
                ushort* vr = v + (long)j * stride;
                var s = Vector256.Create(w[j]);
                a0 = Fma.MultiplyAdd(Fp16.Load8(vr), s, a0);
                a1 = Fma.MultiplyAdd(Fp16.Load8(vr + 8), s, a1);
                a2 = Fma.MultiplyAdd(Fp16.Load8(vr + 16), s, a2);
                a3 = Fma.MultiplyAdd(Fp16.Load8(vr + 24), s, a3);
                a4 = Fma.MultiplyAdd(Fp16.Load8(vr + 32), s, a4);
                a5 = Fma.MultiplyAdd(Fp16.Load8(vr + 40), s, a5);
                a6 = Fma.MultiplyAdd(Fp16.Load8(vr + 48), s, a6);
                a7 = Fma.MultiplyAdd(Fp16.Load8(vr + 56), s, a7);
            }
            a0.Store(o); a1.Store(o + 8); a2.Store(o + 16); a3.Store(o + 24);
            a4.Store(o + 32); a5.Store(o + 40); a6.Store(o + 48); a7.Store(o + 56);
            // Second half of the head.
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = Vector256<float>.Zero;
            for (int j = 0; j < len; j++)
            {
                ushort* vr = v + (long)j * stride + 64;
                var s = Vector256.Create(w[j]);
                a0 = Fma.MultiplyAdd(Fp16.Load8(vr), s, a0);
                a1 = Fma.MultiplyAdd(Fp16.Load8(vr + 8), s, a1);
                a2 = Fma.MultiplyAdd(Fp16.Load8(vr + 16), s, a2);
                a3 = Fma.MultiplyAdd(Fp16.Load8(vr + 24), s, a3);
                a4 = Fma.MultiplyAdd(Fp16.Load8(vr + 32), s, a4);
                a5 = Fma.MultiplyAdd(Fp16.Load8(vr + 40), s, a5);
                a6 = Fma.MultiplyAdd(Fp16.Load8(vr + 48), s, a6);
                a7 = Fma.MultiplyAdd(Fp16.Load8(vr + 56), s, a7);
            }
            a0.Store(o + 64); a1.Store(o + 72); a2.Store(o + 80); a3.Store(o + 88);
            a4.Store(o + 96); a5.Store(o + 104); a6.Store(o + 112); a7.Store(o + 120);
            return;
        }
        new Span<float>(o, hd).Clear();
        for (int j = 0; j < len; j++)
        {
            ushort* vr = v + (long)j * stride;
            var s = Vector256.Create(w[j]);
            for (int d = 0; d < hd; d += 8)
            {
                Fma.MultiplyAdd(Fp16.Load8(vr + d), s, Vector256.Load(o + d)).Store(o + d);
            }
        }
    }

    /// <summary>Stores rows of K and V (fp32, [n x kvDim]) into cache slots [pos0, pos0 + n).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Store(CpuKvLayer kv, float* k, float* v, int n, int pos0)
    {
        int kvDim = kv.KvDim;
        if (pos0 < 0 || pos0 + n > kv.Capacity)
        {
            throw new InvalidOperationException($"KV cache overflow: positions [{pos0}, {pos0 + n}) exceed capacity {kv.Capacity}");
        }
        Fp16.FromFloat(k, kv.K + (long)pos0 * kvDim, n * kvDim);
        Fp16.FromFloat(v, kv.V + (long)pos0 * kvDim, n * kvDim);
    }
}
