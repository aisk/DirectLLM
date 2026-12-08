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

    public void Dispose()
    {
        _k.Dispose();
        _v.Dispose();
    }
}

/// <summary>Causal grouped-query attention over an fp16 KV cache.</summary>
public static unsafe class CpuAttention
{
    /// <summary>For batches under 64 tokens, round each query head to fp16 before the K dot products, as llama.cpp's CPU
    /// flash attention does there (its one-chunk path converts Q to the K cache type; its tiled path for >= 64 queries
    /// keeps Q in fp32). On by default so outputs track llama.cpp closely; turn off for fp32 queries everywhere.</summary>
    public static bool RoundQueryToF16 { get; set; } = true;

    private const int LlamaFaTileQ = 64;

    /// <summary>q: [n x nHead x hd] (rotated), out: [n x nHead x hd]. Token t sits at position pos0 + t and attends
    /// to cache slots [0, pos0 + t]. <paramref name="scores"/> is [workers x capacity] scratch.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Run(CpuThreadPool pool, CpuKvLayer kv, float* q, float* output, int n, int pos0,
        int nHead, int nHeadKv, int hd, float* scores)
    {
        int group = nHead / nHeadKv;
        int kvDim = nHeadKv * hd;
        int qDim = nHead * hd;
        int capacity = kv.Capacity;
        float scale = 1.0f / MathF.Sqrt(hd);
        ushort* kCache = kv.K;
        ushort* vCache = kv.V;
        bool roundQ = RoundQueryToF16 && n < LlamaFaTileQ;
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
