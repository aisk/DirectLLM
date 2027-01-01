using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Cpu;

/// <summary>KV storage of one layer in host memory: K and V rows (<see cref="ModelConfig.Kv"/>), those of
/// every position or, with a sliding window, of the last ones (<see cref="KvWindow"/>).</summary>
internal sealed unsafe class CpuKvLayer : IKvLayer
{
    private readonly NativeBuffer _k;
    private readonly NativeBuffer _v;
    private readonly KvWindow _window;

    public int Capacity { get; }
    public KvFormats Format { get; }
    public int HeadDim { get; }
    public int KRowBytes { get; }
    public int VRowBytes { get; }
    public string Device => "cpu";
    public long Bytes => _k.Bytes + _v.Bytes;

    public CpuKvLayer(int capacity, KvFormats format, int heads, int headDim, KvWindow? window = null)
    {
        KvRows.Require(format.K, headDim);
        KvRows.Require(format.V, headDim);
        Capacity = capacity;
        Format = format;
        HeadDim = headDim;
        KRowBytes = heads * format.K.HeadBytes(headDim);
        VRowBytes = heads * format.V.HeadBytes(headDim);
        _window = window ?? new KvWindow(capacity, 0);
        _k = new NativeBuffer((long)Rows * KRowBytes);
        _v = new NativeBuffer((long)Rows * VRowBytes);
    }

    public byte* K => (byte*)_k.Pointer;
    public byte* V => (byte*)_v.Pointer;

    /// <summary>Rows K and V hold.</summary>
    public int Rows => _window.Rows;

    public int Origin => _window.Origin;
    public int MaxBatch => _window.MaxBatch;

    public KvRowLayout Layout => new(KvLayerKind.Kv, KRowBytes, VRowBytes);

    /// <summary>The slot of <paramref name="pos0"/> for a batch of <paramref name="n"/> tokens (<see cref="KvWindow.Slot"/>).</summary>
    public int Slot(int pos0, int n) => _window.Slot(pos0, n, Rows);

    public void MakeRoom(int pos0, int n)
    {
        int next = _window.Next(pos0, n);
        if (next == Origin)
        {
            return;
        }
        Move(K, KRowBytes);
        Move(V, VRowBytes);
        _window.MoveTo(next);

        void Move(byte* rows, long rowBytes)
        {
            long bytes = (pos0 - next) * rowBytes;
            Buffer.MemoryCopy(rows + (next - Origin) * rowBytes, rows, bytes, bytes); // overlapping ranges are fine
        }
    }

    public int RestorableLength(int length) => _window.RestorableLength(length);

    public void Truncate(int length) => _window.Truncate(length);

    public long SaveBytes(int length) => (length - Origin) * ((long)KRowBytes + VRowBytes);

    public KvLayerState Save(int length) => SaveRows(Origin, length);

    public KvLayerState SaveRows(int first, int end, KvLayerState? reuse = null)
    {
        int slot = _window.SlotOfRange(first, end, Rows);
        byte[] k = KvLayerState.Room(reuse?.K, (long)(end - first) * KRowBytes);
        byte[] v = KvLayerState.Room(reuse?.V, (long)(end - first) * VRowBytes);
        StoredRows(_k, slot, KRowBytes, k.Length).CopyTo(k);
        StoredRows(_v, slot, VRowBytes, v.Length).CopyTo(v);
        return new KvLayerState { Length = end, Start = first, MinLength = _window.MinLength, K = k, V = v };
    }

    public void LoadRows(KvLayerState rows)
    {
        (byte[] k, byte[] v) = rows.Rows(KRowBytes, VRowBytes);
        _window.MoveTo(_window.OriginForRows(rows.Start, rows.Length));
        int skip = Math.Max(0, Origin - rows.Start);
        int slot = _window.SlotOfRange(rows.Start + skip, rows.Length, Rows);
        ReadOnlySpan<byte> kept = k.AsSpan(skip * KRowBytes);
        kept.CopyTo(StoredRows(_k, slot, KRowBytes, kept.Length));
        kept = v.AsSpan(skip * VRowBytes);
        kept.CopyTo(StoredRows(_v, slot, VRowBytes, kept.Length));
    }

    private static Span<byte> StoredRows(NativeBuffer rows, int slot, int rowBytes, int bytes) =>
        new((byte*)rows.Pointer + (long)slot * rowBytes, bytes);

    public void Load(KvLayerState state)
    {
        (ReadOnlyMemory<byte> k, ReadOnlyMemory<byte> v) = _window.Load(state, Capacity, KRowBytes, VRowBytes);
        k.Span.CopyTo(new Span<byte>(_k.Pointer, k.Length));
        v.Span.CopyTo(new Span<byte>(_v.Pointer, v.Length));
    }

    public void Dispose()
    {
        _k.Dispose();
        _v.Dispose();
    }
}

/// <summary>Causal grouped-query attention over a KV cache (<see cref="KvFormats"/>). With rotated rows each query head is
/// rotated in a copy and each output head is rotated back.</summary>
internal static unsafe class CpuAttention
{
    /// <summary>q: [n x nHead x hd] (rotated), out: [n x nHead x hd]. Token t sits in cache slot slot0 + t and attends
    /// to slots [0, slot0 + t], or with a <paramref name="window"/> (0: none) to the last window of them, its own
    /// included. <paramref name="scores"/> is [workers x <see cref="ScratchPerWorker"/>] scratch.
    /// <paramref name="groupedDecode"/>: one-token attention at head_dim 128 takes the grouped path: each K and V row is
    /// widened once per group of heads instead of once per head, with the same arithmetic per head (false:
    /// per head, for comparison).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Run(CpuThreadPool pool, CpuKvLayer kv, float* q, float* output, int n, int slot0, int window,
        int nHead, int nHeadKv, int hd, float* scores, bool groupedDecode)
    {
        int group = nHead / nHeadKv;
        int qDim = nHead * hd;
        int rows = kv.Rows;
        float scale = 1.0f / MathF.Sqrt(hd);
        KvFormat kf = kv.Format.K, vf = kv.Format.V;
        int kHead = kf.HeadBytes(hd), vHead = vf.HeadBytes(hd), kRow = kv.KRowBytes, vRow = kv.VRowBytes;
        int kBlock = kf.RotationBlock(hd), vBlock = vf.RotationBlock(hd);
        byte* kCache = kv.K, vCache = kv.V;
        if (n == 1 && hd == 128 && groupedDecode)
        {
            RunDecodeGrouped(pool, kv, q, output, slot0, window, nHead, nHeadKv, scores);
            return;
        }
        pool.ForDynamic(n * nHead, n == 1 ? 1 : 4, (item, worker) =>
        {
            int t = item / nHead;
            int h = item % nHead;
            int kvh = h / group;
            int len = slot0 + t + 1;
            int lo = KvWindow.FirstKey(slot0 + t, window);
            float* qh = q + (long)t * qDim + h * hd;
            if (kBlock != 0)
            {
                float* rotated = stackalloc float[hd];
                KvRows.Rotated(qh, rotated, hd, kBlock);
                qh = rotated;
            }
            float* sc = scores + (long)worker * rows;
            byte* kb = kCache + kvh * kHead + (long)lo * kRow;
            if (kf.Coding == KvCoding.Q8)
            {
                Scores<Q8Head>(kb, kRow, qh, sc + lo, len - lo, hd, scale);
            }
            else
            {
                Scores<F16Head>(kb, kRow, qh, sc + lo, len - lo, hd, scale);
            }
            CpuOps.Softmax(sc + lo, len - lo);
            float* o = output + (long)t * qDim + h * hd;
            byte* vb = vCache + kvh * vHead + (long)lo * vRow;
            if (vf.Coding == KvCoding.Q8)
            {
                WeightedSum<Q8Head>(vb, vRow, sc + lo, len - lo, o, hd);
            }
            else
            {
                WeightedSum<F16Head>(vb, vRow, sc + lo, len - lo, o, hd);
            }
            KvRows.Fwht(o, hd, vBlock);
        });
    }

    /// <summary>Scratch floats per worker that <see cref="Run"/> needs for <paramref name="capacity"/> cache slots.</summary>
    public static long ScratchPerWorker(int capacity, int nHead, int nHeadKv) =>
        (long)capacity * Math.Max(1, nHead / nHeadKv) + 2L * GroupTile * 128;

    /// <summary>The <c>scores</c> scratch of <see cref="Run"/> on a pool of <paramref name="workers"/>.</summary>
    public static long ScratchFloats(int workers, int capacity, int nHead, int nHeadKv) =>
        workers * ScratchPerWorker(capacity, nHead, nHeadKv);

    private const int GroupTile = 32;

    /// <summary>One-token attention with the query heads of a KV head together (head_dim 128): each K and V row is
    /// widened once per group of heads instead of once per head. The arithmetic per head is the same as
    /// the per-head path.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunDecodeGrouped(CpuThreadPool pool, CpuKvLayer kv, float* q, float* output, int slot0, int window,
        int nHead, int nHeadKv, float* scores)
    {
        const int hd = 128;
        int group = nHead / nHeadKv;
        int rows = kv.Rows;
        float scale = 1.0f / MathF.Sqrt(hd);
        KvFormat kf = kv.Format.K, vf = kv.Format.V;
        int kHead = kf.HeadBytes(hd), vHead = vf.HeadBytes(hd), kRow = kv.KRowBytes, vRow = kv.VRowBytes;
        int kBlock = kf.RotationBlock(hd), vBlock = vf.RotationBlock(hd);
        byte* kCache = kv.K, vCache = kv.V;
        // Split each group so there are about as many items as workers.
        int split = 1;
        while (nHeadKv * split < pool.Threads && split < group && group % (split * 2) == 0)
        {
            split *= 2;
        }
        int m = group / split;
        int len = slot0 + 1;
        int lo = KvWindow.FirstKey(slot0, window);
        long perWorker = ScratchPerWorker(rows, nHead, nHeadKv);
        pool.ForDynamic(nHeadKv * split, 1, (item, worker) =>
        {
            int kvh = item / split;
            int h0 = kvh * group + item % split * m;
            float* sc = scores + worker * perWorker;
            float* tile = sc + (long)rows * group;
            byte* kb = kCache + kvh * kHead;
            byte* vb = vCache + kvh * vHead;
            float* rowScale = stackalloc float[GroupTile];
            float* qi = q + h0 * hd;
            if (kBlock != 0)
            {
                float* rotated = stackalloc float[m * hd];
                for (int i = 0; i < m; i++)
                {
                    KvRows.Rotated(qi + i * hd, rotated + i * hd, hd, kBlock);
                }
                qi = rotated;
            }

            // Scores, a tile of K rows at a time (the same sums as Scores).
            for (int j0 = lo; j0 < len; j0 += GroupTile)
            {
                int j1 = Math.Min(j0 + GroupTile, len);
                for (int j = j0; j < j1; j++)
                {
                    rowScale[j - j0] = KvRows.Widen(kb + (long)j * kRow, tile + (j - j0) * hd, hd, kf);
                }
                for (int i = 0; i < m; i++)
                {
                    float* qh = qi + i * hd;
                    float* si = sc + (long)i * rows;
                    for (int j = j0; j < j1; j++)
                    {
                        float* kr = tile + (j - j0) * hd;
                        Vector256<float> acc0 = default, acc1 = default;
                        for (int d = 0; d < hd; d += 16)
                        {
                            acc0 = Fma.MultiplyAdd(Vector256.Load(kr + d), Vector256.Load(qh + d), acc0);
                            acc1 = Fma.MultiplyAdd(Vector256.Load(kr + d + 8), Vector256.Load(qh + d + 8), acc1);
                        }
                        si[j] = VecDot.HSum(acc0 + acc1) * (rowScale[j - j0] * scale);
                    }
                }
            }
            for (int i = 0; i < m; i++)
            {
                CpuOps.Softmax(sc + (long)i * rows + lo, len - lo);
                new Span<float>(output + (h0 + i) * hd, hd).Clear();
            }

            // Weighted sum of V, a tile at a time; per output element the same sequence of FMAs as WeightedSum.
            for (int j0 = lo; j0 < len; j0 += GroupTile)
            {
                int j1 = Math.Min(j0 + GroupTile, len);
                for (int j = j0; j < j1; j++)
                {
                    rowScale[j - j0] = KvRows.Widen(vb + (long)j * vRow, tile + (j - j0) * hd, hd, vf);
                }
                for (int i = 0; i < m; i++)
                {
                    float* w = sc + (long)i * rows;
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
                            var s = Vector256.Create(w[j] * rowScale[j - j0]);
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
            KvRows.Fwht(output + h0 * hd, m * hd, vBlock);
        });
    }

    /// <summary>A stored head, read 8 values at a time; its values are those times <see cref="Scale"/>.</summary>
    private interface IHead
    {
        static abstract Vector256<float> Load8(byte* head, int d);
        static abstract float Scale(byte* head);
    }

    private readonly struct F16Head : IHead
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Load8(byte* head, int d) => Fp16.Load8((ushort*)head + d);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Scale(byte* head) => 1;
    }

    private readonly struct Q8Head : IHead
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> Load8(byte* head, int d) => KvRows.LoadQ8(head, d);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static float Scale(byte* head) => KvRows.ScaleQ8(head);
    }

    /// <summary>q . k * scale for <paramref name="len"/> heads, <paramref name="stride"/> bytes apart.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Scores<T>(byte* k, int stride, float* q, float* sc, int len, int hd, float scale)
        where T : struct, IHead
    {
        for (int j = 0; j < len; j++)
        {
            byte* kr = k + (long)j * stride;
            sc[j] = Dot<T>(kr, q, hd) * (T.Scale(kr) * scale);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Dot<T>(byte* k, float* q, int hd) where T : struct, IHead
    {
        Vector256<float> acc0 = default, acc1 = default;
        int d = 0;
        for (; d + 16 <= hd; d += 16)
        {
            acc0 = Fma.MultiplyAdd(T.Load8(k, d), Vector256.Load(q + d), acc0);
            acc1 = Fma.MultiplyAdd(T.Load8(k, d + 8), Vector256.Load(q + d + 8), acc1);
        }
        for (; d + 8 <= hd; d += 8)
        {
            acc0 = Fma.MultiplyAdd(T.Load8(k, d), Vector256.Load(q + d), acc0);
        }
        return VecDot.HSum(acc0 + acc1);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void WeightedSum<T>(byte* v, int stride, float* w, int len, float* o, int hd)
        where T : struct, IHead
    {
        if (hd == 128)
        {
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default, a4 = default, a5 = default, a6 = default, a7 = default;
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = Vector256<float>.Zero;
            for (int j = 0; j < len; j++)
            {
                byte* vr = v + (long)j * stride;
                var s = Vector256.Create(w[j] * T.Scale(vr));
                a0 = Fma.MultiplyAdd(T.Load8(vr, 0), s, a0);
                a1 = Fma.MultiplyAdd(T.Load8(vr, 8), s, a1);
                a2 = Fma.MultiplyAdd(T.Load8(vr, 16), s, a2);
                a3 = Fma.MultiplyAdd(T.Load8(vr, 24), s, a3);
                a4 = Fma.MultiplyAdd(T.Load8(vr, 32), s, a4);
                a5 = Fma.MultiplyAdd(T.Load8(vr, 40), s, a5);
                a6 = Fma.MultiplyAdd(T.Load8(vr, 48), s, a6);
                a7 = Fma.MultiplyAdd(T.Load8(vr, 56), s, a7);
            }
            a0.Store(o); a1.Store(o + 8); a2.Store(o + 16); a3.Store(o + 24);
            a4.Store(o + 32); a5.Store(o + 40); a6.Store(o + 48); a7.Store(o + 56);
            // Second half of the head.
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = Vector256<float>.Zero;
            for (int j = 0; j < len; j++)
            {
                byte* vr = v + (long)j * stride;
                var s = Vector256.Create(w[j] * T.Scale(vr));
                a0 = Fma.MultiplyAdd(T.Load8(vr, 64), s, a0);
                a1 = Fma.MultiplyAdd(T.Load8(vr, 72), s, a1);
                a2 = Fma.MultiplyAdd(T.Load8(vr, 80), s, a2);
                a3 = Fma.MultiplyAdd(T.Load8(vr, 88), s, a3);
                a4 = Fma.MultiplyAdd(T.Load8(vr, 96), s, a4);
                a5 = Fma.MultiplyAdd(T.Load8(vr, 104), s, a5);
                a6 = Fma.MultiplyAdd(T.Load8(vr, 112), s, a6);
                a7 = Fma.MultiplyAdd(T.Load8(vr, 120), s, a7);
            }
            a0.Store(o + 64); a1.Store(o + 72); a2.Store(o + 80); a3.Store(o + 88);
            a4.Store(o + 96); a5.Store(o + 104); a6.Store(o + 112); a7.Store(o + 120);
            return;
        }
        new Span<float>(o, hd).Clear();
        for (int j = 0; j < len; j++)
        {
            byte* vr = v + (long)j * stride;
            var s = Vector256.Create(w[j] * T.Scale(vr));
            for (int d = 0; d < hd; d += 8)
            {
                Fma.MultiplyAdd(T.Load8(vr, d), s, Vector256.Load(o + d)).Store(o + d);
            }
        }
    }

    /// <summary>Stores rows of K and V (fp32, [n x kvDim]) into cache slots [slot0, slot0 + n).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Store(CpuKvLayer kv, float* k, float* v, int n, int slot0)
    {
        if (slot0 < 0 || slot0 + n > kv.Rows)
        {
            throw new InvalidOperationException($"KV cache overflow: slots [{slot0}, {slot0 + n}) exceed {kv.Rows} rows");
        }
        int hd = kv.HeadDim;
        Pack(k, kv.K + (long)slot0 * kv.KRowBytes, kv.KRowBytes, kv.Format.K);
        Pack(v, kv.V + (long)slot0 * kv.VRowBytes, kv.VRowBytes, kv.Format.V);

        void Pack(float* x, byte* rows, int rowBytes, KvFormat format)
        {
            int headBytes = format.HeadBytes(hd);
            int heads = n * (rowBytes / headBytes);
            if (format.Coding == KvCoding.F16)
            {
                Fp16.FromFloat(x, (ushort*)rows, heads * hd);
                return;
            }
            for (int i = 0; i < heads; i++)
            {
                KvRows.Pack(x + (long)i * hd, rows + (long)i * headBytes, hd, format);
            }
        }
    }
}
