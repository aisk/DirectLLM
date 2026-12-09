using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.Tests;

/// <summary>The one-token (decode) matmul paths that merge several steps into one parallel region give exactly what
/// the separate steps give. It flips <c>CpuAttention.GroupedDecode</c>, so it runs in the non-parallel
/// <see cref="ProcessStaticsCollection"/>.</summary>
[Collection(ProcessStaticsCollection.Name)]
public unsafe class CpuDecodeTests
{
    private sealed class Pinned : IDisposable
    {
        private readonly System.Runtime.InteropServices.GCHandle _h;

        public Pinned(byte[] data)
        {
            _h = System.Runtime.InteropServices.GCHandle.Alloc(data, System.Runtime.InteropServices.GCHandleType.Pinned);
        }

        public byte* Pointer => (byte*)_h.AddrOfPinnedObject();

        public void Dispose() => _h.Free();
    }

    private static int[] Bits(float[] v) => v.Select(BitConverter.SingleToInt32Bits).ToArray();

    [Theory]
    [InlineData(1, GgmlType.Q4_K, GgmlType.Q4_K, GgmlType.Q6_K)]
    [InlineData(3, GgmlType.Q4_K, GgmlType.Q4_K, GgmlType.Q4_K)]
    [InlineData(8, GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q8_0)]
    [InlineData(5, GgmlType.Q6_K, GgmlType.Q8_0, GgmlType.Q6_K)]
    public void GateUpSiluMatchesSeparateSteps(int threads, GgmlType gateType, GgmlType upType, GgmlType downType)
    {
        const int nEmbd = 512, nFf = 1536;
        var rng = new Random(threads);
        byte[] g = QuantRandom.Weights(gateType, nEmbd, nFf, rng), u = QuantRandom.Weights(upType, nEmbd, nFf, rng);
        float[] x = QuantRandom.Floats(nEmbd, rng);
        using var pool = new CpuThreadPool(threads);
        using var mm = new CpuMatMul(pool);
        using var gp = new Pinned(g);
        using var up = new Pinned(u);
        var gate = new WeightRef("gate", gateType, nEmbd, nFf, gp.Pointer);
        var upW = new WeightRef("up", upType, nEmbd, nFf, up.Pointer);
        float[] h1 = new float[nFf], u1 = new float[nFf], h2 = new float[nFf], u2 = new float[nFf];
        byte[] fused, separate;
        fixed (float* xp = x, h1p = h1, u1p = u1, h2p = h2, u2p = u2)
        {
            byte* act = mm.GateUpSilu(gate, upW, xp, h1p, u1p, downType, out long arb);
            Assert.True(act != null);
            fused = new ReadOnlySpan<byte>(act, (int)arb).ToArray();
            mm.Run(gate, xp, 1, h2p);
            mm.Run(upW, xp, 1, u2p);
            CpuOps.SiluMul(h2p, u2p, nFf);
            byte* act2 = mm.Quantize(downType, h2p, 1, nFf, out long arb2);
            Assert.Equal(arb, arb2);
            separate = new ReadOnlySpan<byte>(act2, (int)arb2).ToArray();
        }
        Assert.Equal(Bits(h2), Bits(h1));
        Assert.Equal(separate, fused);
    }

    /// <summary><see cref="CpuAttention.ScratchFloats"/> covers the grouped decode path on a full cache: a guard
    /// behind the scratch stays intact (Qwen3.5's gated attention sized it as threads x capacity, too small for a
    /// head-dim-128 hybrid model with grouped heads).</summary>
    [Theory]
    [InlineData(8, 32, 4)]
    [InlineData(3, 16, 2)]
    public void GroupedDecodeStaysInsideItsScratch(int threads, int nHead, int nKv)
    {
        const int hd = 128, capacity = 96;
        var rng = new Random(threads);
        using var pool = new CpuThreadPool(threads);
        using var kv = new CpuKvLayer(capacity, nKv * hd);
        float[] k = QuantRandom.Floats(capacity * nKv * hd, rng), v = QuantRandom.Floats(capacity * nKv * hd, rng);
        float[] q = QuantRandom.Floats(nHead * hd, rng);
        float[] output = new float[nHead * hd];
        long size = CpuAttention.ScratchFloats(threads, capacity, nHead, nKv);
        Assert.True(size > (long)threads * capacity);
        float[] scores = new float[size + 64];
        scores.AsSpan((int)size).Fill(12345f);
        fixed (float* kp = k, vp = v, sp = scores, qp = q, op = output)
        {
            CpuAttention.Store(kv, kp, vp, capacity, 0);
            CpuAttention.Run(pool, kv, qp, op, 1, capacity - 1, nHead, nKv, hd, sp);
        }
        Assert.All(scores.AsSpan((int)size).ToArray(), g => Assert.Equal(12345f, g));
    }

    /// <summary>One-token attention over a group of query heads per KV head matches the per-head path bit for bit
    /// (8B and 30B-A3B head layouts, contexts that are and are not a multiple of the tile).</summary>
    [Theory]
    [InlineData(8, 32, 8, 1)]
    [InlineData(8, 32, 4, 77)]
    [InlineData(3, 32, 4, 300)]
    [InlineData(1, 16, 2, 33)]
    public void GroupedDecodeAttentionMatchesPerHead(int threads, int nHead, int nKv, int pos0)
    {
        const int hd = 128, capacity = 512;
        var rng = new Random(pos0);
        using var pool = new CpuThreadPool(threads);
        using var kv = new CpuKvLayer(capacity, nKv * hd);
        float[] k = QuantRandom.Floats((pos0 + 1) * nKv * hd, rng), v = QuantRandom.Floats((pos0 + 1) * nKv * hd, rng);
        float[] q = QuantRandom.Floats(nHead * hd, rng, 3f);
        float[] grouped = new float[nHead * hd], perHead = new float[nHead * hd];
        float[] scores = new float[threads * CpuAttention.ScratchPerWorker(capacity, nHead, nKv)];
        try
        {
            fixed (float* kp = k, vp = v, sp = scores, gp = grouped, hp = perHead)
            {
                CpuAttention.Store(kv, kp, vp, pos0 + 1, 0);
                float[] q1 = (float[])q.Clone(), q2 = (float[])q.Clone();
                fixed (float* q1p = q1, q2p = q2)
                {
                    CpuAttention.GroupedDecode = true;
                    CpuAttention.Run(pool, kv, q1p, gp, 1, pos0, nHead, nKv, hd, sp);
                    CpuAttention.GroupedDecode = false;
                    CpuAttention.Run(pool, kv, q2p, hp, 1, pos0, nHead, nKv, hd, sp);
                }
            }
        }
        finally
        {
            CpuAttention.GroupedDecode = true;
        }
        Assert.Equal(Bits(perHead), Bits(grouped));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(8)]
    public void ComputeOneMatchesOneCallPerWeight(int threads)
    {
        const int nEmbd = 512;
        var rng = new Random(threads);
        (GgmlType Type, int Rows)[] shapes = [(GgmlType.Q4_K, 1024), (GgmlType.Q4_K, 256), (GgmlType.Q6_K, 256)];
        byte[][] data = shapes.Select(s => QuantRandom.Weights(s.Type, nEmbd, s.Rows, rng)).ToArray();
        float[] x = QuantRandom.Floats(nEmbd, rng);
        using var pool = new CpuThreadPool(threads);
        using var mm = new CpuMatMul(pool);
        var pins = data.Select(d => new Pinned(d)).ToArray();
        try
        {
            WeightRef[] ws = shapes.Select((s, i) => new WeightRef($"w{i}", s.Type, nEmbd, s.Rows, pins[i].Pointer)).ToArray();
            float[][] one = shapes.Select(s => new float[s.Rows]).ToArray();
            float[][] each = shapes.Select(s => new float[s.Rows]).ToArray();
            fixed (float* xp = x, o0 = one[0], o1 = one[1], o2 = one[2], e0 = each[0], e1 = each[1], e2 = each[2])
            {
                byte* act = mm.Quantize(GgmlType.Q4_K, xp, 1, nEmbd, out _);
                mm.ComputeOne([(ws[0], (IntPtr)o0), (ws[1], (IntPtr)o1), (ws[2], (IntPtr)o2)], act);
                mm.Run(ws[0], xp, 1, e0);
                mm.Run(ws[1], xp, 1, e1);
                mm.Run(ws[2], xp, 1, e2);
            }
            for (int i = 0; i < shapes.Length; i++)
            {
                Assert.Equal(Bits(each[i]), Bits(one[i]));
            }
        }
        finally
        {
            foreach (Pinned p in pins)
            {
                p.Dispose();
            }
        }
    }
}
