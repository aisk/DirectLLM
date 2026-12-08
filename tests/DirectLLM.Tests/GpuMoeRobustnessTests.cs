using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The expert cache's failure paths and corner cases on the GPU: discarded work resets the LRU and the GPU
/// slot map, InvalidateSlot, background uploads, a cache split over several pages, the top-k kernel's ties, NaN and
/// k == n_exp, the non-finite router diagnostic, Resident vs Cache equality, and gate/up of different quant types.</summary>
[Collection("gpu")]
public class GpuMoeRobustnessTests(GpuFixture fixture, ITestOutputHelper output)
{
    private static HiddenState RandomHidden(int n, int nEmbd, int seed, float nanAt = -1)
    {
        var h = new HiddenState(n, nEmbd);
        h.Resize(n);
        var rng = new Random(seed);
        Span<float> s = h.Span;
        for (int i = 0; i < s.Length; i++)
        {
            s[i] = (float)(rng.NextDouble() * 2 - 1);
        }
        if (nanAt >= 0)
        {
            s[(int)nanAt] = float.NaN;
        }
        return h;
    }

    private sealed class Setup : IDisposable
    {
        public required GgufFile File;
        public required ModelConfig Config;
        public required CpuBackend Cpu;
        public required GpuBackend Gpu;
        public required GpuMoeShared Shared;

        public void Dispose()
        {
            Shared.Dispose();
            Gpu.Dispose();
            Cpu.Dispose();
            File.Dispose();
        }
    }

    private Setup Create(GpuMoeOptions options, int gpuLayers = 4, int maxBatch = 32)
    {
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        GgufFile f = GgufFile.Open(TestModels.Qwen3_30B_A3B);
        ModelConfig c = ModelConfig.FromGguf(f);
        var cpu = new CpuBackend(c, 8);
        var gpu = new GpuBackend(device, c, maxBatch, ownsDevice: false);
        return new Setup { File = f, Config = c, Cpu = cpu, Gpu = gpu, Shared = new GpuMoeShared(gpu, cpu, f, options, gpuLayers) };
    }

    /// <summary>Relative error of the GPU block's update of the hidden state against the CPU block's.</summary>
    private static double Compare(IBlockExecutor cpuMoe, IBlockExecutor gpuMoe, int n, int nEmbd, int seed)
    {
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        HiddenState hc = RandomHidden(n, nEmbd, seed);
        HiddenState hg = RandomHidden(n, nEmbd, seed);
        float[] x0 = hc.Span.ToArray();
        cpuMoe.Run(hc, ctx);
        gpuMoe.Run(hg, ctx);
        float[] dc = hc.Span.ToArray(), dg = hg.Span.ToArray();
        for (int i = 0; i < x0.Length; i++)
        {
            dc[i] -= x0[i];
            dg[i] -= x0[i];
        }
        return QuantRandom.RmsRelError(dg, dc);
    }

    private static uint[] ReadMap(Setup s)
    {
        s.Shared.EnsureMapValid();
        s.Gpu.Device.Flush();
        return s.Gpu.Device.Readback<uint>(s.Shared.SlotMap!, s.Config.LayerCount * s.Config.ExpertCount);
    }

    [SkippableFact]
    public void DiscardedWorkResetsCacheAndSlotMap()
    {
        using Setup s = Create(new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 });
        int nExp = s.Config.ExpertCount;
        using var gpuMoe = new GpuMoeBlock(s.Gpu, s.Shared, s.File, 1);
        using var cpuMoe = new CpuMoeBlock(s.Cpu, s.File, 1);
        // Warm the cache: decode steps (background uploads) and a prefill batch (synchronous uploads).
        Compare(cpuMoe, gpuMoe, 20, s.Config.EmbeddingLength, 1);
        Compare(cpuMoe, gpuMoe, 1, s.Config.EmbeddingLength, 2);
        ExpertSlotLru lru = s.Shared.Cache!.LruFor(1, out int slotBase, out int keyBase);
        Assert.True(lru.Used > 0);
        Assert.Contains(ReadMap(s).Skip(nExp).Take(nExp), v => v != ExpertPages.Skip);

        // A recorded upload that never runs: the device drops the list (as after a failed Submit).
        int expert = Enumerable.Range(0, nExp).First(e => lru.Find(keyBase + e) < 0);
        int slot = s.Shared.AllocateSlot(1, expert);
        Assert.True(slot >= 0);
        s.Shared.Uploader!.Upload(s.Shared.Cache.SlotRange(slot), gpuMoe.Experts.Get(expert));
        // (The uploader may have submitted already: the next slot's map update stays recorded.)
        int expert2 = Enumerable.Range(expert + 1, nExp - expert - 1).First(e => lru.Find(keyBase + e) < 0);
        Assert.True(s.Shared.AllocateSlot(1, expert2) >= 0);
        Assert.True(s.Gpu.Device.HasPendingWork);
        int resets = s.Shared.Resets;
        s.Gpu.Device.DiscardPendingWork();

        Assert.Equal(resets + 1, s.Shared.Resets);
        Assert.Equal(0, lru.Used);
        Assert.All(ReadMap(s), v => Assert.Equal(ExpertPages.Skip, v));
        // The cache works again from scratch, with correct results.
        for (int i = 0; i < 3; i++)
        {
            double err = Compare(cpuMoe, gpuMoe, 1, s.Config.EmbeddingLength, 3);
            Assert.True(err < 3e-2, $"after reset: rel err {err}");
        }
        Assert.True(Compare(cpuMoe, gpuMoe, 20, s.Config.EmbeddingLength, 4) < 3e-2);
        _ = slotBase;
    }

    [SkippableFact]
    public void AbortForwardAfterFailedSubmitResetsTheCache()
    {
        using Setup s = Create(new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 });
        using var gpuMoe = new GpuMoeBlock(s.Gpu, s.Shared, s.File, 1);
        using var cpuMoe = new CpuMoeBlock(s.Cpu, s.File, 1);
        Compare(cpuMoe, gpuMoe, 20, s.Config.EmbeddingLength, 1);
        // The Engine path: a forward fails with work recorded, AbortForward cannot submit it and discards it.
        using var other = new GpuMoeBlock(s.Gpu, s.Shared, s.File, 2);
        s.Gpu.Device.Flush();
        int slot = s.Shared.AllocateSlot(2, 0);
        s.Shared.Uploader!.Upload(s.Shared.Cache!.SlotRange(slot), other.Experts.Get(0));
        s.Shared.AllocateSlot(2, 1); // a recorded map update
        Assert.True(s.Gpu.Device.HasPendingWork);
        int resets = s.Shared.Resets;
        s.Gpu.Device.DiscardPendingWork();
        s.Gpu.AbortForward();
        Assert.Equal(resets + 1, s.Shared.Resets);
        Assert.True(Compare(cpuMoe, gpuMoe, 1, s.Config.EmbeddingLength, 5) < 3e-2);
    }

    [SkippableFact]
    public void InvalidateSlotUpdatesLruAndSlotMap()
    {
        using Setup s = Create(new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 });
        int nExp = s.Config.ExpertCount;
        int slot = s.Shared.AllocateSlot(2, 7);
        Assert.Equal((uint)slot, ReadMap(s)[2 * nExp + 7]);
        ExpertSlotLru lru = s.Shared.Cache!.LruFor(2, out _, out int keyBase);
        Assert.True(lru.Find(keyBase + 7) >= 0);
        s.Shared.InvalidateSlot(2, 7);
        Assert.True(lru.Find(keyBase + 7) < 0);
        Assert.Equal(ExpertPages.Skip, ReadMap(s)[2 * nExp + 7]);
        s.Shared.InvalidateSlot(2, 7); // not cached: a no-op
        Assert.Equal(ExpertPages.Skip, ReadMap(s)[2 * nExp + 7]);
    }

    [SkippableFact]
    public unsafe void BackgroundUploadsLandInTheirSlots()
    {
        using Setup s = Create(new GpuMoeOptions { Mode = ExpertMode.Cache, CacheSlots = 64 });
        int nExp = s.Config.ExpertCount;
        var experts = new MmapExpertWeights(s.File, 3, s.Config.EmbeddingLength, s.Config.ExpertFeedForwardLength, nExp);
        ExpertUploader up = s.Shared.Uploader!;
        Assert.True(up.TryBeginAsync(3, 10, experts.Get(10)));
        Assert.True(up.TryBeginAsync(3, 11, experts.Get(11)));
        Assert.True(up.AsyncPending(3, 10) && up.AsyncPending(3, 11));
        Assert.False(up.TryBeginAsync(3, 12, experts.Get(12)), "only AsyncSlots copies may be in flight");
        s.Shared.CommitUploads(wait: true);
        Assert.False(up.AsyncPending(3, 10));
        ExpertSlotLru lru = s.Shared.Cache!.LruFor(3, out int slotBase, out int keyBase);
        uint[] map = ReadMap(s);
        foreach (int e in new[] { 10, 11 })
        {
            int slot = slotBase + lru.Find(keyBase + e);
            Assert.True(slot >= slotBase);
            Assert.Equal((uint)slot, map[3 * nExp + e]);
            // The slot holds the expert's bytes: [gate | up | down] as in the file.
            ExpertWeights w = experts.Get(e);
            GpuBufferRange range = s.Shared.Cache.SlotRange(slot);
            using GpuBuffer copy = s.Gpu.Device.CreateBuffer((ulong)w.Bytes, GpuBufferKind.Device, "copy");
            s.Gpu.Device.Copy(copy.Slice(0, (ulong)w.Bytes), range.Slice(0, (ulong)w.Bytes));
            s.Gpu.Device.Flush();
            byte[] got = s.Gpu.Device.Readback<byte>(copy, (int)w.Bytes);
            Assert.True(new ReadOnlySpan<byte>(w.Gate.Data, (int)w.Gate.ByteSize).SequenceEqual(got.AsSpan(0, (int)w.Gate.ByteSize)));
            Assert.True(new ReadOnlySpan<byte>(w.Down.Data, (int)w.Down.ByteSize)
                .SequenceEqual(got.AsSpan((int)(w.Gate.ByteSize + w.Up.ByteSize))));
        }
        // A cached expert is not uploaded twice.
        Assert.True(up.TryBeginAsync(3, 10, experts.Get(10)));
        int used = lru.Used;
        s.Shared.CommitUploads(wait: true);
        Assert.Equal(used, lru.Used);
    }

    /// <summary>Slots spread over several page buffers (small MaxPageBytes): the kernels pick the page per slot.</summary>
    [SkippableTheory]
    [InlineData(ExpertMissPolicy.Upload)]
    [InlineData(ExpertMissPolicy.Cpu)]
    public void MultiPageCacheMatchesCpu(ExpertMissPolicy policy)
    {
        GpuDevice device = fixture.Require();
        TestModels.Require(TestModels.Qwen3_30B_A3B);
        using GgufFile probe = GgufFile.Open(TestModels.Qwen3_30B_A3B);
        ModelConfig c = ModelConfig.FromGguf(probe);
        ulong slotBytes = Enumerable.Range(0, 4).Max(l => ExpertSlotLayout.Of(probe, l, c).SlotBytes);
        using Setup s = Create(new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = 36,
            MaxPageBytes = 10 * slotBytes, // 4 pages: 10 + 10 + 10 + 6 slots
            DecodeMissPolicy = policy,
            PrefillMissPolicy = policy,
            PerLayerCache = false,
        });
        Assert.Equal(10, s.Shared.Cache!.SlotsPerPage);
        foreach (int layer in new[] { 1, 3 })
        {
            using var gpuMoe = new GpuMoeBlock(s.Gpu, s.Shared, s.File, layer);
            using var cpuMoe = new CpuMoeBlock(s.Cpu, s.File, layer);
            foreach ((int n, int seed) in new[] { (20, 1), (1, 2), (1, 2), (1, 3), (24, 4), (1, 5) })
            {
                double err = Compare(cpuMoe, gpuMoe, n, c.EmbeddingLength, 10 * layer + seed);
                output.WriteLine($"{policy} layer {layer} n {n}: {err:E2}");
                Assert.True(err < 3e-2, $"layer {layer}, n {n}: rel err {err}");
            }
        }
        Assert.True(s.Shared.Stats.Hits > 0);
    }

    /// <summary>Resident experts and a warm slot cache run the same kernels on the same bytes: their outputs agree
    /// to rounding (a dropped or swapped low-weight expert would not hide under a loose tolerance).</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(20)]
    public void ResidentAndCacheAgree(int n)
    {
        float[] r;
        using (Setup resident = Create(new GpuMoeOptions { Mode = ExpertMode.Resident }, gpuLayers: 2))
        using (var rBlock = new GpuMoeBlock(resident.Gpu, resident.Shared, resident.File, 1))
        {
            r = RunGpu(rBlock, n, 7);
        }
        using Setup cache = Create(new GpuMoeOptions
        {
            Mode = ExpertMode.Cache,
            CacheSlots = 256,
            DecodeMissPolicy = ExpertMissPolicy.Upload,
        }, gpuLayers: 2);
        using var cBlock = new GpuMoeBlock(cache.Gpu, cache.Shared, cache.File, 1);
        RunGpu(cBlock, n, 7); // misses: uploads
        float[] g = RunGpu(cBlock, n, 7); // all hits
        Assert.True(cache.Shared.Stats.Hits > 0);
        double maxRef = r.Max(Math.Abs), maxDiff = 0;
        for (int i = 0; i < r.Length; i++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(r[i] - g[i]));
        }
        output.WriteLine($"n {n}: max |resident - cache| {maxDiff:E2} (max |x| {maxRef:F3})");
        Assert.True(maxDiff <= 1e-6 * Math.Max(1, maxRef), $"max diff {maxDiff}");
    }

    private static float[] RunGpu(GpuMoeBlock block, int n, int seed)
    {
        using var kv = new KvCache([], 0);
        HiddenState h = RandomHidden(n, 2048, seed);
        block.Run(h, new BlockContext(0, kv, default));
        return h.Span.ToArray();
    }

    /// <summary>NaN activations reach the router: every path fails the forward with a clear error instead of
    /// routing to arbitrary experts, and the status is cleared for the next forward.</summary>
    [SkippableTheory]
    [InlineData(ExpertMode.Cache, 1)]
    [InlineData(ExpertMode.Cache, 20)]
    [InlineData(ExpertMode.Resident, 1)]
    [InlineData(ExpertMode.Cpu, 1)]
    public void NonFiniteRouterLogitsFailTheForward(ExpertMode mode, int n)
    {
        using Setup s = Create(new GpuMoeOptions { Mode = mode, CacheSlots = 64 }, gpuLayers: 2);
        using var block = new GpuMoeBlock(s.Gpu, s.Shared, s.File, 1);
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        HiddenState bad = RandomHidden(n, s.Config.EmbeddingLength, 1, nanAt: 5);
        var e = Assert.Throws<NonFiniteRouterLogitsException>(() =>
        {
            block.Run(bad, ctx);
            s.Gpu.CompleteChunk(); // resident decode reports at the end of the chunk
        });
        Assert.Equal(1, e.Layer);
        output.WriteLine(e.Message);
        s.Gpu.AbortForward();
        // Finite input afterwards works.
        HiddenState good = RandomHidden(n, s.Config.EmbeddingLength, 2);
        block.Run(good, ctx);
        s.Gpu.CompleteChunk();
        Assert.All(good.Span.ToArray(), v => Assert.True(float.IsFinite(v)));
    }

    private (int[] Ids, float[] W, uint Status) TopK(float[] logits, int n, int nExp, int k)
    {
        GpuDevice gpu = fixture.Require();
        using GpuBuffer l = gpu.CreateBuffer((ulong)logits.Length * 4, GpuBufferKind.Device, "logits");
        using GpuBuffer ids = gpu.CreateBuffer((ulong)(n * k * 4), GpuBufferKind.Device, "ids");
        using GpuBuffer w = gpu.CreateBuffer((ulong)(n * k * 4), GpuBufferKind.Device, "w");
        using GpuBuffer status = gpu.CreateBuffer(16, GpuBufferKind.Device, "status");
        gpu.Upload(l, logits.AsSpan());
        gpu.Upload(status, new uint[4].AsSpan());
        new GpuKernels(gpu).MoeTopK(l, ids, w, n, nExp, k, status, 2);
        gpu.Flush();
        return (gpu.Readback<int>(ids, n * k), gpu.Readback<float>(w, n * k), gpu.Readback<uint>(status, 4)[2]);
    }

    [SkippableFact]
    public unsafe void TopKTiesNaNAndAllExperts()
    {
        // Ties: all equal -> the k lowest ids, equal weights.
        const int nExp = 128, k = 8;
        (int[] ids, float[] w, uint status) = TopK(new float[nExp], 1, nExp, k);
        Assert.Equal(Enumerable.Range(0, k), ids);
        Assert.All(w, x => Assert.True(Math.Abs(x - 1f / k) < 1e-6, $"weight {x}"));
        Assert.Equal(0u, status);
        // Partial ties: same as the CPU routing (lowest id first among equals).
        var tied = new float[nExp];
        foreach (int e in new[] { 3, 40, 41, 90, 100, 120, 7, 8, 9, 10 })
        {
            tied[e] = e is 3 or 40 or 41 ? 2 : 1;
        }
        (ids, _, _) = TopK(tied, 1, nExp, k);
        var cIds = new int[k];
        var cW = new float[k];
        fixed (float* p = (float[])tied.Clone())
        {
            MoeRouting.Route(p, 1, nExp, k, cIds, cW);
        }
        Assert.Equal(cIds, ids);

        // k == n_exp: every expert, by descending logit.
        float[] all = [0.5f, -1, 3, 2, 0, 1, -2, 0.25f];
        (ids, w, _) = TopK(all, 1, 8, 8);
        Assert.Equal(new[] { 2, 3, 5, 0, 7, 4, 1, 6 }, ids);
        Assert.Equal(1.0, w.Sum(), 5);

        // NaN / Inf in one token: the status word is set; the ids stay distinct and in range.
        var logits = new float[3 * nExp];
        var rng = new Random(1);
        for (int i = 0; i < logits.Length; i++)
        {
            logits[i] = (float)rng.NextDouble();
        }
        logits[nExp + 17] = float.NaN;
        logits[2 * nExp + 3] = float.PositiveInfinity;
        (ids, _, status) = TopK(logits, 3, nExp, k);
        Assert.Equal(1u, status);
        for (int t = 0; t < 3; t++)
        {
            int[] row = ids[(t * k)..((t + 1) * k)];
            Assert.Equal(k, row.Distinct().Count());
            Assert.All(row, id => Assert.InRange(id, 0, nExp - 1));
        }
        (_, _, status) = TopK(logits[..nExp], 1, nExp, k);
        Assert.Equal(0u, status);
    }

    /// <summary>Gate and up of different quant types (Q8_0 gate, Q4_K up, Q4_K down) in one slot: two gate/up
    /// kernels and the split swiglu against a double-precision reference.</summary>
    [SkippableFact]
    public unsafe void MixedGateUpTypesOnGpu()
    {
        GpuDevice gpu = fixture.Require();
        const int nEmbd = 256, nff = 256, nTok = 2, k = 2, pairs = nTok * k;
        var rng = new Random(5);
        MixedExpert[] experts = [MixedExpert.Create(nEmbd, nff, rng), MixedExpert.Create(nEmbd, nff, rng)];
        var layout = new ExpertSlotLayout(GgmlType.Q8_0, GgmlType.Q4_K, GgmlType.Q4_K,
            (ulong)experts[0].Gate.Length, (ulong)experts[0].Up.Length, (ulong)experts[0].Down.Length);
        Assert.False(layout.FusedGateUp);
        ulong stride = layout.SlotBytes;
        var slots = new byte[stride * 2];
        for (int e = 0; e < 2; e++)
        {
            experts[e].Gate.CopyTo(slots, (long)stride * e);
            experts[e].Up.CopyTo(slots, (long)stride * e + (long)layout.UpOffset);
            experts[e].Down.CopyTo(slots, (long)stride * e + (long)layout.DownOffset);
        }
        float[] x = Enumerable.Range(0, nTok * nEmbd).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
        uint[] table = [0, 1, 1, 0]; // token 0: experts 0, 1; token 1: experts 1, 0
        using GpuBuffer page = gpu.CreateBuffer((ulong)slots.Length, GpuBufferKind.Device, "slots");
        using GpuBuffer xb = gpu.CreateBuffer((ulong)x.Length * 4, GpuBufferKind.Device, "x");
        using GpuBuffer tb = gpu.CreateBuffer(pairs * 4, GpuBufferKind.Device, "table");
        using GpuBuffer gu = gpu.CreateBuffer((ulong)pairs * nff * 8, GpuBufferKind.Device, "gu");
        using GpuBuffer act = gpu.CreateBuffer((ulong)pairs * nff * 4, GpuBufferKind.Device, "act");
        using GpuBuffer down = gpu.CreateBuffer((ulong)pairs * nEmbd * 4, GpuBufferKind.Device, "down");
        gpu.Upload(page, slots);
        gpu.Upload(xb, x.AsSpan());
        gpu.Upload(tb, table.AsSpan());
        var kr = new GpuKernels(gpu);
        ExpertPages pages = ExpertPages.Single(page, stride);
        ulong half = (ulong)pairs * nff * 4;
        kr.MatVecExpert(layout.GateType, pages, 0, nEmbd, nff, xb, k, tb, pairs, gu.Slice(0, half));
        kr.MatVecExpert(layout.UpType, pages, layout.UpOffset, nEmbd, nff, xb, k, tb, pairs, gu.Slice(half, half));
        kr.MoeSwiglu(gu, act, pairs, nff, split: true);
        kr.MatVecExpert(layout.DownType, pages, layout.DownOffset, nff, nEmbd, act, 1, tb, pairs, down);
        gpu.Flush();
        float[] got = gpu.Readback<float>(down, pairs * nEmbd);
        for (int p = 0; p < pairs; p++)
        {
            double[] want = experts[table[p]].Reference(x.AsSpan((p / k) * nEmbd, nEmbd));
            float[] row = got[(p * nEmbd)..((p + 1) * nEmbd)];
            double err = QuantRandom.RmsRelError(row, want.Select(v => (float)v).ToArray());
            Assert.True(err < 1e-4, $"pair {p}: rel err {err}");
        }
    }
}

/// <summary>An expert with gate Q8_0, up Q4_K, down Q4_K (random valid blocks) and a double-precision reference.</summary>
internal sealed unsafe class MixedExpert
{
    public required byte[] Gate, Up, Down;
    public required int NEmbd, Nff;

    public static MixedExpert Create(int nEmbd, int nff, Random rng) => new()
    {
        Gate = QuantRandom.Weights(GgmlType.Q8_0, nEmbd, nff, rng),
        Up = QuantRandom.Weights(GgmlType.Q4_K, nEmbd, nff, rng),
        Down = QuantRandom.Weights(GgmlType.Q4_K, nff, nEmbd, rng),
        NEmbd = nEmbd,
        Nff = nff,
    };

    private static double[] Dequantize(GgmlType type, byte[] w, int cols, int rows)
    {
        var f = new float[cols * rows];
        long rowBytes = GgmlTypeInfo.RowSize(type, cols);
        fixed (byte* src = w)
        fixed (float* dst = f)
        {
            for (int r = 0; r < rows; r++)
            {
                Dequant.Row(type, src + r * rowBytes, dst + (long)r * cols, cols);
            }
        }
        return f.Select(v => (double)v).ToArray();
    }

    /// <summary>W_down · (silu(W_gate · x) * (W_up · x)).</summary>
    public double[] Reference(ReadOnlySpan<float> x)
    {
        double[] g = Dequantize(GgmlType.Q8_0, Gate, NEmbd, Nff);
        double[] u = Dequantize(GgmlType.Q4_K, Up, NEmbd, Nff);
        double[] d = Dequantize(GgmlType.Q4_K, Down, Nff, NEmbd);
        var a = new double[Nff];
        for (int r = 0; r < Nff; r++)
        {
            double gs = 0, us = 0;
            for (int i = 0; i < NEmbd; i++)
            {
                gs += g[r * NEmbd + i] * x[i];
                us += u[r * NEmbd + i] * x[i];
            }
            a[r] = gs / (1 + Math.Exp(-gs)) * us;
        }
        var y = new double[NEmbd];
        for (int r = 0; r < NEmbd; r++)
        {
            double s = 0;
            for (int i = 0; i < Nff; i++)
            {
                s += d[r * Nff + i] * a[i];
            }
            y[r] = s;
        }
        return y;
    }

    /// <summary>The expert's matrices as an <see cref="IExpertWeightProvider"/> over pinned copies.</summary>
    public static IExpertWeightProvider Provider(MixedExpert[] experts) => new PinnedProvider(experts);

    private sealed class PinnedProvider : IExpertWeightProvider
    {
        private readonly MixedExpert[] _experts;
        private readonly List<GCHandle> _handles = new();

        public PinnedProvider(MixedExpert[] experts)
        {
            _experts = experts;
            foreach (MixedExpert e in experts)
            {
                _handles.Add(GCHandle.Alloc(e.Gate, GCHandleType.Pinned));
                _handles.Add(GCHandle.Alloc(e.Up, GCHandleType.Pinned));
                _handles.Add(GCHandle.Alloc(e.Down, GCHandleType.Pinned));
            }
        }

        public int Layer => 0;
        public int ExpertCount => _experts.Length;

        public ExpertWeights Get(int expert)
        {
            MixedExpert e = _experts[expert];
            return new ExpertWeights(
                new WeightRef("gate", GgmlType.Q8_0, e.NEmbd, e.Nff, (byte*)_handles[3 * expert].AddrOfPinnedObject()),
                new WeightRef("up", GgmlType.Q4_K, e.NEmbd, e.Nff, (byte*)_handles[3 * expert + 1].AddrOfPinnedObject()),
                new WeightRef("down", GgmlType.Q4_K, e.Nff, e.NEmbd, (byte*)_handles[3 * expert + 2].AddrOfPinnedObject()));
        }
    }
}
