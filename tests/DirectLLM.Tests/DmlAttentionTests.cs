using DirectLLM.Gpu;
using DirectLLM.Quant;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Shape rules of the DirectML prefill attention (pure).</summary>
public class DmlAttentionShapeTests
{
    [Fact]
    public void KeyBucketsSkipTheSlowShortShapesAndStayInTheCache()
    {
        Assert.Equal(2048, DmlAttention.KeyBucket(1536, 8192));
        Assert.Equal(2048, DmlAttention.KeyBucket(2048, 8192));
        Assert.Equal(2560, DmlAttention.KeyBucket(2049, 8192));
        Assert.Equal(8192, DmlAttention.KeyBucket(8000, 8192));
        Assert.Equal(9216, DmlAttention.KeyBucket(8193, 32768));
        Assert.Equal(18432, DmlAttention.KeyBucket(16385, 32768));
        Assert.Equal(1800, DmlAttention.KeyBucket(1700, 1800)); // bounded by the KV capacity
        Assert.Equal(3000, DmlAttention.KeyBucket(2900, 3000));
    }

    [Fact]
    public void RowsArePowersOfTwoWithinTheFloorAndCap()
    {
        Assert.Equal(256, DmlAttention.Rows(256, 2048, 256, 256));
        Assert.Equal(256, DmlAttention.Rows(200, 2048, 256, 256));
        Assert.Equal(128, DmlAttention.Rows(64, 2048, 256, 256)); // 64-row passes lose below ~3K keys
        Assert.Equal(64, DmlAttention.Rows(64, 4096, 256, 256));
        Assert.Equal(0, DmlAttention.Rows(256, 2048, 64, 256)); // row cap 64 is too small for 2K keys
        Assert.Equal(256, DmlAttention.Rows(300, 4096, 256, 300));
        Assert.Equal(64, DmlAttention.Rows(100, 4096, 256, 100)); // buffer rows bound the padding
        Assert.Equal(0, DmlAttention.Rows(100, 2048, 256, 100));
    }

    [Fact]
    public void PassesCoverEveryQueryOnce()
    {
        // 300 queries in 256-row passes: the second pass overlaps the first instead of padding past the batch.
        var passes = DmlAttention.PassPlan(300, 2900, 256, 8192);
        Assert.Equal([(0, 3584), (44, 3584)], passes);
        Assert.Equal([(0, 2048)], DmlAttention.PassPlan(64, 1472, 128, 4096));
    }

    [Fact]
    public void LongPromptsCompileFewShapes()
    {
        // An 8K prompt in 256-token batches at 8K context: one shape per 512-key bucket from 2048, no more.
        var shapes = new HashSet<(int, int)>();
        for (int pos0 = 0; pos0 < 8192; pos0 += 256)
        {
            int n = Math.Min(256, 8192 - pos0);
            if (n < DmlAttention.MinQueries || pos0 + n < AdapterDefaults.Fallback.DmlAttentionMinKeys)
            {
                continue;
            }
            int rows = DmlAttention.Rows(n, DmlAttention.KeyBucket(pos0 + n, 8192), 256, 256);
            foreach ((int _, int keys) in DmlAttention.PassPlan(n, pos0, rows, 8192))
            {
                shapes.Add((rows, keys));
            }
        }
        Assert.Equal(13, shapes.Count);
    }

    [Fact]
    public void BindingSetsCoverTheQueryOffsetsOfABatch()
    {
        Assert.Equal(1, DmlAttention.QueryOffsetsPerShape(256, 256, 8192));   // one pass per batch
        Assert.Equal(2, DmlAttention.QueryOffsetsPerShape(512, 256, 8192));
        Assert.Equal(8, DmlAttention.QueryOffsetsPerShape(2048, 256, 8192));  // the first bucket spans 2048 keys
        Assert.Equal(8, DmlAttention.QueryOffsetsPerShape(2048, 256, 32768)); // 2048-key buckets, 8 passes a batch
        Assert.Equal(16, DmlAttention.QueryOffsetsPerShape(2048, 128, 16384)); // every pass of a batch
        Assert.Equal(2, DmlAttention.QueryOffsetsPerShape(100, 256, 8192));   // 64-row passes in a 100-row buffer
        // Every pass of every batch maps to a shape at one of at most that many query offsets.
        foreach ((int maxBatch, int rowCap, int capacity) in new[] { (2048, 256, 32768), (2048, 128, 16384), (512, 256, 8192), (1024, 64, 8192) })
        {
            int bound = DmlAttention.QueryOffsetsPerShape(maxBatch, rowCap, capacity);
            for (int pos0 = 0; pos0 + maxBatch <= capacity; pos0 += maxBatch / 4)
            {
                int rows = DmlAttention.Rows(maxBatch, DmlAttention.KeyBucket(pos0 + maxBatch, capacity), rowCap, maxBatch);
                if (rows == 0)
                {
                    continue;
                }
                var perShape = DmlAttention.PassPlan(maxBatch, pos0, rows, capacity).GroupBy(p => p.Keys);
                Assert.All(perShape, g => Assert.True(g.Count() <= bound, $"{maxBatch}/{rowCap}/{capacity} @ {pos0}: {g.Count()} > {bound}"));
            }
        }
    }
}

/// <summary>DirectML prefill attention against the own kernel on random data: key counts straddling the threshold
/// and the buckets, GQA ratios, padded and overlapping passes, the fallback on failure.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public sealed class DmlAttentionTests
{
    // No WARP lane: the long-context cases attend 16K to 40K keys, too slow on WARP; KernelSelectorParityWarpTests runs attn-prefill:dml there.
    private readonly ITestOutputHelper _output;
    private readonly GpuDevice? _gpu;
    private readonly string? _skip;

    /// <summary>The fixture's device has DirectML (optional) and <see cref="DmlGemm.DescriptorCapacity"/> descriptors
    /// (<see cref="Runtime.Selection.KernelCalibration.DeviceOptions"/>).</summary>
    public DmlAttentionTests(GpuFixture fixture, ITestOutputHelper output)
    {
        _output = output;
        if (fixture.Device is null)
        {
            _skip = $"no D3D12 GPU: {fixture.Error}";
            return;
        }
        _gpu = fixture.Device;
        _skip = DmlAttention.Unsupported(_gpu, 32, 8, 128);
    }

    /// <summary>Kernels on the DirectML attention path (kernel=attn-prefill:dml): DirectML where a
    /// <see cref="GpuKernels.DmlAttention"/> is set and applies, the own kernels otherwise.</summary>
    private static GpuKernels DmlKernels(GpuDevice gpu) =>
        new(gpu, KernelPaths.Defaults(gpu.Caps) with { PrefillAttention = PrefillAttentionPath.Dml });

    private GpuDevice Require()
    {
        Skip.If(_skip is not null, _skip);
        return _gpu!;
    }

    private sealed class Problem : IDisposable
    {
        public required GpuBuffer Q, K, V, Out, Partials;
        public required int Slots;

        public void Dispose()
        {
            Q.Dispose();
            K.Dispose();
            V.Dispose();
            Out.Dispose();
            Partials.Dispose();
        }
    }

    /// <summary>Random Q for <paramref name="rows"/> rows (n used, the rest is the spare a padded pass reads) and a
    /// random fp16 cache of <paramref name="capacity"/> slots (finite everywhere, like the zero-initialized cache).</summary>
    private static Problem Create(GpuDevice gpu, int rows, int capacity, int nHead, int nKv, int hd, int seed,
        float qScale = 2f)
    {
        var rng = new Random(seed);
        int qd = nHead * hd, kvd = nKv * hd;
        float[] q = QuantRandom.Floats(rows * qd, rng, qScale);
        var k = new Half[capacity * kvd];
        var v = new Half[capacity * kvd];
        for (int i = 0; i < k.Length; i++)
        {
            k[i] = (Half)(rng.NextDouble() * 2 - 1);
            v[i] = (Half)(rng.NextDouble() * 2 - 1);
        }
        var p = new Problem
        {
            Q = gpu.CreateBuffer((ulong)q.Length * 4, GpuBufferKind.Device, "q"),
            K = gpu.CreateBuffer((ulong)k.Length * 2, GpuBufferKind.Device, "k"),
            V = gpu.CreateBuffer((ulong)v.Length * 2, GpuBufferKind.Device, "v"),
            Out = gpu.CreateBuffer((ulong)rows * (ulong)qd * 4, GpuBufferKind.Device, "o"),
            Slots = Math.Max(65536, rows * nHead),
            Partials = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(Math.Max(65536, rows * nHead), hd),
                GpuBufferKind.Device, "partials"),
        };
        gpu.Upload(p.Q, q.AsSpan());
        gpu.Upload(p.K, k.AsSpan());
        gpu.Upload(p.V, v.AsSpan());
        return p;
    }

    private static float[] Run(GpuDevice gpu, GpuKernels kernels, Problem p, int n, int pos0, int nHead, int nKv, int hd)
    {
        kernels.Attention(p.Q, p.K, p.V, p.Out, p.Partials, p.Slots, n, pos0, nHead, nKv, hd);
        gpu.Flush();
        return gpu.Readback<float>(p.Out, n * nHead * hd);
    }

    [SkippableTheory]
    [InlineData(64, 1472, 32, 8, 256)]   // 1536 keys -> 2048 bucket, 128-row pass padded past the batch
    [InlineData(256, 1792, 32, 8, 256)]  // exactly 2048 keys
    [InlineData(200, 2100, 32, 4, 256)]  // 30B GQA ratio, 256-row pass padded by 56
    [InlineData(300, 2900, 16, 8, 300)]  // 0.6B heads, two overlapping 256-row passes
    [InlineData(100, 3500, 32, 8, 128)]  // 128 rows, bucket 3584 past the 3K row floor
    [InlineData(64, 4000, 32, 8, 64)]    // 64-row pass
    [InlineData(256, 7950, 32, 4, 256)]  // 8K: bucket bounded by the cache capacity
    public void MatchesOwnKernel(int n, int pos0, int nHead, int nKv, int rowsInBuffers)
    {
        GpuDevice gpu = Require();
        const int hd = 128;
        int capacity = Math.Min(pos0 + n + 600, 8256);
        using Problem p = Create(gpu, rowsInBuffers, capacity, nHead, nKv, hd, n * 31 + pos0);
        var kernels = DmlKernels(gpu);
        float[] own = Run(gpu, kernels, p, n, pos0, nHead, nKv, hd);
        Assert.False(kernels.LastAttentionUsedDml);

        using var dml = new DmlAttention(gpu, nHead, nKv, hd);
        kernels.DmlAttention = dml;
        float[] got = Run(gpu, kernels, p, n, pos0, nHead, nKv, hd);
        Assert.True(kernels.LastAttentionUsedDml, $"DirectML path not taken ({dml.DisabledReason})");
        Assert.True(dml.Enabled, dml.DisabledReason);
        double err = ErrorMetrics.MaxRel(got, own);
        double maxErr = 0, maxRef = 0;
        for (int i = 0; i < own.Length; i++)
        {
            maxErr = Math.Max(maxErr, Math.Abs(got[i] - own[i]));
            maxRef = Math.Max(maxRef, Math.Abs(own[i]));
        }
        _output.WriteLine($"n {n} @ {pos0}, heads {nHead}/{nKv}: {kernels.LastAttentionPasses} passes, " +
                          $"shapes {dml.CompiledShapes}, build {dml.BuildMilliseconds:F0} ms, rel err {err:E2}, max {maxErr / maxRef:E2}");
        // Q and the output are fp16 inside DirectML; the own kernel keeps them fp32.
        Assert.True(err < 2e-3, $"rel err {err}");
        Assert.True(maxErr / maxRef < 1e-2, $"max err {maxErr / maxRef}");
    }

    /// <summary>DirectML's MHA computes in fp16 (Q, the softmax and its sums, the output); with tens of thousands of
    /// keys a single attention weight drops below fp16's smallest normal (6.1e-5 at 16K keys of a flat softmax) and a
    /// fp16 sum stops absorbing small terms. Checked against the own kernel (fp32 throughout) at long key counts, with
    /// peaked scores (<paramref name="qScale"/> 2) and near-flat ones (0.05: every key weighs about the same, the worst
    /// case for the sums).</summary>
    [SkippableTheory]
    [InlineData(64, 16320, 32, 8, 2.0)]   // Qwen3-8B, 16K keys
    [InlineData(64, 16320, 32, 8, 0.05)]
    [InlineData(64, 32704, 32, 8, 2.0)]   // 32K keys
    [InlineData(64, 32704, 32, 8, 0.05)]
    [InlineData(64, 32704, 32, 4, 0.05)]  // Qwen3-30B-A3B
    [InlineData(64, 40896, 32, 8, 0.05)]  // Qwen3's trained length
    public void MatchesOwnKernelAtLongContext(int n, int pos0, int nHead, int nKv, float qScale)
    {
        GpuDevice gpu = Require();
        const int hd = 128;
        int capacity = pos0 + n;
        using Problem p = Create(gpu, n, capacity, nHead, nKv, hd, pos0 + nKv, qScale);
        var kernels = DmlKernels(gpu);
        float[] own = Run(gpu, kernels, p, n, pos0, nHead, nKv, hd);
        using var dml = new DmlAttention(gpu, nHead, nKv, hd);
        kernels.DmlAttention = dml;
        float[] got = Run(gpu, kernels, p, n, pos0, nHead, nKv, hd);
        Assert.True(kernels.LastAttentionUsedDml, $"DirectML path not taken ({dml.DisabledReason})");
        double err = ErrorMetrics.MaxRel(got, own);
        double maxErr = 0, maxRef = 0;
        for (int i = 0; i < own.Length; i++)
        {
            maxErr = Math.Max(maxErr, Math.Abs(got[i] - own[i]));
            maxRef = Math.Max(maxRef, Math.Abs(own[i]));
        }
        // The floor: the own output rounded to fp16 once, as DirectML's output is.
        double floor = ErrorMetrics.MaxRel(Array.ConvertAll(own, x => (float)(Half)x), own);
        _output.WriteLine($"n {n} @ {pos0}, heads {nHead}/{nKv}, q x {qScale}: rel err {err:E2} (fp16 output " +
                          $"rounding {floor:E2}), max {maxErr / maxRef:E2} (max |out| {maxRef:E2})");
        Assert.True(err < 3e-3, $"rel err {err}");
        Assert.True(maxErr / maxRef < 1e-2, $"max err {maxErr / maxRef}");
    }

    [SkippableTheory]
    [InlineData(256, 1000)] // 1256 keys: below the threshold
    [InlineData(32, 3000)]  // too few queries
    [InlineData(1, 5000)]   // decode
    public void ShortPassesStayOnTheOwnKernel(int n, int pos0)
    {
        GpuDevice gpu = Require();
        using Problem p = Create(gpu, 256, pos0 + n, 32, 8, 128, 7);
        var kernels = DmlKernels(gpu);
        using var dml = new DmlAttention(gpu, 32, 8, 128);
        kernels.DmlAttention = dml;
        Run(gpu, kernels, p, n, pos0, 32, 8, 128);
        Assert.False(kernels.LastAttentionUsedDml);
        Assert.Equal(0, dml.CompiledShapes);
    }

    [SkippableFact]
    public void FailureFallsBackToTheOwnKernelWithOneWarning()
    {
        GpuDevice gpu = Require();
        using Problem p = Create(gpu, 256, 2600, 32, 8, 128, 11);
        var kernels = DmlKernels(gpu);
        float[] own = Run(gpu, kernels, p, 256, 2300, 32, 8, 128);
        var log = new List<string>();
        using var dml = new DmlAttention(gpu, 32, 8, 128, new DmlAttentionOptions { Log = log.Add });
        dml.SimulateFailure = true;
        kernels.DmlAttention = dml;
        float[] got = Run(gpu, kernels, p, 256, 2300, 32, 8, 128);
        Assert.False(kernels.LastAttentionUsedDml);
        Assert.False(dml.Enabled);
        Assert.Equal(own, got);
        got = Run(gpu, kernels, p, 256, 2300, 32, 8, 128);
        Assert.Equal(own, got);
        Assert.Single(log);
        Assert.Contains("using the own attention kernel", log[0]);
    }

    [SkippableFact]
    public void ShapesOverTheReservationRunOnTheOwnKernel()
    {
        GpuDevice gpu = Require();
        using Problem p = Create(gpu, 256, 4096, 32, 8, 128, 13);
        var kernels = DmlKernels(gpu);
        float[] own = Run(gpu, kernels, p, 256, 3840, 32, 8, 128);
        ulong small = DmlAttention.MeasureBytes(gpu, 32, 8, 128, 256, 2048)!.Value + DmlAttention.MaskBytes(256, 2048);
        using var dml = new DmlAttention(gpu, 32, 8, 128, new DmlAttentionOptions { MaxBytes = small });
        kernels.DmlAttention = dml;
        Assert.Equal(own, Run(gpu, kernels, p, 256, 3840, 32, 8, 128));
        Assert.False(kernels.LastAttentionUsedDml);
        Assert.True(dml.Enabled);
        Run(gpu, kernels, p, 256, 1792, 32, 8, 128);
        Assert.True(kernels.LastAttentionUsedDml);
        Assert.True(dml.AllocatedBytes <= small + 64, $"{dml.AllocatedBytes} > {small}");
    }

    // Small heads keep the long-context cases cheap: 4 query / 2 KV heads of 64.
    private const int SmallHeads = 4, SmallKv = 2, SmallHd = 64;

    /// <summary>Runs <paramref name="batches"/> through <paramref name="dml"/> and checks each against the own
    /// kernel: the DirectML path taken, still enabled, fp16-close.</summary>
    private void MatchAll(GpuDevice gpu, DmlAttention dml, Problem p, params (int N, int Pos0)[] batches)
    {
        var own = new GpuKernels(gpu);
        GpuKernels kernels = DmlKernels(gpu);
        kernels.DmlAttention = dml;
        foreach ((int n, int pos0) in batches)
        {
            float[] expected = Run(gpu, own, p, n, pos0, SmallHeads, SmallKv, SmallHd);
            float[] got = Run(gpu, kernels, p, n, pos0, SmallHeads, SmallKv, SmallHd);
            Assert.True(dml.Enabled, dml.DisabledReason);
            Assert.True(kernels.LastAttentionUsedDml, $"n {n} @ {pos0}: DirectML path not taken");
            Assert.All(got, v => Assert.True(float.IsFinite(v)));
            double err = ErrorMetrics.MaxRel(got, expected);
            _output.WriteLine($"n {n} @ {pos0}: {kernels.LastAttentionPasses} passes, shapes {dml.CompiledShapes}, rel err {err:E2}");
            Assert.True(err < 2e-3, $"n {n} @ {pos0}: rel err {err}");
        }
    }

    /// <summary>A batch needing more shapes than the cache keeps: the shapes it prepared are pinned, so eviction
    /// releases only older ones and every pass records (regression: evicting a prepared shape threw in Record and
    /// disabled DirectML).</summary>
    [SkippableTheory]
    [InlineData(1)]
    [InlineData(2)]
    public void EvictionKeepsTheShapesOfTheBatch(int maxShapes)
    {
        GpuDevice gpu = Require();
        using Problem p = Create(gpu, 1024, 6144, SmallHeads, SmallKv, SmallHd, 17);
        using var dml = new DmlAttention(gpu, SmallHeads, SmallKv, SmallHd, new DmlAttentionOptions { MaxShapes = maxShapes });
        // 512 @ 1792: passes of 2048 and 2560 keys; 1024 @ 2700: four buckets; then back to the first.
        MatchAll(gpu, dml, p, (512, 1792), (1024, 2700), (256, 1792), (512, 1792), (256, 5000));
        Assert.True(dml.CompiledShapes <= Math.Max(maxShapes, 4), $"{dml.CompiledShapes} shapes cached");
    }

    /// <summary>One binding set per shape: a batch whose passes share a shape at different query offsets runs out of
    /// sets and flushes before rebinding.</summary>
    [SkippableFact]
    public void BindingSetExhaustionFlushes()
    {
        GpuDevice gpu = Require();
        using Problem p = Create(gpu, 1024, 6144, SmallHeads, SmallKv, SmallHd, 19);
        using var dml = new DmlAttention(gpu, SmallHeads, SmallKv, SmallHd, new DmlAttentionOptions { BindingSets = 1 });
        // 1024 @ 4096: two passes at 4608 keys and two at 5120, each pair at two query offsets.
        MatchAll(gpu, dml, p, (1024, 4096), (1024, 4096), (512, 2048));
    }

    /// <summary>Two sessions (their own KV caches) alternate on one instance with few binding sets.</summary>
    [SkippableFact]
    public void SessionsAlternate()
    {
        GpuDevice gpu = Require();
        using Problem a = Create(gpu, 512, 4096, SmallHeads, SmallKv, SmallHd, 23);
        using Problem b = Create(gpu, 512, 4096, SmallHeads, SmallKv, SmallHd, 29);
        using var dml = new DmlAttention(gpu, SmallHeads, SmallKv, SmallHd, new DmlAttentionOptions { BindingSets = 2, MaxShapes = 3 });
        for (int i = 0; i < 3; i++)
        {
            MatchAll(gpu, dml, a, (512, 1600 + 300 * i));
            MatchAll(gpu, dml, b, (256, 1800 + 500 * i));
        }
    }

    /// <summary>Contexts past 8K and 16K (1024- and 2048-key buckets), several passes per shape.</summary>
    [SkippableFact]
    public void LongContextsMatch()
    {
        GpuDevice gpu = Require();
        using Problem p = Create(gpu, 1024, 20480, SmallHeads, SmallKv, SmallHd, 31);
        using var dml = new DmlAttention(gpu, SmallHeads, SmallKv, SmallHd);
        MatchAll(gpu, dml, p, (256, 9000), (1024, 12000), (1024, 16500), (300, 20000));
    }

    /// <summary>Cache slots past the batch hold stale entries (an older, longer conversation): NaN, Inf or huge
    /// values there must not reach the output, though a padded pass reads them.</summary>
    [SkippableTheory]
    [InlineData(true, float.NaN)]
    [InlineData(false, float.NaN)]
    [InlineData(true, float.PositiveInfinity)]
    [InlineData(false, float.NegativeInfinity)]
    [InlineData(true, 30000f)]
    [InlineData(false, 60000f)]
    public void StaleCacheSlotsPastTheBatchDoNotLeak(bool key, float value)
    {
        GpuDevice gpu = Require();
        int kvd = SmallKv * SmallHd;
        (int N, int Pos0)[] batches = [(256, 2100), (1024, 2400), (512, 9100), (256, 16900)];
        foreach ((int n, int pos0) in batches)
        {
            int end = pos0 + n, capacity = end + 2560;
            using Problem p = Create(gpu, 1024, capacity, SmallHeads, SmallKv, SmallHd, 37 + n);
            var stale = new Half[(capacity - end) * kvd];
            Array.Fill(stale, (Half)value);
            gpu.Upload(key ? p.K : p.V, stale.AsSpan(), (ulong)end * (ulong)kvd * 2);
            using var dml = new DmlAttention(gpu, SmallHeads, SmallKv, SmallHd);
            MatchAll(gpu, dml, p, (n, pos0));
        }
    }

    /// <summary>A planned reservation is allocated when the instance is created (model build), so VRAM budget
    /// checks see it, and no shape grows it.</summary>
    [SkippableFact]
    public void PlannedReservationIsAllocatedUpFront()
    {
        GpuDevice gpu = Require();
        const int capacity = 4096;
        ulong planned = DmlAttention.MeasureBytes(gpu, SmallHeads, SmallKv, SmallHd, 256, capacity)!.Value +
                        DmlAttention.MaskBytes(256, capacity);
        using Problem p = Create(gpu, 1024, capacity, SmallHeads, SmallKv, SmallHd, 41);
        using var dml = new DmlAttention(gpu, SmallHeads, SmallKv, SmallHd,
            new DmlAttentionOptions { MaxBytes = planned, KeyCapacity = capacity });
        ulong allocated = dml.AllocatedBytes;
        Assert.InRange(allocated, planned, planned + 32);
        MatchAll(gpu, dml, p, (256, 1792), (1024, 2048), (256, 3840));
        Assert.Equal(allocated, dml.AllocatedBytes);
    }

    /// <summary>A planned reservation that cannot be allocated at build leaves the own kernel, with one
    /// warning.</summary>
    [SkippableFact]
    public void UnallocatableReservationFallsBack()
    {
        GpuDevice gpu = Require();
        using Problem p = Create(gpu, 256, 4096, SmallHeads, SmallKv, SmallHd, 43);
        var log = new List<string>();
        using var dml = new DmlAttention(gpu, SmallHeads, SmallKv, SmallHd,
            new DmlAttentionOptions { MaxBytes = 5UL << 30, KeyCapacity = 4096, Log = log.Add });
        Assert.False(dml.Enabled);
        Assert.Single(log);
        GpuKernels kernels = DmlKernels(gpu);
        kernels.DmlAttention = dml;
        Run(gpu, kernels, p, 256, 3000, SmallHeads, SmallKv, SmallHd);
        Assert.False(kernels.LastAttentionUsedDml);
        Assert.Equal(0UL, dml.AllocatedBytes);
    }

    /// <summary>The planner's fallback formula never under-reserves what DirectML reports.</summary>
    [SkippableTheory]
    [InlineData(16, 8)]
    [InlineData(32, 8)]
    [InlineData(32, 4)]
    public void EstimateCoversTheReportedTemporary(int nHead, int nKv)
    {
        GpuDevice gpu = Require();
        foreach (int rows in new[] { 64, 128, 256 })
        {
            foreach (int keys in new[] { 2048, 4096, 8192, 16384 })
            {
                ulong measured = DmlAttention.MeasureBytes(gpu, nHead, nKv, 128, rows, keys)!.Value;
                ulong estimate = DmlAttention.EstimateTemporaryBytes(nHead, nKv, 128, rows, keys);
                _output.WriteLine($"{nHead}/{nKv} {rows} x {keys}: measured {measured} estimate {estimate} ratio {(double)estimate / measured:F2}");
                Assert.True(measured <= estimate, $"{rows} x {keys}: {measured} > {estimate}");
                Assert.True(estimate < measured * 1.15, $"{rows} x {keys}: estimate {estimate} far above {measured}");
            }
        }
    }
}
