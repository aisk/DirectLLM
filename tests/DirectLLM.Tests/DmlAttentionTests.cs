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
            if (n < DmlAttention.MinQueries || pos0 + n < DmlAttention.DefaultMinKeys)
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
    public void EnvironmentOverrideParses()
    {
        Assert.Equal(("on", 2048), EnvKnobs.ParseDmlAttention("2048"));
        Assert.Equal(("off", 0), EnvKnobs.ParseDmlAttention("0"));
        Assert.Equal(("off", 0), EnvKnobs.ParseDmlAttention("OFF"));
        Assert.Equal(("auto", 0), EnvKnobs.ParseDmlAttention("auto"));
        Assert.Equal(((string?)null, 0), EnvKnobs.ParseDmlAttention(null));
        Assert.Equal(((string?)null, 0), EnvKnobs.ParseDmlAttention("maybe"));
    }
}

/// <summary>DirectML prefill attention against the own kernel on random data: key counts straddling the threshold
/// and the buckets, GQA ratios, padded and overlapping passes, the fallback on failure.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public sealed class DmlAttentionTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly GpuDevice? _gpu;
    private readonly string? _skip;

    public DmlAttentionTests(GpuFixture fixture, ITestOutputHelper output)
    {
        _output = output;
        if (fixture.Device is null)
        {
            _skip = $"no D3D12 GPU: {fixture.Error}";
            return;
        }
        _gpu = new GpuDevice(new GpuDeviceOptions { EnableDirectML = true, DirectMLOptional = true, DmlDescriptorCapacity = 1 << 16 });
        _skip = DmlAttention.Unsupported(_gpu, 32, 8, 128);
    }

    public void Dispose() => _gpu?.Dispose();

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
    private static Problem Create(GpuDevice gpu, int rows, int capacity, int nHead, int nKv, int hd, int seed)
    {
        var rng = new Random(seed);
        int qd = nHead * hd, kvd = nKv * hd;
        float[] q = QuantRandom.Floats(rows * qd, rng, 2f);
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
        var kernels = new GpuKernels(gpu);
        float[] own = Run(gpu, kernels, p, n, pos0, nHead, nKv, hd);
        Assert.False(kernels.LastAttentionUsedDml);

        using var dml = new DmlAttention(gpu, nHead, nKv, hd);
        kernels.DmlAttention = dml;
        float[] got = Run(gpu, kernels, p, n, pos0, nHead, nKv, hd);
        Assert.True(kernels.LastAttentionUsedDml, $"DirectML path not taken ({dml.DisabledReason})");
        Assert.True(dml.Enabled, dml.DisabledReason);
        double err = QuantRandom.RelError(got, own);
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

    [SkippableTheory]
    [InlineData(256, 1000)] // 1256 keys: below the threshold
    [InlineData(32, 3000)]  // too few queries
    [InlineData(1, 5000)]   // decode
    public void ShortPassesStayOnTheOwnKernel(int n, int pos0)
    {
        GpuDevice gpu = Require();
        using Problem p = Create(gpu, 256, pos0 + n, 32, 8, 128, 7);
        var kernels = new GpuKernels(gpu);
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
        var kernels = new GpuKernels(gpu);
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
        var kernels = new GpuKernels(gpu);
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
