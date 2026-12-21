using DirectLLM.Quant;
using DirectLLM.Gpu;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.GpuTestData;

namespace DirectLLM.Tests;

/// <summary>The tiled attention kernel (attn_tile.hlsl) against the per-head one (attn.hlsl) on the same fp16 cache:
/// causal batches at key counts up to 64K for GQA groups of 1 to 16 and head dims 64, 128 and 256, with partial last
/// tiles, every wave pin the device runs, every candidate tile shape, and key lists per tile with a mask per token
/// against the per-head sparse kernel. The summation order differs, so the outputs agree to fp32 rounding.</summary>
public abstract class TiledAttentionChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private const int MaxSlots = 65536;

    /// <summary>Random fp16 K and V caches of <paramref name="slots"/> rows of <paramref name="kvDim"/>.</summary>
    private static (ushort[] K, ushort[] V) Caches(int slots, int kvDim, int seed)
    {
        var k = new ushort[(long)slots * kvDim];
        var v = new ushort[k.Length];
        int parts = Math.Max(1, Math.Min(Environment.ProcessorCount, slots / 1024));
        Parallel.For(0, parts, p =>
        {
            var rng = new Random(seed * 31 + p);
            long a = k.Length * p / parts, b = k.Length * (p + 1) / parts;
            for (long i = a; i < b; i++)
            {
                k[i] = Fp16.FromFloat((float)(rng.NextDouble() * 2 - 1));
                v[i] = Fp16.FromFloat((float)(rng.NextDouble() * 2 - 1));
            }
        });
        return (k, v);
    }

    /// <summary>Tiled against per-head attention of <paramref name="n"/> tokens at <paramref name="pos0"/>; returns
    /// the relative error.</summary>
    private double Compare(GpuKernels kernels, int nHead, int nKv, int hd, int n, int pos0)
    {
        GpuDevice gpu = kernels.Device;
        var rng = new Random(nHead * 7 + nKv * 131 + hd + n * 1000 + pos0);
        int qDim = nHead * hd, kvDim = nKv * hd, slots = pos0 + n;
        // Peaked scores (q x 3) so the softmax has both dominant and negligible keys.
        float[] q = QuantRandom.Floats(n * qDim, rng, 3f);
        (ushort[] kCache, ushort[] vCache) = Caches(slots, kvDim, rng.Next());
        using GpuBuffer qb = Buffer<float>(gpu, q, "q");
        using GpuBuffer kcb = Buffer<ushort>(gpu, kCache, "kc");
        using GpuBuffer vcb = Buffer<ushort>(gpu, vCache, "vc");
        using GpuBuffer oTile = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o-tile");
        using GpuBuffer oHead = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o-head");
        using GpuBuffer pb = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(MaxSlots, hd), GpuBufferKind.Device, "partials");
        GpuKernels tiledKernels = kernels.With(kernels.Paths with { TiledAttention = TiledAttentionMode.On });
        Assert.True(tiledKernels.UsesTiledAttention(n, pos0, nHead, nKv, hd));
        tiledKernels.Attention(qb, kcb, vcb, oTile, pb, MaxSlots, n, pos0, nHead, nKv, hd);
        GpuKernels perHeadKernels = kernels.With(kernels.Paths with { TiledAttention = TiledAttentionMode.Off });
        perHeadKernels.GroupedAttention = false;
        perHeadKernels.Attention(qb, kcb, vcb, oHead, pb, MaxSlots, n, pos0, nHead, nKv, hd);
        float[] tiled = Read(gpu, oTile, n * qDim);
        float[] perHead = Read(gpu, oHead, n * qDim);
        Assert.All(tiled, x => Assert.True(float.IsFinite(x)));
        return ErrorMetrics.MaxRel(tiled, perHead);
    }

    [SkippableTheory]
    [InlineData(16, 8, 128, 70, 0)]      // Qwen3-0.6B (G 2)
    [InlineData(16, 8, 128, 256, 1000)]
    [InlineData(8, 4, 64, 100, 300)]     // G 2, head dim 64
    [InlineData(16, 8, 256, 40, 2000)]   // G 2, head dim 256
    [InlineData(32, 8, 128, 64, 0)]      // Qwen3-8B (G 4)
    [InlineData(32, 8, 128, 200, 8191)]
    [InlineData(32, 8, 128, 64, 65472)]  // 64K keys
    [InlineData(16, 4, 256, 70, 9000)]   // Qwen3.5-9B (G 4)
    [InlineData(32, 8, 64, 128, 500)]    // Llama 3.2-1B (G 4, head dim 64)
    [InlineData(32, 4, 128, 70, 4100)]   // Qwen3-30B-A3B (G 8)
    [InlineData(32, 4, 128, 64, 32704)]
    [InlineData(16, 2, 256, 40, 40000)]  // Qwen3.5-35B-A3B, Qwen4 (G 8)
    [InlineData(16, 2, 256, 64, 65472)]  // 64K keys
    [InlineData(14, 2, 64, 90, 700)]     // Qwen2.5-0.5B (G 7)
    [InlineData(40, 8, 128, 50, 1000)]   // Qwen2.5-14B (G 5)
    [InlineData(16, 16, 128, 40, 300)]   // G 1
    [InlineData(32, 2, 128, 20, 500)]    // G 16
    [InlineData(32, 8, 128, 1, 4095)]    // decode (attn-tile=on)
    [InlineData(32, 8, 128, 3, 600)]     // speculative verify batch
    public void TiledAttentionMatchesPerHead(int nHead, int nKv, int hd, int n, int pos0)
    {
        GpuDevice gpu = fixture.Require();
        Skip.If(gpu.Caps.Software && pos0 + n > 16384, "64K keys take minutes on WARP");
        double err = Compare(Kernels(gpu), nHead, nKv, hd, n, pos0);
        output.WriteLine($"heads {nHead}/{nKv} hd {hd} n {n} pos0 {pos0}: rel err {err:E2}");
        Assert.True(err < 1e-5, $"rel err {err}");
    }

    /// <summary>The kernel unpinned and pinned to every wave size the device runs: it has no wave intrinsics, so the
    /// pin must not change the result.</summary>
    [SkippableTheory]
    [InlineData(0)]
    [InlineData(32)]
    [InlineData(64)]
    public void TiledAttentionMatchesPerHeadWithEveryWavePin(int wave)
    {
        GpuDevice gpu = fixture.Require();
        foreach ((int nHead, int nKv, int hd, int n, int pos0) in new[]
                 { (32, 8, 128, 70, 300), (16, 2, 256, 40, 1000), (16, 8, 128, 64, 100), (8, 4, 64, 33, 200) })
        {
            double err = Compare(Kernels(gpu, wave), nHead, nKv, hd, n, pos0);
            output.WriteLine($"wave {wave}, heads {nHead}/{nKv} hd {hd}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"wave {wave}, heads {nHead}/{nKv} hd {hd}: rel err {err}");
        }
    }

    /// <summary>Every candidate tile shape (<see cref="AttnTileConfig.Candidates"/>) of a shape.</summary>
    [SkippableTheory]
    [InlineData(32, 8, 128)]
    [InlineData(32, 4, 128)]
    [InlineData(16, 8, 128)]
    [InlineData(16, 2, 256)]
    [InlineData(16, 4, 256)]
    [InlineData(8, 4, 64)]
    public void EveryCandidateTileShapeMatchesPerHead(int nHead, int nKv, int hd)
    {
        GpuDevice gpu = fixture.Require();
        foreach (AttnTileConfig config in AttnTileConfig.Candidates(hd, nHead / nKv, AttnTileConfig.SupportsDot2(gpu.Caps)))
        {
            GpuKernels kernels = Kernels(gpu);
            kernels = kernels.With(kernels.Paths with { AttnTileOverride = config });
            double err = Compare(kernels, nHead, nKv, hd, 70, 1500);
            output.WriteLine($"heads {nHead}/{nKv} hd {hd} {config}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"{config}: rel err {err}");
        }
    }

    /// <summary>Key lists per query tile with a mask per token against the per-head sparse kernel over each token's
    /// admitted entries: lists in random order, of every length from 1 to the stride, so some chunks of some tiles
    /// are past their list and some tokens admit only part of a chunk.</summary>
    [SkippableTheory]
    [InlineData(32, 8, 128, 70, 256, 4096)]
    [InlineData(16, 2, 256, 40, 2048, 8192)]  // Qwen4's shape, a 2048-entry list
    [InlineData(16, 8, 128, 50, 96, 1000)]
    [InlineData(8, 4, 64, 64, 64, 300)]
    public void TiledSparseAttentionMatchesPerHead(int nHead, int nKv, int hd, int n, int listStride, int capacity)
    {
        GpuDevice gpu = fixture.Require();
        GpuKernels kernels = Kernels(gpu);
        var rng = new Random(nHead + hd + n + listStride);
        int qDim = nHead * hd, kvDim = nKv * hd, words = listStride / 32;
        int tq = kernels.TiledTileTokens(nHead, nKv, hd), tiles = (n + tq - 1) / tq;
        float[] q = QuantRandom.Floats(n * qDim, rng, 3f);
        (ushort[] kCache, ushort[] vCache) = Caches(capacity, kvDim, rng.Next());
        var list = new uint[tiles * listStride];
        var lcnt = new uint[tiles];
        var mask = new uint[n * words];
        var sel = new uint[n * listStride];
        var cnt = new uint[n];
        for (int tile = 0; tile < tiles; tile++)
        {
            int count = tile == 0 ? listStride : tile == 1 ? 1 : rng.Next(1, listStride + 1);
            lcnt[tile] = (uint)count;
            uint[] slots = Enumerable.Range(0, capacity).OrderBy(_ => rng.Next()).Take(count).Select(s => (uint)s).ToArray();
            slots.CopyTo(list, tile * listStride);
            for (int t = tile * tq; t < Math.Min(n, tile * tq + tq); t++)
            {
                // Each token admits about 60% of the list, at least one entry.
                for (int i = 0; i < count; i++)
                {
                    if (rng.NextDouble() < 0.6 || i == t % count)
                    {
                        mask[t * words + i / 32] |= 1u << (i % 32);
                        sel[t * listStride + cnt[t]++] = slots[i];
                    }
                }
            }
        }
        using GpuBuffer qb = Buffer<float>(gpu, q, "q");
        using GpuBuffer kcb = Buffer<ushort>(gpu, kCache, "kc");
        using GpuBuffer vcb = Buffer<ushort>(gpu, vCache, "vc");
        using GpuBuffer lb = Buffer<uint>(gpu, list, "list");
        using GpuBuffer lcb = Buffer<uint>(gpu, lcnt, "lcnt");
        using GpuBuffer mb = Buffer<uint>(gpu, mask, "mask");
        using GpuBuffer sb = Buffer<uint>(gpu, sel, "sel");
        using GpuBuffer cb = Buffer<uint>(gpu, cnt, "cnt");
        using GpuBuffer oTile = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o-tile");
        using GpuBuffer oHead = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o-head");
        using GpuBuffer pb = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(MaxSlots, hd), GpuBufferKind.Device, "partials");
        kernels.TiledSparseAttention(qb, kcb, vcb, lb, lcb, mb, listStride, oTile, pb, MaxSlots, n, nHead, nKv, hd,
            capacity);
        kernels.SparseGroupAttention = false;
        kernels.GroupedAttention = false;
        kernels.SparseAttention(qb, kcb, vcb, sb, cb, listStride, oHead, pb, MaxSlots, n, nHead, nKv, hd, capacity);
        float[] tiled = Read(gpu, oTile, n * qDim);
        float[] perHead = Read(gpu, oHead, n * qDim);
        Assert.All(tiled, x => Assert.True(float.IsFinite(x)));
        double err = ErrorMetrics.MaxRel(tiled, perHead);
        output.WriteLine($"heads {nHead}/{nKv} hd {hd} n {n} list {listStride}: rel err {err:E2}");
        Assert.True(err < 1e-5, $"rel err {err}");
    }
}

/// <summary><see cref="TiledAttentionChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class TiledAttentionGpuTests(GpuFixture fixture, ITestOutputHelper output) : TiledAttentionChecks(fixture, output);

/// <summary><see cref="TiledAttentionChecks"/> on WARP: 4-lane waves, UMA (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class TiledAttentionWarpTests(WarpFixture fixture, ITestOutputHelper output) : TiledAttentionChecks(fixture, output);

/// <summary>attn_tile.hlsl without a device: every default and candidate tile shape compiles (DXC only), unpinned and
/// pinned, with the same bindings; the shapes the C# side accepts are exactly the ones the kernel compiles; chunks
/// cover the keys.</summary>
public class TiledAttentionShapeTests
{
    private static readonly ShaderCompiler Compiler = new(cacheDirectory: "");

    private static readonly int[] HeadDims = [64, 128, 256];
    private static readonly int[] Groups = [1, 2, 4, 5, 7, 8, 16];

    private static Dictionary<string, string> Defines(int hd, int g, bool sparse, AttnTileConfig c, int wave = 0)
    {
        var d = new Dictionary<string, string>
        {
            ["HD"] = hd.ToString(), ["G"] = g.ToString(), ["SPARSE"] = sparse ? "1" : "0",
        };
        foreach ((string key, object value) in c.Defines())
        {
            d[key] = value.ToString()!;
        }
        if (wave > 0)
        {
            d["WAVE"] = wave.ToString();
        }
        return d;
    }

    [Fact]
    public void EveryDefaultShapeIsValidAndCompiles()
    {
        var jobs = (from hd in HeadDims from g in Groups from sparse in new[] { false, true } select (hd, g, sparse)).ToList();
        foreach ((int hd, int g, bool sparse) in jobs)
        {
            Assert.True(AttnTileConfig.Covers(g * 2, 2, hd));
            Assert.Null(AttnTileConfig.Default(hd, g).Invalid(hd, g, sparse));
        }
        // DXC compiles on as many threads as there are cores (the compiler keeps one instance per thread).
        Parallel.ForEach(jobs, job =>
        {
            CompiledShader s = Compiler.CompileShader("attn_tile.hlsl",
                defines: Defines(job.hd, job.g, job.sparse, AttnTileConfig.Default(job.hd, job.g)));
            Assert.Equal((9, job.sparse ? 6 : 3, 1), (s.ConstantCount, s.SrvCount, s.UavCount));
        });
    }

    [Fact]
    public void EveryCandidateCompilesUnpinnedAndPinned()
    {
        var jobs = new List<(int Hd, int G, AttnTileConfig C, int Wave)>();
        foreach ((int hd, int g) in new[] { (128, 4), (128, 8), (128, 2), (256, 8), (256, 4), (64, 2), (64, 4) })
        {
            IReadOnlyList<AttnTileConfig> candidates = AttnTileConfig.Candidates(hd, g);
            Assert.True(candidates.Count >= 3, $"hd {hd} g {g}: {candidates.Count} candidates");
            Assert.Equal(AttnTileConfig.Default(hd, g), candidates[0]);
            foreach (AttnTileConfig c in candidates)
            {
                Assert.Equal(c, AttnTileConfig.Unpack(c.Pack()));
                jobs.Add((hd, g, c, 0));
            }
            jobs.Add((hd, g, candidates[0], 32));
            jobs.Add((hd, g, candidates[0], 64));
        }
        Parallel.ForEach(jobs, job =>
        {
            CompiledShader s = job.Wave == 0
                ? Compiler.CompileShader("attn_tile.hlsl", defines: Defines(job.Hd, job.G, false, job.C))
                : Compiler.CompileShader("attn_tile.hlsl", profile: WaveReductions.Profile,
                    defines: Defines(job.Hd, job.G, true, job.C, job.Wave));
            Assert.Equal((9, job.Wave == 0 ? 3 : 6, 1), (s.ConstantCount, s.SrvCount, s.UavCount));
        });
    }

    [Fact]
    public void AnInvalidShapeIsRejectedOnBothSides()
    {
        // 48 keys do not divide a mask word; 3 threads per row do not split head dim 128 into slices of 4.
        var badSparse = new AttnTileConfig(8, 48, 8, 1);
        Assert.NotNull(badSparse.Invalid(128, 4, sparse: true));
        Assert.Throws<InvalidOperationException>(() =>
            Compiler.CompileShader("attn_tile.hlsl", defines: Defines(128, 4, true, badSparse)));
        // 128 keys of head dim 128 need more registers than a thread has; 512 threads are more than a group may have.
        var tooBig = new AttnTileConfig(8, 128, 8, 1);
        Assert.Contains("registers", tooBig.Invalid(128, 4, sparse: false));
        Assert.Throws<InvalidOperationException>(() =>
            Compiler.CompileShader("attn_tile.hlsl", defines: Defines(128, 4, false, tooBig)));
        var tooMany = new AttnTileConfig(16, 32, 8, 1);
        Assert.Contains("threads", tooMany.Invalid(128, 4, sparse: false));
        Assert.Throws<InvalidOperationException>(() =>
            Compiler.CompileShader("attn_tile.hlsl", defines: Defines(128, 4, false, tooMany)));
        Assert.False(AttnTileConfig.Covers(96, 4, 128)); // G 24
        Assert.False(AttnTileConfig.Covers(32, 8, 96));
    }

    [Fact]
    public void TiledChunksCoverTheKeys()
    {
        foreach (int len in new[] { 1, 31, 64, 1000, 2048, 8192, 32768, 65536, 262144 })
        {
            foreach ((int n, int nHead, int nKv, int tq) in new[] { (64, 32, 8, 8), (512, 32, 8, 8), (70, 16, 2, 4), (1, 32, 8, 8) })
            {
                (int chunkLen, int chunks) = GpuKernels.TiledAttentionChunks(len, n, nHead, nKv, tq, 65536);
                Assert.Equal(0, chunkLen % 32);
                Assert.True((long)chunkLen * chunks >= len, $"len {len}: {chunks} x {chunkLen}");
                Assert.True((long)chunkLen * (chunks - 1) < len, $"len {len}: empty chunk ({chunks} x {chunkLen})");
                Assert.True((long)n * nHead * chunks <= 65536 || chunks == 1);
                Assert.True(chunkLen >= Math.Min(GpuKernels.TiledMinChunk, (len + 31) / 32 * 32));
            }
        }
    }
}
