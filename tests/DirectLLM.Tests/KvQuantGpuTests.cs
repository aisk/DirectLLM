using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Quant;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Xunit.Abstractions;
using static DirectLLM.TestSupport.GpuTestData;
using static DirectLLM.TestSupport.PlannerInputs;

namespace DirectLLM.Tests;

/// <summary>What a load with quantized KV rows runs on the GPU, without a device.</summary>
public class KvQuantPathTests
{
    /// <summary>A batch runs the own kernel fp16 rows take, and never DirectML, whatever was chosen for them; the planner
    /// prices it so.</summary>
    [Fact]
    public void QuantizedRowsTakeTheOwnKernels()
    {
        ModelConfig f16 = Dense8B().Config, q8 = f16 with { Kv = KvFormats.Q8Head };
        KernelPaths chosen = KernelPaths.Defaults(new DeviceCaps()) with
        {
            PrefillAttention = PrefillAttentionPath.Dml, DmlAttentionMinKeys = 1,
        };
        Assert.Equal(chosen, chosen.WithKv(KvFormats.F16));
        Assert.True(chosen.WithKv(q8.Kv).QuantizedKv);
        ModelConfig pairs = q8 with { HeadCountKv = q8.HeadCount / 2 }; // groups attn_group.hlsl does not cover
        foreach ((int n, int keys) in new[] { (1, 1), (1, 32768), (64, 4096), (512, 65536) })
        {
            Assert.Equal(n > 1, PlacementSolver.AttentionKernelOf(f16, chosen, n, keys, sparse: false) == PrefillAttentionKernel.DirectML);
            PrefillAttentionKernel Kernel(ModelConfig c, TiledAttentionMode mode, bool sparse = false) =>
                PlacementSolver.AttentionKernelOf(c, (chosen with { TiledAttention = mode }).WithKv(c.Kv), n, keys, sparse);
            Assert.Equal(n > 1 ? PrefillAttentionKernel.Tiled : PrefillAttentionKernel.Grouped, Kernel(q8, TiledAttentionMode.Auto));
            Assert.Equal(n > 1 ? PrefillAttentionKernel.Tiled : PrefillAttentionKernel.PerHead, Kernel(pairs, TiledAttentionMode.Auto));
            Assert.Equal(PrefillAttentionKernel.Tiled, Kernel(q8, TiledAttentionMode.On));
            Assert.Equal(PrefillAttentionKernel.Grouped, Kernel(q8, TiledAttentionMode.Off));
            Assert.Equal(PrefillAttentionKernel.PerHead, Kernel(pairs, TiledAttentionMode.Off));
            Assert.Equal(PrefillAttentionKernel.PerHead, Kernel(q8, TiledAttentionMode.PerHead));
            Assert.Equal(PrefillAttentionKernel.Sparse, Kernel(q8, TiledAttentionMode.On, sparse: true));
            // Rows of two codings are never tiled.
            foreach (KvFormats mixed in new[] { new KvFormats(KvFormats.Q8Head.K, KvFormat.F16), new KvFormats(KvFormat.F16, KvFormats.Q8Head.V) })
            {
                Assert.Equal(PrefillAttentionKernel.Grouped, Kernel(q8 with { Kv = mixed }, TiledAttentionMode.On));
                Assert.Equal(PrefillAttentionKernel.PerHead, Kernel(pairs with { Kv = mixed }, TiledAttentionMode.Auto));
                Assert.Equal(PrefillAttentionKernel.PerHead, Kernel(q8 with { Kv = mixed }, TiledAttentionMode.PerHead));
            }
        }
        // A token reads the stored bytes, and the GPU takes a measured share of fp16's time for them.
        foreach ((ModelConfig config, double share) in new[] { (q8, 0.6), (q8 with { HeadCountKv = q8.HeadCount / 8 }, 1.2), (pairs, 0.5), (q8 with { HeadDim = 64 }, 0.5),
                     (q8 with { HeadCount = 48, HeadCountKv = 8 }, 0.5) })
        {
            ModelConfig halves = config with { Kv = KvFormats.F16 };
            double bytes = PlacementSolver.DecodeAttentionBytes(halves, 0, 1000, onGpu: true);
            Assert.Equal(bytes, PlacementSolver.GpuDecodeAttentionCost(halves, 0, 1000));
            Assert.Equal(bytes * config.KvRowBytes / halves.KvRowBytes, PlacementSolver.DecodeAttentionBytes(config, 0, 1000, onGpu: true), 1e-6 * bytes);
            Assert.Equal(bytes * share, PlacementSolver.GpuDecodeAttentionCost(config, 0, 1000), 1e-6 * bytes);
        }
        // The batch's fp16 rows before their pack.
        Assert.Equal(64UL * (ulong)q8.KvDim * 4,
            PlacementSolver.ScratchBytes(q8, 64, 1024) - PlacementSolver.ScratchBytes(f16, 64, 1024));
    }

    /// <summary>A format no GPU kernel reads stops the GPU blocks when they are made, and their plan.</summary>
    [Fact]
    public void AFormatWithoutAKernelIsRefused()
    {
        KvFormat blocks = new("q8b32", KvCoding.Q8, 32, 64), rotation48 = new("q8b32", KvCoding.Q8, 0, 48),
            tooWide = new("q8b32", KvCoding.Q8, 0, 256), narrow = new("q8b32", KvCoding.Q8, 0, 32);
        ModelConfig c = Dense8B().Config;
        foreach (KvFormats kv in new[] { new KvFormats(blocks, KvFormat.F16), new KvFormats(KvFormat.F16, blocks), new(rotation48, KvFormat.F16),
                     new(tooWide, KvFormat.F16), new(KvFormat.F16, narrow) })
        {
            Assert.Contains("q8b32", Assert.Throws<NotSupportedException>(() => GpuDenseAttention.CheckShapes(c with { Kv = kv })).Message);
            Assert.Throws<NotSupportedException>(() => GpuGatedAttention.CheckShapes(c with { Kv = kv }));
        }
        GpuDenseAttention.CheckShapes(c with { Kv = KvFormats.Q8Head });
        GpuGatedAttention.CheckShapes(c with { Kv = KvFormats.Q8Head });
    }

    /// <summary>The variants for quantized rows compile (and the fp16 ones of the same files), attn_group's with each form
    /// of its reduction.</summary>
    [Fact]
    public void TheKernelsCompile()
    {
        using var dir = new TempDir();
        var compiler = new ShaderCompiler(cacheDirectory: dir.Path);
        foreach (int hd in new[] { 64, 128, 256 })
        {
            foreach (string keys in new[] { "", "SPARSE", "WINDOW" })
            {
                foreach ((int k, int v) in new[] { (0, 0), (1, 1), (1, 0), (0, 1) })
                {
                    Dictionary<string, string> d = new() { ["HD"] = $"{hd}", ["KFMT"] = $"{k}", ["VFMT"] = $"{v}" };
                    if (keys != "")
                    {
                        d[keys] = "1";
                    }
                    Assert.NotEmpty(compiler.Compile("attn.hlsl", defines: d));
                }
            }
            foreach (int g in hd == 64 ? [] : hd == 128 ? new[] { 4, 8, 16 } : [4, 8])
            {
                foreach ((int k, int v, string keys, string wave) in from f in new[] { (1, 1), (1, 0), (0, 1) }
                         from keys in new[] { "", "SPARSE", "WINDOW" }
                         from wave in new[] { "", "WAVE=32", "PIN=64" }
                         select (f.Item1, f.Item2, keys, wave))
                {
                    Dictionary<string, string> d = new() { ["HD"] = $"{hd}", ["G"] = $"{g}", ["KFMT"] = $"{k}", ["VFMT"] = $"{v}" };
                    if (keys != "")
                    {
                        d[keys] = "1";
                    }
                    if (wave != "")
                    {
                        d[wave.Split('=')[0]] = wave.Split('=')[1];
                    }
                    Assert.NotEmpty(compiler.Compile("attn_group.hlsl", profile: wave == "" ? "cs_6_0" : WaveReductions.Profile, defines: d));
                }
            }
            foreach (int rot in new[] { 1, 64, hd })
            {
                foreach (string file in new[] { "kv_pack.hlsl", "fwht.hlsl" })
                {
                    Assert.NotEmpty(compiler.Compile(file, defines: new Dictionary<string, string> { ["HD"] = $"{hd}", ["ROT"] = $"{rot}" }));
                }
            }
        }
    }
}

/// <summary>attn_tile.hlsl for quantized rows without a device.</summary>
public class KvQuantTileShapeTests
{
    private static readonly int[] HeadDims = [64, 128, 256];

    /// <summary>The shapes a load or a calibration may pick.</summary>
    private static IEnumerable<AttnTileConfig> Shapes(int hd, int g) => AttnTileConfig.Candidates(hd, g, dot2: true)
        .Concat(Enum.GetValues<AttnTileShape>().Select(s => AttnTileConfig.For(hd, g, s))).Distinct();

    /// <summary>Every shape picked for fp16 rows also holds the scales of q8 rows in its groupshared memory, and a shape
    /// that does not is refused.</summary>
    [Fact]
    public void EveryTileShapeHoldsTheScales()
    {
        foreach (int hd in HeadDims)
        {
            for (int g = 1; g <= 16; g++)
            {
                Assert.All(Shapes(hd, g), c => Assert.Null(c.Invalid(hd, g, scales: true)));
            }
        }
        var full = new AttnTileConfig(6, 128, 8, 1); // 32704 bytes, and 512 of scales
        Assert.Null(full.Invalid(64, 5));
        Assert.Contains("groupshared", full.Invalid(64, 5, scales: true));
    }

    [Fact]
    public void TheUsualTileShapesCompile() => Compile(
        [(128, 4, AttnTileConfig.Default(128, 4, dot2: true), 1, 1, false), (128, 4, AttnTileConfig.Default(128, 4), 1, 1, true),
            (256, 8, AttnTileConfig.Default(256, 8, dot2: true), 1, 1, false), (64, 2, AttnTileConfig.Default(64, 2), 1, 1, true)]);

    /// <summary>Every shape compiles for q8 rows.</summary>
    [Fact]
    [Trait("Category", "Slow")]
    public void EveryTileShapeCompiles() => Compile(
        [.. from hd in HeadDims
            from g in new[] { 1, 2, 4, 5, 6, 7, 8, 16 }
            from c in Shapes(hd, g)
            from window in new[] { false, true }
            select (hd, g, c, 1, 1, window)]);

    private static void Compile((int Hd, int G, AttnTileConfig C, int K, int V, bool Window)[] jobs)
    {
        var compiler = new ShaderCompiler(cacheDirectory: "");
        Parallel.ForEach(jobs, job =>
        {
            var d = new Dictionary<string, string> { ["HD"] = $"{job.Hd}", ["G"] = $"{job.G}", ["KFMT"] = $"{job.K}", ["VFMT"] = $"{job.V}" };
            foreach ((string key, object value) in job.C.Defines())
            {
                d[key] = $"{value}";
            }
            if (job.Window)
            {
                d["WINDOW"] = "1";
            }
            CompiledShader s = compiler.CompileShader("attn_tile.hlsl", profile: job.C.Profile, defines: d);
            Assert.Equal((job.Window ? 9 : 8, 3, 1), (s.ConstantCount, s.SrvCount, s.UavCount));
        });
    }
}

/// <summary>The kernels of quantized KV rows against the CPU's reference (<see cref="KvRows"/>) and against attention in
/// double precision over the rows it gives back; the layers and the prefill stream with K and V rows of different
/// sizes.</summary>
public abstract unsafe class KvQuantChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private const byte Poison = 0x7E; // an fp16 NaN, as a value and as a scale

    private static KvFormats Of(string id) => id switch
    {
        "q8h" => KvFormats.Q8Head,
        "q8h+f16" => new(KvFormats.Q8Head.K, KvFormat.F16),
        "f16+q8h" => new(KvFormat.F16, KvFormats.Q8Head.V),
        _ => throw new ArgumentException(id),
    };

    /// <summary>The prologues over quantized rows: the queries are the fp16 ones' bits, and the rows those
    /// <see cref="KvRows.PackScalar"/> makes of the fp16 cache's, at their slots. The RoPE table before the batch is NaN:
    /// the kernels read it only at the batch's own slots, which lets them index a slice of it from 0.</summary>
    [SkippableTheory]
    [InlineData("q8h", 64, 1, 0)]
    [InlineData("q8h", 64, 9, 5)]
    [InlineData("q8h", 128, 1, 7)]
    [InlineData("q8h", 128, 33, 300)]
    [InlineData("q8h", 256, 1, 40)]
    [InlineData("q8h", 256, 17, 3)]
    [InlineData("q8h+f16", 128, 5, 11)]
    [InlineData("f16+q8h", 128, 5, 11)]
    public void ThePrologueStoresTheReferencesRows(string format, int hd, int n, int pos0)
    {
        GpuDevice gpu = fixture.Require();
        KvFormats kv = Of(format);
        const int nHead = 4, nKv = 2;
        int qDim = nHead * hd, kvDim = nKv * hd, slots = pos0 + n + 1;
        var rng = new Random(hd + n + pos0);
        float[] q = QuantRandom.Floats(n * 2 * qDim, rng, 2f);
        float[] k = QuantRandom.Floats(n * kvDim, rng, 2f);
        float[] v = QuantRandom.Floats(n * kvDim, rng);
        k[3] = v[hd + 5] = 60; // outliers
        v.AsSpan((n - 1) * kvDim, hd).Clear();
        if (n > 4)
        {
            (k[2 * kvDim + 9], v[3 * kvDim + hd - 1]) = (float.NaN, float.NaN);
        }
        float[] norms = QuantRandom.Floats(2 * hd, rng);

        var f16 = new GpuKernels(gpu);
        GpuKernels q8 = f16.With(f16.Paths.WithKv(kv));
        using GpuBuffer pack = gpu.CreateBuffer((ulong)(n * kvDim * 4), GpuBufferKind.Device, "pack");
        q8.KvPackScratch = pack;
        using GpuBuffer kb = Buffer<float>(gpu, k, "k"), vb = Buffer<float>(gpu, v, "v"), nb = Buffer<float>(gpu, norms, "norms");

        foreach (bool gated in new[] { false, true })
        {
            int ropeDims = gated ? hd / 4 : hd;
            var rope = new float[slots * ropeDims];
            fixed (float* pr = rope)
            {
                for (int p = 0; p < slots; p++)
                {
                    CpuOps.RopeCache(p, ropeDims, 1e6f, pr + p * ropeDims);
                }
            }
            rope.AsSpan(0, pos0 * ropeDims).Fill(float.NaN);
            using GpuBuffer rb = Buffer<float>(gpu, rope, "rope");
            (float[] Q, byte[] K, byte[] V) Run(GpuKernels kernels, int kRow, int vRow)
            {
                using GpuBuffer qg = Buffer<float>(gpu, q, "qg"), qo = Buffer<float>(gpu, q.AsSpan(0, n * qDim), "q");
                using GpuBuffer kc = Poisoned(gpu, slots * kRow), vc = Poisoned(gpu, slots * vRow);
                if (gated)
                {
                    kernels.GatedQkNormRope(qg, qo, kb, vb, nb, rb, kc, vc, n, pos0, nHead, nKv, hd, ropeDims, 1e-6f);
                }
                else
                {
                    kernels.QkNormRope(qo, kb, vb, nb, rb, kc, vc, n, pos0, nHead, nKv, hd, 1e-6f);
                }
                gpu.Flush();
                return (gpu.Readback<float>(qo, n * qDim), gpu.Readback<byte>(kc, slots * kRow), gpu.Readback<byte>(vc, slots * vRow));
            }
            (float[] Q, byte[] K, byte[] V) plain = Run(f16, kvDim * 2, kvDim * 2);
            (float[] Q, byte[] K, byte[] V) packed = Run(q8, nKv * kv.K.HeadBytes(hd), nKv * kv.V.HeadBytes(hd));
            Assert.DoesNotContain(plain.Q, float.IsNaN);
            Assert.Equal(plain.Q.Select(BitConverter.SingleToInt32Bits), packed.Q.Select(BitConverter.SingleToInt32Bits));
            CheckRows(gated ? "gated K" : "K", kv.K, plain.K, packed.K);
            CheckRows(gated ? "gated V" : "V", kv.V, plain.V, packed.V);
        }

        void CheckRows(string what, KvFormat f, byte[] halves, byte[] got)
        {
            int headBytes = f.HeadBytes(hd), off = 0, notFinite = 0;
            var x = new float[hd];
            var want = new byte[headBytes];
            for (int head = 0; head < slots * nKv; head++)
            {
                ReadOnlySpan<byte> stored = got.AsSpan(head * headBytes, headBytes), source = halves.AsSpan(head * hd * 2, hd * 2);
                int slot = head / nKv;
                if (slot < pos0 || slot >= pos0 + n)
                {
                    Assert.True(stored.IndexOfAnyExcept(Poison) < 0, $"{what}: slot {slot} was written");
                    continue;
                }
                if (f.Coding == KvCoding.F16)
                {
                    Assert.Equal(source.ToArray(), stored.ToArray());
                    continue;
                }
                for (int i = 0; i < hd; i++)
                {
                    x[i] = Fp16.ToFloat(BitConverter.ToUInt16(source[(2 * i)..]));
                }
                fixed (float* px = x)
                fixed (byte* pw = want)
                {
                    KvRows.PackScalar(px, pw, hd, f);
                }
                if (!Half.IsFinite(BitConverter.UInt16BitsToHalf(BitConverter.ToUInt16(want))))
                {
                    Assert.False(Half.IsFinite(BitConverter.UInt16BitsToHalf(BitConverter.ToUInt16(stored))), $"{what}: slot {slot}");
                    Assert.True(stored[2..].IndexOfAnyExcept((byte)0) < 0);
                    notFinite++;
                    continue;
                }
                // HLSL's division is not correctly rounded (1 ulp): a scale may take the fp16 value beside the CPU's, and
                // a value at a tie the step beside.
                Assert.InRange(BitConverter.ToUInt16(stored) - BitConverter.ToUInt16(want), -1, 1);
                Assert.Equal(0, BitConverter.ToUInt16(stored[2..]));
                for (int i = 4; i < headBytes; i++)
                {
                    int d = (sbyte)stored[i] - (sbyte)want[i];
                    Assert.True(Math.Abs(d) <= 1, $"{what}: slot {slot}, value {i - 4}: {(sbyte)stored[i]}, not {(sbyte)want[i]}");
                    off += d == 0 ? 0 : 1;
                }
            }
            output.WriteLine($"{what}: {off} of {n * kvDim} values a step off");
            Assert.Equal(f.Coding == KvCoding.Q8 && n > 4 ? 1 : 0, notFinite);
            Assert.True(off <= n * kvDim / 100, $"{what}: {off} of {n * kvDim} values a step off");
        }
    }

    /// <summary>Dense and sliding-window attention over quantized rows, one token and batches, in one pass and in slices,
    /// per head (attn.hlsl), tiled (attn_tile.hlsl) and, where it covers the shape, per GQA group (attn_group.hlsl), which
    /// agree. Rows no query reads are NaN.</summary>
    [SkippableTheory]
    [InlineData("q8h", 8, 4, 64, 1, 0, 0)]
    [InlineData("q8h", 8, 4, 64, 20, 200, 0)]
    [InlineData("q8h", 8, 2, 128, 1, 700, 0)]
    [InlineData("q8h", 8, 2, 128, 70, 300, 0)]
    [InlineData("q8h", 16, 2, 256, 1, 2049, 0)]
    [InlineData("q8h", 16, 4, 256, 9, 130, 0)]
    [InlineData("q8h", 32, 2, 128, 1, 700, 0)]
    [InlineData("q8h", 32, 2, 128, 7, 193, 0)]
    [InlineData("q8h", 32, 2, 128, 20, 300, 0)]
    [InlineData("q8h", 32, 2, 128, 20, 300, 150)]
    [InlineData("q8h", 8, 1, 128, 1, 300, 0)]
    [InlineData("q8h", 8, 2, 128, 1, 700, 150)]
    [InlineData("q8h", 8, 1, 128, 40, 300, 150)]
    [InlineData("q8h", 8, 4, 64, 40, 300, 33)]
    [InlineData("q8h", 8, 4, 256, 20, 100, 64)]
    [InlineData("q8h", 8, 2, 128, 70, 1500, 0)]
    [InlineData("q8h", 8, 1, 256, 70, 1500, 700)]
    [InlineData("q8h", 4, 4, 128, 33, 600, 0)]
    [InlineData("q8h", 7, 1, 64, 33, 600, 0)]
    [InlineData("q8h+f16", 8, 4, 64, 20, 300, 0)]
    [InlineData("f16+q8h", 8, 4, 64, 20, 300, 0)]
    [InlineData("q8h+f16", 8, 2, 128, 20, 300, 150)]
    [InlineData("f16+q8h", 8, 2, 128, 20, 300, 150)]
    [InlineData("q8h+f16", 32, 2, 128, 9, 300, 0)]
    [InlineData("f16+q8h", 32, 2, 128, 9, 300, 0)]
    [InlineData("q8h+f16", 16, 2, 256, 9, 300, 0)]
    [InlineData("f16+q8h", 16, 2, 256, 9, 300, 0)]
    public void AttentionMatchesTheReference(string format, int nHead, int nKv, int hd, int n, int pos0, int window)
    {
        GpuDevice gpu = fixture.Require();
        KvFormats kv = Of(format);
        int qDim = nHead * hd, kvDim = nKv * hd, len = pos0 + n, slots = 8192;
        var rng = new Random(nHead + hd + n + pos0 + window);
        float[] q = QuantRandom.Floats(n * qDim, rng, 3f);
        (byte[] kRows, float[] k) = Rows(QuantRandom.Floats(len * kvDim, rng), kv.K, hd);
        (byte[] vRows, float[] v) = Rows(QuantRandom.Floats(len * kvDim, rng), kv.V, hd);
        double[] want = Reference.Attention(q, k, v, n, pos0, nHead, nKv, hd, window: window);
        int unread = KvWindow.FirstKey(pos0, window);
        kRows.AsSpan(0, unread * nKv * kv.K.HeadBytes(hd)).Fill(Poison);
        vRows.AsSpan(0, unread * nKv * kv.V.HeadBytes(hd)).Fill(Poison);

        using GpuBuffer kb = Buffer<byte>(gpu, kRows, "k", extra: 0), vb = Buffer<byte>(gpu, vRows, "v", extra: 0);
        using GpuBuffer ob = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o");
        using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(slots, hd), GpuBufferKind.Device, "partials");
        var outputs = new List<float[]>();
        foreach ((long budget, TiledAttentionMode mode) in
                 from b in new[] { GpuKernels.DefaultAttentionWorkBudget, 3L * nHead * (window > 0 ? window : len) }
                 from m in GpuKernels.GroupedShape(nHead, nKv, hd)
                     ? new[] { TiledAttentionMode.PerHead, TiledAttentionMode.Off, TiledAttentionMode.On }
                     : [TiledAttentionMode.Off, TiledAttentionMode.On]
                 select (b, m))
        {
            var kernels = new GpuKernels(gpu, (KernelPaths.Defaults(gpu.Caps) with
            {
                TiledAttention = mode, AttentionWorkBudget = budget,
            }).WithKv(kv));
            bool tiled = mode == TiledAttentionMode.On && kv.K.Coding == kv.V.Coding;
            Assert.Equal(tiled, kernels.UsesTiledAttention(n, pos0, nHead, nKv, hd));
            Assert.Equal(mode != TiledAttentionMode.PerHead && GpuKernels.GroupedShape(nHead, nKv, hd), kernels.UsesGroupedAttention(nHead, nKv, hd));
            using GpuBuffer qb = Buffer<float>(gpu, q, "q"); // rotated in place
            kernels.Attention(qb, kb, vb, ob, part, slots, n, pos0, nHead, nKv, hd, window);
            outputs.Add(Read(gpu, ob, n * qDim));
            double err = CheckData.RelError(outputs[^1], want);
            output.WriteLine($"{mode}, {kernels.LastAttentionPasses} passes: rel err {err:E2}");
            // The tiled kernel takes four times the budget a pass.
            Assert.Equal(budget != GpuKernels.DefaultAttentionWorkBudget && n > (tiled ? 12 : 3),
                kernels.LastAttentionPasses > 1);
            Assert.True(err < 1e-5, $"{mode}: rel err {err}");
        }
        double[] first = [.. outputs[0].Select(x => (double)x)];
        Assert.All(outputs, o => Assert.InRange(CheckData.RelError(o, first), 0, 1e-5));
    }

    /// <summary>attn_tile.hlsl over quantized rows in every shape a load or a calibration may pick, and its default one pinned
    /// to other wave sizes. <paramref name="large"/>: queries of thousands over small keys, for dot products a driver forms in
    /// fp16: the scores stay moderate, but a K of full int8 range times such a query would overflow.</summary>
    [SkippableTheory]
    [InlineData("q8h", 8, 2, 128)]
    [InlineData("q8h", 8, 1, 128)]
    [InlineData("q8h", 4, 2, 128)]
    [InlineData("q8h", 8, 1, 256)]
    [InlineData("q8h", 8, 2, 256)]
    [InlineData("q8h", 4, 2, 64)]
    [InlineData("q8h", 16, 1, 64)]
    [InlineData("q8h", 16, 1, 128)]
    [InlineData("q8h", 16, 1, 256)]
    [InlineData("q8h", 8, 2, 128, true)]
    [InlineData("q8h", 8, 1, 256, true)]
    public void EveryTileShapeMatchesTheReference(string format, int nHead, int nKv, int hd, bool large = false)
    {
        GpuDevice gpu = fixture.Require();
        const int n = 37, pos0 = 700, slots = 8192;
        KvFormats kv = Of(format);
        int qDim = nHead * hd, kvDim = nKv * hd, len = pos0 + n;
        var rng = new Random(nHead + hd);
        float[] q = QuantRandom.Floats(n * qDim, rng, large ? 1.5e4f : 3f);
        (byte[] kRows, float[] k) = Rows(QuantRandom.Floats(len * kvDim, rng, large ? 2e-4f : 1f), kv.K, hd);
        (byte[] vRows, float[] v) = Rows(QuantRandom.Floats(len * kvDim, rng), kv.V, hd);
        double[] want = Reference.Attention(q, k, v, n, pos0, nHead, nKv, hd);
        using GpuBuffer kb = Buffer<byte>(gpu, kRows, "k", extra: 0), vb = Buffer<byte>(gpu, vRows, "v", extra: 0);
        using GpuBuffer ob = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o");
        using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(slots, hd), GpuBufferKind.Device, "partials");
        bool dot2 = AttnTileConfig.SupportsDot2(gpu.Caps);
        AttnTileConfig usual = AttnTileConfig.Default(hd, nHead / nKv, dot2);
        IEnumerable<AttnTileConfig> shapes = AttnTileConfig.Candidates(hd, nHead / nKv, dot2)
            .Concat(Enum.GetValues<AttnTileShape>().Where(s => dot2 || !AttnTileConfig.NeedsDot2(s)).Select(s => AttnTileConfig.For(hd, nHead / nKv, s)));
        foreach ((AttnTileConfig config, int? pin) in shapes.Distinct().Select(c => (c, (int?)null))
                     .Concat(new[] { 8, 16, 32, 64 }.Where(w => WavePins.Unsupported(gpu.Caps, w) is null).Select(w => (usual, (int?)w))))
        {
            var kernels = new GpuKernels(gpu, (KernelPaths.Defaults(gpu.Caps) with
            {
                TiledAttention = TiledAttentionMode.On, AttnTileOverride = config, AttentionWave = pin,
            }).WithKv(kv));
            using GpuBuffer qb = Buffer<float>(gpu, q, "q"); // rotated in place
            kernels.Attention(qb, kb, vb, ob, part, slots, n, pos0, nHead, nKv, hd);
            double err = CheckData.RelError(Read(gpu, ob, n * qDim), want);
            output.WriteLine($"{config}{(pin is null ? "" : $" wave {pin}")}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"{config}, wave {pin}: rel err {err}");
        }
    }

    /// <summary>attn_group.hlsl over q8 rows with every form of its tile maximum the device runs: groupshared, wave
    /// intrinsics, and groupshared pinned to another wave size.</summary>
    [SkippableTheory]
    [InlineData(0, 0)]
    [InlineData(32, 0)]
    [InlineData(64, 0)]
    [InlineData(32, 64)]
    public void EveryWaveFormOfTheGroupedKernelMatchesTheReference(int wave, int pin)
    {
        GpuDevice gpu = fixture.Require();
        string? reason = WaveReductions.Unsupported(gpu.Caps, (WaveReduction)wave) ??
            (pin != 0 ? WavePins.Unsupported(gpu.Caps, pin) : null);
        Skip.If(reason is not null, reason);
        const int n = 17, pos0 = 300, slots = 8192;
        KvFormats kv = KvFormats.Q8Head;
        var kernels = new GpuKernels(gpu, (KernelPaths.Defaults(gpu.Caps) with
        {
            WaveReduction = (WaveReduction)wave, AttentionWave = pin == 0 ? null : pin,
        }).WithKv(kv));
        foreach ((int nHead, int nKv, int hd) in new[] { (32, 2, 128), (8, 1, 128), (8, 2, 128), (16, 2, 256), (16, 4, 256) })
        {
            int qDim = nHead * hd, kvDim = nKv * hd, len = pos0 + n;
            var rng = new Random(nHead + hd + wave);
            float[] q = QuantRandom.Floats(n * qDim, rng, 3f);
            (byte[] kRows, float[] k) = Rows(QuantRandom.Floats(len * kvDim, rng), kv.K, hd);
            (byte[] vRows, float[] v) = Rows(QuantRandom.Floats(len * kvDim, rng), kv.V, hd);
            using GpuBuffer qb = Buffer<float>(gpu, q, "q"), kb = Buffer<byte>(gpu, kRows, "k", extra: 0), vb = Buffer<byte>(gpu, vRows, "v", extra: 0);
            using GpuBuffer ob = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o");
            using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(slots, hd), GpuBufferKind.Device, "partials");
            Assert.True(kernels.UsesGroupedAttention(nHead, nKv, hd));
            kernels.Attention(qb, kb, vb, ob, part, slots, n, pos0, nHead, nKv, hd);
            double err = CheckData.RelError(Read(gpu, ob, n * qDim), Reference.Attention(q, k, v, n, pos0, nHead, nKv, hd));
            output.WriteLine($"{nHead}/{nKv} x {hd}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"{nHead}/{nKv} x {hd}: rel err {err}");
        }
        Assert.False(kernels.PinRejected);
    }

    /// <summary>Attention over each token's own cells, per head and per GQA group. Rows outside every selection are NaN.</summary>
    [SkippableTheory]
    [InlineData("q8h", 8, 4, 64, 5, 300)]
    [InlineData("q8h", 8, 2, 128, 1, 700)]
    [InlineData("q8h", 16, 2, 256, 12, 600)]
    [InlineData("q8h", 16, 2, 256, 1, 600)]
    [InlineData("q8h", 16, 4, 256, 17, 600)]
    [InlineData("q8h", 8, 1, 128, 17, 600)]
    [InlineData("q8h+f16", 8, 2, 128, 5, 300)]
    [InlineData("f16+q8h", 8, 2, 128, 5, 300)]
    public void SparseAttentionMatchesTheReference(string format, int nHead, int nKv, int hd, int n, int capacity)
    {
        GpuDevice gpu = fixture.Require();
        KvFormats kv = Of(format);
        const int stride = 259;
        int qDim = nHead * hd, kvDim = nKv * hd, slots = 8192;
        var rng = new Random(nHead + hd + n + capacity);
        float[] q = QuantRandom.Floats(n * qDim, rng, 3f);
        (byte[] kRows, float[] k) = Rows(QuantRandom.Floats(capacity * kvDim, rng), kv.K, hd);
        (byte[] vRows, float[] v) = Rows(QuantRandom.Floats(capacity * kvDim, rng), kv.V, hd);
        var sel = new uint[n * stride];
        var count = new uint[n];
        var want = new double[n * qDim];
        var read = new HashSet<int>();
        for (int t = 0; t < n; t++)
        {
            int[] cells = [.. Enumerable.Range(0, capacity).Where(c => c % 7 != 3).OrderBy(_ => rng.Next()).Take(Math.Max(1, stride - 20 * t)).Order()];
            count[t] = (uint)cells.Length;
            for (int i = 0; i < cells.Length; i++)
            {
                sel[t * stride + i] = (uint)cells[i];
            }
            read.UnionWith(cells);
            Fp64Reference.Attention(q.AsSpan(t * qDim, qDim), k, v, cells, nHead, nKv, hd).CopyTo(want, t * qDim);
        }
        for (int row = 0; row < capacity; row++)
        {
            if (!read.Contains(row))
            {
                kRows.AsSpan(row * nKv * kv.K.HeadBytes(hd), nKv * kv.K.HeadBytes(hd)).Fill(Poison);
                vRows.AsSpan(row * nKv * kv.V.HeadBytes(hd), nKv * kv.V.HeadBytes(hd)).Fill(Poison);
            }
        }
        using GpuBuffer sb = Buffer<uint>(gpu, sel, "sel"), cb = Buffer<uint>(gpu, count, "cnt");
        using GpuBuffer kb = Buffer<byte>(gpu, kRows, "k", extra: 0), vb = Buffer<byte>(gpu, vRows, "v", extra: 0);
        using GpuBuffer ob = gpu.CreateBuffer((ulong)(n * qDim * 4), GpuBufferKind.Device, "o");
        using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(slots, hd), GpuBufferKind.Device, "partials");
        foreach (bool grouped in GpuKernels.GroupedShape(nHead, nKv, hd) ? new[] { false, true } : [false])
        {
            var kernels = new GpuKernels(gpu, KernelPaths.Defaults(gpu.Caps).WithKv(kv)) { SparseGroupAttention = grouped };
            using GpuBuffer qb = Buffer<float>(gpu, q, "q"); // rotated in place
            kernels.SparseAttention(qb, kb, vb, sb, cb, stride, ob, part, slots, n, nHead, nKv, hd, capacity);
            double err = CheckData.RelError(Read(gpu, ob, n * qDim), want);
            output.WriteLine($"{(grouped ? "per group" : "per head")}: rel err {err:E2}");
            Assert.True(err < 1e-5, $"{(grouped ? "per group" : "per head")}: rel err {err}");
        }
    }

    /// <summary>A cache of fp16 size is not too small for its q8 rows, one a row short is, and DirectML, which reads fp16
    /// only, is refused.</summary>
    [SkippableFact]
    public void TheRowsSizeIsChecked()
    {
        GpuDevice gpu = fixture.Require();
        const int nHead = 8, nKv = 2, hd = 128, len = 10, slots = 1024;
        KvFormats kv = KvFormats.Q8Head;
        int row = nKv * kv.K.HeadBytes(hd);
        GpuKernels kernels = new(gpu, KernelPaths.Defaults(gpu.Caps).WithKv(kv));
        using GpuBuffer q = Buffer<float>(gpu, new float[nHead * hd], "q"), cache = Buffer<byte>(gpu, new byte[len * row], "kv", extra: 0);
        using GpuBuffer o = gpu.CreateBuffer(nHead * hd * 4, GpuBufferKind.Device, "o");
        using GpuBuffer part = gpu.CreateBuffer(GpuKernels.AttentionPartialBytes(slots, hd), GpuBufferKind.Device, "partials");
        kernels.Attention(q, cache, cache, o, part, slots, 1, len - 1, nHead, nKv, hd);
        Assert.Throws<ArgumentOutOfRangeException>(() => kernels.Attention(q, cache, cache, o, part, slots, 1, len, nHead, nKv, hd));
        GpuKernels tiled = kernels.With(kernels.Paths with { TiledAttention = TiledAttentionMode.On });
        tiled.Attention(q, cache, cache, o, part, slots, 1, len - 1, nHead, nKv, hd);
        Assert.Throws<ArgumentOutOfRangeException>(() => tiled.Attention(q, cache, cache, o, part, slots, 1, len, nHead, nKv, hd));
        GpuKernels dml = kernels.With(kernels.Paths with { PrefillAttention = PrefillAttentionPath.Dml, DmlAttentionMinKeys = 1 });
        Assert.Throws<InvalidOperationException>(() =>
            dml.Attention(q, cache, cache, o, part, slots, DmlAttention.MinQueries, 0, nHead, nKv, hd));
        gpu.DiscardPendingWork();
    }

    /// <summary>A layer whose K and V rows differ in size keeps them across a growth and a shrink, in tiled buffers and in
    /// new ones.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ALayerOfUnequalRowsResizes(bool committed)
    {
        GpuDevice gpu = fixture.Require();
        const int kRow = 2 * 132, vRow = 2 * 256, length = 3000;
        bool before = gpu.CommittedBuffersForTest;
        gpu.CommittedBuffersForTest = committed;
        try
        {
            using var layer = new GpuKvLayer(gpu, 0, 70000, kRow, vRow);
            var rng = new Random(3);
            byte[] k = new byte[length * kRow], v = new byte[length * vRow];
            rng.NextBytes(k);
            rng.NextBytes(v);
            layer.Load(new KvLayerState { Length = length, K = k, V = v });
            foreach (int rows in new[] { 65536, 4096 })
            {
                layer.Resize(rows, length);
                Assert.Equal((rows, (long)rows * (kRow + vRow)), (layer.Allocated, layer.Bytes));
                Assert.True(layer.K.Size >= (ulong)rows * kRow && layer.V.Size >= (ulong)rows * vRow);
                KvLayerState state = layer.Save(length);
                Assert.Equal(layer.SaveBytes(length), state.K!.Length + state.V!.Length);
                Assert.Equal(k, state.K);
                Assert.Equal(v, state.V);
            }
        }
        finally
        {
            gpu.CommittedBuffersForTest = before;
        }
    }

    /// <summary>A sliding-window layer of unequal rows moves whole rows, through a scratch that ends inside one.</summary>
    [SkippableFact]
    public void ALayerOfUnequalRowsMakesRoom()
    {
        GpuDevice gpu = fixture.Require();
        const int kRow = 132, vRow = 256, capacity = 256, window = 16, batch = 8, length = 200;
        KvWindow.ForTest.Value = (16, 16);
        try
        {
            using GpuBuffer move = gpu.CreateBuffer(1000, GpuBufferKind.Device, "move");
            using var layer = new GpuKvLayer(gpu, 0, capacity, kRow, vRow, window: new KvWindow(capacity, window), move: move);
            for (int pos = 0; pos < length; pos += batch)
            {
                layer.MakeRoom(pos, batch);
                gpu.Flush();
                int slot = layer.Slot(pos, batch);
                gpu.Upload<byte>(layer.K, Numbered(pos, batch, kRow, 0), (ulong)(slot * kRow));
                gpu.Upload<byte>(layer.V, Numbered(pos, batch, vRow, 0xFF), (ulong)(slot * vRow));
            }
            Assert.True(layer.Origin > 0);
            KvLayerState state = layer.Save(length);
            Assert.Equal(Numbered(state.Start, length - state.Start, kRow, 0), state.K);
            Assert.Equal(Numbered(state.Start, length - state.Start, vRow, 0xFF), state.V);
        }
        finally
        {
            KvWindow.ForTest.Value = null;
        }

        static byte[] Numbered(int pos, int rows, int rowBytes, int flip) =>
            [.. Enumerable.Range(0, rows * rowBytes).Select(i => (byte)((pos + i / rowBytes) ^ flip))];
    }

    /// <summary>Layers whose prefill is streamed leave in the host cache, byte for byte, the rows GPU layers keep, and near
    /// those of the CPU (which quantizes the projections' inputs, the GPU does not), also where the second batch reads the first one's rows back; with <paramref name="oneLayer"/> the readback buffer holds one
    /// layer's.</summary>
    [SkippableTheory]
    [InlineData("q8h", false)]
    [InlineData("q8h", true)]
    [InlineData("q8h+f16", true)]
    [InlineData("f16+q8h", false)]
    public void TheStreamWritesTheRowsOfAGpuLayer(string format, bool oneLayer)
    {
        GpuDevice device = fixture.Require();
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3);
        ModelConfig c = ModelArchitectures.ReadConfig(f) with { Kv = Of(format) };
        const int capacity = 128, layers = 2;
        using var cpu = new CpuBackend(c, 4);
        using var gpu = new GpuBackend(device, c, 64, ModelArchitectures.Of(c).GpuScratch(c), ownsDevice: false);
        using var stream = new GpuLayerStream(gpu, cpu.Pool, f, [0, 1], capacity, oneLayer ? 1 : GpuLayerStream.MaxKvOutBytes);
        Assert.Equal(oneLayer ? 1 : layers, stream.KvOutLayers);
        var resident = new IAttentionBlock[layers];
        var streamed = new IAttentionBlock[layers];
        var host = new IAttentionBlock[layers];
        for (int i = 0; i < layers; i++)
        {
            resident[i] = GpuPreNormAttention.Dense(gpu, f, i);
            host[i] = CpuPreNormAttention.Dense(cpu, f, i);
            streamed[i] = new StreamedAttnBlock(CpuPreNormAttention.Dense(cpu, f, i), stream);
        }
        try
        {
            using var refKv = new KvCache(resident, capacity);
            using var kv = new KvCache(streamed, capacity);
            using var hostKv = new KvCache(host, capacity);
            int pos0 = 0;
            foreach (int n in new[] { 48, 40 })
            {
                float[] x = QuantRandom.Floats(n * c.EmbeddingLength, new Random(n));
                float[] Run(IAttentionBlock[] blocks, KvCache cache)
                {
                    var h = new HiddenState(n, c.EmbeddingLength);
                    h.Resize(n);
                    x.CopyTo(h.Span);
                    foreach (IAttentionBlock b in blocks)
                    {
                        b.Run(h, new BlockContext(pos0, cache, default));
                    }
                    Assert.Equal(cache != hostKv, ReferenceEquals(h.DeviceOwner, gpu));
                    stream.CompleteBatch();
                    cache.Advance(n);
                    return h.Span.ToArray();
                }
                Assert.Equal(Run(resident, refKv), Run(streamed, kv));
                Run(host, hostKv);
                pos0 += n;
            }
            for (int i = 0; i < layers; i++)
            {
                KvLayerState want = refKv[i].Save(pos0), got = kv[i].Save(pos0);
                Assert.Equal((pos0 * c.KRowBytes, pos0 * c.VRowBytes), (got.K!.Length, got.V!.Length));
                Assert.Equal(want.K, got.K);
                Assert.Equal(want.V, got.V);
                KvLayerState reference = hostKv[i].Save(pos0);
                double k = ErrorMetrics.L2Rel(Values(got.K, c.Kv.K, c.HeadDim), Values(reference.K!, c.Kv.K, c.HeadDim));
                double v = ErrorMetrics.L2Rel(Values(got.V, c.Kv.V, c.HeadDim), Values(reference.V!, c.Kv.V, c.HeadDim));
                output.WriteLine($"layer {i} against the CPU: K {k:E2}, V {v:E2}");
                Assert.True(k < 5e-2 && v < 5e-2, $"layer {i}: K {k}, V {v}");
            }
        }
        finally
        {
            foreach (IAttentionBlock b in resident.Concat(streamed).Concat(host))
            {
                b.Dispose();
            }
        }
    }

    private static GpuBuffer Poisoned(GpuDevice gpu, int bytes)
    {
        var data = new byte[bytes];
        data.AsSpan().Fill(Poison);
        return Buffer<byte>(gpu, data, "cache", extra: 0);
    }

    /// <summary>The heads of <paramref name="x"/> stored as <paramref name="format"/>, and the values they give back.</summary>
    private static (byte[] Rows, float[] Values) Rows(float[] x, KvFormat format, int hd)
    {
        int headBytes = format.HeadBytes(hd);
        var rows = new byte[x.Length / hd * headBytes];
        fixed (float* px = x)
        fixed (byte* pr = rows)
        {
            for (int head = 0; head < x.Length / hd; head++)
            {
                byte* at = pr + head * headBytes;
                if (format.Coding == KvCoding.Q8)
                {
                    KvRows.PackScalar(px + head * hd, at, hd, format);
                    continue;
                }
                for (int i = 0; i < hd; i++)
                {
                    ((ushort*)at)[i] = Fp16.FromFloat(px[head * hd + i]);
                }
            }
        }
        return (rows, Values(rows, format, hd));
    }

    /// <summary>The values stored rows give back.</summary>
    internal static float[] Values(byte[] rows, KvFormat format, int hd)
    {
        int headBytes = format.HeadBytes(hd);
        var values = new float[rows.Length / headBytes * hd];
        fixed (float* p = values)
        fixed (byte* r = rows)
        {
            for (int head = 0; head < rows.Length / headBytes; head++)
            {
                if (format.Coding == KvCoding.Q8)
                {
                    KvRows.UnpackScalar(r + head * headBytes, p + head * hd, hd, format);
                    continue;
                }
                for (int i = 0; i < hd; i++)
                {
                    p[head * hd + i] = Fp16.ToFloat(((ushort*)(r + head * headBytes))[i]);
                }
            }
        }
        return values;
    }
}

/// <summary><see cref="KvQuantChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class KvQuantGpuTests(GpuFixture fixture, ITestOutputHelper output) : KvQuantChecks(fixture, output);

/// <summary><see cref="KvQuantChecks"/> on WARP (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class KvQuantWarpTests(WarpFixture fixture, ITestOutputHelper output) : KvQuantChecks(fixture, output);
