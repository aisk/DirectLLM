using DirectLLM.Cpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.Runtime.Selection;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Attention and sessions over q8 KV rows on the CPU (<see cref="KvFormats.Q8Head"/>).</summary>
public unsafe class KvQ8CpuTests(ITestOutputHelper output)
{
    /// <summary>K and V rows of different sizes.</summary>
    private static readonly KvFormats KOnly = new(KvFormat.Q8Head(-1), KvFormat.F16), VOnly = new(KvFormat.F16, KvFormat.Q8Head(64));

    internal static KvFormats Of(string id) => new[] { KvFormats.F16, KvFormats.Q8Head, KOnly, VOnly }.Single(f => f.Id == id);

    // ------------------------------------------------------------------ kernels

    /// <summary>Attention against the fp64 reference over the rows as they unpack; a one-token batch gives the same bits
    /// with its heads grouped and one at a time.</summary>
    [Theory]
    [InlineData("q8h", 64, 4, 2, 0, 40, 0)]
    [InlineData("q8h", 64, 4, 2, 50, 30, 16)]
    [InlineData("q8h", 128, 32, 4, 77, 1, 0)]
    [InlineData("q8h", 128, 32, 2, 90, 1, 16)]
    [InlineData("q8h", 128, 32, 2, 90, 7, 16)]
    [InlineData("q8h", 256, 16, 2, 33, 5, 0)]
    [InlineData("q8h+f16", 128, 32, 4, 77, 1, 0)]
    [InlineData("q8h+f16", 64, 4, 2, 20, 9, 0)]
    [InlineData("f16+q8h", 128, 32, 4, 77, 1, 0)]
    [InlineData("f16+q8h", 64, 4, 2, 20, 9, 0)]
    public void AttentionMatchesTheReference(string format, int hd, int nHead, int nKv, int pos0, int n, int window)
    {
        const int capacity = 128, threads = 4;
        int kvDim = nKv * hd, qDim = nHead * hd, len = pos0 + n;
        var rng = new Random(hd + pos0);
        float[] k = QuantRandom.Floats(len * kvDim, rng), v = QuantRandom.Floats(len * kvDim, rng);
        float[] q = QuantRandom.Floats(n * qDim, rng, 3f), q0 = [.. q];
        using var pool = new CpuThreadPool(threads);
        using var kv = new CpuKvLayer(capacity, Of(format), nKv, hd);
        long size = CpuAttention.ScratchFloats(threads, capacity, nHead, nKv);
        float[][] got = [new float[n * qDim], new float[n * qDim]];
        float[] scores = new float[size + 64];
        scores.AsSpan((int)size).Fill(12345f);
        fixed (float* kp = k, vp = v, qp = q, sp = scores, g0 = got[0], g1 = got[1])
        {
            CpuAttention.Store(kv, kp, vp, len, 0);
            CpuAttention.Run(pool, kv, qp, g0, n, pos0, window, nHead, nKv, hd, sp, groupedDecode: true);
            CpuAttention.Run(pool, kv, qp, g1, n, pos0, window, nHead, nKv, hd, sp, groupedDecode: false);
        }
        Assert.Equal(q0, q);
        Assert.Equal(got[1], got[0]);
        Assert.All(scores.AsSpan((int)size).ToArray(), g => Assert.Equal(12345f, g));
        double[] want = Reference.Attention(q, Unpack(kv.K, kv.Format.K), Unpack(kv.V, kv.Format.V), n, pos0, nHead, nKv, hd,
            window: window);
        double worst = Enumerable.Range(0, want.Length).Max(i => Math.Abs(got[0][i] - want[i]));
        output.WriteLine($"max error {worst:E2}");
        Assert.InRange(worst, 0, 5e-6);

        float[] Unpack(byte* rows, KvFormat f)
        {
            var x = new float[len * kvDim];
            fixed (float* p = x)
            {
                for (int i = 0; i < len * nKv; i++)
                {
                    byte* head = rows + (long)i * f.HeadBytes(hd);
                    if (f.Coding == KvCoding.F16)
                    {
                        KvRows.Widen(head, p + (long)i * hd, hd, f);
                    }
                    else
                    {
                        KvRows.UnpackScalar(head, p + (long)i * hd, hd, f);
                    }
                }
            }
            return x;
        }
    }

    /// <summary>A row is its own: batches of 64, 16 and 1 tokens store the same bytes.</summary>
    [Theory]
    [InlineData("q8h")]
    [InlineData("q8h+f16")]
    public void TheRowsDoNotDependOnTheBatches(string format)
    {
        const int hd = 128, nKv = 2, n = 64;
        var rng = new Random(1);
        float[] k = QuantRandom.Floats(n * nKv * hd, rng), v = QuantRandom.Floats(n * nKv * hd, rng);
        KvLayerState[] states = [.. new[] { 64, 16, 1 }.Select(Stored)];
        Assert.Contains(states[0].K!, b => b != 0);
        Assert.All(states, s => Assert.Equal((states[0].K, states[0].V), (s.K, s.V), (a, b) =>
            a.K!.AsSpan().SequenceEqual(b.K) && a.V!.AsSpan().SequenceEqual(b.V)));

        KvLayerState Stored(int batch)
        {
            using var kv = new CpuKvLayer(n, Of(format), nKv, hd);
            fixed (float* kp = k, vp = v)
            {
                for (int pos = 0; pos < n; pos += batch)
                {
                    CpuAttention.Store(kv, kp + pos * nKv * hd, vp + pos * nKv * hd, batch, pos);
                }
            }
            return kv.Save(n);
        }
    }

    /// <summary>A head size the format cannot hold: the model keeps fp16, and a layer asked for it refuses.</summary>
    [Fact]
    public void HeadsThatDoNotDivideBy64KeepFp16()
    {
        Assert.Equal((KvFormats.Q8Head, null), (KvFormats.For(KvType.Q8, 128), KvFormats.Refusal(KvType.Q8, 128)));
        Assert.Equal((KvFormats.F16, "q8 asked: head dim 96 is not a multiple of 64"),
            (KvFormats.For(KvType.Q8, 96), KvFormats.Refusal(KvType.Q8, 96)));
        Assert.Equal((KvFormats.F16, null), (KvFormats.For(KvType.F16, 96), KvFormats.Refusal(KvType.F16, 96)));
        Assert.Throws<NotSupportedException>(() => new CpuKvLayer(8, KOnly, 1, 96));
        Assert.Throws<NotSupportedException>(() => new CpuKvLayer(8, new(KvFormat.F16, new("test", KvCoding.Q8, 32, 64)), 1, 64));
    }

    // ------------------------------------------------------------------ sessions

    private static Engine Load(string model, KvFormats kv, string? disk = null) => Engine.Load(SyntheticModels.All[model](), Options(kv, disk));

    /// <summary>The CPU's engine options of the session tests.</summary>
    internal static EngineOptions Options(KvFormats kv, string? disk = null) =>
        new EngineOptions
        {
            Context = 1024,
            Device = ComputeDevice.Cpu,
            Log = _ => { },
            PrefixCacheBytes = 64L << 20,
            PrefixCacheDiskBytes = disk is null ? 0 : 4L << 20,
            PrefixCacheDirectory = disk,
            Debug = new DebugOptions { PrefillBatch = 64, PrefixDiskWrite = DiskTriggers.SeenTwice },
        }.WithKv(kv);

    internal static int[] Tokens(int n, int seed)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => rng.Next(256)).ToArray();
    }

    internal static float[] Decode(Session s, ReadOnlySpan<int> tokens)
    {
        var logits = new List<float>();
        foreach (int t in tokens)
        {
            logits.AddRange(s.Eval([t]));
        }
        return [.. logits];
    }

    /// <summary>A saved state restored into another session, and the session itself cut back to the state's length, go on
    /// with the same logits, bit for bit. The logits stay near fp16's.</summary>
    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen3-grouped")]
    [InlineData("qwen35moe")]
    [InlineData("muse-glimmer")]
    public void ResumesBitForBit(string model) =>
        CheckResume(output, model, KvFormats.Q8Head, kv => Load(model, kv));

    internal static void CheckResume(ITestOutputHelper output, string what, KvFormats format, Func<KvFormats, Engine> load)
    {
        int[] tokens = Tokens(150, 1), next = Tokens(16, 2);
        using Engine engine = load(format);
        Assert.Equal(format, engine.Config.Kv);
        using Session s = engine.CreateSession(), restored = engine.CreateSession();
        KvRowLayout[] rows = [.. s.Kv.Layouts.Where(l => l.Kind == KvLayerKind.Kv)];
        Assert.NotEmpty(rows);
        Assert.All(rows, l => Assert.Equal((engine.Config.KRowBytes, engine.Config.VRowBytes), (l.KRowBytes, l.VRowBytes)));
        float[] last = s.Eval(tokens);
        KvCacheState state = s.Kv.Save();
        if (!s.Kv.IsRecurrent)
        {
            Assert.Equal(s.Kv.SaveBytes(tokens.Length), state.Bytes);
        }
        float[]?[] recurrent = s.Kv.SaveRecurrent();
        float[] expected = Decode(s, next);
        restored.Kv.Restore(state);
        Assert.Equal(expected, Decode(restored, next));
        s.Eval(Tokens(40, 3));
        s.Kv.Truncate(tokens.Length, recurrent);
        Assert.Equal(expected, Decode(s, next));

        using Engine fp16 = load(KvFormats.F16);
        using Session f = fp16.CreateSession();
        double error = ErrorMetrics.L2Rel(last, f.Eval(tokens));
        output.WriteLine($"{what}: {error:E2} from fp16 after {tokens.Length} tokens");
        // The synthetic hybrid's residual drowns its one attention layer: it shows nothing of q8's error.
        if (!s.Kv.IsRecurrent)
        {
            Assert.InRange(error, 1e-4, 0.1);
        }
    }

    /// <summary>A prefix on the disk comes back bit for bit, and an fp16 engine does not see it.</summary>
    [Fact]
    public void TheDiskTierKeepsTheRows() => CheckDiskTier(output, (kv, disk) => Load("qwen3", kv, disk));

    internal static void CheckDiskTier(ITestOutputHelper output, Func<KvFormats, string, Engine> load)
    {
        using var dir = new PrefixDiskDir(nameof(KvQ8CpuTests), 1L << 20);
        int[] prefix = Tokens(256, 1), second = [.. prefix, .. Tokens(50, 4)];
        float[] expected;
        using (Engine first = Open(KvFormats.Q8Head))
        {
            using Session s = first.CreateSession();
            foreach (int seed in new[] { 2, 3 })
            {
                _ = s.Generate([.. prefix, .. Tokens(60, seed)], new SamplingOptions { Temperature = 0 },
                    new GenerationOptions { MaxTokens = 1 }).ToList();
            }
            Assert.True(first.DiskStore!.Drain(TimeSpan.FromSeconds(30), now: true));
            Assert.Contains(first.DiskStore.Nodes, n => n.End == 256);
            output.WriteLine($"{first.DiskStore.Status.Bytes >> 10} KiB on the disk");
            Assert.InRange(first.DiskStore.Status.Bytes, 1, 1 << 20);
            expected = s.Sync(second, out int kept);
            Assert.Equal(256, kept);
        }
        foreach (KvFormats kv in new[] { KvFormats.F16, KvFormats.Q8Head })
        {
            using Engine again = Open(kv);
            using Session x = again.CreateSession();
            float[] logits = x.Sync(second, out int reused);
            Assert.Equal(kv == KvFormats.Q8Head ? 256 : 0, reused);
            if (reused > 0)
            {
                Assert.Equal(PrefixSource.Disk, x.LastPrefixSource);
                Assert.Equal(expected, logits);
            }
        }

        Engine Open(KvFormats kv)
        {
            Engine engine = load(kv, dir.Path);
            PrefixAnchorTests.SmallThresholds(engine);
            engine.PrefixStore!.Chain = engine.DiskStore!.Chain;
            Assert.True(engine.DiskStore.WaitReady(TimeSpan.FromSeconds(120))); // the index loads on the thread pool, which a full test run keeps busy
            engine.DiskStore.Options = new DiskTierOptions
            {
                MinDiskTokens = 128, MinDiskGainSeconds = 0, MinDiskRestoreSeconds = 0, FreeSpaceFloor = 0, FreeSpaceShare = 0,
            };
            engine.DiskStore.ReadBytesPerSecond = 2e9;
            return engine;
        }
    }

    /// <summary>A batch that reaches past the dense window takes the sparse path for all its tokens, and those below the
    /// window still select every row: over the same q8 rows they get the logits of dense attention, bit for bit.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void SparseAttentionOverEveryRowIsDenseAttention()
    {
        string path = TestModels.Require(TestModels.Qwen4Tiny);
        const int below = 64;
        int vocab = 0;
        float[] Run(bool dense)
        {
            using Engine engine = Engine.Load(path, new EngineOptions
            {
                Context = 4096, Device = ComputeDevice.Cpu, Log = _ => { },
                KvType = KvType.Q8,
                Debug = new DebugOptions
                {
                    PrefillBatch = 512, Attention = new AttentionTuning { ForceDenseQsa = dense },
                },
            });
            vocab = engine.Config.VocabSize;
            int from = engine.Config.Qwen4!.SparseFrom;
            int[] tokens = TestData.LongTokens(engine, from + below);
            using Session s = engine.CreateSession();
            s.Eval(tokens.AsSpan(0, from - below));
            return s.EvalAll(tokens.AsSpan(from - below));
        }
        float[] sparse = Run(false), dense = Run(true);
        Assert.Equal(2 * below * vocab, sparse.Length);
        Assert.Equal(0f, ErrorMetrics.MaxAbs(sparse.AsSpan(0, below * vocab), dense.AsSpan(0, below * vocab)));
        // Past the window the selection drops pools: the sparse path did run.
        Assert.True(ErrorMetrics.MaxAbs(sparse.AsSpan(below * vocab), dense.AsSpan(below * vocab)) > 1e-4f);
    }

    /// <summary>The MTP draft head keeps q8 rows as well, and drafting leaves plain greedy decoding's tokens.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void DraftingKeepsThePlainTokens()
    {
        using Engine engine = Engine.Load(TestModels.Require(TestModels.Qwen4Tiny), new EngineOptions
        {
            Context = 512, Device = ComputeDevice.Cpu, Log = _ => { },
            Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = 2 },
            KvType = KvType.Q8,
            Debug = new DebugOptions { PrefillBatch = 64 },
        });
        IMtpHead head = Assert.IsAssignableFrom<IMtpHead>(engine.Model.Mtp);
        using (KvCache cache = head.CreateCache(64))
        {
            Assert.All(cache.Layouts, l => Assert.Equal((engine.Config.KRowBytes, engine.Config.VRowBytes), (l.KRowBytes, l.VRowBytes)));
        }
        int[] prompt = TestData.LongTokens(engine, 100);
        int[] Run(int depth)
        {
            using Session s = engine.CreateSession();
            return [.. s.Generate(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 24, SpeculativeDepth = depth })
                .Select(p => p.Token).Where(t => t >= 0)];
        }
        int[] plain = Run(0);
        Assert.NotEmpty(plain);
        Assert.Equal(plain, Run(2));
    }

    /// <summary>Qwen4's sparse attention past the dense window: the first layer, whose input no cache has touched, keeps
    /// the indexer keys of fp16 and so selects the same rows; the logits stay near.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void SparseAttentionSelectsAsWithFp16()
    {
        string path = TestModels.Require(TestModels.Qwen4Tiny);
        int[]? tokens = null;
        (KvCacheState State, float[] Logits) Run(KvFormats kv)
        {
            using Engine engine = Engine.Load(path, new EngineOptions
            {
                Context = 4096, Device = ComputeDevice.Cpu, Log = _ => { },
                Debug = new DebugOptions { PrefillBatch = 512 },
            }.WithKv(kv));
            tokens ??= TestData.LongTokens(engine, engine.Config.Qwen4!.SparseFrom + 300);
            using Session s = engine.CreateSession();
            s.Eval(tokens.AsSpan(0, tokens.Length - 32));
            float[] logits = Decode(s, tokens.AsSpan(tokens.Length - 32));
            return (s.Kv.Save(), logits);
        }
        (KvCacheState f16, float[] a) = Run(KvFormats.F16);
        (KvCacheState q8, float[] b) = Run(KvFormats.Q8Head);
        int first = Enumerable.Range(0, f16.Layers.Length).First(i => f16.Layers[i].IndexPooled is not null);
        output.WriteLine($"first indexed layer {first}");
        Assert.Equal(f16.Layers[first].IndexPooled, q8.Layers[first].IndexPooled);
        LogitsDiff d = new LogitsDiff(a.Length / 32).AddAll(a, b);
        output.WriteLine(d.ToString());
        Assert.InRange(d.MeanKl, 0, 5e-2);
    }

    /// <summary>64 positions after 2K tokens of text: q8 stays near fp16 (rotated rows gave a mean KL of 4.9e-3 on the
    /// 0.6B in the simulation, docs/decisions.md).</summary>
    [SkippableTheory]
    [Trait("Category", "Model")]
    [Trait("Category", "Slow")]
    [InlineData(nameof(TestModels.Qwen3_06B))]
    [InlineData(nameof(TestModels.Qwen35_08B))]
    public void StaysNearFp16OnText(string model)
    {
        string path = TestModels.Require((string)typeof(TestModels).GetProperty(model)!.GetValue(null)!);
        const int prompt = 2048, scored = 64;
        float[] Run(KvFormats kv)
        {
            using Engine engine = Engine.Load(path, new EngineOptions
            {
                Context = 4096, Device = ComputeDevice.Cpu, Log = _ => { },
            }.WithKv(kv));
            int[] tokens = TestData.LongTokens(engine, prompt + scored);
            using Session s = engine.CreateSession();
            s.Eval(tokens.AsSpan(0, prompt));
            return s.EvalAll(tokens.AsSpan(prompt, scored));
        }
        float[] a = Run(KvFormats.F16), b = Run(KvFormats.Q8Head);
        LogitsDiff d = new LogitsDiff(a.Length / scored).AddAll(a, b);
        output.WriteLine($"{model}: {d}");
        Assert.InRange(d.MeanKl, 0, 2e-2);
        Assert.InRange(d.Top1, 0.85, 1);
    }
}
