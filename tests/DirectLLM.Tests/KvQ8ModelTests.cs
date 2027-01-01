using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Models with q8 KV rows (<see cref="KvFormats.Q8Head"/>) on a device: all layers, half of them, and half with
/// the prefill stream running the others. Sliding windows are in <see cref="WindowedKvGpuChecks"/>.</summary>
public abstract class KvQ8ModelChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    private const string All = "all", Half = "half", Stream = "stream";

    /// <summary>The GPU-sized tiny Qwen4, F32 matrices: the only Qwen4 test model whose shapes the GPU takes.</summary>
    private const string Qwen4 = "qwen4-wide-f32";

    private const string Wide = "-widened";

    /// <summary>fp32 GEMMs: the int8 ones round each batch differently.</summary>
    private static readonly IReadOnlyList<KernelForce> s_fp32 = KernelSelectors.Parse("gemm-*:fp32");

    private static string PathOf(string model) => model switch
    {
        Qwen4 => TestModels.Require(TestModels.Qwen4WideF32),
        "qwen3moe-every" => SyntheticModels.Qwen3MoeEvery,
        "qwen35moe-every" => SyntheticModels.Qwen35MoeEvery,
        _ when model.EndsWith(Wide, StringComparison.Ordinal) => SyntheticModels.Widened(model[..^Wide.Length]),
        _ => SyntheticModels.All[model](),
    };

    /// <summary>The model with F32 weights of the same values (<see cref="SyntheticModels.Widened"/>), for what the CPU runs.</summary>
    private static string Widened(string model) => model == Qwen4 || model.EndsWith("-f32", StringComparison.Ordinal) ? model : model + Wide;

    private Engine Load(string model, string where, KvFormats kv, int batch = 64, string? disk = null, int context = 1024,
        SpeculativeOptions? speculative = null, TiledAttentionMode tile = TiledAttentionMode.Auto)
    {
        fixture.Require();
        EngineOptions o = KvQ8CpuTests.Options(kv, disk);
        o = o with
        {
            Context = context,
            Device = ComputeDevice.Gpu,
            AdapterIndex = fixture.AdapterIndex,
            Speculative = speculative ?? o.Speculative,
            Debug = o.Debug with { PrefillBatch = batch, Kernels = s_fp32, TiledAttention = tile },
        };
        int layers;
        using (Gguf.GgufFile f = Gguf.GgufFile.Open(PathOf(model)))
        {
            layers = ModelArchitectures.ReadConfig(f).LayerCount;
        }
        if (where != All)
        {
            o = o with
            {
                Debug = o.Debug with
                {
                    GpuLayers = layers / 2, PrefillStream = where == Stream ? PrefillStreamMode.On : PrefillStreamMode.Off,
                },
            };
        }
        Engine engine = Engine.Load(PathOf(model), o);
        Assert.Equal(where == All ? layers : layers / 2, engine.Placement!.GpuLayers);
        Assert.Equal(where == Stream, engine.Model.Owned.OfType<GpuLayerStream>().Any());
        Assert.Equal(kv, engine.Model.Owned.OfType<GpuBackend>().Single().Kernels.Paths.Kv);
        return engine;
    }

    private static Engine Cpu(string model, int context = 1024) => Engine.Load(PathOf(Widened(model)), KvQ8CpuTests.Options(KvFormats.Q8Head) with { Context = context });

    private void Near(string what, ReadOnlySpan<float> got, ReadOnlySpan<float> want, double max)
    {
        double err = ErrorMetrics.L2Rel(got, want);
        output.WriteLine($"{what}: rel err {err:E2}");
        Assert.True(err < max, $"{what}: rel err {err:E2}");
    }

    /// <summary><see cref="Near"/> by rows of <paramref name="width"/> values: half of them within
    /// <paramref name="median"/>, 95% within <paramref name="most"/>. A random MoE has a few positions that multiply
    /// any difference by hundreds, fp16 rows or not, and the error over all positions, held to 5e-2, is theirs.</summary>
    private void NearMost(string what, float[] got, float[] want, int width, double median, double most)
    {
        double[] rows = [.. Enumerable.Range(0, want.Length / width)
            .Select(i => ErrorMetrics.L2Rel(got.AsSpan(i * width, width), want.AsSpan(i * width, width))).Order()];
        double half = rows[rows.Length / 2], p95 = rows[rows.Length * 95 / 100], all = ErrorMetrics.L2Rel(got, want);
        output.WriteLine($"{what}: rows' median {half:E2}, 95% {p95:E2}, worst {rows[^1]:E2}; rel err {all:E2}");
        Assert.Equal(want.Length, got.Length);
        Assert.True(half < median && p95 < most && all < 5e-2, $"{what}: rows' median {half:E2}, 95% {p95:E2}, rel err {all:E2}");
    }

    /// <summary>A prompt and decoded tokens against the CPU, and the prompt again in small batches. What the CPU
    /// runs has F32 weights, and the MoE models use every expert, so neither its rounded activations nor a route that flips
    /// hides the error of the rows (each moves a MoE's logits by 0.2 to 0.3, with fp16 rows as well). The rows are compared too: the logits of the hybrid hardly show its one attention layer.</summary>
    [SkippableTheory]
    [InlineData("qwen3", All)]
    [InlineData("qwen3", Half)]
    [InlineData("qwen3", Stream)]
    [InlineData("qwen3-grouped", All)]
    [InlineData("granite", All)]
    [InlineData("qwen3moe-every", All)]
    [InlineData("qwen35moe-every", All)]
    [InlineData("qwen35moe-every", Half)]
    [InlineData("muse-glimmer-f32", All)]
    [InlineData("muse-glimmer-grouped-f32", Stream)]
    public void MatchesTheCpu(string model, string where)
    {
        int[] tokens = KvQ8CpuTests.Tokens(200, 1), next = KvQ8CpuTests.Tokens(8, 2);
        (float[] Logits, KvCacheState State) Run(Engine engine)
        {
            using Session s = engine.CreateSession();
            float[] logits = [.. s.EvalAll(tokens), .. KvQ8CpuTests.Decode(s, next)];
            engine.Model.FlushDevices();
            return (logits, s.Kv.Save());
        }
        string on = where == All ? model : Widened(model);
        using Engine cpu = Cpu(model), gpu = Load(on, where, KvFormats.Q8Head), small = Load(on, where, KvFormats.Q8Head, batch: 7);
        (float[] Logits, KvCacheState State) a = Run(cpu), b = Run(gpu), c = Run(small);
        int vocab = cpu.Config.VocabSize;
        NearMost("against the CPU", b.Logits, a.Logits, vocab, 3e-3, 1.5e-2);
        NearRows("against the CPU", b.State, a.State, 8e-3, 1.5e-2);
        // Small batches run another kernel than the whole prompt, about 1e-6 apart, which now and then moves an int8 a step.
        // Muse Glimmer's layers, whose windows average few keys, multiply that (RX 6800: 2e-4 in layer 1, 4e-3 in layer 7;
        // from fp16 rows 1e-5 and 1e-4), as far as the distance to the CPU, and by one kernel its batches agree within 5e-5.
        bool grows = model.StartsWith("muse-glimmer", StringComparison.Ordinal);
        NearMost("batches of 7", c.Logits, b.Logits, vocab, grows ? 3e-3 : 1e-5, grows ? 1.5e-2 : 2e-4);
        NearRows("batches of 7", c.State, b.State, grows ? 8e-3 : 1e-3, grows ? 1.5e-2 : 5e-3);

        void NearRows(string what, KvCacheState got, KvCacheState want, double median, double most)
        {
            ModelConfig config = cpu.Config;
            foreach ((int l, KvLayerState x, KvLayerState y) in got.Layers.Zip(want.Layers, (x, y) => (x, y)).Select((p, i) => (i, p.x, p.y)))
            {
                if (x.K is null)
                {
                    continue;
                }
                // A layer with a window keeps the rows its batches left it: the last ones are in both.
                NearMost($"{what}, K of layer {l}", Last(x.K, y.K!, config.Kv.K), Last(y.K!, x.K, config.Kv.K), config.KvDim, median, most);
                NearMost($"{what}, V of layer {l}", Last(x.V!, y.V!, config.Kv.V), Last(y.V!, x.V!, config.Kv.V), config.KvDim, median, most);
            }

            float[] Last(byte[] rows, byte[] other, KvFormat f) =>
                KvQuantChecks.Values(rows[^Math.Min(rows.Length, other.Length)..], f, config.HeadDim);
        }
    }

    /// <summary>With one kernel for every batch the prompt in small batches gives the logits of the whole one, far inside
    /// <see cref="MatchesTheCpu"/>'s bounds for Muse Glimmer. Grouped only from 16 tokens up: below, attn_group.hlsl cuts
    /// the keys finer, and that rounding moves int8 values a step (1.2E-3 in batches of 7, 4E-5 with fp16 rows).</summary>
    [SkippableTheory]
    [InlineData("muse-glimmer-f32", "PerHead", 7)]
    [InlineData("muse-glimmer-grouped-f32", "PerHead", 7)]
    [InlineData("muse-glimmer-grouped-f32", "Off", 20)]
    public void OneKernelGivesTheSameInSmallBatches(string model, string mode, int small)
    {
        int[] tokens = KvQ8CpuTests.Tokens(200, 1), next = KvQ8CpuTests.Tokens(8, 2);
        int vocab = 0;
        float[] Run(int batch)
        {
            using Engine engine = Load(model, All, KvFormats.Q8Head, batch, tile: Enum.Parse<TiledAttentionMode>(mode));
            GpuKernels kernels = engine.Model.Owned.OfType<GpuBackend>().Single().Kernels;
            ModelConfig c = engine.Config;
            Assert.False(kernels.UsesTiledAttention(batch, 0, c.HeadCount, c.HeadCountKv, c.HeadDim));
            Assert.Equal(mode == "Off", kernels.UsesGroupedAttention(c.HeadCount, c.HeadCountKv, c.HeadDim));
            vocab = c.VocabSize;
            using Session s = engine.CreateSession();
            return [.. s.EvalAll(tokens), .. KvQ8CpuTests.Decode(s, next)];
        }
        float[] whole = Run(256);
        NearMost($"batches of {small}, {mode}", Run(small), whole, vocab, 1e-5, 1e-4);
    }

    /// <summary>A saved state in another session and a session cut back to it go on bit for bit
    /// (<see cref="KvQ8CpuTests.ResumesBitForBit"/>).</summary>
    [SkippableTheory]
    [InlineData("qwen3", All, "q8h")]
    [InlineData("qwen3", All, "q8h+f16")]
    [InlineData("qwen3", All, "f16+q8h")]
    [InlineData("qwen3", Stream, "q8h")]
    [InlineData("qwen3-grouped", All, "q8h")]
    [InlineData("qwen35moe", All, "q8h")]
    [InlineData("qwen35moe", Half, "q8h")]
    [InlineData("muse-glimmer", All, "q8h")]
    public void ResumesBitForBit(string model, string where, string format) =>
        KvQ8CpuTests.CheckResume(output, $"{model} {format} {where}", KvQ8CpuTests.Of(format), kv => Load(model, where, kv));

    /// <summary>The rows of a GPU cache in the caches of the CPU and of a half-offloaded model (layers a rebuild moves),
    /// and back: the next tokens' logits stay those of the session they came from.</summary>
    [SkippableTheory]
    [InlineData("qwen3")]
    [InlineData("qwen35moe-every")]
    public void TheRowsMoveBetweenDevices(string model)
    {
        int[] tokens = KvQ8CpuTests.Tokens(150, 1), next = KvQ8CpuTests.Tokens(8, 2);
        using Engine gpu = Load(model, All, KvFormats.Q8Head), half = Load(Widened(model), Half, KvFormats.Q8Head), cpu = Cpu(model);
        using Session s = gpu.CreateSession();
        s.Eval(tokens);
        gpu.Model.FlushDevices();
        KvCacheState state = s.Kv.Save();
        float[] expected = KvQ8CpuTests.Decode(s, next);
        foreach ((string name, Engine engine) in new[] { ("half", half), ("cpu", cpu) })
        {
            using Session t = engine.CreateSession();
            engine.Model.FlushDevices(); // a new recurrent layer records the zeroing of its state
            t.Kv.Restore(state);
            KvCacheState back = t.Kv.Save();
            foreach ((KvLayerState a, KvLayerState b) in state.Layers.Zip(back.Layers))
            {
                Assert.Equal(a.K, b.K);
                Assert.Equal(a.V, b.V);
            }
            Near(name, KvQ8CpuTests.Decode(t, next), expected, 1e-3);
        }
    }

    /// <summary>A rebuild with the layers where they were keeps the session bit for bit.</summary>
    [SkippableTheory]
    [InlineData("qwen3")]
    [InlineData("qwen35moe")]
    public void ARebuildKeepsTheRows(string model)
    {
        int[] tokens = KvQ8CpuTests.Tokens(100, 1), next = KvQ8CpuTests.Tokens(8, 2);
        using var vram = new FixedVram();
        using Engine engine = Load(model, All, KvFormats.Q8Head);
        float[] Run(bool rebuild)
        {
            using Session s = engine.CreateSession();
            s.Sync(tokens, out _);
            if (rebuild)
            {
                using (engine.Gate.Enter())
                {
                    engine.RebuildLayers(false, 0, "test");
                }
                Assert.Equal(tokens.Length, s.Kv.Length);
                Assert.Equal(KvFormats.Q8Head, engine.Model.Owned.OfType<GpuBackend>().Single().Kernels.Paths.Kv);
            }
            return KvQ8CpuTests.Decode(s, next);
        }
        Assert.Equal(Run(false), Run(true));
    }

    /// <summary>An image in the prompt: its rows and the text's after it take M-RoPE angles, from a table of the batch's
    /// positions. In one batch and cut inside the image, against the CPU.</summary>
    [SkippableFact]
    public void ImagePositionsMatchTheCpu()
    {
        int[] tokens = KvQ8CpuTests.Tokens(120, 1), next = KvQ8CpuTests.Tokens(8, 2);
        float[] Run(Engine engine, bool image)
        {
            Assert.NotNull(engine.Config.RopeSections);
            var media = new PromptMedia(image
                ? [new MediaSpan(40, 8, 5, 7, () => QuantRandom.Floats(40 * engine.Config.EmbeddingLength, new Random(3), 0.05f))]
                : []);
            int vocab = engine.Config.VocabSize;
            var logits = new float[tokens.Length * vocab];
            using Session s = engine.CreateSession();
            engine.Model.ForwardInto(tokens, s.Kv, logits, allLogits: true, default, decode: false, sink: null, media, 0);
            Assert.Equal(image ? tokens.Length - 40 + 8 : tokens.Length, s.Kv.NextPosition);
            return [.. logits, .. KvQ8CpuTests.Decode(s, next)];
        }
        const string model = "qwen35moe-every"; // (MatchesTheCpu)
        using Engine cpu = Cpu(model), gpu = Load(model, All, KvFormats.Q8Head), small = Load(model, All, KvFormats.Q8Head, batch: 25);
        float[] a = Run(cpu, true), b = Run(gpu, true), c = Run(small, true);
        Near("against the CPU", b, a, 1.5e-2);
        Near("batches of 25", c, b, 5e-3);
        Assert.True(ErrorMetrics.L2Rel(Run(gpu, false), b) > 0.1, "the image changes the logits");
    }

    /// <summary>Qwen4 past the dense window (QSA): prompt batches and decoded tokens over each token's selected cells,
    /// against the CPU, and the prompt in small batches; with an image before the window's end, whose M-RoPE table the
    /// selection and the attention share.</summary>
    [SkippableTheory]
    [Trait("Category", "Model")]
    [InlineData(false)]
    [InlineData(true)]
    public void SparseAttentionMatchesTheCpu(bool image)
    {
        fixture.Require();
        string path = PathOf(Qwen4);
        using Engine cpu = Cpu(Qwen4, 4096), gpu = Load(Qwen4, All, KvFormats.Q8Head, batch: 512, context: 4096),
            small = Load(Qwen4, All, KvFormats.Q8Head, batch: 48, context: 4096);
        Skip.If(image && cpu.Config.RopeSections is null, $"{path} has no M-RoPE sections");
        int dense = cpu.Config.Qwen4!.SparseFrom;
        int[] tokens = TestData.LongTokens(cpu, dense + 110);
        // The last batch holds the scored rows: the logits of the whole prompt would take gigabytes.
        (float[] Prompt, float[] Steps) Run(Engine engine)
        {
            PromptMedia? media = image
                ? new PromptMedia([new MediaSpan(dense - 60, 8, 6, 7, () => QuantRandom.Floats(48 * engine.Config.EmbeddingLength, new Random(3), 0.05f))])
                : null;
            int vocab = engine.Config.VocabSize, head = dense + 62;
            using Session s = engine.CreateSession();
            engine.Model.ForwardInto(tokens.AsSpan(0, head), s.Kv, new float[vocab], false, default, false, null, media, 0);
            var logits = new float[40 * vocab];
            engine.Model.ForwardInto(tokens.AsSpan(head, 40), s.Kv, logits, true, default, false, null, media, head);
            return (logits, KvQ8CpuTests.Decode(s, tokens.AsSpan(head + 40)));
        }
        (float[] Prompt, float[] Steps) a = Run(cpu), b = Run(gpu), c = Run(small);
        Compare("prompt against the CPU", a.Prompt, b.Prompt);
        Compare("decode against the CPU", a.Steps, b.Steps);
        Compare("prompt in batches of 48", b.Prompt, c.Prompt);
        Compare("decode after batches of 48", b.Steps, c.Steps);

        void Compare(string what, float[] x, float[] y)
        {
            LogitsDiff d = new LogitsDiff(cpu.Config.VocabSize).AddAll(x, y);
            output.WriteLine($"{what}: {d}");
            // fp16 rows: below 1e-7. A selected pool that differs is what moves q8's.
            Assert.True(d.MeanKl < 1e-5, $"{what}: {d}");
        }
    }

    /// <summary>The draft head's cache has the model's rows: greedy replies with drafts are those without, and the cache
    /// they leave is a plain one. The head's weights are random and nothing it drafts is accepted, so a second reply
    /// gets the first one's tokens as drafts, every fifth wrong: steps that keep both drafts, one or none.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void TheDraftHeadSpeculates()
    {
        fixture.Require();
        using Engine engine = Load(Qwen4, All, KvFormats.Q8Head, speculative: new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = 2 });
        Assert.NotNull(engine.Model.Mtp);
        List<int> prompt = engine.Tokenizer.Encode("The quick brown fox jumps over the lazy dog. The quick brown fox");
        (int[] Reply, GenerationStats Stats, float[] Next) Run()
        {
            using Session s = engine.CreateSession();
            int[] tokens = [.. s.Generate(prompt, new SamplingOptions { Temperature = 0 },
                new GenerationOptions { MaxTokens = 32, RenderSpecial = false }).Select(p => p.Token).Where(t => t >= 0)];
            GenerationStats stats = s.LastStats;
            output.WriteLine($"{tokens.Length} tokens, {stats.SpeculativeSteps} speculative steps, {stats.AcceptedDrafts}/{stats.DraftedTokens} drafts accepted");
            Assert.True(stats.SpeculativeSteps > 0);
            Assert.False(s.Kv.Speculating);
            int[] all = [.. prompt, .. tokens];
            float[] logits = s.Sync([.. all, all[^1]], out int reused);
            Assert.InRange(reused, all.Length - 1, all.Length);
            return (tokens, stats, logits);
        }
        (int[] reply, _, float[] next) = Run();
        int[] full = [.. prompt, .. reply];
        int vocab = engine.Config.VocabSize;
        MtpSpeculator.DraftForTest.Value = p => p >= full.Length ? 0 : p % 5 == 0 ? (full[p] + 1) % vocab : full[p];
        try
        {
            (int[] Reply, GenerationStats Stats, float[] Next) drafted = Run();
            Assert.Equal(reply, drafted.Reply);
            Assert.InRange(drafted.Stats.AcceptedDrafts, 8, drafted.Stats.DraftedTokens - 1);
            Near("after accepted drafts", drafted.Next, next, 1e-3);
        }
        finally
        {
            MtpSpeculator.DraftForTest.Value = null;
        }

        using Session plain = engine.CreateSession();
        float[] logits = plain.Eval(prompt.ToArray());
        foreach (int t in reply)
        {
            Assert.Equal(t, Array.IndexOf(logits, logits.Max()));
            logits = plain.Eval([t]);
        }
        Near("after the reply", next, plain.Eval([full[^1]]), 1e-3);
    }

    /// <summary>A prefix on the disk comes back bit for bit into VRAM, and an fp16 engine does not see it.</summary>
    [SkippableFact]
    public void TheDiskTierKeepsTheRows()
    {
        fixture.Require();
        KvQ8CpuTests.CheckDiskTier(output, (kv, disk) => Load("qwen3", All, kv, disk: disk));
    }
}

/// <summary><see cref="KvQ8ModelChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class KvQ8ModelGpuTests(GpuFixture fixture, ITestOutputHelper output) : KvQ8ModelChecks(fixture, output);

/// <summary><see cref="KvQ8ModelChecks"/> on WARP (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class KvQ8ModelWarpTests(WarpFixture fixture, ITestOutputHelper output) : KvQ8ModelChecks(fixture, output);
