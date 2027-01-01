using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Speculative decoding with the MTP draft head beyond the greedy depth sweep of SessionTests: which families
/// load the draft head in auto mode on each device, the draft vocabulary's fallback to the whole vocabulary, and
/// speculation with temperature sampling (reproducible per seed, and the cache it leaves is the one a plain run of
/// the same tokens leaves). Speculation across a layer rebuild is in RebuildDuringGenerationTests.</summary>
public class SpeculationTests(ITestOutputHelper output)
{
    /// <summary>Auto speculates where the family's measurements said it pays: Qwen3.5 on the GPU only, Qwen4 on both
    /// devices, nothing else; on and off override it; a model without an MTP layer never loads one.</summary>
    [Fact]
    public void AutoModeFollowsTheFamilyPerDevice()
    {
        ModelConfig withMtp = PlannerInputs.Moe30B().Config with { NextnLayers = 1 };
        var auto = new SpeculativeOptions();
        Assert.Equal(SpeculativeMode.Auto, auto.Mode);
        foreach (IModelArchitecture arch in ModelArchitectures.All)
        {
            foreach (bool gpu in new[] { false, true })
            {
                bool expected = arch.Name switch
                {
                    "Qwen3.5" => gpu,
                    "Qwen4" => true,
                    _ => false,
                };
                Assert.True(expected == arch.SpeculatesByDefault(gpu), $"{arch.Name} on the {(gpu ? "GPU" : "CPU")}");
                Assert.Equal(expected, ModelBuilder.WantsMtp(arch, withMtp, auto, gpu));
                Assert.True(ModelBuilder.WantsMtp(arch, withMtp, auto with { Mode = SpeculativeMode.On }, gpu));
                Assert.False(ModelBuilder.WantsMtp(arch, withMtp, auto with { Mode = SpeculativeMode.Off }, gpu));
                Assert.False(ModelBuilder.WantsMtp(arch, withMtp with { NextnLayers = 0 },
                    auto with { Mode = SpeculativeMode.On }, gpu));
            }
        }
    }

    /// <summary>The default options load Qwen3.5-0.8B's draft head on the GPU (SpeculationGpuTests) and not on the
    /// CPU, and the tiny Qwen4's on the CPU.</summary>
    [SkippableTheory]
    [Trait("Category", "Model")]
    [InlineData("qwen35", ComputeDevice.Cpu, false)]
    [InlineData("qwen4", ComputeDevice.Cpu, true)]
    public void AutoModeLoadsTheDraftHeadPerDevice(string model, ComputeDevice device, bool drafts)
    {
        string path = TestModels.Require(model == "qwen35" ? TestModels.Qwen35_08B : TestModels.Qwen4Tiny);
        using Engine engine = Engine.Load(path, new EngineOptions { Context = 256, Device = device, Log = _ => { } });
        Assert.True(engine.Config.NextnLayers > 0, "the model has an MTP layer");
        Assert.Equal(device, engine.Backend);
        Assert.Equal(drafts, engine.Model.Mtp is not null);
        using Session s = engine.CreateSession();
        Assert.Equal(drafts, s.Speculates);
    }

    private static Engine LoadQwen4Tiny() => Engine.Load(TestModels.Require(TestModels.Qwen4Tiny), new EngineOptions
    {
        Context = 512,
        Device = ComputeDevice.Cpu,
        Log = _ => { },
        Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = 2 },
        Debug = new DebugOptions { PrefillBatch = 64 },
    });

    /// <summary>The CPU head's catch-up rows (<see cref="IMtpHead.Fill"/>) compute only their KV: the cache is the one
    /// running the whole layer leaves, bit for bit, in batches of odd sizes, with unknown features, and past the QSA
    /// dense range (the MTP layer is a QSA layer; its pooled indexer keys are compared too).</summary>
    [SkippableTheory]
    [Trait("Category", "Model")]
    [InlineData(false)]
    [InlineData(true)]
    public void CpuHeadFillStoresTheKvOfTheWholeLayer(bool q8)
    {
        using Engine engine = Engine.Load(TestModels.Require(TestModels.Qwen4Tiny), new EngineOptions
        {
            Context = 4096,
            Device = ComputeDevice.Cpu,
            Log = _ => { },
            Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On },
            KvType = q8 ? KvType.Q8 : KvType.F16,
            Debug = new DebugOptions { PrefillBatch = 512 },
        });
        IMtpHead head = Assert.IsAssignableFrom<IMtpHead>(engine.Model.Mtp);
        Assert.Equal("cpu", head.Device);
        int sparseFrom = engine.Config.Qwen4!.SparseFrom, length = sparseFrom + 300;
        head.StoreFeatures(TestData.RandomHidden(head.MaxRows, head.FeatureWidth, 3), 0);
        var rng = new Random(9);
        int[] tokens = [.. Enumerable.Range(0, length).Select(_ => rng.Next(engine.Config.VocabSize))];
        using KvCache run = head.CreateCache(4096), fill = head.CreateCache(4096);
        for (int pos = 0, step = 0; pos < length; step++)
        {
            int rows = Math.Min(length - pos, step % 3 == 0 ? 1 : step % 3 == 1 ? 77 : head.MaxRows);
            int[] slots = [.. Enumerable.Range(0, rows).Select(i => (pos + i) % 13 == 0 ? -1 : (pos + i) % head.MaxRows)];
            head.Run(tokens.AsSpan(pos, rows), slots, run, decode: false);
            head.Fill(tokens.AsSpan(pos, rows), slots, fill);
            pos += rows;
        }
        KvCacheState a = run.Save(), b = fill.Save();
        Assert.Equal(length, b.Length);
        Assert.Equal(a.Layers.Length, b.Layers.Length);
        for (int l = 0; l < a.Layers.Length; l++)
        {
            Assert.NotNull(a.Layers[l].IndexPooled);
            Assert.Equal(a.Layers[l].K, b.Layers[l].K);
            Assert.Equal(a.Layers[l].V, b.Layers[l].V);
            Assert.Equal(a.Layers[l].IndexRaw, b.Layers[l].IndexRaw);
            Assert.Equal(a.Layers[l].IndexPooled, b.Layers[l].IndexPooled);
        }
    }

    /// <summary>Qwen4 drafts from the first 98304 tokens; text past them (Chinese, about half its tokens) switches the
    /// drafts to the whole vocabulary. The tokens stay plain greedy decoding's.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void DraftVocabularyFallsBackOnRareText()
    {
        using Engine engine = LoadQwen4Tiny();
        IMtpHead head = Assert.IsAssignableFrom<IMtpHead>(engine.Model.Mtp);
        Assert.True(head.Projection.Rows < engine.Config.VocabSize, $"{head.Projection.Rows} draft rows");
        List<int> prompt = engine.Tokenizer.Encode("内存管理的历史从固定分区开始，经过分页和分段，最后到达按需调页的虚拟内存。");
        int rare = prompt.Count(t => t >= head.Projection.Rows && engine.Tokenizer.TypeOf(t) == TokenType.Normal);
        output.WriteLine($"{prompt.Count} prompt tokens, {rare} past the {head.Projection.Rows} draft rows");
        Assert.True(rare >= MtpSpeculator.VocabularyThreshold);

        int[] Run(int depth)
        {
            using Session s = engine.CreateSession();
            return [.. s.Generate(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 16, SpeculativeDepth = depth })
                .Select(p => p.Token).Where(t => t >= 0)];
        }
        int[] plain = Run(0);
        int[] speculative = Run(2);
        Assert.True(head.Projection.WholeVocabulary);
        Assert.Equal(plain, speculative);
    }

    /// <summary>Speculation with temperature sampling (speculative sampling accepts or replaces each draft): the same
    /// seed gives the same reply, the drafts of a trained head are accepted at times, and the cache left behind
    /// (rejected rows rolled back, the recurrent states through their speculation slots) gives the logits of a fresh
    /// plain decoding of the same tokens.</summary>
    [SkippableTheory]
    [Trait("Category", "Model")]
    [InlineData("qwen35")]
    [InlineData("qwen4")]
    public void TemperatureSamplingSpeculatesAndLeavesAPlainCache(string model)
    {
        bool trained = model == "qwen35";
        string path = TestModels.Require(trained ? TestModels.Qwen35_08B : TestModels.Qwen4Tiny);
        using Engine engine = Engine.Load(path, new EngineOptions
        {
            Context = 512,
            Device = ComputeDevice.Cpu,
            Log = _ => { },
            Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = 2 },
            Debug = new DebugOptions { PrefillBatch = 64 },
        });
        Skip.If(engine.Model.Mtp is null, "no MTP layer");
        var sampling = new SamplingOptions { Temperature = 0.8f, TopK = 40, TopP = 0.95f, Seed = 1234 };
        List<int> prompt = trained
            ? engine.CreateSession().BuildChatPrompt([ChatMessage.User("Write a short poem about the sea.")], ReasoningEffort.Off).ToList()
            : engine.Tokenizer.Encode("The quick brown fox jumps over the lazy dog. The quick brown fox");

        (int[] Reply, GenerationStats Stats, float[] Next) Run()
        {
            using Session s = engine.CreateSession();
            int[] reply = [.. s.Generate(prompt, sampling, new GenerationOptions { MaxTokens = 32, RenderSpecial = false })
                .Select(p => p.Token).Where(t => t >= 0)];
            GenerationStats stats = s.LastStats;
            Assert.False(s.Kv.Speculating);
            // The cache holds the prompt and the reply, but perhaps its last token (sampled, not evaluated).
            int[] full = [.. prompt, .. reply];
            int[] cache = [.. s.Tokens];
            Assert.InRange(cache.Length, full.Length - 1, full.Length);
            Assert.Equal(full[..cache.Length], cache);
            // One token more: the cache is extended, not rewound (a recurrent model rewinds to a checkpoint).
            float[] next = s.Sync([.. full, full[^1]], out int reused);
            Assert.Equal(cache.Length, reused);
            return (reply, stats, next);
        }
        var a = Run();
        var b = Run();
        output.WriteLine($"{a.Reply.Length} tokens, {a.Stats.SpeculativeSteps} speculative steps, " +
            $"{a.Stats.AcceptedDrafts}/{a.Stats.DraftedTokens} drafts accepted");
        Assert.Equal(a.Reply, b.Reply);
        Assert.True(a.Stats.SpeculativeSteps > 0);
        if (trained)
        {
            Assert.True(a.Stats.AcceptedDrafts > 0, "a trained head's drafts are accepted at times");
        }

        // Plain decoding of the same tokens: the prompt, then one decode step per reply token.
        using Session plain = engine.CreateSession();
        plain.Sync(prompt, out _);
        float[] expected = [];
        foreach (int t in a.Reply.Append(a.Reply[^1]))
        {
            expected = plain.Eval([t]);
        }
        var d = new LogitsDiff(engine.Config.VocabSize);
        d.Add(expected, a.Next);
        output.WriteLine($"next-token logits against plain decoding: {d}");
        Assert.True(d.MaxAbs == 0, d.ToString()); // the verify rows are decode steps, bit for bit
    }
}

[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class SpeculationGpuTests(GpuFixture gpu, ITestOutputHelper output)
{
    [SkippableFact]
    public void AutoModeLoadsQwen35sDraftHeadOnTheGpu()
    {
        gpu.Require();
        new SpeculationTests(output).AutoModeLoadsTheDraftHeadPerDevice("qwen35", ComputeDevice.Gpu, drafts: true);
    }
}
