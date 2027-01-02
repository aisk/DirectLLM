using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Synthetic long prompts for the prefix cache's tests: ids from a range every test model has as ordinary
/// tokens, with the chat template's end-of-turn token where a test puts a template mark.</summary>
internal static class LongPrompts
{
    /// <summary><paramref name="count"/> ids from a seeded generator, none of them an end-of-turn token.</summary>
    public static int[] Random(Engine engine, int seed, int count)
    {
        var rng = new Random(seed);
        int top = Math.Min(engine.Config.VocabSize, 20_000);
        var ids = new int[count];
        for (int i = 0; i < count; i++)
        {
            int t;
            do
            {
                t = rng.Next(200, top);
            }
            while (engine.TurnEndTokens.Contains(t));
            ids[i] = t;
        }
        return ids;
    }

    /// <summary>A "system block" of <paramref name="count"/> ids that ends with the end-of-turn token.</summary>
    public static int[] SystemBlock(Engine engine, int seed, int count)
    {
        int[] ids = Random(engine, seed, count);
        ids[^1] = engine.TurnEndTokens.First();
        return ids;
    }

    /// <summary><paramref name="tokens"/> with an image of <paramref name="grid"/> x <paramref name="grid"/> tokens at
    /// <paramref name="start"/>: random features, the same for the same <paramref name="key"/>.</summary>
    public static Prompt WithImage(Engine engine, int[] tokens, int start, int grid, ulong key)
    {
        var rng = new Random((int)key);
        float[] rows = [.. Enumerable.Range(0, grid * grid * engine.Config.EmbeddingLength).Select(_ => rng.NextSingle() - 0.5f)];
        return new Prompt(tokens, new PromptMedia([new MediaSpan(start, grid, grid, key, () => rows)]));
    }
}

/// <summary>Anchors (docs/design-prefix-cache.md, "Anchors") on the hybrid models: copies of the recurrent
/// states taken at template marks, on the grid and at wanted positions, so another conversation on the same prefix
/// resumes there instead of at 0. Run on the tiny Qwen4 (CPU); the GPU models are in
/// <see cref="PrefixAnchorGpuTests"/>.</summary>
[Trait("Category", "Model")]
public class PrefixAnchorTests(ITestOutputHelper output)
{
    /// <summary>Loads <paramref name="model"/>: a property of <see cref="TestModels"/> (skips when its file is missing)
    /// or a name in <see cref="SyntheticModels.All"/>.</summary>
    internal static Engine Load(string model, ComputeDevice device, int context = 4096, string? diskDir = null,
        long? diskBytes = 0, DebugOptions? debug = null, SpeculativeMode speculative = SpeculativeMode.Off)
    {
        if (device == ComputeDevice.Gpu)
        {
            GpuGate.Require();
        }
        string path = typeof(TestModels).GetProperty(model) is { } real
            ? TestModels.Require((string)real.GetValue(null)!)
            : SyntheticModels.All[model]();
        return Engine.Load(path, new EngineOptions
        {
            Context = context,
            Device = device,
            Log = _ => { },
            PrefixCacheBytes = 2L << 30,
            PrefixCacheDiskBytes = diskBytes,
            PrefixCacheDirectory = diskDir,
            Speculative = new SpeculativeOptions { Mode = speculative },
            Debug = debug ?? new DebugOptions { PrefillBatch = 64, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32") },
        });
    }

    /// <summary>Replaces the engine's store with one whose thresholds fit test prompts of a few thousand tokens, and
    /// which keeps no RAM reserve (another program's use of it would refuse the parks).</summary>
    internal static void SmallThresholds(Engine engine) =>
        engine.PrefixStore = new PrefixStore(2L << 30,
            new PrefixCacheOptions { MinParkTokens = 16, MinRestoreGain = 64, ContinuationSlack = 8, CommitReserve = 0 })
        {
            Chain = engine.PrefixStore!.Chain,
            Identity = engine.PrefixStore.Identity,
        };

    /// <summary>A second conversation on the same system block diverges after it: the live state resumes at the
    /// anchor taken at the block's end (snapped to a block boundary), bit for bit as a fresh prefill of the same
    /// prompt, and the first conversation is parked with the anchor.</summary>
    [SkippableFact]
    public void ASecondConversationResumesAtTheSystemAnchor() =>
        SecondConversationResumesAtTheSystemAnchor(output, nameof(TestModels.Qwen4Tiny), ComputeDevice.Cpu, null);

    internal static void SecondConversationResumesAtTheSystemAnchor(ITestOutputHelper output, string model,
        ComputeDevice device, DebugOptions? debug)
    {
        using Engine engine = Load(model, device, debug: debug);
        Assert.Equal(debug?.SuperBatchTokens ?? 0, engine.Model.SuperBatchTokens);
        SmallThresholds(engine);
        int[] sys = LongPrompts.SystemBlock(engine, 1, 1500);
        int[] a = [.. sys, .. LongPrompts.Random(engine, 2, 600)];
        int[] b = [.. sys, .. LongPrompts.Random(engine, 3, 700)];
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        PrefixAnchor anchor = Assert.Single(engine.PrefixStore!.Anchors);
        Assert.Equal(1280, anchor.Position);
        Assert.Equal(AnchorKind.Mark, anchor.Kind);
        float[] resumed = s.Sync(b, out int reused);
        output.WriteLine($"{model} {device}: reused {reused} of {b.Length}");
        Assert.Equal(1280, reused);
        Assert.Equal(PrefixSource.Live, s.LastPrefixSource);
        PrefixEntry parked = Assert.Single(engine.PrefixStore.Entries);
        Assert.Contains(anchor, parked.Snapshot.Anchors);
        // A fresh prefill with an empty store (the parked conversation would be restored at its anchor otherwise),
        // split at the same mark.
        SmallThresholds(engine);
        using Session fresh = engine.CreateSession();
        float[] expected = fresh.Sync(b, out int freshReused);
        Assert.Equal(0, freshReused);
        Assert.Equal(expected, resumed);
    }

    /// <summary>Three conversations share 2000 tokens without a mark: the second finds the KV but no anchor near the
    /// divergence, so it wants one there and its prefill takes it; the third resumes at it.</summary>
    [SkippableFact]
    public void AWantedAnchorIsTakenOnTheSecondDivergenceAndUsedOnTheThird() =>
        WantedAnchorIsTakenOnTheSecondDivergenceAndUsedOnTheThird(output, nameof(TestModels.Qwen4Tiny),
            ComputeDevice.Cpu, null);

    internal static void WantedAnchorIsTakenOnTheSecondDivergenceAndUsedOnTheThird(ITestOutputHelper output,
        string model, ComputeDevice device, DebugOptions? debug)
    {
        using Engine engine = Load(model, device, debug: debug);
        SmallThresholds(engine);
        int[] shared = LongPrompts.Random(engine, 4, 2000);
        int[] c1 = [.. shared, .. LongPrompts.Random(engine, 5, 300)];
        int[] c2 = [.. shared, .. LongPrompts.Random(engine, 6, 300)];
        int[] c3 = [.. shared, .. LongPrompts.Random(engine, 7, 300)];
        using Session s = engine.CreateSession();
        s.Sync(c1, out _);
        Assert.Empty(engine.PrefixStore!.Anchors);
        s.Sync(c2, out int reused2);
        Assert.Equal(0, reused2);
        PrefixAnchor wanted = Assert.Single(engine.PrefixStore.Anchors, a => a.Kind == AnchorKind.Wanted);
        Assert.Equal(1792, wanted.Position);
        float[] resumed = s.Sync(c3, out int reused3);
        output.WriteLine($"{model} {device}: reused {reused2}, then {reused3}");
        Assert.Equal(1792, reused3);
        using Session fresh = engine.CreateSession();
        float[] expected = fresh.Sync(c3, out _);
        float diff = expected.Zip(resumed).Max(p => MathF.Abs(p.First - p.Second));
        Assert.True(diff < (device == ComputeDevice.Gpu ? 2e-2f : 2e-3f), $"max |logit diff| {diff}");
    }

    /// <summary>A parked conversation carries its anchors: a later prompt that shares only its first 5000 tokens
    /// restores it at the grid anchor at 4096 (the ring's checkpoints are all near its end), and the anchors count
    /// against the RAM budget.</summary>
    [SkippableFact]
    public void AParkedConversationResumesAtItsGridAnchor()
    {
        using Engine engine = Load(nameof(TestModels.Qwen4Tiny), ComputeDevice.Cpu, context: 8192);
        SmallThresholds(engine);
        int[] a = [.. LongPrompts.SystemBlock(engine, 8, 1500), .. LongPrompts.Random(engine, 9, 4500)];
        int[] other = LongPrompts.Random(engine, 10, 300);
        int[] a2 = [.. a[..5000], .. LongPrompts.Random(engine, 11, 200)];
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        PrefixStore store = engine.PrefixStore!;
        Assert.Equal([1280, 4096], store.Anchors.Select(x => x.Position).Order());
        Assert.Equal(AnchorKind.Grid, store.Anchors.Single(x => x.Position == 4096).Kind);
        Assert.True(store.AnchorBytes > 0);
        Assert.Equal(store.AnchorBytes, store.Bytes);
        s.Sync(other, out _);
        PrefixEntry parked = Assert.Single(store.Entries);
        Assert.Equal([1280, 4096], parked.Snapshot.Anchors.Select(x => x.Position));
        Assert.Equal(parked.Snapshot.Bytes + store.AnchorBytes, store.Bytes);
        s.Sync(a2, out int reused);
        Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
        Assert.Equal(4096, reused);
    }

    /// <summary>A KV-only model takes no anchors (every position is a restore point).</summary>
    [SkippableFact]
    public void AKvOnlyModelTakesNone()
    {
        using Engine engine = Load(nameof(TestModels.Qwen3_06B), ComputeDevice.Cpu, context: 4096);
        SmallThresholds(engine);
        using Session s = engine.CreateSession();
        s.Sync([.. LongPrompts.SystemBlock(engine, 1, 1500), .. LongPrompts.Random(engine, 2, 100)], out _);
        Assert.Empty(engine.PrefixStore!.Anchors);
    }

    /// <summary>The template marks are the positions after each end-of-turn token; anchors go at the first and at
    /// the one before the final turn.</summary>
    [Fact]
    public void TemplateMarksAreTheTurnEnds()
    {
        int[] marks = TemplateMarks.Find([5, 9, 1, 9, 2, 3, 9, 4, 9], new HashSet<int> { 9 });
        Assert.Equal([2, 4, 7, 9], marks);
        Assert.Equal([2, 7], TemplateMarks.AnchorMarks(marks));
        Assert.Equal([2], TemplateMarks.AnchorMarks([2, 4]));
        Assert.Empty(TemplateMarks.Find([1, 2, 3], new HashSet<int>()));
    }
}

/// <summary><see cref="PrefixAnchorTests"/>' scenarios on the GPU-sized tiny Qwen4 and Qwen3.5-0.8B, in batches and
/// in super-batches of 8 batches (<see cref="DebugOptions.SuperBatchTokens"/>): the batches end at the anchors as in
/// batch-major order, so the anchors and the logits are the same.</summary>
[Collection("gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Gpu")]
public class PrefixAnchorGpuTests(ITestOutputHelper output)
{
    public static TheoryData<string> Models => [nameof(TestModels.Qwen4Wide), nameof(TestModels.Qwen35_08B)];

    private static DebugOptions SuperBatch => new() { PrefillBatch = 64, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32"), SuperBatchTokens = 512 };

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void ASecondConversationResumesAtTheSystemAnchor(string model) =>
        PrefixAnchorTests.SecondConversationResumesAtTheSystemAnchor(output, model, ComputeDevice.Gpu, null);

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void AWantedAnchorIsTakenOnTheSecondDivergenceAndUsedOnTheThird(string model) =>
        PrefixAnchorTests.WantedAnchorIsTakenOnTheSecondDivergenceAndUsedOnTheThird(output, model, ComputeDevice.Gpu,
            null);

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void ASecondConversationResumesAtTheSystemAnchorInSuperBatches(string model) =>
        PrefixAnchorTests.SecondConversationResumesAtTheSystemAnchor(output, model, ComputeDevice.Gpu, SuperBatch);

    [SkippableTheory]
    [MemberData(nameof(Models))]
    public void AWantedAnchorIsTakenInSuperBatches(string model) =>
        PrefixAnchorTests.WantedAnchorIsTakenOnTheSecondDivergenceAndUsedOnTheThird(output, model, ComputeDevice.Gpu,
            SuperBatch);
}