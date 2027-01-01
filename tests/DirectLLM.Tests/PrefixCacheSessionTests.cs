using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The prefix cache on a real session (docs/design-prefix-cache.md, "Parked conversations"): a conversation A,
/// another prompt B, then A's next turn. The restored state must give the logits and tokens of an uninterrupted A bit
/// for bit on the same placement, reuse as much, and be marked restored. Run per model and device by
/// <see cref="SessionTests"/> (Qwen3.5 and Qwen4, with the MTP draft head) and <see cref="PrefixCacheKvTests"/>
/// (Qwen3, KV only).</summary>
internal static class PrefixCacheScenarios
{
    /// <summary>Replaces the engine's store with one whose thresholds fit short test prompts, and which keeps no
    /// RAM reserve (another program's use of it would refuse the parks), until disposed.</summary>
    public static IDisposable SmallStore(Engine engine, int maxEntries = 16)
    {
        PrefixStore? before = engine.PrefixStore;
        engine.PrefixStore = new PrefixStore(1L << 30,
            new PrefixCacheOptions { MinParkTokens = 16, MinRestoreGain = 8, ContinuationSlack = 8, MaxEntries = maxEntries, CommitReserve = 0 });
        return new Undo(() => engine.PrefixStore = before);
    }

    private sealed class Undo(Action undo) : IDisposable
    {
        public void Dispose() => undo();
    }

    private const string TextA =
        "The history of memory management in operating systems begins with fixed partitions, moves through paging " +
        "and segmentation, and arrives at virtual memory with demand paging.";

    private const string TextB = "Write a short title for this conversation, in five words or fewer, without quotes.";

    private const string TextC =
        "A lighthouse keeper on a remote island keeps a logbook of every ship that passes, the weather of each day " +
        "and the birds that rest on the rail of the lamp room.";

    public static (List<int> A, List<int> A2, List<int> B, List<int> C) Prompts(Engine engine)
    {
        List<int> a = engine.Tokenizer.Encode(TextA, parseSpecial: false, addBos: false);
        List<int> a2 = [.. a, .. engine.Tokenizer.Encode(" Which of these came first, and why?", parseSpecial: false, addBos: false)];
        List<int> b = engine.Tokenizer.Encode(TextB, parseSpecial: false, addBos: false);
        List<int> c = engine.Tokenizer.Encode(TextC, parseSpecial: false, addBos: false);
        Assert.NotEqual(a[0], b[0]);
        Assert.NotEqual(a[0], c[0]);
        return (a, a2, b, c);
    }

    private static readonly GenerationOptions Greedy8 = new() { MaxTokens = 8, RenderSpecial = true };

    private static int[] Generate(Session s, IReadOnlyList<int> prompt) =>
        s.Generate(prompt, SamplingOptions.Greedy, Greedy8).Select(p => p.Token).ToArray();

    /// <summary>A, B, then A2 (A plus a new turn): the logits of A2's prefill and the greedy tokens after it equal an
    /// uninterrupted A, A2; the reuse is the same, and the statistics say restored.</summary>
    public static void RestoresAConversationBitForBit(Engine engine, ITestOutputHelper output)
    {
        (List<int> a, List<int> a2, List<int> b, _) = Prompts(engine);
        using Session s = engine.CreateSession();
        float[] expected;
        int expectedReuse;
        using (SmallStore(engine))
        {
            s.Clear();
            s.Sync(a, out _);
            expected = s.Sync(a2, out expectedReuse);
            Assert.Empty(engine.PrefixStore!.Entries);
        }
        using (SmallStore(engine))
        {
            s.Clear();
            s.Sync(a, out _);
            s.Sync(b, out int reusedB);
            Assert.Equal(0, reusedB);
            Assert.Equal(a.Count, Assert.Single(engine.PrefixStore!.Entries).Snapshot.Length);
            float[] restored = s.Sync(a2, out int reused);
            output.WriteLine($"A {a.Count}, A2 {a2.Count}, B {b.Count} tokens; reused {reused} (uninterrupted {expectedReuse})");
            Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
            Assert.Equal(expectedReuse, reused);
            Assert.Equal(expected, restored);
            Assert.Equal(a2, s.Tokens);
        }
        int[] expectedTokens;
        using (SmallStore(engine))
        {
            s.Clear();
            s.Sync(a, out _);
            expectedTokens = Generate(s, a2);
        }
        using (SmallStore(engine))
        {
            s.Clear();
            s.Sync(a, out _);
            s.Sync(b, out _);
            int[] tokens = Generate(s, a2);
            Assert.Equal(expectedTokens, tokens);
            GenerationStats st = s.LastStats;
            Assert.Equal(PrefixSource.Restored, st.PrefixSource);
            Assert.Equal(expectedReuse, st.ReusedTokens);
            Assert.Equal(expectedReuse, st.RestoredTokens);
            Assert.True(st.RestoredBytes > 0);
            Assert.True(st.SwapSeconds > 0);
        }
    }

    /// <summary>A with a reply, B, then a turn that keeps A but not the reply: the restored state resumes where the live
    /// one would (a recurrent model: the checkpoint at the end of A's prompt, below the entry's length).</summary>
    public static void RestoresBelowTheEntrysLength(Engine engine, ITestOutputHelper output)
    {
        (List<int> a, List<int> a2, List<int> b, _) = Prompts(engine);
        using Session s = engine.CreateSession();
        float[] expected;
        int expectedReuse;
        using (SmallStore(engine))
        {
            s.Clear();
            Generate(s, a);
            expected = s.Sync(a2, out expectedReuse);
        }
        using (SmallStore(engine))
        {
            s.Clear();
            Generate(s, a);
            int replied = s.Kv.Length;
            s.Sync(b, out _);
            PrefixEntry entry = Assert.Single(engine.PrefixStore!.Entries);
            Assert.Equal(replied, entry.Snapshot.Length);
            Assert.Equal(a.Count, entry.Snapshot.PromptLength);
            float[] restored = s.Sync(a2, out int reused);
            output.WriteLine($"A {a.Count} + reply = {replied}; A2 {a2.Count}; reused {reused} (uninterrupted {expectedReuse})");
            Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
            Assert.Equal(expectedReuse, reused);
            Assert.Equal(expected, restored);
        }
    }

    /// <summary>Three conversations in rotation in a store that holds two: the least recently used one is evicted,
    /// never the one being restored.</summary>
    public static void RotatesThreeConversationsUnderABudgetOfTwo(Engine engine, ITestOutputHelper output)
    {
        (List<int> a, List<int> a2, List<int> b, List<int> c) = Prompts(engine);
        List<int> b2 = [.. b, .. engine.Tokenizer.Encode(" Keep it short.", parseSpecial: false, addBos: false)];
        List<int> c2 = [.. c, .. engine.Tokenizer.Encode(" What did the keeper see?", parseSpecial: false, addBos: false)];
        using Session s = engine.CreateSession();
        using (SmallStore(engine, maxEntries: 2))
        {
            PrefixStore store = engine.PrefixStore!;
            s.Clear();
            s.Sync(a, out _);
            s.Sync(b, out _);
            s.Sync(c, out _);
            Assert.Equal(2, store.Count); // A and B parked
            s.Sync(a2, out int reusedA);
            Assert.Equal(PrefixSource.Restored, s.LastPrefixSource); // C parked, B (least recently used) evicted
            Assert.True(store.Count <= 2);
            s.Sync(b2, out int reusedB);
            Assert.NotEqual(PrefixSource.Restored, s.LastPrefixSource);
            Assert.Equal(0, reusedB);
            s.Sync(c2, out int reusedC);
            Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
            Assert.True(store.Count <= 2);
            output.WriteLine($"reused A {reusedA}, B {reusedB}, C {reusedC}");
            Assert.True(reusedA >= a.Count - Session.RecurrentCheckpointTail);
            Assert.True(reusedC >= c.Count - Session.RecurrentCheckpointTail);
        }
    }

    /// <summary>cache_prompt false reads the whole prompt, but the conversation it replaces is parked, and comes
    /// back.</summary>
    public static void CachePromptFalseStillParks(Engine engine)
    {
        (List<int> a, List<int> a2, List<int> b, _) = Prompts(engine);
        using Session s = engine.CreateSession();
        using (SmallStore(engine))
        {
            s.Clear();
            s.Sync(a, out _);
            s.Generate(b, SamplingOptions.Greedy, Greedy8 with { CachePrompt = false }).ToList();
            Assert.Equal(0, s.LastStats.ReusedTokens);
            Assert.Equal(a.Count, s.LastStats.ParkedTokens);
            s.Sync(a2, out int reused);
            Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
            Assert.True(reused >= a.Count - Session.RecurrentCheckpointTail);
        }
    }
}

/// <summary>The prefix cache on Qwen3-0.6B (KV only, no recurrent state) on the CPU (the GPU in
/// <see cref="PrefixCacheKvGpuTests"/>); the recurrent families run the same scenarios in
/// <see cref="SessionTests"/>.</summary>
[Trait("Category", "Model")]
public class PrefixCacheKvTests(ITestOutputHelper output)
{
    internal static Engine Load(ComputeDevice device, long? prefixCache = null, int context = 512, bool kvFirst = true) =>
        Engine.Load(TestModels.Require(TestModels.Qwen3_06B), new EngineOptions
        {
            Context = context,
            Device = device,
            Log = _ => { },
            PrefixCacheBytes = prefixCache,
            KvFirst = kvFirst,
            Debug = new DebugOptions { PrefillBatch = 64 },
        });

    [SkippableFact]
    public void RestoresAConversationBitForBit()
    {
        using Engine engine = Load(ComputeDevice.Cpu);
        PrefixCacheScenarios.RestoresAConversationBitForBit(engine, output);
        PrefixCacheScenarios.RestoresBelowTheEntrysLength(engine, output);
    }

    [SkippableFact]
    public void RotatesThreeConversationsUnderABudgetOfTwo()
    {
        using Engine engine = Load(ComputeDevice.Cpu);
        PrefixCacheScenarios.RotatesThreeConversationsUnderABudgetOfTwo(engine, output);
        PrefixCacheScenarios.CachePromptFalseStillParks(engine);
    }

    /// <summary>--prefix-cache off without KV first: no store, and a conversation replaced by another prompt is read again.</summary>
    [SkippableFact]
    public void OffReusesNothingAfterAnotherPrompt()
    {
        using Engine engine = Load(ComputeDevice.Cpu, prefixCache: 0, kvFirst: false);
        Assert.Null(engine.PrefixStore);
        Assert.Null(engine.PrefixCacheStatus);
        (List<int> a, List<int> a2, List<int> b, _) = PrefixCacheScenarios.Prompts(engine);
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        s.Sync(b, out _);
        s.Sync(a2, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(PrefixSource.None, s.LastPrefixSource);
    }

    /// <summary>The automatic budget is a planned figure; a given one is taken as it is.</summary>
    [SkippableFact]
    public void TheBudgetFollowsTheOption()
    {
        using Engine engine = Load(ComputeDevice.Cpu, prefixCache: 300L << 20);
        Assert.Equal(300L << 20, engine.PrefixCacheStatus!.BudgetBytes);
        Assert.Equal(0, engine.PrefixCacheStatus.Entries);
        // The identity a parked state is stamped with: the same file and options give the same key on every load.
        SnapshotIdentity id = engine.PrefixStore!.Identity!;
        Assert.Equal(SnapshotIdentity.CurrentLayout, id.LayoutVersion);
        Assert.Equal(SnapshotIdentity.CurrentNumerics, id.NumericsEpoch);
        Assert.Contains("Q8_0", id.Quant);
        // Another context size gives the same key: a prefix fits any context that holds it.
        using Engine again = Load(ComputeDevice.Cpu, prefixCache: 300L << 20, context: 1024);
        Assert.Equal(id.Key, again.PrefixStore!.Identity!.Key);
        // The context is not part of the key (a prefix fits any context that holds it); the content is.
        Assert.NotEqual(id.Key, (id with { ModelContent = "other" }).Key);
        Assert.NotEqual(id.Key, (id with { NumericsEpoch = id.NumericsEpoch + 1 }).Key);
        Assert.Equal("f16", id.KvFormat);
        Assert.NotEqual(id.Key, (id with { KvFormat = "q8" }).Key);
    }
}

/// <summary><see cref="PrefixCacheKvTests"/> on the GPU, and parked states across a device loss.</summary>
[Collection("gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Gpu")]
public class PrefixCacheKvGpuTests(ITestOutputHelper output)
{
    private static Engine Load() => PrefixCacheKvTests.Load(ComputeDevice.Gpu);

    [SkippableFact]
    public void RestoresAConversationBitForBit()
    {
        GpuGate.Require();
        using Engine engine = Load();
        PrefixCacheScenarios.RestoresAConversationBitForBit(engine, output);
        PrefixCacheScenarios.RestoresBelowTheEntrysLength(engine, output);
    }

    [SkippableFact]
    public void RotatesThreeConversationsUnderABudgetOfTwo()
    {
        GpuGate.Require();
        using Engine engine = Load();
        PrefixCacheScenarios.RotatesThreeConversationsUnderABudgetOfTwo(engine, output);
        PrefixCacheScenarios.CachePromptFalseStillParks(engine);
    }

    /// <summary>Parked states survive device loss (their layout is the device's own): after the loss the next request
    /// of a parked conversation restores it instead of reading it again.</summary>
    [SkippableFact]
    public void EntriesSurviveDeviceLoss()
    {
        GpuGate.Require();
        using Engine engine = Load();
        (List<int> a, List<int> a2, List<int> b, _) = PrefixCacheScenarios.Prompts(engine);
        using Session s = engine.CreateSession();
        using (PrefixCacheScenarios.SmallStore(engine))
        {
            float[] expected;
            int expectedReuse;
            s.Sync(a, out _);
            expected = s.Sync(a2, out expectedReuse);
            s.Clear();
            s.Sync(a, out _);
            s.Sync(b, out _); // parks A
            Assert.True(engine.SimulateDeviceLoss());
            Assert.Throws<Gpu.DeviceRemovedException>(() => s.Sync([.. b, 12095], out _));
            float[] restored = s.Sync(a2, out int reused);
            Assert.Equal(1, engine.Recoveries);
            Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
            Assert.Equal(expectedReuse, reused);
            float diff = expected.Zip(restored).Max(p => MathF.Abs(p.First - p.Second));
            output.WriteLine($"max |logit diff| across the recovery: {diff}");
            Assert.True(diff < 1e-3f, $"{diff}");
        }
    }
}

/// <summary>What a request does with the conversation it replaces (<see cref="Session.Displace"/>), on a synthetic
/// model.</summary>
public class PrefixCacheDisplaceTests
{
    /// <summary>A conversation under the RAM budget is parked; one over it is dropped, and one log line says why.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AReplacedConversationIsParkedOrDroppedWithTheReason(bool overBudget)
    {
        var log = new System.Collections.Concurrent.ConcurrentQueue<string>();
        using Engine engine = Engine.Load(SyntheticModels.MuseGlimmer, new EngineOptions
        {
            Context = 1024, Device = ComputeDevice.Cpu, PrefixCacheBytes = 1L << 30, Log = log.Enqueue,
            KvFirst = false, // a hold comes first (HeldConversationTests)
        });
        using IDisposable store = PrefixCacheScenarios.SmallStore(engine);
        if (overBudget)
        {
            engine.PrefixStore!.BudgetBytes = 1024;
        }
        using Session s = engine.CreateSession();
        s.Sync(LongPrompts.Random(engine, 1, 200), out _);
        s.Sync(LongPrompts.Random(engine, 2, 40), out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(overBudget ? 0 : 1, engine.PrefixStore!.Count);
        string line = Assert.Single(log, l => l.Contains("parked"));
        Assert.Contains(overBudget ? "not parked (" : "parked 200 tokens", line);
        Assert.Equal(overBudget, line.Contains("is over the"));
    }
}
