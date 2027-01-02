using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>A long conversation held in VRAM while another request runs in a temporary KV
/// (docs/design-prefix-cache.md, "Held conversations"): the scenarios, for any model and device.</summary>
internal static class HeldScenarios
{
    public const int ParkTokens = 64;

    public static EngineOptions Options(ComputeDevice device, int? adapter = null, Action<string>? log = null) => new()
    {
        Context = 2048,
        Device = device,
        AdapterIndex = adapter,
        Log = log ?? (_ => { }),
        PrefixCacheBytes = 2L << 30,
        PrefixCacheDiskBytes = 0,
        Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = 2 },
        Debug = new DebugOptions { PrefillBatch = 64, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32") },
    };

    /// <summary>A store that holds any replaced conversation of <see cref="ParkTokens"/> tokens or more.</summary>
    public static PrefixStore SmallStore(Engine engine, long holdMinBytes = 0, long budget = 2L << 30, TimeProvider? time = null) =>
        engine.PrefixStore = new PrefixStore(budget, new PrefixCacheOptions
        {
            MinParkTokens = ParkTokens, MinRestoreGain = 32, ContinuationSlack = 8, CommitReserve = 0, HoldMinBytes = holdMinBytes,
        })
        {
            Time = time ?? TimeProvider.System,
        };

    public static int[] Generate(Session s, IReadOnlyList<int> prompt, int max, CancellationToken ct = default) =>
        s.Generate(prompt, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = max }, ct).Select(p => p.Token).ToArray();

    private static void AssertSame(KvCacheState? expected, KvCacheState? actual, string what)
    {
        Assert.Equal(expected is null, actual is null);
        if (expected is null || actual is null)
        {
            return;
        }
        Assert.Equal(expected.Log, actual.Log);
        for (int i = 0; i < expected.Layers.Length; i++)
        {
            KvLayerState e = expected.Layers[i], a = actual.Layers[i];
            bool same = e.K.AsSpan().SequenceEqual(a.K) && e.V.AsSpan().SequenceEqual(a.V) &&
                e.IndexRaw.AsSpan().SequenceEqual(a.IndexRaw) && e.IndexPooled.AsSpan().SequenceEqual(a.IndexPooled) &&
                e.State.AsSpan().SequenceEqual(a.State);
            Assert.True(same, $"{what}: layer {i} differs");
            Assert.Equal(e.Checkpoints.Select(c => c.Position), a.Checkpoints.Select(c => c.Position));
            Assert.All(e.Checkpoints.Zip(a.Checkpoints), c => Assert.Equal(c.First.State, c.Second.State));
        }
    }

    /// <summary>A prompt with a reply, then a next turn that keeps the reply (so the draft head's kept rows matter) or
    /// renders it again; with title requests in between, and without: the same logits, tokens, drafts, reuse, KV, recurrent
    /// states and draft-head rows, and the temporary KV's memory is given back.</summary>
    public static void ContinuesBitForBit(Engine engine, ITestOutputHelper output, bool keepReply)
    {
        int[] a = LongPrompts.Random(engine, 1, 400), title = LongPrompts.Random(engine, 2, 30);
        (int[] Reply, float[] Logits, int Reused, SessionSnapshot State, int[] Next, int Drafted, int Accepted) Run(bool titles)
        {
            SmallStore(engine);
            using Session s = engine.CreateSession();
            int[] reply = Generate(s, a, 9);
            if (titles)
            {
                for (int i = 0; i < 2; i++)
                {
                    int held = s.Kv.Length;
                    ulong before = s.Kv.VramBytes, taken = Backend(engine)?.KvHeldBytes ?? 0;
                    KvCache kv = s.Kv;
                    Assert.Equal(6, Generate(s, title, 6).Length);
                    Assert.Equal(held, s.LastStats.HeldTokens);
                    Assert.Equal(0, s.LastStats.ParkedTokens + s.LastStats.ReusedTokens);
                    Assert.Same(kv, s.Kv);
                    Assert.Equal((0, held, before), (s.HeldTokens, s.Kv.Length, s.Kv.VramBytes));
                    Assert.Equal(taken, Backend(engine)?.KvHeldBytes ?? 0);
                }
            }
            int[] a2 = [.. a, .. keepReply ? reply : [], .. LongPrompts.Random(engine, 3, 20)];
            float[] logits = (float[])s.Sync(a2, out int reused).Clone();
            Assert.Equal(PrefixSource.Live, s.LastPrefixSource);
            Assert.Equal(0, engine.PrefixStore!.Count);
            SessionSnapshot state = s.Park();
            int[] next = Generate(s, a2, 12);
            return (reply, logits, reused, state, next, s.LastStats.DraftedTokens, s.LastStats.AcceptedDrafts);
        }
        var plain = Run(titles: false);
        var held = Run(titles: true);
        output.WriteLine($"reused {plain.Reused} of {a.Length}+{plain.Reply.Length}, drafted {plain.Drafted}, accepted {plain.Accepted}");
        Assert.Equal(plain.Reply, held.Reply);
        Assert.True(plain.Reused >= a.Length - Session.RecurrentCheckpointTail);
        Assert.Equal(plain.Reused, held.Reused);
        Assert.Equal(plain.Logits, held.Logits);
        AssertSame(plain.State.Main, held.State.Main, "KV");
        AssertSame(plain.State.Draft, held.State.Draft, "draft head");
        Assert.Equal(plain.Next, held.Next);
        Assert.Equal((plain.Drafted, plain.Accepted), (held.Drafted, held.Accepted));
    }

    public static GpuBackend? Backend(Engine engine) => engine.Model.Owned.OfType<GpuBackend>().FirstOrDefault();

    /// <summary>A request that fails to hold, is cancelled in its prefill, or fails in its decode leaves the long conversation
    /// where it was, with the memory of the temporary KV given back.</summary>
    public static void FailuresGiveEverythingBack(Engine engine)
    {
        PrefixStore store = SmallStore(engine);
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 300), b = LongPrompts.Random(engine, 2, 40);
        s.Sync(a, out _);
        KvCache kv = s.Kv;
        ulong taken = Backend(engine)?.KvHeldBytes ?? 0;
        void Untouched()
        {
            Assert.Same(kv, s.Kv);
            Assert.Equal((a.Length, 0), (s.Kv.Length, s.HeldTokens));
            Assert.Equal(taken, Backend(engine)?.KvHeldBytes ?? 0);
        }

        // Cancelled between two layers of the prefill.
        using var cts = new CancellationTokenSource();
        engine.Model.Trace = (name, _) =>
        {
            Assert.Equal(a.Length, s.HeldTokens);
            cts.Cancel();
        };
        Assert.ThrowsAny<OperationCanceledException>(() => Generate(s, b, 4, cts.Token));
        engine.Model.Trace = null;
        Untouched();

        s.FailKvGrowthAtForTest = b.Length + 2;
        Assert.Throws<ContextOverflowException>(() => Generate(s, b, 8));
        s.FailKvGrowthAtForTest = null;
        Untouched();

        // The consumer stops early.
        foreach (TokenPiece _ in s.Generate(b, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 8 }))
        {
            Assert.Equal(a.Length, s.HeldTokens);
            break;
        }
        Untouched();
        Assert.Equal(0, store.Count);

        // No hold: the next step parks it.
        s.FailHoldForTest = true;
        Generate(s, b, 4);
        Assert.Equal((0, a.Length), (s.LastStats.HeldTokens, s.LastStats.ParkedTokens));
        Assert.Same(kv, s.Kv);
        Assert.Equal(taken, Backend(engine)?.KvHeldBytes ?? 0);
        s.Sync([.. a, .. b], out int reused);
        Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
        Assert.Equal(a.Length, reused);
    }

    /// <summary>A reply that outgrows the VRAM beside the held conversation goes on, bit for bit: the held one is parked and its
    /// memory released.</summary>
    public static void AReplyThatCannotGrowGoesOn(Engine engine)
    {
        PrefixStore store = SmallStore(engine);
        int[] a = LongPrompts.Random(engine, 1, 300), b = LongPrompts.Random(engine, 2, 100);
        int[] expected;
        using (Session alone = engine.CreateSession())
        {
            expected = Generate(alone, b, 24);
        }
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        KvCache kv = s.Kv;
        s.FailSideGrowthAtForTest = b.Length + 9;
        Assert.Equal(expected, Generate(s, b, 24));
        Assert.Equal((a.Length, 0), (s.LastStats.HeldTokens, s.HeldTokens));
        Assert.NotSame(kv, s.Kv);
        Assert.Equal(a.Length, Assert.Single(store.Entries).Snapshot.Length);
        s.FailSideGrowthAtForTest = null;
        s.Sync([.. a, 7], out int reused);
        Assert.Equal((PrefixSource.Restored, a.Length), (s.LastPrefixSource, reused));
    }
}

/// <summary><see cref="HeldScenarios"/> and the rules of the hold on the CPU, on synthetic models (Qwen3.5: recurrent
/// layers; Qwen3: KV only).</summary>
public class HeldConversationTests(ITestOutputHelper output)
{
    private static Engine Load(string? model = null, Action<string>? log = null, bool kvFirst = true) =>
        Engine.Load(model ?? SyntheticModels.Qwen35Moe, HeldScenarios.Options(ComputeDevice.Cpu, log: log) with { KvFirst = kvFirst });

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ContinuesBitForBit(bool keepReply)
    {
        foreach (string model in (string[])[SyntheticModels.Qwen35Moe, SyntheticModels.Qwen3, SyntheticModels.MuseGlimmer])
        {
            using Engine engine = Load(model);
            HeldScenarios.ContinuesBitForBit(engine, output, keepReply);
        }
    }

    /// <summary>With q8 rows a hold continues the same, and the held conversation and the temporary KV count as what they
    /// take.</summary>
    [Fact]
    public void Q8RowsAreHeldAndCounted()
    {
        EngineOptions o = HeldScenarios.Options(ComputeDevice.Cpu);
        using Engine f16 = Engine.Load(SyntheticModels.Qwen3, o), q8 = Engine.Load(SyntheticModels.Qwen3, o with { KvType = KvType.Q8 });
        HeldScenarios.ContinuesBitForBit(q8, output, keepReply: true);
        (long Held, ulong Side, long Parked) Sizes(Engine engine)
        {
            HeldScenarios.SmallStore(engine);
            using Session s = engine.CreateSession();
            s.Sync(LongPrompts.Random(engine, 1, 300), out _);
            long parked = s.Kv.SaveBytes(s.Kv.Length);
            s.Sync(LongPrompts.Random(engine, 2, 30), out _);
            Assert.Equal(300, s.HeldTokens);
            return (s.Held.Bytes, s.Kv.SizeOfNew(100).Host, parked);
        }
        var (a, b) = (Sizes(f16), Sizes(q8));
        int fullRow = f16.Config.KvRowBytes, row = q8.Config.KvRowBytes;
        Assert.True(row < fullRow);
        Assert.Equal((a.Held * row / fullRow, a.Side * (ulong)row / (ulong)fullRow, a.Parked * row / fullRow), b);
    }

    [Fact]
    public void FailuresGiveEverythingBack()
    {
        using Engine engine = Load();
        HeldScenarios.FailuresGiveEverythingBack(engine);
    }

    /// <summary>A sub-agent's turns stay in the temporary KV; the long conversation comes back with all of its tokens and
    /// the sub-agent is parked, and comes back beside it.</summary>
    [Fact]
    public void ASubAgentKeepsTheTemporaryKvForItsTurns()
    {
        using Engine engine = Load();
        PrefixStore store = HeldScenarios.SmallStore(engine);
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 500), b = LongPrompts.Random(engine, 2, 150);
        HeldScenarios.Generate(s, a, 4);
        int held = s.Kv.Length;
        int[] turn = b;
        for (int i = 0; i < 3; i++)
        {
            int before = turn.Length;
            HeldScenarios.Generate(s, turn, 4);
            Assert.Equal(held, s.HeldTokens);
            if (i > 0)
            {
                Assert.Equal(PrefixSource.Live, s.LastStats.PrefixSource);
                Assert.True(s.LastStats.ReusedTokens >= before - 50 - Session.RecurrentCheckpointTail);
            }
            turn = [.. turn, .. LongPrompts.Random(engine, 10 + i, 50)];
        }
        Assert.Equal(0, store.Count);
        int[] a2 = [.. a, .. LongPrompts.Random(engine, 3, 20)];
        HeldScenarios.Generate(s, a2, 4);
        Assert.Equal((0, PrefixSource.Live), (s.HeldTokens, s.LastStats.PrefixSource));
        Assert.True(s.LastStats.ReusedTokens >= a.Length - Session.RecurrentCheckpointTail);
        Assert.Single(store.Entries);

        HeldScenarios.Generate(s, turn, 4);
        Assert.Equal(PrefixSource.Restored, s.LastStats.PrefixSource);
        Assert.Equal(s.LastStats.HeldTokens, s.HeldTokens);
        Assert.True(s.HeldTokens >= a2.Length);
    }

    /// <summary>A request on the same long prefix as the held conversation does not cut it down to that prefix.</summary>
    [Fact]
    public void ASharedPrefixDoesNotCutTheHeldConversation()
    {
        using Engine engine = Load(SyntheticModels.Qwen3);
        HeldScenarios.SmallStore(engine, budget: 1); // nothing can be parked
        using Session s = engine.CreateSession();
        int[] shared = LongPrompts.Random(engine, 1, 200);
        int[] a = [.. shared, .. LongPrompts.Random(engine, 2, 300)];
        s.Sync(a, out _);
        foreach (int seed in (int[])[3, 4])
        {
            s.Sync([.. shared, .. LongPrompts.Random(engine, seed, 100)], out int _);
            Assert.Equal(a.Length, s.HeldTokens);
        }
        s.Sync([.. a, 7], out int reused);
        Assert.Equal((a.Length, 0), (reused, s.HeldTokens));
    }

    /// <summary>A request the temporary KV has no room for is served as without a hold. When the conversation in the temporary
    /// KV outgrows it, it stays there and the held one gives way: parked, or dropped when nothing can be.</summary>
    [Fact]
    public void ARequestOverTheRoomFallsThrough()
    {
        var log = new System.Collections.Concurrent.ConcurrentQueue<string>();
        using Engine engine = Load(SyntheticModels.Qwen3, log.Enqueue);
        PrefixStore store = HeldScenarios.SmallStore(engine);
        using Session s = engine.CreateSession();
        KvCache kv = s.Kv;
        KvCache.StepForTest = 64;
        long room = (long)(kv.SizeOfNew(128) is var size ? size.Vram + size.Host : 0);
        try
        {
            int[] a = LongPrompts.Random(engine, 1, 500), b = LongPrompts.Random(engine, 2, 100);
            s.Sync(a, out _);
            s.SideKvRoomForTest = room;
            HeldScenarios.Generate(s, b, 64); // 164 positions
            Assert.Equal((0, 0, a.Length), (s.HeldTokens, s.LastStats.HeldTokens, s.LastStats.ParkedTokens));
            store.BudgetBytes = 1;
            store.Clear(EvictionReason.OverBudget, []);
            log.Clear();
            s.Sync(a, out _);
            HeldScenarios.Generate(s, b, 64);
            string line = log.Last(l => l.Contains("dropped"));
            Assert.StartsWith($"prefix-cache: dropped {a.Length} tokens", line);
            Assert.Contains("not held in VRAM (a temporary KV of 164 tokens needs", line);
            Assert.Contains("not parked (", line);

            store.BudgetBytes = 2L << 30;
            s.Sync(a, out _);
            b = LongPrompts.Random(engine, 4, 100);
            HeldScenarios.Generate(s, b, 8);
            Assert.Equal(a.Length, s.HeldTokens);
            int[] more = [.. b, .. LongPrompts.Random(engine, 3, 100)];
            HeldScenarios.Generate(s, more, 8);
            Assert.Equal((0, PrefixSource.Live, b.Length), (s.HeldTokens, s.LastStats.PrefixSource, s.LastStats.ReusedTokens));
            Assert.NotSame(kv, s.Kv);
            Assert.Contains(store.Entries, e => e.Snapshot.Length == a.Length);

            // Nothing can be parked: only the held conversation is lost.
            store.BudgetBytes = 1;
            store.Clear(EvictionReason.OverBudget, []);
            s.SideKvRoomForTest = null;
            s.Clear();
            s.Sync(a, out _);
            s.SideKvRoomForTest = room;
            HeldScenarios.Generate(s, b, 8);
            Assert.Equal(a.Length, s.HeldTokens);
            log.Clear();
            HeldScenarios.Generate(s, more, 8);
            Assert.Equal((0, PrefixSource.Live, b.Length), (s.HeldTokens, s.LastStats.PrefixSource, s.LastStats.ReusedTokens));
            Assert.StartsWith($"prefix-cache: dropped {a.Length} tokens", Assert.Single(log, l => l.Contains("dropped")));
        }
        finally
        {
            KvCache.StepForTest = 0;
        }
    }

    /// <summary>A request that takes the held conversation's place parks the temporary state without evicting the entry it is
    /// about to be restored from.</summary>
    [Fact]
    public void TakingTheHeldPlaceKeepsTheEntryToRestore()
    {
        using Engine engine = Load(SyntheticModels.Qwen3);
        PrefixStore store = HeldScenarios.SmallStore(engine);
        using Session s = engine.CreateSession();
        int[] e = LongPrompts.Random(engine, 1, 200), h = LongPrompts.Random(engine, 2, 300), t = LongPrompts.Random(engine, 3, 200);
        s.Sync(e, out _);
        s.SideKvRoomForTest = 0;
        s.Sync(h, out _);
        PrefixEntry entry = Assert.Single(store.Entries);
        s.SideKvRoomForTest = long.MaxValue;
        s.Sync(t, out _);
        Assert.Equal(h.Length, s.HeldTokens);

        store.BudgetBytes = entry.Snapshot.Bytes * 7 / 4; // the held one, or one of the others
        s.SideKvRoomForTest = 0;
        s.Sync([.. e, .. LongPrompts.Random(engine, 4, 20)], out int reused);
        Assert.Equal((PrefixSource.Restored, e.Length, 0), (s.LastPrefixSource, reused, s.HeldTokens));
        Assert.Contains(entry, store.Entries);
    }

    [Fact]
    public void AReplyThatCannotGrowTakesTheHeldConversationsPlace()
    {
        using Engine engine = Load();
        HeldScenarios.AReplyThatCannotGrowGoesOn(engine);
    }

    /// <summary>An engine without RAM for parked conversations: turned off, or the automatic budget found none.</summary>
    private static Engine LoadWithoutRam(bool auto, Action<string>? log = null, bool kvFirst = true, bool key = true)
    {
        EngineOptions o = HeldScenarios.Options(ComputeDevice.Cpu, log: log);
        return Engine.Load(SyntheticModels.Qwen35Moe, o with
        {
            Context = 4096, PrefixCacheBytes = auto ? null : 0, RamLimit = auto ? 1L << 30 : null, KvFirst = kvFirst,
            Debug = o.Debug with { PrefixHold = key },
        });
    }

    /// <summary>Without RAM for parked conversations the hold works as with it: the long conversation keeps every token,
    /// and a sub-agent is dropped with the reason when the long one goes on. Nothing is kept in RAM or on disk.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void HoldsWithoutRamForParkedConversations(bool auto)
    {
        var log = new System.Collections.Concurrent.ConcurrentQueue<string>();
        using Engine engine = LoadWithoutRam(auto, log.Enqueue);
        Assert.Equal(0, engine.PrefixStore!.BudgetBytes);
        Assert.Null(engine.PrefixCacheStatus);
        Assert.Null(engine.DiskStore);
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue; // not the machine's free RAM
        int[] a = LongPrompts.Random(engine, 1, 2200);
        float[] logits = (float[])s.Sync(a, out _).Clone();
        foreach (int length in (int[])[40, 700])
        {
            HeldScenarios.Generate(s, LongPrompts.Random(engine, 2, length), 4);
            Assert.Equal((a.Length, 0), (s.LastStats.HeldTokens, s.LastStats.ParkedTokens));
            Assert.Equal(s.Kv.AllocatedBytes, s.LastStats.HeldBytes);
            if (length > 512)
            {
                // Still held between the sub-agent's turns: /health shows it although there is no RAM budget.
                Assert.Equal(new PrefixCacheStatus(0, 0, 0) { HeldTokens = a.Length, HeldBytes = s.LastStats.HeldBytes }, engine.PrefixCacheStatus);
            }
            Assert.Equal(logits, s.Sync(a, out int reused));
            Assert.Equal((a.Length, PrefixSource.Live, 0), (reused, s.LastPrefixSource, s.HeldTokens));
            Assert.Null(engine.PrefixCacheStatus);
        }
        Assert.Contains("not parked (no RAM for it)", Assert.Single(log, l => l.Contains("dropped")));
        Assert.Equal((0, 0L), (engine.PrefixStore.Count, engine.PrefixStore.Bytes));
        Assert.DoesNotContain(log, l => l.Contains("disk cache"));
    }

    /// <summary>With KV first (or the debug key) off too, nothing is kept.</summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    public void KeepsNothingWithoutRamAndKvFirst(bool kvFirst, bool key)
    {
        using Engine engine = LoadWithoutRam(auto: false, kvFirst: kvFirst, key: key);
        Assert.Null(engine.PrefixStore);
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 700);
        s.Sync(a, out _);
        HeldScenarios.Generate(s, LongPrompts.Random(engine, 2, 40), 4);
        Assert.Equal(0, s.LastStats.HeldTokens);
        s.Sync(a, out int reused);
        Assert.Equal(0, reused);
    }

    /// <summary>A reply that outgrows the VRAM beside the held conversation when nothing can be parked: the reply goes on and
    /// the held conversation is dropped, with the reason in the log, and read again later.</summary>
    [Fact]
    public void AReplyThatCannotGrowDropsTheHeldConversationWithoutRam()
    {
        var log = new System.Collections.Concurrent.ConcurrentQueue<string>();
        using Engine engine = LoadWithoutRam(auto: false, log.Enqueue);
        int[] a = LongPrompts.Random(engine, 1, 2200), b = LongPrompts.Random(engine, 2, 100);
        int[] expected;
        using (Session alone = engine.CreateSession())
        {
            expected = HeldScenarios.Generate(alone, b, 24);
        }
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue;
        s.Sync(a, out _);
        s.FailSideGrowthAtForTest = b.Length + 9;
        Assert.Equal(expected, HeldScenarios.Generate(s, b, 24));
        Assert.Equal((a.Length, 0, 0), (s.LastStats.HeldTokens, s.HeldTokens, engine.PrefixStore!.Count));
        Assert.Contains($"dropped {a.Length} tokens: not parked (no RAM for it)", Assert.Single(log, l => l.Contains("dropped")));
        s.Sync(a, out int reused);
        Assert.Equal((0, PrefixSource.None), (reused, s.LastPrefixSource));
    }

    /// <summary>A prompt that outgrows the temporary KV: the time in which the held conversation gives way is swap time, not
    /// prefill time.</summary>
    [Fact]
    public void AHeldConversationThatGivesWayTakesNoPrefillTime()
    {
        int dropped = 0;
        var clock = new ManualClock(DateTimeOffset.UnixEpoch);
        using Engine engine = LoadWithoutRam(auto: false, l =>
        {
            if (l.Contains("dropped"))
            {
                dropped++;
                clock.Advance(TimeSpan.FromSeconds(500));
            }
        });
        engine.PrefixStore = new PrefixStore(0, engine.PrefixStore!.Options) { Time = clock };
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue;
        s.Sync(LongPrompts.Random(engine, 1, 2200), out _);
        s.FailSideGrowthAtForTest = 50;
        HeldScenarios.Generate(s, LongPrompts.Random(engine, 2, 100), 1);
        Assert.Equal((1, 2200, 0), (dropped, s.LastStats.HeldTokens, s.HeldTokens));
        Assert.InRange(s.LastStats.SwapSeconds, 500, double.MaxValue);
        Assert.Equal(0, s.LastStats.PrefillSeconds); // all of its real time is less than that
    }

    /// <summary>A short read, as after going back in a conversation, says nothing about the prefill rate.</summary>
    [Fact]
    public void ShortPrefillsAreNoRateSamples()
    {
        using Engine engine = Load();
        double rate = engine.PrefixRates.PrefillTokensPerSecond;
        engine.RecordPrefill(4, 1);
        engine.RecordPrefill(1023, 1000);
        Assert.Equal(rate, engine.PrefixRates.PrefillTokensPerSecond);
        engine.RecordPrefill(1024, 2);
        Assert.Equal(512, engine.PrefixRates.PrefillTokensPerSecond);
        engine.RecordPrefill(4, 1);
        Assert.Equal(512, engine.PrefixRates.PrefillTokensPerSecond);
    }

    /// <summary>When nothing can be parked, only a conversation that loses 2048 tokens is held (4096 when the temporary KV takes
    /// VRAM from an expert cache), and not when the request
    /// reuses more of it than it drops: in a temporary KV it would read more again than the hold saves.</summary>
    [Theory]
    [InlineData(700, 600, 100, false)]
    [InlineData(600, 700, 100, true)]
    [InlineData(0, 2047, null, false)]
    [InlineData(0, 2048, null, true)]
    [InlineData(0, 4095, null, false, true)]
    [InlineData(0, 4096, null, true, true)]
    public void WithoutRamAHoldMustSaveMoreThanItReadsAgain(int shared, int rest, int? minTokens, bool held, bool experts = false)
    {
        EngineOptions o = HeldScenarios.Options(ComputeDevice.Cpu);
        using Engine engine = Engine.Load(SyntheticModels.Qwen3, o with { PrefixCacheBytes = 0, Context = 8192 });
        if (minTokens is { } min)
        {
            engine.PrefixStore = new PrefixStore(0, new PrefixCacheOptions { NoRamHoldMinTokens = min, NoRamHoldMinTokensBesideExperts = min });
        }
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue;
        s.TakesFromExpertsForTest = experts;
        int[] system = LongPrompts.Random(engine, 1, shared);
        s.Sync([.. system, .. LongPrompts.Random(engine, 2, rest)], out _);
        s.Sync([.. system, .. LongPrompts.Random(engine, 3, 50)], out int reused);
        Assert.Equal(held ? shared + rest : 0, s.HeldTokens);
        Assert.Equal(held ? 0 : shared, reused);
    }

    /// <summary>The model was replaced twice and the session saw neither: what it held belongs to the first model and does not
    /// come back.</summary>
    [Fact]
    public void ARebuildAfterAMissedReplacementDropsTheHold()
    {
        using Engine engine = Load();
        HeldScenarios.SmallStore(engine);
        int[] a = LongPrompts.Random(engine, 1, 300), a2 = [.. a, 7];
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        s.Sync(LongPrompts.Random(engine, 2, 100), out _);
        Assert.Equal(a.Length, s.HeldTokens);
        engine.RecoverDevice(force: true);
        engine.RebuildLayers(more: false, 0, "test");
        Assert.Equal((0, 0), (s.HeldTokens, s.Kv.Length));
        float[] logits = s.Sync(a2, out int reused);
        Assert.Equal((0, PrefixSource.None), (reused, s.LastPrefixSource));
        using Session fresh = engine.CreateSession();
        Assert.Equal(fresh.Sync(a2, out _), logits);
    }

    /// <summary>A turn of another session does not act on a pending layer rebuild while a reply runs beside a held
    /// conversation; the first turn after that reply does.</summary>
    [Fact]
    public void ARebuildWaitsForAReplyBesideAHeldConversation()
    {
        var log = new System.Collections.Concurrent.ConcurrentQueue<string>();
        using Engine engine = Load(SyntheticModels.Qwen3, log.Enqueue);
        HeldScenarios.SmallStore(engine);
        using Session a = engine.CreateSession(), b = engine.CreateSession();
        b.SideKvRoomForTest = long.MaxValue;
        int[] h = LongPrompts.Random(engine, 1, 300), p = LongPrompts.Random(engine, 2, 30), q = LongPrompts.Random(engine, 3, 20);
        b.Sync(h, out _);
        var monitor = new LayerRebuildMonitor(new MemoryPolicy { Rebuild = true });
        MemorySnapshot demoted = MemoryGovernorFakes.Idle with
        {
            KmtDemoted = MemoryGovernorFakes.GiB, KmtDemotedCritical = MemoryGovernorFakes.GiB,
        };
        for (int i = 0; i < monitor.Policy.RebuildSamples; i++)
        {
            monitor.OnSample(demoted, 0, 4, 4, headOnGpu: true);
        }
        RebuildRequest? request = monitor.Pending;
        Assert.NotNull(request);
        int replied = 0;
        foreach (TokenPiece _ in b.Generate(p, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 6 }))
        {
            if (++replied == 2)
            {
                engine.LayerRebuild = monitor; // the pressure came during the reply
                a.Sync(q, out int _);
                a.Sync([.. q, 5], out int _);
                Assert.Same(request, monitor.Pending);
                Assert.Single(log, l => l.Contains("no layer rebuild yet"));
            }
            Assert.Equal(h.Length, b.HeldTokens);
        }
        Assert.True(replied > 2);
        Assert.Equal((0, h.Length), (b.HeldTokens, b.Kv.Length));
        a.Sync([.. q, 7], out int _);
        Assert.Null(monitor.Pending); // considered, and refused on the CPU
    }

    /// <summary><see cref="Session.GenerateAsync"/> cancelled beside a held conversation, in its prefill and after its first
    /// token, brings the long one back.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ACancelledAsyncReplyBringsTheHeldConversationBack(bool inPrefill)
    {
        using Engine engine = Load();
        HeldScenarios.SmallStore(engine);
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 300);
        float[] logits = s.Sync(a, out _);
        KvCache kv = s.Kv;
        using var cts = new CancellationTokenSource();
        int held = 0, pieces = 0;
        if (inPrefill)
        {
            engine.Model.Trace = (_, _) =>
            {
                held = s.HeldTokens;
                cts.Cancel();
            };
        }
        await Assert.ThrowsAnyAsync<OperationCanceledException>(async () =>
        {
            await foreach (TokenPiece _ in s.GenerateAsync(LongPrompts.Random(engine, 2, 40), SamplingOptions.Greedy,
                new GenerationOptions { MaxTokens = 16 }, cts.Token))
            {
                held = s.HeldTokens;
                pieces++;
                cts.Cancel();
            }
        });
        engine.Model.Trace = null;
        Assert.Equal((a.Length, inPrefill ? 0 : 1), (held, pieces));
        Assert.Same(kv, s.Kv);
        Assert.Equal(0, s.HeldTokens);
        Assert.Equal(logits, s.Sync(a, out int reused));
        Assert.Equal(a.Length, reused);
    }

    /// <summary>An unload during a hold writes the long conversation, and the other one from RAM: the next load restores it
    /// from disk.</summary>
    [Theory]
    [InlineData(KvType.F16)]
    [InlineData(KvType.Q8)]
    public void AnUnloadDuringAHoldWritesTheLongConversation(KvType kv)
    {
        using var dir = new PrefixDiskDir(nameof(AnUnloadDuringAHoldWritesTheLongConversation), 1L << 20);
        var clock = new ManualClock(DateTimeOffset.UtcNow);
        Engine LoadDisk(DiskTriggers triggers)
        {
            EngineOptions o = HeldScenarios.Options(ComputeDevice.Cpu, log: output.WriteLine);
            Engine e = Engine.Load(SyntheticModels.Qwen3, o with
            {
                PrefixCacheDiskBytes = 64L << 20, PrefixCacheDirectory = dir.Path, KvType = kv,
                Debug = o.Debug with { PrefixDiskWrite = triggers },
            });
            PrefixStore store = HeldScenarios.SmallStore(e, time: clock);
            store.Chain = e.DiskStore!.Chain;
            Assert.True(e.DiskStore.WaitReady(TimeSpan.FromSeconds(60)));
            e.DiskStore.Options = new DiskTierOptions
            {
                MinDiskTokens = 64, MinDiskGainSeconds = 0, MinDiskRestoreSeconds = 0, FreeSpaceFloor = 0, FreeSpaceShare = 0,
                WaitedWriteSeconds = 60, RestoreCostShare = 1000, // no real-time limit that a busy PC could exceed
            };
            e.DiskStore.ReadBytesPerSecond = 2e9;
            return e;
        }
        int[] a, b;
        using (Engine engine = LoadDisk(DiskTriggers.Unload))
        {
            a = LongPrompts.Random(engine, 1, 200);
            b = LongPrompts.Random(engine, 2, 255); // saved first, for its length
            using Session s = engine.CreateSession();
            s.Sync(a, out _);
            s.Sync(b, out _);
            Assert.Equal(a.Length, s.HeldTokens);
            // The hold is over its time, and an idle check that would end it between the two saves is due.
            clock.Advance(TimeSpan.FromMinutes(31));
            var idle = new BackgroundJob("idle check", EngineBackground.Priorities.Memory, TimeSpan.Zero, _ =>
            {
                s.ExpireHold(default);
                return BackgroundStep.Done;
            });
            int jobs = -1;
            engine.DiskStore!.FileWrittenForTest = _ =>
            {
                engine.Background.Add(idle);
                jobs = Math.Max(jobs, engine.Background.Jobs.Count);
            };
            engine.SaveAtUnload();
            Assert.Equal((0, 0), (jobs, idle.Steps)); // the background work ended before the first save
            Assert.Equal((a.Length, b.Length), (s.HeldTokens, s.Kv.Length)); // each was written from its own caches
        }
        using Engine again = LoadDisk(DiskTriggers.None); // what it restores is not written again
        using Session next = again.CreateSession();
        next.Sync([.. a, 7], out int reused);
        Assert.Equal(PrefixSource.Disk, next.LastPrefixSource);
        Assert.InRange(reused, a.Length - Session.RecurrentCheckpointTail, a.Length);
        next.Clear();
        next.Sync([.. b, 7], out reused);
        Assert.Equal((PrefixSource.Disk, b.Length - Session.RecurrentCheckpointTail), (next.LastPrefixSource, reused));
    }

    /// <summary>A held conversation with an image keeps its media keys and its M-RoPE positions; the same text with another
    /// image does not continue it.</summary>
    [Fact]
    public void AHeldConversationKeepsItsImage()
    {
        using Engine engine = Load();
        const int Start = 40, Grid = 4;
        int[] text = LongPrompts.Random(engine, 1, 300), more = [.. text, .. LongPrompts.Random(engine, 3, 20)];
        Prompt With(int[] tokens, ulong key) => LongPrompts.WithImage(engine, tokens, Start, Grid, key);
        (float[] Logits, int Reused, int Next) Run(bool title)
        {
            HeldScenarios.SmallStore(engine);
            using Session s = engine.CreateSession();
            s.Sync(With(text, 7), out _);
            if (title)
            {
                HeldScenarios.Generate(s, LongPrompts.Random(engine, 2, 40), 4);
                Assert.Equal(text.Length, s.LastStats.HeldTokens);
                // Another image: a second conversation, in the temporary KV.
                s.Sync(With(more, 8), out int other);
                Assert.Equal((text.Length, 0), (s.HeldTokens, other));
            }
            float[] logits = s.Sync(With(more, 7), out int reused);
            Assert.Equal((PrefixSource.Live, 0), (s.LastPrefixSource, s.HeldTokens));
            Assert.Equal((7UL, 0UL), (s.Kv.MediaKey(Start), s.Kv.MediaKey(Start + Grid * Grid)));
            return (logits, reused, s.Kv.NextPosition);
        }
        var plain = Run(title: false);
        var held = Run(title: true);
        Assert.Equal((text.Length, more.Length - Grid * Grid + Grid), (plain.Reused, plain.Next));
        Assert.Equal((plain.Reused, plain.Next), (held.Reused, held.Next));
        Assert.Equal(plain.Logits, held.Logits);
    }

    /// <summary>A small conversation is parked, and so is every one with KV first or the debug key off.</summary>
    [Theory]
    [InlineData(true, true, 1L << 30)]
    [InlineData(false, true, 0)]
    [InlineData(true, false, 0)]
    public void OnlyALargeConversationIsHeldAndOnlyWithKvFirst(bool kvFirst, bool key, long holdMinBytes)
    {
        EngineOptions o = HeldScenarios.Options(ComputeDevice.Cpu);
        using Engine engine = Engine.Load(SyntheticModels.Qwen3, o with { KvFirst = kvFirst, Debug = o.Debug with { PrefixHold = key } });
        PrefixStore store = HeldScenarios.SmallStore(engine, holdMinBytes);
        using Session s = engine.CreateSession();
        s.Sync(LongPrompts.Random(engine, 1, 200), out _);
        s.Sync(LongPrompts.Random(engine, 2, 40), out _);
        Assert.Equal((0, 1), (s.HeldTokens, store.Count));
    }

    /// <summary>A rebuild, an unload and a clear end the hold: the long conversation is the one saved, and a temporary state
    /// worth keeping joins the parked ones.</summary>
    [Fact]
    public void RebuildAndClearEndTheHold()
    {
        using Engine engine = Load();
        PrefixStore store = HeldScenarios.SmallStore(engine);
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 300), b = LongPrompts.Random(engine, 2, 100);
        s.Sync(a, out _);
        s.Sync(b, out _);
        Assert.Equal(a.Length, s.HeldTokens);
        engine.RebuildLayers(more: false, 0, "test");
        Assert.Equal((0, a.Length), (s.HeldTokens, s.Kv.Length));
        Assert.Equal(b.Length, Assert.Single(store.Entries).Snapshot.Length);
        s.Sync([.. b, 7, 8], out _);
        Assert.Equal((PrefixSource.Restored, a.Length), (s.LastPrefixSource, s.HeldTokens));
        s.Clear();
        Assert.Equal((0, 0), (s.HeldTokens, s.Kv.Length));
    }

    /// <summary>The same prompt as the held conversation's last one returns its logits without a forward pass.</summary>
    [Fact]
    public void TheSamePromptAgainNeedsNoForwardPass()
    {
        using Engine engine = Load();
        HeldScenarios.SmallStore(engine);
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 300);
        float[] logits = s.Sync(a, out _);
        s.Sync(LongPrompts.Random(engine, 2, 40), out _);
        engine.Model.Trace = (name, _) => Assert.Fail(name);
        Assert.Equal(logits, s.Sync(a, out int reused));
        Assert.Equal(a.Length, reused);
        engine.Model.Trace = null;
    }
}

/// <summary><see cref="HeldScenarios"/> on the tiny Qwen4 on the CPU: recurrent layers, QSA and the MTP draft head.</summary>
[Trait("Category", "Model")]
public class HeldConversationMtpTests(ITestOutputHelper output)
{
    [SkippableFact]
    public void TheDraftHeadContinuesBitForBit()
    {
        using Engine engine = Engine.Load(TestModels.Require(TestModels.Qwen4Tiny), HeldScenarios.Options(ComputeDevice.Cpu));
        Assert.NotNull(engine.Model.Mtp);
        HeldScenarios.ContinuesBitForBit(engine, output, keepReply: false);
        HeldScenarios.ContinuesBitForBit(engine, output, keepReply: true);
        HeldScenarios.FailuresGiveEverythingBack(engine);
        HeldScenarios.AReplyThatCannotGrowGoesOn(engine);
    }
}

/// <summary><see cref="HeldScenarios"/> on a D3D12 device: the recurrent states' VRAM, the draft head's feature store in
/// VRAM, device loss.</summary>
public abstract class HeldConversationDeviceChecks(DeviceFixture fixture, ITestOutputHelper output)
{
    protected Engine Load(string path, bool draftHead = true, KvType kv = KvType.F16)
    {
        fixture.RequireAdapter();
        EngineOptions o = HeldScenarios.Options(ComputeDevice.Gpu, fixture.AdapterIndex) with { KvType = kv };
        return Engine.Load(path, draftHead ? o : o with { Speculative = new SpeculativeOptions { Mode = SpeculativeMode.Off } });
    }

    protected void Check(string path, KvType kv = KvType.F16)
    {
        using Engine engine = Load(path, kv: kv);
        HeldScenarios.ContinuesBitForBit(engine, output, keepReply: false);
        HeldScenarios.ContinuesBitForBit(engine, output, keepReply: true);
        HeldScenarios.FailuresGiveEverythingBack(engine);
        HeldScenarios.AReplyThatCannotGrowGoesOn(engine);
        Assert.Equal(0UL, HeldScenarios.Backend(engine)!.KvHeldBytes);
    }

    [SkippableTheory]
    [InlineData(KvType.F16)]
    [InlineData(KvType.Q8)]
    public void HybridContinuesBitForBitAndGivesTheVramBack(KvType kv) => Check(SyntheticModels.Qwen35Moe, kv);

    [SkippableTheory]
    [InlineData(KvType.F16)]
    [InlineData(KvType.Q8)]
    public void KvOnlyContinuesBitForBitAndGivesTheVramBack(KvType kv) => Check(SyntheticModels.Qwen3, kv);

    [SkippableTheory]
    [Trait("Category", "Model")]
    [InlineData(KvType.F16)]
    [InlineData(KvType.Q8)]
    public void TheDraftHeadContinuesBitForBit(KvType kv) => Check(TestModels.Require(TestModels.Qwen4Wide), kv);

    [SkippableFact]
    public void DeviceLossDropsBothStates()
    {
        using Engine engine = Load(SyntheticModels.Qwen35Moe, draftHead: false);
        HeldScenarios.SmallStore(engine);
        using Session s = engine.CreateSession();
        Assert.True(s.Kv.IsRecurrent);
        Assert.Equal(s.Kv.VramBytes, HeldScenarios.Backend(engine)!.KvHeldBytes);
        int[] a = LongPrompts.Random(engine, 1, 300), b = LongPrompts.Random(engine, 2, 100);
        s.Sync(a, out _);
        HeldScenarios.Generate(s, b, 4);
        Assert.Equal(a.Length, s.HeldTokens);
        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => HeldScenarios.Generate(s, [.. b, 7, 8], 4));
        Assert.Equal(0, s.HeldTokens);
        HeldScenarios.Generate(s, [.. a, 7], 4);
        Assert.Equal((1, 0), (engine.Recoveries, s.LastStats.ReusedTokens));
        Assert.Equal(s.Kv.VramBytes, HeldScenarios.Backend(engine)!.KvHeldBytes);
    }

    /// <summary>Nothing held, and the loss is met where the recurrent states go back to a checkpoint, or where
    /// <see cref="Session.Clear"/> returns to a held conversation: one failure, then the next request recovers.</summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ALossOutsideAForwardPassIsRecorded(bool clear)
    {
        using Engine engine = Load(SyntheticModels.Qwen35Moe, draftHead: false);
        HeldScenarios.SmallStore(engine);
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 300);
        HeldScenarios.Generate(s, a, 4);
        if (clear)
        {
            HeldScenarios.Generate(s, LongPrompts.Random(engine, 2, 100), 4);
        }
        Assert.Equal(clear, s.HeldTokens > 0);
        Assert.True(engine.SimulateDeviceLoss());
        // The next turn renders the reply again, so it starts with a cut.
        Assert.Throws<DeviceRemovedException>(() =>
        {
            if (clear)
            {
                s.Clear();
            }
            else
            {
                HeldScenarios.Generate(s, [.. a, 7, 8], 4);
            }
        });
        Assert.True(engine.IsDeviceLost);
        Assert.Equal(0, s.HeldTokens);
        Assert.Equal(4, HeldScenarios.Generate(s, [.. a, 7, 8], 4).Length);
        Assert.Equal((1, 0), (engine.Recoveries, s.LastStats.ReusedTokens));
    }
}

/// <summary><see cref="HeldConversationDeviceChecks"/> on WARP (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class HeldConversationWarpTests(WarpFixture fixture, ITestOutputHelper output) : HeldConversationDeviceChecks(fixture, output);

/// <summary><see cref="HeldConversationDeviceChecks"/> on the hardware GPU, and on small real models.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class HeldConversationGpuTests(GpuFixture fixture, ITestOutputHelper output) : HeldConversationDeviceChecks(fixture, output)
{
    public static TheoryData<string> Models => new() { TestModels.Qwen35_08B, TestModels.Qwen3_06B };

    [SkippableTheory]
    [Trait("Category", "Model")]
    [MemberData(nameof(Models))]
    public void RealModelsContinueBitForBit(string model) => Check(TestModels.Require(model));

    /// <summary>A share without room for a second set of recurrent states refuses the hold before anything is
    /// allocated.</summary>
    [SkippableFact]
    [Trait("Category", "Model")]
    public void RecurrentStatesOverTheShareRefuseTheHold()
    {
        using Engine engine = Load(TestModels.Require(TestModels.Qwen35_08B), draftHead: false);
        GpuBackend gpu = HeldScenarios.Backend(engine)!;
        HeldScenarios.SmallStore(engine);
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 300);
        s.Sync(a, out _);
        gpu.KvShareBytes = gpu.KvHeldBytes + (1 << 20);
        ulong before = gpu.KvHeldBytes;
        HeldScenarios.Generate(s, LongPrompts.Random(engine, 2, 40), 4);
        Assert.Equal((0, a.Length), (s.LastStats.HeldTokens, s.LastStats.ParkedTokens));
        Assert.Equal(before, gpu.KvHeldBytes);
    }
}

/// <summary>What a title-sized request costs a 16K-token conversation on the models agents use, with the conversation
/// held, parked in RAM, and dropped (a RAM budget of 64 MiB). Prints the times; asserts only that
/// the held conversation came back. The disk tier is
/// off.</summary>
public abstract class HeldConversationTiming(string model, ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData("hold")]
    [InlineData("park")]
    [InlineData("drop")]
    public void ATitleRequestBesideALongConversation(string mode)
    {
        Slow.Require();
        GpuGate.Require();
        TestModels.Require(model);
        var log = new System.Collections.Concurrent.ConcurrentQueue<string>();
        using Engine engine = BigEngines.Load(model, new EngineOptions
        {
            Context = 65536, Device = ComputeDevice.Gpu, Log = log.Enqueue, PrefixCacheDiskBytes = 0,
            PrefixCacheBytes = mode == "drop" ? 64L << 20 : 2L << 30, KvFirst = mode == "hold",
        });
        engine.PrefixStore = new PrefixStore(engine.PrefixStore!.BudgetBytes, new PrefixCacheOptions { HoldMinBytes = 0 });
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 16384);
        GpuBackend gpu = HeldScenarios.Backend(engine)!;

        int[] Turn(string what, int[] prompt, int max)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            int[] reply = HeldScenarios.Generate(s, prompt, max);
            GenerationStats t = s.LastStats;
            output.WriteLine($"{mode} {what}: {sw.Elapsed.TotalSeconds:F2} s (swap {t.SwapSeconds:F2}, prefill {t.PrefillSeconds:F2}), " +
                             $"prompt {t.PromptTokens}, reused {t.ReusedTokens} ({t.PrefixSource}), held {t.HeldTokens}, parked {t.ParkedTokens}, " +
                             $"KV {gpu.KvHeldBytes >> 20} MiB");
            return reply;
        }

        int[] reply = Turn("long prompt", a, 32);
        int[] next = [.. a, .. reply];
        for (int i = 0; i < 3; i++)
        {
            ulong kv = gpu.KvHeldBytes;
            Turn($"title {i}", LongPrompts.Random(engine, 10 + i, 200), 32);
            if (mode == "hold")
            {
                Assert.Equal(next.Length, s.LastStats.HeldTokens);
                Assert.Equal(kv, gpu.KvHeldBytes);
            }
            next = [.. next, .. LongPrompts.Random(engine, 20 + i, 100)];
            reply = Turn($"next turn {i}", next, 32);
            if (mode == "hold")
            {
                Assert.Equal(PrefixSource.Live, s.LastStats.PrefixSource);
            }
            next = [.. next, .. reply];
        }
        foreach (string line in log.Where(l => l.StartsWith("prefix-cache:", StringComparison.Ordinal) ||
                                               l.Contains("KV cache", StringComparison.Ordinal)))
        {
            output.WriteLine(line);
        }
    }

    /// <summary>Without a RAM budget, a title and the next turn beside conversations of several lengths, held or dropped and
    /// read again: what <see cref="PrefixCacheOptions.NoRamHoldMinTokens"/> and
    /// <see cref="PrefixCacheOptions.NoRamHoldMinTokensBesideExperts"/> are set by.</summary>
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATitleRequestWithoutARamBudget(bool hold)
    {
        Slow.Require();
        GpuGate.Require();
        TestModels.Require(model);
        using Engine engine = BigEngines.Load(model, new EngineOptions
        {
            Context = 65536, Device = ComputeDevice.Gpu, PrefixCacheDiskBytes = 0, PrefixCacheBytes = 0, KvFirst = true,
        });
        int min = hold ? 1 : int.MaxValue;
        engine.PrefixStore = new PrefixStore(0, new PrefixCacheOptions { NoRamHoldMinTokens = min, NoRamHoldMinTokensBesideExperts = min });
        using Session s = engine.CreateSession();
        int seed = 1;
        foreach (int length in (int[])[512, 512, 1024, 2048, 4096, 8192]) // the first one warms up
        {
            s.Clear();
            int[] next = LongPrompts.Random(engine, seed++, length);
            next = [.. next, .. HeldScenarios.Generate(s, next, 8)];
            double title = 0, turn = 0;
            const int Rounds = 5;
            for (int i = 0; i < Rounds; i++)
            {
                int[] prompt = LongPrompts.Random(engine, seed++, 200);
                var sw = System.Diagnostics.Stopwatch.StartNew(); // the return to the held conversation is not in the statistics
                HeldScenarios.Generate(s, prompt, 32);
                title += sw.Elapsed.TotalSeconds;
                Assert.Equal(hold, s.LastStats.HeldTokens > 0);
                next = [.. next, .. LongPrompts.Random(engine, seed++, 100)];
                sw.Restart();
                int[] reply = HeldScenarios.Generate(s, next, 32);
                turn += sw.Elapsed.TotalSeconds;
                next = [.. next, .. reply];
            }
            output.WriteLine($"{(hold ? "hold" : "drop")} {length} tokens: title {title / Rounds:F3} s, next turn {turn / Rounds:F3} s, " +
                             $"both {(title + turn) / Rounds:F3} s");
        }
    }
}

[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class HeldConversationTimingQwen35Tests(ITestOutputHelper output) : HeldConversationTiming(TestModels.Qwen35_9B, output);

[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
[Trait("Category", "Huge")]
[Trait(HugeModel.Trait, HugeModel.Qwen4)]
public class HeldConversationTimingQwen4Tests(ITestOutputHelper output) : HeldConversationTiming(TestModels.Qwen4_35B_A3B, output);
