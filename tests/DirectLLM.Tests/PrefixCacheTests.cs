using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Tests;

/// <summary>The prefix cache's decision (<see cref="PrefixCachePolicy"/>) and store (<see cref="PrefixStore"/>) on
/// numbers and synthetic snapshots, no model
/// (docs/design-prefix-cache.md, "The park and restore rule").</summary>
public class PrefixCachePolicyTests
{
    private static readonly PrefixCacheOptions O = new();
    private const long Budget = 4L << 30;

    private static LiveView Live(int length, int keep, int promptLength, long bytes = 100 << 20, bool covered = false,
        int? common = null) =>
        new(length, keep, common ?? keep, promptLength, bytes, covered);

    [Fact]
    public void AContinuationIsNotParked()
    {
        // Main request 1 left 17.2K prompt + 300 reply; request 2 keeps the prompt and re-renders the reply.
        PrefixDecision d = PrefixCachePolicy.Decide(Live(17_500, 17_190, 17_200), [], true, Budget, O);
        Assert.False(d.ParkLive);
        Assert.Equal(0, d.RestoreEntryId);
        // A long reply dropped by the next turn (a think block) is still a continuation.
        d = PrefixCachePolicy.Decide(Live(25_000, 17_200, 17_200), [], true, Budget, O);
        Assert.False(d.ParkLive);
        Assert.Equal(NotParked.Continuation, d.NotParked);
    }

    [Fact]
    public void ADivergenceInsideThePromptParks()
    {
        // A title request shares only the template's first tokens.
        PrefixDecision d = PrefixCachePolicy.Decide(Live(17_500, 3, 17_200), [], true, Budget, O);
        Assert.True(d.ParkLive);
        Assert.Equal(0, d.RestoreEntryId);
    }

    [Fact]
    public void TwoConversationsOnOneLongSystemPromptParkEachOther()
    {
        // They share 12K of a 17K prompt: more than half, which llama.cpp's rule would let the other destroy.
        PrefixDecision d = PrefixCachePolicy.Decide(Live(17_500, 12_000, 17_200), [], true, Budget, O);
        Assert.True(d.ParkLive);
        // The parked one comes back for its next turn: it keeps 17.2K, the live one 12K.
        d = PrefixCachePolicy.Decide(Live(17_300, 12_000, 17_100), [new EntryView(1, 17_200)], true, Budget, O);
        Assert.True(d.ParkLive);
        Assert.Equal(1, d.RestoreEntryId);
    }

    [Fact]
    public void ASideRequestUnderTheThresholdIsDropped()
    {
        // The title request's 215 tokens are replaced by the restored main conversation.
        PrefixDecision d = PrefixCachePolicy.Decide(Live(215, 3, 175), [new EntryView(7, 17_200)], true, Budget, O);
        Assert.False(d.ParkLive);
        Assert.Equal(7, d.RestoreEntryId);
    }

    [Fact]
    public void RestoreNeedsTheGain()
    {
        EntryView[] entries = [new EntryView(1, 1_000 + O.MinRestoreGain - 1), new EntryView(2, 900)];
        Assert.Equal(0, PrefixCachePolicy.Decide(Live(5_000, 1_000, 4_000), entries, true, Budget, O).RestoreEntryId);
        entries[0] = new EntryView(1, 1_000 + O.MinRestoreGain);
        Assert.Equal(1, PrefixCachePolicy.Decide(Live(5_000, 1_000, 4_000), entries, true, Budget, O).RestoreEntryId);
    }

    [Fact]
    public void CachePromptFalseRestoresNothingButStillParks()
    {
        PrefixDecision d = PrefixCachePolicy.Decide(Live(17_500, 17_190, 17_200), [new EntryView(1, 17_300)], false,
            Budget, O);
        Assert.True(d.ParkLive); // it would be cleared, though the request continues it
        Assert.Equal(0, d.RestoreEntryId);
    }

    [Fact]
    public void ACoveredStateIsNotParkedAgain()
    {
        PrefixDecision d = PrefixCachePolicy.Decide(Live(17_500, 3, 17_200, covered: true), [], true, Budget, O);
        Assert.False(d.ParkLive);
        Assert.Equal(NotParked.Covered, d.NotParked);
    }

    [Fact]
    public void AStateLargerThanTheBudgetIsNotParked()
    {
        PrefixDecision d = PrefixCachePolicy.Decide(Live(60_000, 3, 59_000, bytes: 3L << 30), [], true, 2L << 30, O);
        Assert.False(d.ParkLive);
        Assert.Equal(NotParked.OverBudget, d.NotParked);
    }
}

/// <summary>The store's superseding, eviction order and budget on synthetic snapshots.</summary>
/// <summary>The planner's automatic prefix cache budget (<see cref="PlacementSolver.PrefixCacheAuto"/>).</summary>
public class PrefixCacheBudgetTests
{
    private const ulong G = 1UL << 30;

    [Fact]
    public void AQuarterOfTheRamLeftCappedAndOffBelowTheMinimum()
    {
        var hw = new HardwareInfo { RamAvailable = 24 * G };
        Assert.Equal((5 * G, "auto"), PlacementSolver.PrefixCacheAuto(hw, 0)); // (24 - 4) / 4
        Assert.Equal(4 * G, PlacementSolver.PrefixCacheAuto(hw, 4 * G).Bytes);
        Assert.Equal(PlacementSolver.PrefixCacheCap, PlacementSolver.PrefixCacheAuto(new HardwareInfo { RamAvailable = 64 * G }, 0).Bytes);
        Assert.Equal(0UL, PlacementSolver.PrefixCacheAuto(hw, 19 * G).Bytes);
        Assert.Equal(0UL, PlacementSolver.PrefixCacheAuto(new HardwareInfo(), 0).Bytes);
        Assert.Equal(2 * G, PlacementSolver.PrefixCacheAuto(hw with { RamLimit = 12 * G }, 0).Bytes);
    }

    [Fact]
    public void BesideTheMmapsPageCacheTwoConversations()
    {
        // Qwen4-35B-A3B on 32 GB: the experts' page cache takes the free RAM; two 17K conversations still fit.
        var hw = new HardwareInfo { RamAvailable = 24 * G };
        (ulong bytes, string note) = PlacementSolver.PrefixCacheAuto(hw, G, pageCacheBytes: 18 * G, entryBytes: 3 * G / 4);
        Assert.Equal(3 * G / 2, bytes);
        Assert.Contains("page cache", note);
        // A smaller page cache leaves the quarter, when that is more.
        Assert.Equal((4 * G, "auto"), PlacementSolver.PrefixCacheAuto(hw, 0, pageCacheBytes: 4 * G, entryBytes: G));
        // Nothing to spare even without the page cache: off.
        Assert.Equal(0UL, PlacementSolver.PrefixCacheAuto(hw, 21 * G, pageCacheBytes: 2 * G, entryBytes: G).Bytes);
    }
}

public class PrefixStoreTests
{
    private const int Mib = 1 << 20;

    /// <summary>A snapshot of <paramref name="tokens"/> with one KV layer of <paramref name="mib"/> MiB and, when
    /// <paramref name="points"/> is given, one recurrent layer that can resume at its length and those positions.</summary>
    private static SessionSnapshot Snap(int[] tokens, int mib, int promptLength = 0, int[]? points = null)
    {
        var layers = new List<KvLayerState>
        {
            new() { Length = tokens.Length, K = new byte[mib * Mib / 2], V = new byte[mib * Mib / 2] },
        };
        if (points is not null)
        {
            layers.Add(new KvLayerState
            {
                Length = tokens.Length,
                State = new float[1],
                Checkpoints = points.Select(p => (p, new float[1])).ToArray(),
            });
        }
        var state = new KvCacheState
        {
            Length = tokens.Length,
            Capacity = 1 << 16,
            FirstLayer = 0,
            Log = tokens,
            Layers = layers.ToArray(),
        };
        return new SessionSnapshot(state, null, promptLength);
    }

    private static int[] Tokens(int start, int count) => Enumerable.Range(start, count).ToArray();

    private static PrefixStore Store(long budgetMib, int maxEntries = 16) =>
        new(budgetMib * Mib, new PrefixCacheOptions { MaxEntries = maxEntries });

    [Fact]
    public void ALongerStateOfTheSameConversationSupersedesTheOlder()
    {
        var store = Store(1024);
        var evicted = new List<Eviction>();
        store.Add(Snap(Tokens(0, 1000), 10), null, evicted);
        store.Add(Snap(Tokens(5000, 800), 10), null, evicted);
        store.Add(Snap(Tokens(0, 2000), 20), null, evicted);
        Assert.Equal([800, 2000], store.Entries.Select(e => e.Snapshot.Length));
        Assert.Equal(EvictionReason.Superseded, Assert.Single(evicted).Reason);
        Assert.Equal(30L * Mib + 4 * 2800, store.Bytes); // the KV bytes and the token logs
    }

    /// <summary>The copy a longer park replaced has no owner but keeps its commit: a park that does not fit has it collected
    /// before a live conversation goes, or the park is refused.</summary>
    [Theory]
    [InlineData(1, 2, null)] // the collection is enough
    [InlineData(2, 1, null)] // it is not: an entry goes too
    [InlineData(9, 0, "commit headroom")]
    public void AParkCollectsReplacedCopiesBeforeItEvicts(int collectionsNeeded, int left, string? refused)
    {
        int collected = 0;
        PrefixStore store = new(1024L * Mib, new PrefixCacheOptions { ReleaseDeadBytes = 8L * Mib });
        store.Release = () => collected++;
        store.Ram = () => new SystemMemory.Info(ulong.MaxValue / 4, 1, collected >= collectionsNeeded ? 1UL << 40 : 0, 0, 0, 0);
        var evicted = new List<Eviction>();
        store.Add(Snap(Tokens(0, 1000), 10), null, evicted);
        store.Add(Snap(Tokens(5000, 800), 10), null, evicted);
        Assert.Equal(0, store.DeadBytes);
        store.Add(Snap(Tokens(0, 2000), 20), null, evicted);
        Assert.Equal(10L * Mib + 4 * 1000, store.DeadBytes);

        string? refusal = Session.MakeRoom(store, 10L * Mib, null, evicted, default);
        Assert.Equal(left, store.Count);
        Assert.Equal(2 - left + 1, collected);
        if (refused is null)
        {
            Assert.Null(refusal);
        }
        else
        {
            Assert.Contains(refused, refusal);
        }
        // Nothing left since: the next park that does not fit does not collect again before it evicts.
        store.Ram = () => new SystemMemory.Info(ulong.MaxValue / 4, 1, 0, 0, 0, 0);
        collected = 0;
        Assert.NotNull(Session.MakeRoom(store, 10L * Mib, null, evicted, default));
        Assert.Equal(left, collected);
    }

    /// <summary>A small rest is not worth the pause before an eviction, unless it is all the park lacks.</summary>
    [Theory]
    [InlineData(1L << 30, 0)]
    [InlineData(1L << 20, 1)]
    public void ASmallRestIsCollectedOnlyWhenItIsEnough(long lacking, int collections)
    {
        int returned = 0;
        PrefixStore store = Store(1024);
        store.Add(Snap(Tokens(0, 1000), 10), null, []);
        store.Add(Snap(Tokens(0, 2000), 10), null, []);
        ulong need = 10UL * Mib + store.Options.CommitReserve;
        store.Release = () => returned++;
        store.Ram = () => new SystemMemory.Info(need, 1, need - (ulong)lacking, 0, 0, 0);
        Assert.NotNull(Session.MakeRoom(store, 10L * Mib, store.Newest, [], default));
        Assert.Equal(collections, returned);
    }

    /// <summary>What the disk queue holds cannot be returned: no pause for it, until the queue has let it go.</summary>
    [Fact]
    public void WhatTheDiskQueueHoldsIsNotCollectedFor()
    {
        int returned = 0;
        long held = 10L * Mib + 4 * 1000;
        PrefixStore store = new(1024L * Mib, new PrefixCacheOptions { ReleaseDeadBytes = 8L * Mib })
        {
            Release = () => returned++, QueuedBytes = () => held, Ram = () => new SystemMemory.Info(0, 1, 0, 0, 0, 0),
        };
        store.Add(Snap(Tokens(0, 1000), 10), null, []);
        store.Add(Snap(Tokens(0, 2000), 10), null, []);
        SystemMemory.Info ram = store.Ram();
        store.ReturnDeadOnce(ref ram);
        Assert.NotNull(Session.MakeRoom(store, 10L * Mib, store.Newest, [], default));
        Assert.Equal(0, returned);
        store.Add(Snap(Tokens(0, 3000), 10), null, []); // another one left, which nobody holds
        store.ReturnDeadOnce(ref ram);
        Assert.Equal((1, held), (returned, store.UnreturnedBytes));
        long written = held;
        held = 0;
        Assert.Equal(written, store.ReturnableBytes);
        store.NoteReleased(written); // the writer's own collection
        store.ReturnDeadOnce(ref ram);
        Assert.Equal((1, 0L), (returned, store.UnreturnedBytes));
    }

    /// <summary>The governor asks at every check while RAM stays short; the collection that returns the memory runs again only
    /// when another entry left.</summary>
    [Fact]
    public void TheGovernorReturnsTheMemoryOnceNotAtEveryCheck()
    {
        int returned = 0;
        PrefixStore store = new(1024L * Mib, new PrefixCacheOptions { ReleaseDeadBytes = 8L * Mib })
        {
            Release = () => returned++,
            Ram = () => new SystemMemory.Info(0, 1, (ulong)returned * 100, 0, 0, 0),
        };
        store.Add(Snap(Tokens(0, 1000), 10), null, []);
        SystemMemory.Info ram = store.Ram();
        Assert.Equal(0UL, store.ReturnDeadOnce(ref ram));
        store.Add(Snap(Tokens(0, 2000), 10), null, []);
        Assert.Equal(100UL, store.ReturnDeadOnce(ref ram));
        Assert.Equal(100UL, ram.CommitAvailable);
        Assert.Equal(0UL, store.ReturnDeadOnce(ref ram));
        Assert.Equal(1, returned);
        store.Add(Snap(Tokens(0, 3000), 10), null, []);
        Assert.Equal(100UL, store.ReturnDeadOnce(ref ram));
        Assert.Equal(2, returned);
    }

    [Fact]
    public void WhatAnotherHolderStillReadsStaysCounted()
    {
        PrefixStore store = Store(1024);
        DiskRowSource queued = AddAndDrop(store); // the rows of the first one, as a queued write holds them
        long held = 1L * Mib + 4 * 1000;
        Assert.Equal(3L * Mib + 4 * 2800, store.DeadBytes);
        store.CollectDead();
        Assert.Equal((held, 3L * Mib + 4 * 2800), (store.DeadBytes, store.UnreturnedBytes));
        GC.KeepAlive(queued);

        [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
        static DiskRowSource AddAndDrop(PrefixStore store)
        {
            SessionSnapshot first = Snap(Tokens(0, 1000), 1);
            store.Add(first, null, []);
            store.Add(Snap(Tokens(5000, 1800), 2), null, []);
            store.ShrinkTo(0, null, EvictionReason.RamPressure, []);
            return DiskWriteJob.RowsOf(first.Main);
        }
    }

    [Fact]
    public void ARecurrentStateSupersedesOnlyWhenItResumesAtTheOldersPrompt()
    {
        // The older: prompt 1000, reply to 1100, checkpoints 996 and 1000.
        SessionSnapshot older = Snap(Tokens(0, 1100), 1, promptLength: 1000, points: [996, 1000]);
        // A newer state that kept only checkpoints past the older's prompt cannot resume there.
        SessionSnapshot far = Snap(Tokens(0, 3000), 1, promptLength: 2900, points: [2000, 2896, 2900]);
        Assert.False(PrefixStore.Supersedes(far, older, slack: 64));
        // One that resumes at the older's prompt (its own checkpoint at 1000) does.
        SessionSnapshot near = Snap(Tokens(0, 3000), 1, promptLength: 2900, points: [1000, 2896, 2900]);
        Assert.True(PrefixStore.Supersedes(near, older, slack: 64));
        // Another conversation never does.
        Assert.False(PrefixStore.Supersedes(Snap(Tokens(1, 3000), 1, points: [1000]), older, slack: 64));
    }

    [Fact]
    public void OverTheBudgetTheLeastRecentlyUsedGoesFirstButNeverTheNewEntry()
    {
        var store = Store(100);
        var evicted = new List<Eviction>();
        PrefixEntry a = store.Add(Snap(Tokens(0, 600), 40), null, evicted);
        store.Add(Snap(Tokens(10_000, 600), 40), null, evicted);
        store.Touch(a); // a restored: b is now the least recently used
        store.Add(Snap(Tokens(20_000, 600), 40), null, evicted);
        Assert.Equal([0, 20_000], store.Entries.Select(e => e.Snapshot.Tokens[0]));
        Assert.Equal(EvictionReason.OverBudget, Assert.Single(evicted).Reason);
        // A state larger than the budget evicts everything else but stays (the caller checks Fits first).
        store.Add(Snap(Tokens(30_000, 600), 150), null, evicted);
        Assert.Single(store.Entries);
        Assert.False(store.Fits(150L * Mib));
    }

    [Fact]
    public void TheEntryAboutToBeRestoredIsNotEvicted()
    {
        var store = Store(100);
        var evicted = new List<Eviction>();
        PrefixEntry a = store.Add(Snap(Tokens(0, 600), 40), null, evicted);
        store.Add(Snap(Tokens(10_000, 600), 40), null, evicted);
        store.Add(Snap(Tokens(20_000, 600), 40), null, evicted, protect: a);
        Assert.Contains(a, store.Entries);
        Assert.DoesNotContain(store.Entries, e => e.Snapshot.Tokens[0] == 10_000);
    }

    [Fact]
    public void EntriesTheLiveStateCoversGoFirst()
    {
        var store = Store(100);
        var evicted = new List<Eviction>();
        store.Add(Snap(Tokens(0, 600), 40), null, evicted);
        store.Add(Snap(Tokens(10_000, 600), 40), null, evicted);
        store.Add(Snap(Tokens(20_000, 600), 40), s => s.Tokens[0] == 10_000, evicted);
        Assert.Equal([0, 20_000], store.Entries.Select(e => e.Snapshot.Tokens[0]));
    }

    [Fact]
    public void TheEntryCountIsBounded()
    {
        var store = Store(1024, maxEntries: 2);
        var evicted = new List<Eviction>();
        for (int i = 0; i < 4; i++)
        {
            store.Add(Snap(Tokens(i * 10_000, 600), 1), null, evicted);
        }
        Assert.Equal(2, store.Count);
        Assert.Equal([20_000, 30_000], store.Entries.Select(e => e.Snapshot.Tokens[0]));
    }

    [Fact]
    public void ShrinkToKeepsTheNewest()
    {
        var store = Store(1024);
        var evicted = new List<Eviction>();
        store.Add(Snap(Tokens(0, 600), 40), null, evicted);
        store.Add(Snap(Tokens(10_000, 600), 40), null, evicted);
        PrefixEntry newest = store.Add(Snap(Tokens(20_000, 600), 40), null, evicted);
        long freed = store.ShrinkTo(0, store.Newest, EvictionReason.RamPressure, evicted);
        Assert.Equal(newest, Assert.Single(store.Entries));
        Assert.True(freed >= 80L * Mib);
        Assert.All(evicted, e => Assert.Equal(EvictionReason.RamPressure, e.Reason));
    }

    [Fact]
    public void ASmallerBudgetEvictsTheNewestLast()
    {
        var store = Store(1024);
        var evicted = new List<Eviction>();
        store.Add(Snap(Tokens(0, 600), 40), null, evicted);
        store.Add(Snap(Tokens(10_000, 600), 40), null, evicted);
        PrefixEntry newest = store.Add(Snap(Tokens(20_000, 600), 60), null, evicted);
        long budgetSeen = 0;
        store.OnEviction = (_, _) => budgetSeen = store.BudgetBytes;
        Assert.True(store.Resize(70L * Mib, evicted) >= 80L * Mib);
        Assert.Equal(newest, Assert.Single(store.Entries));
        Assert.Equal((70L * Mib, 70L * Mib), (budgetSeen, store.BudgetBytes));
        store.Resize(0, evicted);
        Assert.Empty(store.Entries);
        Assert.Equal(3, evicted.Count);
        Assert.Equal(0, store.Resize(1024L * Mib, evicted));
        Assert.Equal(1024L * Mib, store.BudgetBytes);
    }

    [Fact]
    public void AnEvictedConversationIsRecognizedByItsPrompt()
    {
        var store = Store(50);
        var evicted = new List<Eviction>();
        store.Add(Snap(Tokens(0, 600), 40), null, evicted);
        store.Add(Snap(Tokens(10_000, 600), 40), null, evicted); // evicts the first: over budget
        Assert.Equal(600, store.WasEvicted(Tokens(0, 700)));
        Assert.Equal(0, store.WasEvicted(Tokens(1, 700)));
        Assert.Equal(0, store.WasEvicted(Tokens(0, 100))); // too short to tell
    }

    [Fact]
    public void RestorePointsAreTheOnesEveryRecurrentLayerHolds()
    {
        SessionSnapshot s = Snap(Tokens(0, 1100), 1, promptLength: 1000, points: [64, 996, 1000]);
        Assert.Equal([64, 996, 1000, 1100], s.RestorePoints!);
        Assert.Equal(1000, s.SettledLength(1050));
        Assert.Equal(0, s.SettledLength(63));
        Assert.Equal(1050, Snap(Tokens(0, 1100), 1).SettledLength(1050)); // KV only: anywhere
    }

    [Fact]
    public void BlocksNameEveryPrefixSoAShorterOneStaysAddressable()
    {
        // "abc" and "abcde": the longer conversation's blocks start with all of the shorter one's.
        SessionSnapshot shortOne = Snap(Tokens(0, 600), 1, promptLength: 600, points: [596, 600]);
        SessionSnapshot longOne = Snap([.. Tokens(0, 600), .. Tokens(9000, 500)], 1, promptLength: 1100, points: [596, 600, 1096, 1100]);
        Assert.Equal([256, 512, 596, 600], shortOne.Blocks.Select(b => b.Position));
        Assert.Equal([256, 512, 596, 600, 768, 1024, 1096, 1100], longOne.Blocks.Select(b => b.Position));
        Assert.Equal(600, PrefixBlocks.LongestShared(shortOne.Blocks, longOne.Blocks));
        // Fixed boundaries are not restore points of a hybrid state; the checkpoints are.
        Assert.False(longOne.Blocks.Single(b => b.Position == 512).Restorable);
        Assert.True(longOne.Blocks.Single(b => b.Position == 596).Restorable);
        Assert.Equal(600, PrefixBlocks.LongestShared(longOne.Blocks, shortOne.Blocks, restorableOnly: true));
        // A prompt that diverges at token 300 shares the first block only.
        int[] other = [.. Tokens(0, 300), .. Tokens(5000, 400)];
        Assert.Equal(256, PrefixBlocks.LongestShared(PrefixBlocks.Of(other), longOne.Blocks));
        // An image's key is part of the name.
        Assert.NotEqual(PrefixBlocks.Of(Tokens(0, 256))[0].Hash, PrefixBlocks.Of(Tokens(0, 256), p => p == 10 ? 42UL : 0)[0].Hash);
    }
}
