using DirectLLM.Model;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Tests;

/// <summary>The chained hash every tier names prefixes by and the one eviction score
/// (docs/design-prefix-cache.md, "Chains and blocks", "Eviction score"), no model.</summary>
public class PrefixChainAndScoreTests
{
    private static readonly PrefixChain Chain = new(new byte[16]);

    private static int[] Tokens(int start, int count) => Enumerable.Range(start, count).ToArray();

    [Fact]
    public void EqualPrefixesHaveEqualHashesAtEveryBoundary()
    {
        int[] a = [.. Tokens(0, 1000), .. Tokens(5000, 300)];
        int[] b = [.. Tokens(0, 1000), .. Tokens(7000, 600)];
        UInt128[] ha = Chain.Boundaries(a, null), hb = Chain.Boundaries(b, null);
        Assert.Equal(ha[..3], hb[..3]); // 256, 512, 768: shared
        Assert.NotEqual(ha[3], hb[3]); // 1024: past the divergence at 1000
        // A position that is not a boundary chains from the boundary before it, the same way in both lookups.
        Assert.Equal(Chain.At(a, null, [700])[0], Chain.At(ha, a, null, 700));
        Assert.Equal(Chain.At(a, null, [700])[0], Chain.At(b, null, [700])[0]);
        Assert.Equal(ha[1], Chain.At(a, null, [512])[0]);
        Assert.Equal(Chain.Root, Chain.At(ha, a, null, 0));
    }

    [Fact]
    public void ATokenAMediaKeyOrTheSaltChangesEveryHashFromItsBlockOn()
    {
        int[] a = Tokens(0, 1024);
        int[] changed = (int[])a.Clone();
        changed[300] = 99_999;
        UInt128[] ha = Chain.Boundaries(a, null);
        UInt128[] hc = Chain.Boundaries(changed, null);
        Assert.Equal(ha[0], hc[0]);
        Assert.All(Enumerable.Range(1, 3), i => Assert.NotEqual(ha[i], hc[i]));
        UInt128[] hm = Chain.Boundaries(a, p => p == 600 ? 42UL : 0);
        Assert.Equal(ha[..2], hm[..2]);
        Assert.NotEqual(ha[2], hm[2]);
        Assert.NotEqual(ha[3], hm[3]);
        // A text position hashes the same through the media path (key 0) as through the text path.
        Assert.Equal(ha, Chain.Boundaries(a, _ => 0));
        byte[] salt = new byte[16];
        salt[0] = 1;
        UInt128[] hs = new PrefixChain(salt).Boundaries(a, null);
        Assert.All(Enumerable.Range(0, 4), i => Assert.NotEqual(ha[i], hs[i]));
    }

    [Fact]
    public void TheRamTiersNamesAreTheDisksPositions()
    {
        int[] a = Tokens(0, 1100);
        PrefixBlock[] blocks = PrefixBlocks.Of(a, extra: [596, 1100], chain: Chain);
        UInt128[] boundaries = Chain.Boundaries(a, null);
        foreach (PrefixBlock b in blocks)
        {
            Assert.Equal(Chain.At(boundaries, a, null, b.Position), b.Hash);
        }
        Assert.Equal([256, 512, 596, 768, 1024, 1100], blocks.Select(b => b.Position));
    }

    // ------------------------------------------------------------------ score

    private static readonly DateTimeOffset T0 = new(2026, 12, 1, 0, 0, 0, TimeSpan.Zero);

    [Fact]
    public void TheCountDecaysByTheHalfLifeAndAUseAddsOne()
    {
        var u = UseCount.First(T0);
        Assert.Equal(1, PrefixScore.Decayed(u, T0, PrefixScore.RamHalfLife), 9);
        Assert.Equal(0.5, PrefixScore.Decayed(u, T0.AddHours(1), PrefixScore.RamHalfLife), 9);
        Assert.Equal(0.25, PrefixScore.Decayed(u, T0.AddDays(14), PrefixScore.DiskHalfLife), 9);
        UseCount twice = PrefixScore.Use(u, T0.AddHours(1), PrefixScore.RamHalfLife);
        Assert.Equal(1.5, twice.F, 9);
        Assert.Equal(T0.AddHours(1), twice.Last);
    }

    [Fact]
    public void FrequencyRecencySizeAndCostEnterOneScore()
    {
        DateTimeOffset now = T0.AddHours(2);
        var once = UseCount.First(T0);
        UseCount thrice = PrefixScore.Use(PrefixScore.Use(once, T0, PrefixScore.RamHalfLife), T0, PrefixScore.RamHalfLife);
        var recent = UseCount.First(now);
        ScoreView[] views =
        [
            new(once, Saved: 10, Bytes: 1 << 30), // 0: old, one use
            new(thrice, Saved: 10, Bytes: 1 << 30), // 1: old, three uses
            new(recent, Saved: 10, Bytes: 1 << 30), // 2: one use, now
            new(once, Saved: 10, Bytes: 256 << 20), // 3: old, one use, a quarter of the bytes
            new(once, Saved: 40, Bytes: 1 << 30), // 4: old, one use, four times the prefill it saves
        ];
        List<int> order = PrefixScore.EvictionOrder(views, now, PrefixScore.RamHalfLife);
        Assert.Equal(0, order[0]);
        // Three uses two hours ago count 0.75; a quarter of the bytes or four times the saving ties with one use now
        // (1.0 each) and loses on age.
        Assert.Equal(2, order[^1]);
        Assert.True(order.IndexOf(1) < order.IndexOf(3));
        Assert.Equal(PrefixScore.Score(views[3], now, PrefixScore.RamHalfLife), PrefixScore.Score(views[4], now, PrefixScore.RamHalfLife), 9);
    }

    [Fact]
    public void WhatTheDiskAlsoHoldsLeavesRamNinetyTimesSooner()
    {
        // The 9B's 20K prefix (720 MiB of KV), RAM tier: without it, a 23 s prefill or, on a 3 GB/s disk, a read.
        var rates = new PrefixRates(900, 5e9, 3e9);
        long bytes = 720L << 20;
        double nowhereElse = PrefixScore.Prefill(20480, rates.PrefillTokensPerSecond) - PrefixScore.Transfer(bytes, rates.UploadBytesPerSecond);
        double onDisk = PrefixScore.Transfer(bytes, Math.Min(rates.DiskBytesPerSecond!.Value, rates.UploadBytesPerSecond), 0.005);
        Assert.True(nowhereElse / onDisk > 50, $"{nowhereElse / onDisk}");
        var u = UseCount.First(T0);
        List<int> order = PrefixScore.EvictionOrder([new(u, nowhereElse, bytes), new(u, onDisk, bytes)], T0, PrefixScore.RamHalfLife);
        Assert.Equal([1, 0], order);
    }

    [Fact]
    public void LeavesGoFirstAndPinsStay()
    {
        var u = UseCount.First(T0);
        // A head (0) with a low score and two tails; the head may only go after both tails.
        ScoreView[] views =
        [
            new(u, Saved: 1, Bytes: 1 << 30),
            new(u, Saved: 50, Bytes: 1 << 20, Parent: 0),
            new(u, Saved: 60, Bytes: 1 << 20, Parent: 0),
            new(u, Saved: 0.5, Bytes: 1 << 30, Pinned: true),
        ];
        Assert.Equal([1, 2, 0], PrefixScore.EvictionOrder(views, T0, PrefixScore.DiskHalfLife));
        // Only as many as the bytes asked for.
        Assert.Equal([1], PrefixScore.EvictionOrder(views, T0, PrefixScore.DiskHalfLife, bytes: 1));
    }

    [Fact]
    public void AnAnchorNothingCanUseLeavesTheRamTier()
    {
        var store = new PrefixStore(1L << 30, new PrefixCacheOptions());
        var anchor = new PrefixAnchor(4096, 7, [new float[1000]], AnchorKind.Grid);
        store.AddAnchor(anchor);
        store.HoldLive(anchor);
        Assert.Equal(4000, store.AnchorBytes);
        store.DropUnreachableAnchors();
        Assert.True(anchor.IsAlive);
        store.ReleaseLive(anchor); // the live conversation moved on and no entry holds it
        store.DropUnreachableAnchors();
        Assert.False(anchor.IsAlive);
        Assert.Equal(0, store.Bytes);
    }

    [Fact]
    public void TheRamStoreEvictsByScoreUnderAnInjectedClock()
    {
        var clock = new ManualClock(T0);
        var store = new PrefixStore(100L << 20, new PrefixCacheOptions()) { Time = clock };
        var evicted = new List<Eviction>();
        PrefixEntry a = store.Add(Snap(Tokens(0, 2000), 40), null, evicted);
        clock.Advance(TimeSpan.FromHours(3));
        store.Add(Snap(Tokens(10_000, 2000), 40), null, evicted);
        store.Touch(a); // a used again now: 1 + 1/8
        clock.Advance(TimeSpan.FromMinutes(1));
        store.Add(Snap(Tokens(20_000, 2000), 40), null, evicted);
        Assert.Equal([0, 20_000], store.Entries.Select(e => e.Snapshot.Tokens[0]));
        Assert.Equal(1, a.Restores);
        Assert.Equal(T0.AddHours(3), a.LastUsedTime);
        Assert.Equal(T0, a.Created);
    }

    /// <summary>An anchor ranks below its entry and both go: the entry leaves first, so that it can be written with the
    /// anchor.</summary>
    [Fact]
    public void AnEvictedEntryStillHasItsAnchors()
    {
        var anchor = new PrefixAnchor(1024, 1, [new float[16 << 20]], AnchorKind.Grid);
        bool? alive = null;
        var store = new PrefixStore(1L << 30, new PrefixCacheOptions())
        {
            Time = new ManualClock(T0), OnEviction = (e, _) => alive = e.Snapshot.Anchors[0].IsAlive,
        };
        SessionSnapshot s = Snap(Tokens(0, 9000), 1);
        store.Add(new SessionSnapshot(s.Main, null, 0, [anchor]), null, []);
        store.ShrinkTo(8L << 20, null, EvictionReason.RamPressure, []); // the anchor is enough
        Assert.Equal((1, false), (store.Count, anchor.IsAlive));

        var again = new PrefixAnchor(1024, 1, [new float[16 << 20]], AnchorKind.Grid);
        store.Clear(EvictionReason.Superseded, []);
        store.Add(new SessionSnapshot(s.Main, null, 0, [again]), null, []);
        store.ShrinkTo(0, null, EvictionReason.RamPressure, []);
        Assert.Equal((true, 0, false), (alive, store.Count, again.IsAlive));
    }

    private static SessionSnapshot Snap(int[] tokens, int mib) => new(new KvCacheState
    {
        Length = tokens.Length,
        Capacity = 1 << 16,
        FirstLayer = 0,
        Log = tokens,
        Layers = [new KvLayerState { Length = tokens.Length, K = new byte[mib << 19], V = new byte[mib << 19] }],
    }, null);
}

/// <summary>A clock tests move by hand.</summary>
internal sealed class ManualClock(DateTimeOffset start) : TimeProvider
{
    private DateTimeOffset _now = start;

    public override DateTimeOffset GetUtcNow() => _now;

    public override long TimestampFrequency => TimeSpan.TicksPerSecond;

    public override long GetTimestamp() => _now.UtcTicks;

    public void Advance(TimeSpan by) => _now += by;
}
