using DirectLLM.Gpu;

namespace DirectLLM.Tests;

/// <summary>The VRAM expert cache's slot LRU: free slots first, pinned hits, scan (prefill) demotion.</summary>
public class ExpertSlotLruTests
{
    [Fact]
    public void LruFillsFreeSlotsThenEvictsLeastRecentlyUsed()
    {
        var lru = new ExpertSlotLru(3, 10);
        lru.BeginBatch();
        Assert.Equal(0, lru.Allocate(0, out int ev));
        Assert.Equal(-1, ev);
        Assert.Equal(1, lru.Allocate(1, out _));
        lru.BeginBatch();
        Assert.Equal(2, lru.Allocate(2, out _));
        Assert.Equal(3, lru.Used);

        // Use 0 again: 1 becomes the least recently used.
        lru.BeginBatch();
        Assert.True(lru.TryHit(0, out int s0));
        Assert.Equal(0, s0);
        lru.BeginBatch();
        Assert.Equal(1, lru.Allocate(3, out ev));
        Assert.Equal(1, ev);
        Assert.Equal(-1, lru.Find(1));
        Assert.Equal(1, lru.Find(3));
        Assert.Equal([2, 0, 1], lru.LruOrder().ToArray());
        Assert.Equal(1, lru.Evictions);
        Assert.Equal(1, lru.Hits);
        Assert.Equal(4, lru.Misses);
    }

    [Fact]
    public void ColdAllocationsTakeOnlyFreeSlotsAtTheLeastRecentlyUsedEnd()
    {
        var lru = new ExpertSlotLru(4, 10);
        lru.BeginBatch();
        lru.Allocate(0, out _);
        // The preload adds its experts most recent first: each goes behind the ones before it.
        Assert.Equal(1, lru.AllocateCold(5));
        Assert.Equal(2, lru.AllocateCold(6));
        Assert.Equal(-1, lru.AllocateCold(5)); // cached already
        Assert.Equal([0, 5, 6], lru.MruOrder().Select(lru.KeyAt).ToArray());
        Assert.Equal([6, 5, 0], lru.LruOrder().Select(lru.KeyAt).ToArray());
        Assert.Equal(1, lru.Free);
        Assert.Equal(1, lru.Misses); // a preload is no miss
        Assert.Equal(3, lru.AllocateCold(7));
        Assert.Equal(-1, lru.AllocateCold(8)); // full: a cold allocation never evicts
        Assert.Equal(0, lru.Evictions);
        Assert.Equal(3, lru.Find(7));
        // A forward pass evicts the coldest preloaded expert first, and a hit makes one the most recent.
        lru.BeginBatch();
        Assert.True(lru.TryHit(6, out _));
        Assert.Equal(3, lru.Allocate(9, out int evicted));
        Assert.Equal(7, evicted);
        Assert.Equal([9, 6, 0, 5], lru.MruOrder().Select(lru.KeyAt).ToArray());
    }

    [Fact]
    public void LruNeverEvictsPinnedHits()
    {
        var lru = new ExpertSlotLru(2, 10);
        lru.BeginBatch();
        lru.Allocate(0, out _);
        lru.Allocate(1, out _);
        lru.BeginBatch();
        // Key 0 is the LRU entry, but it is hit (pinned) in this batch: the miss must take key 1's slot.
        Assert.True(lru.TryHit(0, out _));
        Assert.Equal(1, lru.Allocate(5, out int ev));
        Assert.Equal(1, ev);
        // Everything pinned now: no slot for another miss.
        Assert.Equal(-1, lru.Allocate(6, out _));
        Assert.Equal(2, lru.Pinned);
        // Next batch unpins.
        lru.BeginBatch();
        Assert.Equal(0, lru.Pinned);
        Assert.Equal(0, lru.Allocate(6, out ev));
        Assert.Equal(0, ev);
        lru.Invalidate(6);
        Assert.Equal(-1, lru.Find(6));
        Assert.Equal(1, lru.Used);
        Assert.Equal(0, lru.Allocate(7, out ev));
        Assert.Equal(-1, ev);
        Assert.Throws<InvalidOperationException>(() => lru.Allocate(5, out _));
    }

    [Fact]
    public void LruScanEvictionKeepsAStableSubset()
    {
        // 4 slots, a cyclic sweep over 6 keys: LRU would miss every time, MRU eviction keeps keys 0..2.
        var lru = new ExpertSlotLru(4, 6);
        int hits = 0;
        for (int round = 0; round < 5; round++)
        {
            for (int key = 0; key < 6; key++)
            {
                lru.BeginBatch();
                if (lru.TryHit(key, out _))
                {
                    hits++;
                }
                else
                {
                    Assert.True(lru.Allocate(key, out _, scan: true) >= 0);
                }
            }
        }
        Assert.Equal(4 * 3, hits);
        Assert.True(lru.Find(0) >= 0 && lru.Find(1) >= 0 && lru.Find(2) >= 0);
    }

    [Fact]
    public void RetiredSlotsAreNeverHandedOutAgain()
    {
        var lru = new ExpertSlotLru(4, 10);
        lru.BeginBatch();
        for (int k = 0; k < 4; k++)
        {
            Assert.Equal(k, lru.Allocate(k, out _));
        }
        lru.BeginBatch();
        Assert.Equal(1, lru.Retire(1)); // held key 1
        Assert.Equal(-1, lru.Retire(1)); // already retired
        Assert.Equal(-1, lru.Find(1));
        Assert.Equal(3, lru.Used);
        Assert.Equal(1, lru.Retired);
        Assert.True(lru.IsRetired(1));
        // Evictions cycle through the three live slots only.
        for (int k = 4; k < 10; k++)
        {
            lru.BeginBatch();
            Assert.NotEqual(1, lru.Allocate(k, out _));
        }
        // A free slot can be retired too, and a pinned one.
        var lru2 = new ExpertSlotLru(3, 5);
        lru2.BeginBatch();
        lru2.Allocate(0, out _);
        Assert.Equal(-1, lru2.Retire(2)); // free
        Assert.Equal(0, lru2.Retire(0)); // pinned in this batch
        Assert.Equal(0, lru2.Pinned);
        Assert.Equal(1, lru2.Allocate(3, out _));
        Assert.Equal(-1, lru2.Allocate(4, out _)); // the only live slot is pinned
        lru2.Retire(1);
        lru2.BeginBatch();
        Assert.Equal(-1, lru2.Allocate(4, out _)); // nothing left
        Assert.Equal(0, lru2.Used);
    }
}
