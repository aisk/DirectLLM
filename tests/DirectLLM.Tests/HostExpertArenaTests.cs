using DirectLLM.Storage;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The host expert arena's slot bookkeeping: LRU eviction, pins, shrinking and growing, publication of
/// complete slots only, advisory (prefetch) reservations and their protection, orphaned fills, and many threads at
/// once.</summary>
public class HostExpertArenaTests(ITestOutputHelper output)
{
    [Fact]
    public unsafe void ArenaEvictsLeastRecentlyUsedUnpinned()
    {
        using var a = new HostExpertArena(3, 1000, 10);
        Assert.Equal(1024, a.SlotBytes); // 64-byte aligned stride
        int[] s = new int[3];
        for (int k = 0; k < 3; k++)
        {
            s[k] = a.Reserve(k, stamp: 1);
            a.Slot(s[k])[0] = (byte)k; // the slot memory is usable
            a.Publish(s[k]);
            a.Unpin(s[k]);
        }
        Assert.Equal(3, a.Used);
        // LRU order: 0, 1, 2 (oldest first). Using 0 again makes 1 the victim.
        Assert.Equal(new[] { s[0], s[1], s[2] }, a.LruOrder());
        Assert.True(a.TryPin(0, 2, out int slot0, out bool ready0));
        Assert.True(ready0);
        a.Unpin(slot0);
        Assert.Equal(new[] { s[1], s[2], s[0] }, a.LruOrder());
        // A pinned entry is not an eviction candidate.
        Assert.True(a.TryPin(1, 2, out int slot1, out _));
        int s3 = a.Reserve(3, 3);
        Assert.Equal(s[2], s3); // 1 is pinned, 2 is the least recently used unpinned
        Assert.Equal(-1, a.Find(2));
        Assert.Equal(1, a.Evictions);
        a.Publish(s3);
        // Everything pinned: no slot.
        Assert.True(a.TryPin(0, 3, out _, out _));
        Assert.Equal(-1, a.Reserve(4, 3));
        a.Unpin(slot1);
        Assert.Equal(slot1, a.Reserve(4, 3));
    }

    [Fact]
    public unsafe void ArenaShrinksFromTheHighEndAndGrowsBack()
    {
        // 8 slots of 3 KiB: slot ends are not page aligned, so the last live slot's page must stay committed.
        using var a = new HostExpertArena(8, 3072, 16);
        for (int k = 0; k < 6; k++)
        {
            int s = a.Reserve(k, stamp: 1);
            Assert.Equal(k, s);
            a.Slot(s)[a.SlotBytes - 1] = (byte)(k + 1);
            a.Publish(s);
            a.Unpin(s);
        }
        Assert.True(a.TryPin(4, 2, out int pinned, out _)); // slot 4 pinned
        int loading = a.Reserve(6, 2, advisory: true); // slot 6 loading
        Assert.Equal(6, loading);
        // From the top: 7 (free) goes, 6 (loading) stops the walk.
        Assert.Equal(1, a.Shrink(4, floor: 2));
        Assert.Equal(7, a.LiveSlots);
        a.Publish(loading);
        // 6 (ready) and 5 (ready) go, 4 (pinned) stops it; their experts are forgotten.
        Assert.Equal(2, a.Shrink(4, floor: 2));
        Assert.Equal(5, a.LiveSlots);
        Assert.Equal(-1, a.Find(5));
        Assert.Equal(-1, a.Find(6));
        Assert.Equal(5 * a.SlotBytes, a.Bytes);
        Assert.Equal(4, a.Slot(3)[a.SlotBytes - 1]); // the live slots keep their data
        Assert.Equal(5, a.Slot(4)[a.SlotBytes - 1]);
        Assert.Throws<ArgumentOutOfRangeException>(() => a.Slot(5));
        a.Unpin(pinned);
        Assert.Equal(3, a.Shrink(10, floor: 2)); // the floor
        Assert.Equal(2, a.LiveSlots);
        Assert.Equal(2, a.Used);
        Assert.Equal(-1, a.Reserve(9, 3, advisory: true, protectFrom: 1)); // only recent entries left
        // Grow: the slots come back free and writable, handed out from the lowest.
        Assert.Equal(4, a.Grow(4));
        Assert.Equal(6, a.LiveSlots);
        Assert.Equal(2, a.Reserve(9, 3));
        a.Slot(5)[0] = 1;
        Assert.Equal(2, a.Grow(10));
        Assert.Equal(0, a.Grow(1)); // at the maximum
        Assert.Equal(8, a.LiveSlots);
        Assert.Equal(a.MaxBytes, a.Bytes);
    }

    [Fact]
    public void ArenaPublishesOnlyCompleteSlots()
    {
        using var a = new HostExpertArena(2, 64, 4);
        int s = a.Reserve(1, 1);
        // Loading: mapped (nobody starts a second read) but not ready, and not evictable.
        Assert.True(a.TryPin(1, 1, out int same, out bool ready));
        Assert.Equal(s, same);
        Assert.False(ready);
        Assert.Empty(a.LruOrder());
        a.Publish(s);
        Assert.True(a.IsReady(s));
        Assert.Equal(2, a.PinCount(s));
        a.Unpin(s);
        a.Unpin(s);
        Assert.Equal(new[] { s }, a.LruOrder());
        Assert.Throws<InvalidOperationException>(() => a.Unpin(s));
        Assert.Throws<InvalidOperationException>(() => a.Reserve(1, 1)); // already cached
        // A failed fill: aborted, unless someone pinned it meanwhile (that pinner re-reads it).
        int t = a.Reserve(2, 1, advisory: true);
        Assert.Equal(0, a.PinCount(t));
        Assert.True(a.TryPin(2, 1, out _, out bool r2));
        Assert.False(r2);
        Assert.False(a.Abort(t));
        Assert.Equal(t, a.Find(2));
        a.Publish(t);
        a.Unpin(t);
        int u = a.Reserve(3, 5); // evicts the LRU tail
        Assert.True(a.Abort(u, force: true));
        Assert.Equal(-1, a.Find(3));
    }

    [Fact]
    public void AdvisoryReservationsNeverEvictRecentEntries()
    {
        using var a = new HostExpertArena(2, 64, 8);
        foreach (int k in new[] { 0, 1 })
        {
            int s = a.Reserve(k, stamp: 5);
            a.Publish(s);
            a.Unpin(s);
        }
        // Both used at step 5: a prefetch protecting steps >= 5 gets nothing; protecting >= 6 may evict.
        Assert.Equal(-1, a.Reserve(2, 6, advisory: true, protectFrom: 5));
        Assert.Equal(-1, a.Find(2));
        int p = a.Reserve(2, 6, advisory: true, protectFrom: 6);
        Assert.True(p >= 0);
        Assert.Equal(-1, a.Find(0)); // the older one
        // Demand reservations always take the tail.
        a.Publish(p);
        Assert.True(a.Reserve(3, 6) >= 0);
    }

    [Fact]
    public void ScanEntriesAreEvictedFirst()
    {
        using var a = new HostExpertArena(3, 64, 8);
        int keep = a.Reserve(0, 1);
        a.Publish(keep);
        a.Unpin(keep);
        int scan = a.Reserve(1, 2, scan: true);
        a.Publish(scan);
        a.Unpin(scan);
        Assert.Equal(scan, a.LruOrder()[0]);
    }

    [Fact]
    public void AdvisoryEntriesAreProtectedFromTheNextPrefetch()
    {
        using var a = new HostExpertArena(3, 64, 8);
        int old = a.Reserve(0, stamp: 1);
        a.Publish(old);
        a.Unpin(old);
        // Step 6: two prefetches (for L+1) land, unused so far.
        int p = a.Reserve(1, 6, advisory: true, protectFrom: 5);
        a.Publish(p);
        int q = a.Reserve(2, 6, advisory: true, protectFrom: 5);
        a.Publish(q);
        // The L+2 prefetch of the same step may evict the old entry, but not the fresh prefetches.
        int r = a.Reserve(3, 6, advisory: true, protectFrom: 5);
        Assert.Equal(old, r);
        a.Publish(r);
        Assert.Equal(-1, a.Reserve(4, 6, advisory: true, protectFrom: 5));
        Assert.Equal(p, a.Find(1));
        Assert.Equal(q, a.Find(2));
    }

    [Fact]
    public void OrphanedFillIsFreedWithItsLastPin()
    {
        using var a = new HostExpertArena(2, 64, 8);
        int s = a.Reserve(1, 1, advisory: true);
        Assert.True(a.TryPin(1, 1, out _, out bool ready));
        Assert.False(ready);
        Assert.False(a.Abort(s)); // the prefetch failed while a waiter held a pin
        Assert.Equal(1, a.Loading);
        a.Unpin(s); // the waiter's re-read failed too
        Assert.Equal(0, a.Loading);
        Assert.Equal(-1, a.Find(1));
        Assert.Equal(0, a.Used);
    }

    /// <summary>Publish, pin and unpin from several threads at once (reader threads publish while the forward thread
    /// and background uploads pin): no slot is handed out half-written, and the bookkeeping balances at the end.
    /// The run is bounded by work, not by time: the threads go on until the owners made <c>Reservations</c>
    /// reservations and the pinners checked <c>Checks</c> ready slots, both while the others run. (It used to stop
    /// after two seconds of wall time and then require 1000 checks, which a loaded machine or a starved thread pool
    /// did not always reach: the tasks started late or got few time slices.) Dedicated threads, so the thread
    /// pool's injection rate does not matter.</summary>
    [Fact]
    public void ArenaStressManyThreads()
    {
        const int keys = 64, slots = 16, Reservations = 200_000, Checks = 50_000;
        var stallLimit = TimeSpan.FromSeconds(30);
        using var a = new HostExpertArena(slots, 64, keys);
        var toPublish = new System.Collections.Concurrent.BlockingCollection<int>();
        var errors = new System.Collections.Concurrent.ConcurrentQueue<string>();
        long stamp = 1, pinsChecked = 0, reserved = 0;
        bool stop = false;

        unsafe void Owner(int part)
        {
            var rng = new Random(part);
            while (!Volatile.Read(ref stop))
            {
                int key = rng.Next(keys / 2) * 2 + part; // each owner reserves only its own keys
                if (a.Find(key) >= 0)
                {
                    continue;
                }
                long now = Interlocked.Increment(ref stamp);
                bool advisory = rng.Next(2) == 0;
                int s = a.Reserve(key, now, advisory, protectFrom: now - 4);
                if (s < 0)
                {
                    Thread.Yield();
                    continue;
                }
                Interlocked.Increment(ref reserved);
                *(int*)a.Slot(s) = key;
                if (advisory)
                {
                    toPublish.Add(s); // a "reader thread" publishes or aborts it
                }
                else
                {
                    a.Publish(s);
                    a.Unpin(s);
                }
            }
        }

        void Reader()
        {
            var rng = new Random(99);
            foreach (int s in toPublish.GetConsumingEnumerable())
            {
                if (rng.Next(10) == 0)
                {
                    a.Abort(s); // a pinner may hold it: then it is orphaned
                }
                else
                {
                    a.Publish(s);
                }
            }
        }

        unsafe void Pinner(int seed)
        {
            var rng = new Random(seed);
            while (!Volatile.Read(ref stop))
            {
                // Pinners never block: on an oversubscribed CPU they would take the owners' and the reader's turns.
                Thread.Yield();
                int key = rng.Next(keys);
                if (!a.TryPin(key, Interlocked.Read(ref stamp), out int s, out bool ready))
                {
                    continue;
                }
                if (ready)
                {
                    if (*(int*)a.Slot(s) != key)
                    {
                        errors.Enqueue($"slot {s} holds {*(int*)a.Slot(s)}, expected {key}");
                    }
                    Interlocked.Increment(ref pinsChecked);
                }
                if (rng.Next(4) == 0)
                {
                    Thread.SpinWait(50);
                }
                a.Unpin(s);
            }
        }

        // The threads run at the CPU workers' priority (WorkerThreads), so CPU tests running in parallel do not
        // starve them.
        Thread[] workers =
        [
            WorkerThreads.Start(() => Owner(0), "arena-owner-0"), WorkerThreads.Start(() => Owner(1), "arena-owner-1"),
            .. Enumerable.Range(0, 3).Select(i => WorkerThreads.Start(() => Pinner(i), $"arena-pinner-{i}")),
        ];
        Thread reader = WorkerThreads.Start(Reader, "arena-reader");
        // A guard against a livelock or a deadlock only: it fails when a count still short of its target has not moved
        // for stallLimit. On an idle machine the work takes well under a second; on one core next to other tests it
        // took minutes while both counts kept moving, which a fixed limit on the whole run (two minutes) called a
        // livelock.
        var guard = System.Diagnostics.Stopwatch.StartNew();
        TimeSpan reservedMoved = TimeSpan.Zero, pinsMoved = TimeSpan.Zero;
        long lastReserved = 0, lastPins = 0;
        bool stalled = false;
        while ((Interlocked.Read(ref reserved) < Reservations || Interlocked.Read(ref pinsChecked) < Checks) && errors.IsEmpty)
        {
            Thread.Sleep(1);
            long r = Interlocked.Read(ref reserved), p = Interlocked.Read(ref pinsChecked);
            TimeSpan now = guard.Elapsed;
            (lastReserved, reservedMoved) = r != lastReserved ? (r, now) : (lastReserved, reservedMoved);
            (lastPins, pinsMoved) = p != lastPins ? (p, now) : (lastPins, pinsMoved);
            if ((r < Reservations && now - reservedMoved > stallLimit) || (p < Checks && now - pinsMoved > stallLimit))
            {
                stalled = true;
                break;
            }
        }
        Volatile.Write(ref stop, true);
        foreach (Thread t in workers)
        {
            t.Join();
        }
        toPublish.CompleteAdding();
        reader.Join();
        output.WriteLine($"{pinsChecked} ready pins checked, {reserved} reservations, {a.Evictions} evictions in {guard.ElapsedMilliseconds} ms");
        Assert.Empty(errors);
        Assert.False(stalled, $"no progress for {stallLimit.TotalSeconds:F0} s: a livelock or a deadlock");
        Assert.True(reserved >= Reservations && pinsChecked >= Checks);
        Assert.Equal(0, a.TotalPins);
        Assert.Equal(0, a.Loading);
        Assert.Equal(a.Used, a.LruOrder().Length); // every mapped slot is an eviction candidate again
    }
}
