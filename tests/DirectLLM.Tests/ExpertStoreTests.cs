using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Storage;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>The expert store on the experts of the generated <see cref="SyntheticModels.Qwen3Moe"/>: bytes equal to
/// the mmap, CPU MoE parity, prefetch, and its failure paths (failed demand reads and prefetches, slot exhaustion,
/// holds, Dispose with prefetches in flight). The planner's side of the tiers is in PlannerTests, the SSD calibration
/// in CostCalibrationTests.</summary>
public class ExpertStoreTests(ITestOutputHelper output)
{
    private static ExpertStore Store(GgufFile f, ModelConfig c, int slots = 0, PrefetchMode prefetch = PrefetchMode.Off,
        CpuBackend? cpu = null) =>
        new(f, c, new ExpertStoreOptions { Slots = slots > 0 ? slots : ExpertStore.MinSlots(c), Prefetch = prefetch }, cpu: cpu,
            routerInput: cpu is null ? null : ModelArchitectures.Of(c).CreateRouterInput(f, c));

    [Fact]
    public unsafe void ArenaBytesEqualMmapBytes()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using ExpertStore store = Store(f, c);
        output.WriteLine($"reader unbuffered: {store.Reader.Unbuffered}");
        foreach (int layer in new[] { 0, 1, c.LayerCount - 1 })
        {
            var mmap = new MmapExpertWeights(f, layer, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
            ArenaExpertWeights arena = store.ForLayer(layer);
            int[] experts = [0, 1, 2, c.ExpertCount / 2, c.ExpertCount - 1]; // 0-2 adjacent in the file: merged reads
            arena.Acquire(experts);
            try
            {
                foreach (int e in experts)
                {
                    ExpertWeights a = arena.Get(e), m = mmap.Get(e);
                    Assert.Equal(m.Gate.Type, a.Gate.Type);
                    Assert.Equal(m.Down.Type, a.Down.Type);
                    Assert.True(new ReadOnlySpan<byte>(a.Gate.Data, (int)a.Gate.ByteSize)
                        .SequenceEqual(new ReadOnlySpan<byte>(m.Gate.Data, (int)m.Gate.ByteSize)), $"{layer}/{e} gate");
                    Assert.True(new ReadOnlySpan<byte>(a.Up.Data, (int)a.Up.ByteSize)
                        .SequenceEqual(new ReadOnlySpan<byte>(m.Up.Data, (int)m.Up.ByteSize)), $"{layer}/{e} up");
                    Assert.True(new ReadOnlySpan<byte>(a.Down.Data, (int)a.Down.ByteSize)
                        .SequenceEqual(new ReadOnlySpan<byte>(m.Down.Data, (int)m.Down.ByteSize)), $"{layer}/{e} down");
                }
            }
            finally
            {
                arena.Release();
            }
            Assert.Throws<InvalidOperationException>(() => arena.Get(0));
        }
        ExpertStatsSnapshot s = store.Stats.Snapshot();
        output.WriteLine(s.ArenaSummary);
        Assert.Equal(15, s.ArenaMisses);
        // Again: all in RAM now.
        store.ForLayer(1).Acquire([2, c.ExpertCount / 2]);
        store.ForLayer(1).Release();
        Assert.Equal(2, store.Stats.Snapshot().ArenaHits);
    }

    [Fact]
    public void CpuMoeFromArenaMatchesMmap()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 8);
        // A small arena: the prefill batch evicts earlier experts, decode steps re-read some.
        using ExpertStore store = Store(f, c, ExpertStore.MinSlots(c) + 8, PrefetchMode.On, cpu);
        using var kv = new KvCache([], 0);
        var ctx = new BlockContext(0, kv, default);
        foreach (int layer in new[] { 0, 1 })
        {
            using var mmapBlock = CpuPreNormBlock.Moe(cpu, f, layer);
            using var arenaBlock = CpuPreNormBlock.Moe(cpu, f, layer, store);
            foreach ((int n, int seed) in new[] { (1, 1), (40, 2), (1, 3), (1, 1) })
            {
                HiddenState a = RandomHidden(n, c.EmbeddingLength, 10 * layer + seed);
                HiddenState b = RandomHidden(n, c.EmbeddingLength, 10 * layer + seed);
                mmapBlock.Run(a, ctx);
                arenaBlock.Run(b, ctx);
                Assert.True(a.Span.SequenceEqual(b.Span), $"layer {layer}, n {n}: arena and mmap outputs differ");
            }
        }
        store.WaitForPrefetches();
        ExpertStatsSnapshot s = store.Stats.Snapshot();
        output.WriteLine(s.ToString());
        Assert.True(s.ArenaMisses > 0 && s.ArenaHits > 0);
        Assert.True(s.Prefetched > 0, "decode of layer 0 prefetches layer 1"); // prefetch forced on
        long expertBytes = new MmapExpertWeights(f, 0, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount).Get(0).Bytes;
        Assert.True(s.SsdBytes >= s.ArenaMisses * expertBytes);
        Assert.Equal(0, store.Arena.LruOrder().Length - store.Arena.Used); // nothing left pinned or loading
    }

    [Fact]
    public void PrefetchedExpertsAreHits()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using ExpertStore store = Store(f, c, prefetch: PrefetchMode.On);
        store.BeginStep(1);
        Assert.Equal(3, store.Prefetch(5, [7, 8, 9]));
        Assert.Equal(0, store.Prefetch(5, [7])); // already loading
        // Demand right away: waits for the reads in flight instead of reading again.
        ArenaExpertWeights w = store.ForLayer(5);
        w.Acquire([7, 8, 9, 10]);
        w.Release();
        ExpertStatsSnapshot s = store.Stats.Snapshot();
        Assert.Equal(3, s.PrefetchUsed);
        Assert.Equal(3, s.ArenaHits);
        Assert.Equal(1, s.ArenaMisses);
        // A prefetch never evicts what this or the previous step used: a full arena of recent entries refuses it.
        int slots = store.Arena.Slots;
        int key = 0;
        for (int layer = 0; key < slots && layer < c.LayerCount; layer++)
        {
            if (layer == 5)
            {
                continue;
            }
            ArenaExpertWeights lw = store.ForLayer(layer);
            int[] batch = Enumerable.Range(0, Math.Min(c.ExpertCount, slots - key)).ToArray();
            lw.Acquire(batch);
            lw.Release();
            key += batch.Length;
        }
        Assert.Equal(slots, store.Arena.Used);
        int[] uncached = [c.ExpertCount - 2, c.ExpertCount - 1];
        Assert.Equal(0, store.Prefetch(5, uncached));
        store.BeginStep(1);
        store.BeginStep(1);
        Assert.Equal(2, store.Prefetch(5, uncached)); // old enough now
        store.WaitForPrefetches();
    }

    /// <summary>A demand read fails: Acquire throws, nothing stays pinned or loading, and the next Acquire works.</summary>
    [Fact]
    public void DemandReadFailureReleasesEverything()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using ExpertStore store = Store(f, c);
        ArenaExpertWeights w = store.ForLayer(3);
        w.Acquire([1]); // a hit in the failing batch
        w.Release();
        bool fail = true;
        store.Reader.ReadFault = (_, _, _, _) => Volatile.Read(ref fail) ? ExpertFileReaderTests.Injected() : null;
        Assert.Throws<IOException>(() => w.Acquire([1, 2, 3, 4]));
        Assert.Equal(0, store.Arena.TotalPins);
        Assert.Equal(0, store.Arena.Loading);
        Assert.Equal(-1, store.Arena.Find(3 * c.ExpertCount + 2));
        Assert.True(store.Arena.Find(3 * c.ExpertCount + 1) >= 0); // the hit stays cached
        Volatile.Write(ref fail, false);
        w.Acquire([1, 2, 3, 4]);
        w.Release();
        Assert.Equal(0, store.Arena.TotalPins);
    }

    /// <summary>A prefetch fails while the forward thread waits for it: the waiter reads the expert itself; if that
    /// read fails too, the slot is freed instead of staying "loading" forever (review bug 3).</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public unsafe void PrefetchFailureThenWaiterReRead(bool reReadSucceeds)
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using ExpertStore store = Store(f, c, prefetch: PrefetchMode.On);
        using var gate = new ManualResetEventSlim(false);
        int phase = 0, entered = 0; // 0: block then fail, 1: read, 2: fail
        store.Reader.ReadFault = (_, _, _, _) =>
        {
            switch (Volatile.Read(ref phase))
            {
                case 0:
                    Interlocked.Increment(ref entered);
                    gate.Wait(TimeSpan.FromSeconds(30));
                    return ExpertFileReaderTests.Injected("injected prefetch failure");
                case 2:
                    return ExpertFileReaderTests.Injected("injected re-read failure");
                default:
                    return null;
            }
        };
        store.BeginStep(1);
        Assert.Equal(1, store.Prefetch(5, [7]));
        int key = 5 * c.ExpertCount + 7, slot = store.Arena.Find(key);
        Thread release = WorkerThreads.Start(() =>
        {
            // Once the waiter holds its pin and the prefetch read is stuck, let the prefetch fail.
            SpinWait.SpinUntil(() => store.Arena.PinCount(slot) > 0 && Volatile.Read(ref entered) > 0, 10_000);
            Volatile.Write(ref phase, reReadSucceeds ? 1 : 2);
            gate.Set();
        }, "release-prefetch");
        ArenaExpertWeights w = store.ForLayer(5);
        if (reReadSucceeds)
        {
            w.Acquire([7]);
            var mmap = new MmapExpertWeights(f, 5, c.EmbeddingLength, c.ExpertFeedForwardLength, c.ExpertCount);
            ExpertWeights a = w.Get(7), m = mmap.Get(7);
            Assert.True(new ReadOnlySpan<byte>(a.Down.Data, (int)a.Down.ByteSize)
                .SequenceEqual(new ReadOnlySpan<byte>(m.Down.Data, (int)m.Down.ByteSize)));
            w.Release();
            Assert.Equal(slot, store.Arena.Find(key));
            Assert.True(store.Arena.IsReady(slot));
        }
        else
        {
            Assert.Throws<IOException>(() => w.Acquire([7]));
            Assert.Equal(-1, store.Arena.Find(key));
        }
        Assert.True(release.Join(WorkerThreads.Hang), "the releasing thread hung");
        Assert.True(store.WaitForPrefetches(TimeSpan.FromSeconds(10)));
        Assert.Equal(0, store.Arena.TotalPins);
        Assert.Equal(0, store.Arena.Loading);
        Assert.Equal(store.Arena.Used, store.Arena.LruOrder().Length);
    }

    /// <summary>Every slot pinned by the step itself: a clear error at once, and the pins of the failed call are
    /// released. Slots that only prefetches in flight occupy: the demand waits for them and succeeds.</summary>
    [Fact]
    public void SlotExhaustionFailsWhenPermanentAndWaitsWhenTransient()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        int nExp = c.ExpertCount;
        using ExpertStore store = Store(f, c, prefetch: PrefetchMode.On);
        int slots = store.Arena.Slots, extra = slots - nExp;
        Assert.True(extra >= ExpertStore.DefaultMaxPrefetchInFlight + ExpertStore.MaxHolds);
        ArenaExpertWeights l0 = store.ForLayer(0), l1 = store.ForLayer(1);
        l0.Acquire(Enumerable.Range(0, nExp).ToArray()); // a prefill batch pins a whole layer

        // Permanent: more than the free slots, nothing outstanding. It fails at once: waiting for a slot would take
        // the store's SlotWaitTimeout (30 s), which the hang guard (10 s) catches.
        WorkerThreads.Run(() =>
        {
            var e = Assert.Throws<InvalidOperationException>(() => l1.Acquire(Enumerable.Range(0, extra + 1).ToArray()));
            output.WriteLine(e.Message);
        }, "acquire");
        Assert.Equal(nExp, store.Arena.TotalPins);
        Assert.Equal(0, store.Arena.Loading);

        // Transient: prefetches in flight hold most of the free slots; the demand needs more than are left.
        using var gate = new ManualResetEventSlim(false);
        store.Reader.ReadFault = (_, _, _, _) =>
        {
            gate.Wait(TimeSpan.FromSeconds(30));
            return null;
        };
        store.BeginStep(1);
        int prefetched = store.Prefetch(2, Enumerable.Range(0, ExpertStore.DefaultMaxPrefetchInFlight).ToArray());
        Assert.Equal(ExpertStore.DefaultMaxPrefetchInFlight, prefetched);
        int need = extra - prefetched + 2;
        // The release comes from a thread of the workers' priority: a thread-pool task could start later than the
        // store's 30 s wait on a busy machine.
        // Ordered by events, not by time: on a busy machine this thread can be descheduled for longer than the sleep.
        long releasedAt = 0;
        WorkerThreads.Start(() =>
        {
            Thread.Sleep(300);
            Volatile.Write(ref releasedAt, System.Diagnostics.Stopwatch.GetTimestamp());
            gate.Set();
        }, "release-prefetches");
        var sw = System.Diagnostics.Stopwatch.StartNew();
        l1.Acquire(Enumerable.Range(0, need).ToArray());
        output.WriteLine($"demand of {need} waited {sw.ElapsedMilliseconds} ms for {prefetched} prefetches");
        Assert.True(Volatile.Read(ref releasedAt) != 0, "the demand did not wait for the prefetches in flight");
        l1.Release();
        l0.Release();
        Assert.True(store.WaitForPrefetches(TimeSpan.FromSeconds(10)));
        Assert.Equal(0, store.Arena.TotalPins);
        Assert.Equal(0, store.Arena.Loading);
    }

    /// <summary>A hold keeps its expert through evictions; it is not counted as a miss; Dispose waits for an
    /// outstanding hold (a background upload still copying) before freeing the arena, and leaks it rather than free
    /// memory under a copy that never ends.</summary>
    [Fact]
    public unsafe void HoldSurvivesEvictionAndDelaysDispose()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        var store = Store(f, c);
        try
        {
            ArenaExpertWeights l4 = store.ForLayer(4);
            IDisposable hold = l4.Hold(9)!;
            Assert.Equal(0, store.Stats.Snapshot().ArenaMisses); // count: false
            int key = 4 * c.ExpertCount + 9, slot = store.Arena.Find(key);
            Assert.Equal(1, store.HoldsInFlight);
            // Sweep enough experts to cycle the whole arena twice.
            foreach (int layer in new[] { 0, 1, 2, 3 })
            {
                ArenaExpertWeights w = store.ForLayer(layer);
                w.Acquire(Enumerable.Range(0, c.ExpertCount).ToArray());
                w.Release();
            }
            Assert.True(store.Arena.Evictions > store.Arena.Slots);
            Assert.Equal(slot, store.Arena.Find(key));
            Assert.True(store.Arena.IsReady(slot));
            // A background copy still running when the store is disposed: Dispose waits for it.
            // On a thread of the workers' priority: a thread-pool task could start later than Dispose's 10 s wait
            // for the hold on a busy machine, and the store would then leak the arena as for a hold never released.
            Exception? copyFailure = null;
            long releasedAt = 0;
            Thread copy = WorkerThreads.Start(() =>
            {
                try
                {
                    Thread.Sleep(300);
                    _ = *store.Arena.Slot(slot); // the slot memory is still mapped while the hold is out
                    Volatile.Write(ref releasedAt, System.Diagnostics.Stopwatch.GetTimestamp());
                    hold.Dispose();
                }
                catch (Exception e)
                {
                    copyFailure = e;
                }
            }, "background-copy");
            var sw = System.Diagnostics.Stopwatch.StartNew();
            store.Dispose();
            output.WriteLine($"dispose waited {sw.ElapsedMilliseconds} ms for the hold");
            // Ordered by events, not by time (this thread can be descheduled for longer than the copy's sleep).
            Assert.True(Volatile.Read(ref releasedAt) != 0, "Dispose returned before the hold was released");
            Assert.True(copy.Join(WorkerThreads.Hang), "the background copy hung");
            Assert.Null(copyFailure);
            Assert.Throws<ObjectDisposedException>(() => store.Arena.Slot(0));
        }
        finally
        {
            store.Dispose();
        }

        // A hold that is never released: Dispose gives up and leaks the arena instead of freeing it.
        var logs = new List<string>();
        var leaky = new ExpertStore(f, c, new ExpertStoreOptions
        {
            Slots = ExpertStore.MinSlots(c),
            Prefetch = PrefetchMode.Off,
            HoldDisposeTimeout = TimeSpan.FromMilliseconds(100),
            Log = logs.Add,
        });
        IDisposable stuck = leaky.ForLayer(0).Hold(1)!;
        leaky.Dispose();
        Assert.Contains(logs, s => s.Contains("not freed"));
        _ = leaky.Arena.Slot(0); // still mapped
        stuck.Dispose();
        leaky.Arena.Dispose();
    }

    [Fact]
    public void StoreDisposeWithPrefetchesInFlight()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        var store = Store(f, c, prefetch: PrefetchMode.On);
        store.Reader.DisposeGrace = TimeSpan.FromMilliseconds(200);
        store.Reader.ReadFault = (_, _, _, ct) =>
        {
            ct.WaitHandle.WaitOne(TimeSpan.FromSeconds(30));
            return new OperationCanceledException();
        };
        store.BeginStep(1);
        Assert.Equal(12, store.Prefetch(6, Enumerable.Range(0, 12).ToArray())); // some in flight, some queued
        store.Dispose();
        Assert.Equal(0, store.PrefetchesInFlight);
        Assert.True(store.IsDisposed);
        Assert.Equal(0, store.Prefetch(7, [1])); // advisory after dispose: dropped, not thrown
    }

    [Fact]
    public unsafe void LookaheadWantsAtMostEveryExpert()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.Qwen3Moe);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        using var cpu = new CpuBackend(c, 4);
        using var store = new ExpertStore(f, c, new ExpertStoreOptions
        {
            Slots = ExpertStore.MinSlots(c) + 64,
            Prefetch = PrefetchMode.On,
            PrefetchPerLayer = c.ExpertCount + 50,
            MaxPrefetchInFlight = 4,
        }, cpu: cpu, routerInput: ModelArchitectures.Of(c).CreateRouterInput(f, c));
        store.BeginStep(1);
        HiddenState h = RandomHidden(1, c.EmbeddingLength, 3);
        fixed (float* x = h.Span)
        {
            store.Lookahead(0, x);
        }
        store.IssuePrefetch();
        Assert.True(store.WaitForPrefetches(TimeSpan.FromSeconds(30)));
        Assert.Equal(4, store.Stats.Snapshot().Prefetched);
    }

    [Fact]
    public void MinSlotsLeavesRoomForPrefetchesAndHolds()
    {
        ModelConfig c = PlannerInputs.Moe30B().Config;
        Assert.Equal(c.ExpertCount + 4 * c.ExpertUsedCount, ExpertStore.MinSlots(c)); // 4k = 32 >= 26
        ModelConfig small = c with { ExpertUsedCount = 2 };
        Assert.Equal(c.ExpertCount + ExpertStore.DefaultMaxPrefetchInFlight + ExpertStore.MaxHolds,
            ExpertStore.MinSlots(small));
    }

    [Fact]
    public void MaxHoldsCoversTheUploadersAsyncSlots() =>
        // A literal in Storage (no dependency on Gpu), so the two must be kept in step by hand.
        Assert.True(ExpertStore.MaxHolds >= ExpertUploader.AsyncSlots);
}
