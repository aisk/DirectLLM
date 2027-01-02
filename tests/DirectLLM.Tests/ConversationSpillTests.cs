using System.Collections.Concurrent;
using System.Diagnostics;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;
using DirectLLM.TestSupport;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>A conversation that neither VRAM nor RAM keeps is written to disk before another one replaces it
/// (docs/design-prefix-cache.md, "Write triggers", T6), and comes back from there: the scenarios, for any model and
/// device.</summary>
internal static class SpillScenarios
{
    public static EngineOptions Options(PrefixDiskDir dir, ComputeDevice device, Action<string>? log = null) => new()
    {
        Context = 4096,
        Device = device,
        Log = log ?? (_ => { }),
        PrefixCacheBytes = 0,
        KvFirst = false,
        PrefixCacheDiskBytes = 128L << 20,
        PrefixCacheDirectory = dir.Path,
        Debug = new DebugOptions
        {
            PrefillBatch = 64, Kernels = Runtime.Selection.KernelSelectors.Parse("gemm-*:fp32"),
            PrefixDiskWrite = DiskTriggers.Replaced, PrefixDiskCap = dir.Allowance,
        },
    };

    /// <summary>The engine's disk tier with thresholds for conversations of a block or two, and a RAM store without a budget
    /// to match.</summary>
    public static DiskPrefixStore Disk(PrefixDiskDir dir, Engine engine, TimeProvider? time = null)
    {
        PrefixStore opened = engine.PrefixStore!;
        Assert.Equal((0L, PrefixStore.DiskAnchorBytes), (opened.BudgetBytes, opened.AnchorFloorBytes));
        engine.PrefixStore = new PrefixStore(0, new PrefixCacheOptions
        {
            MinParkTokens = 64, MinRestoreGain = 32, ContinuationSlack = 8, CommitReserve = 0, NoRamHoldMinTokens = 64,
            NoRamHoldMinTokensBesideExperts = 64,
        })
        {
            Chain = opened.Chain, Identity = opened.Identity, AnchorFloorBytes = opened.AnchorFloorBytes,
            OnEviction = opened.OnEviction, OnSuperseded = opened.OnSuperseded, QueuedBytes = opened.QueuedBytes, Time = time ?? opened.Time,
        };
        DiskPrefixStore disk = engine.DiskStore!;
        disk.Time = time ?? disk.Time;
        Assert.True(disk.WaitReady(TimeSpan.FromSeconds(120)));
        disk.Options = new DiskTierOptions
        {
            MinDiskTokens = 128, MinDiskGainSeconds = 0, MinDiskRestoreSeconds = 0, FreeSpaceFloor = 0, FreeSpaceShare = 0,
            MaxWriteBytesPerDay = dir.Allowance, HardWriteCap = true, SpillCostShare = 1000,
            SpillUnprovenSeconds = 0, SpillUnprovenCapShare = 1,
        };
        disk.ReadBytesPerSecond = 2e9;
        return disk;
    }

    /// <summary>A, B, A again: the same logits as a session that only ran A, from disk; then B and A once more, which write
    /// only A's new blocks and one anchor.</summary>
    public static void TwoConversationsAlternate(ITestOutputHelper output, PrefixDiskDir dir, string path, EngineOptions options,
        int length = 260)
    {
        using Engine engine = Engine.Load(path, options);
        DiskPrefixStore disk = Disk(dir, engine);
        int[] a = LongPrompts.Random(engine, 1, length), b = LongPrompts.Random(engine, 2, 80);
        int restored = a.Length - Session.RecurrentCheckpointTail;
        int[] a2 = [.. a[..restored], .. LongPrompts.Random(engine, 3, 200)], a3 = [.. a2[..^4], .. LongPrompts.Random(engine, 4, 30)];
        float[] expected2, expected3;
        using (Session alone = engine.CreateSession())
        {
            alone.Sync(a, out _);
            expected2 = (float[])alone.Sync(a2, out int kept).Clone();
            Assert.Equal(restored, kept);
            expected3 = (float[])alone.Sync(a3, out kept).Clone();
            Assert.Equal(a2.Length - 4, kept);
        }
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        Assert.Empty(disk.Nodes);
        s.Sync(b, out _);
        bool hybrid = s.Kv.IsRecurrent;
        if (options.Device == ComputeDevice.Gpu)
        {
            Assert.InRange(s.Kv.VramBytes, 1UL, (ulong)s.Kv.Bytes);
            Assert.Equal(options.Debug.GpuLayers is not null, s.Kv.VramBytes < (ulong)s.Kv.Bytes); // the other layers' rows are in RAM
        }
        Assert.Contains(disk.Nodes, n => n.Kind == DiskNodeKind.Extent && n.End == restored);
        Assert.Equal(hybrid ? [restored] : [], disk.Nodes.Where(n => n.Kind == DiskNodeKind.Anchor).Select(n => n.First));
        Assert.Equal(expected2, s.Sync(a2, out int reused));
        Assert.Equal((PrefixSource.Disk, restored), (s.LastPrefixSource, reused));

        HashSet<UInt128> before = [.. disk.Nodes.Select(n => n.Name)];
        long written = disk.BytesWritten;
        s.Sync(b, out _);
        List<DiskNode> fresh = disk.Nodes.Where(n => !before.Contains(n.Name)).ToList();
        output.WriteLine($"{Path.GetFileName(path)}: first {written >> 10} KiB, then {(disk.BytesWritten - written) >> 10} KiB");
        DiskNode extent = Assert.Single(fresh, n => n.Kind == DiskNodeKind.Extent);
        Assert.Equal((restored / 256 * 256, a2.Length - 4), (extent.First, extent.End));
        Assert.Equal(hybrid ? 1 : 0, disk.Nodes.Count(n => n.Kind == DiskNodeKind.Anchor && n.First == a2.Length - 4));
        Assert.True(disk.Nodes.Count(n => n.Kind == DiskNodeKind.Anchor) <= 3);
        var loaded = new List<int>();
        disk.LoadedForTest = loaded.Add;
        Assert.Equal(expected3, s.Sync(a3, out reused));
        Assert.Equal((PrefixSource.Disk, a2.Length - 4), (s.LastPrefixSource, reused));
        Assert.Equal([restored / 256 * 256, a2.Length - 4], loaded); // two extents, the last block cut short
        Assert.Equal(options.Speculative?.Mode == SpeculativeMode.On, s.DiskReadForTest!.HasDraft);
    }
}

/// <summary>An unload while a conversation is held in VRAM: that one and the current one are both written, each from its own
/// caches, and a new engine goes on with either as if it had never left.</summary>
internal static class UnloadScenarios
{
    public static void BothConversationsComeBack(ITestOutputHelper output, PrefixDiskDir dir, string path, EngineOptions options)
    {
        var log = new ConcurrentQueue<string>();
        options = options with
        {
            KvFirst = true, Log = log.Enqueue, Debug = options.Debug with { PrefixDiskWrite = DiskTriggers.Unload },
        };
        int[][] first, next;
        var expected = new float[2][];
        using (Engine engine = Engine.Load(path, options))
        {
            DiskPrefixStore disk = SpillScenarios.Disk(dir, engine);
            first = [LongPrompts.Random(engine, 1, 260), LongPrompts.Random(engine, 2, 150)];
            next = first.Select((p, i) => (int[])[.. p[..^Session.RecurrentCheckpointTail], .. LongPrompts.Random(engine, 3 + i, 40)]).ToArray();
            for (int i = 0; i < 2; i++)
            {
                using Session alone = engine.CreateSession();
                alone.Sync(first[i], out _);
                expected[i] = (float[])alone.Sync(next[i], out int kept).Clone();
                Assert.Equal(first[i].Length - Session.RecurrentCheckpointTail, kept);
            }
            using Session s = engine.CreateSession();
            s.SideKvRoomForTest = long.MaxValue;
            s.Sync(first[0], out _);
            s.Sync(first[1], out _);
            Assert.Equal((first[0].Length, first[1].Length), (s.HeldTokens, s.Kv.Length));
            if (options.Device == ComputeDevice.Gpu)
            {
                Assert.InRange(s.Kv.VramBytes, 1UL, (ulong)s.Kv.Bytes);
                Assert.Equal(options.Debug.GpuLayers is not null, s.Kv.VramBytes < (ulong)s.Kv.Bytes);
            }
            Assert.Equal(0, disk.BytesWritten);
            engine.SaveAtUnload();
            output.WriteLine($"{Path.GetFileName(path)}: {disk.BytesWritten >> 10} KiB");
        }
        foreach (string line in log.Where(l => l.Contains("prefix-cache:")))
        {
            output.WriteLine(line);
        }
        Assert.Equal(2, log.Count(l => l.StartsWith(DiskPrefixStore.SavingPrefix, StringComparison.Ordinal)));
        Assert.DoesNotContain(log, l => l.Contains("not saved whole"));
        using Engine again = Engine.Load(path, options);
        SpillScenarios.Disk(dir, again);
        for (int i = 0; i < 2; i++)
        {
            using Session s = again.CreateSession();
            float[] actual = s.Sync(next[i], out int reused);
            Assert.Equal((PrefixSource.Disk, first[i].Length - Session.RecurrentCheckpointTail), (s.LastPrefixSource, reused));
            Assert.Equal(expected[i], actual);
        }
    }
}

/// <summary><see cref="SpillScenarios"/> on synthetic models on the CPU, and the cases in which the disk does not take the
/// conversation. A few hundred KB of writes each.</summary>
public sealed class ConversationSpillTests(ITestOutputHelper output) : IDisposable
{
    private readonly PrefixDiskDir _dir = new(nameof(ConversationSpillTests), 2L << 20);
    private readonly ConcurrentQueue<string> _log = new();

    public void Dispose() => _dir.Dispose();

    private Engine Load(string model = "qwen35moe", Func<EngineOptions, EngineOptions>? with = null)
    {
        EngineOptions o = SpillScenarios.Options(_dir, ComputeDevice.Cpu, _log.Enqueue);
        if (model == "qwen3")
        {
            o = o with { KvType = KvType.Q8 }; // rows are all it writes, and these are half as large
        }
        return Engine.Load(SyntheticModels.All[model](), with?.Invoke(o) ?? o);
    }

    [Theory]
    [InlineData("qwen3", KvType.F16)]
    [InlineData("qwen3", KvType.Q8)]
    [InlineData("qwen35moe", KvType.F16)]
    public void TwoConversationsAlternateBitForBit(string model, KvType kv) => SpillScenarios.TwoConversationsAlternate(output, _dir,
        SyntheticModels.All[model](), SpillScenarios.Options(_dir, ComputeDevice.Cpu) with { KvType = kv });

    /// <summary>The write did not work out: the request runs all the same, and one line says why each step refused.</summary>
    [Theory]
    [InlineData("cap", "today")]
    [InlineData("cost", "prefill")]
    [InlineData("io", "a failure injected by a test")]
    [InlineData("state", "a state a test made up")]
    [InlineData("new", "no request returned to it so far, and reading its 256 tokens again takes 2.6 s, under 30 s")]
    [InlineData("heads", "conversations are not kept there")]
    [InlineData("short", "under 2048")]
    public void AConversationTheDiskDoesNotTakeIsDroppedWithTheReason(string what, string reason)
    {
        using Engine engine = Load(with: o => what == "heads" ? o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Heads } } : o);
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = what switch
        {
            "cap" => disk.Options with { MaxWriteBytesPerDay = 1 << 10 },
            "cost" => disk.Options with { SpillCostShare = 0 },
            "new" => disk.Options with { SpillUnprovenSeconds = 30 },
            "short" => disk.Options with { MinDiskTokens = 2048 },
            _ => disk.Options,
        };
        if (what is "io" or "state")
        {
            disk.FileWrittenForTest = _ => throw (what == "io" ? new IOException(reason) : new InvalidOperationException(reason));
        }
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 60);
        s.Sync(a, out _);
        float[] logits = (float[])s.Sync(b, out int reused).Clone();
        Assert.Equal(0, reused);
        string line = Assert.Single(_log, l => l.Contains("dropped"));
        Assert.StartsWith($"prefix-cache: dropped {a.Length} tokens: not parked (no RAM for it); not written to disk (", line);
        Assert.Contains(reason, line);
        Assert.Equal(what is "io" or "state" ? 1 : 0, disk.Nodes.Count);
        using Session fresh = engine.CreateSession();
        Assert.Equal(fresh.Sync(b, out _), logits);
    }

    /// <summary>The client leaves while its request waits for the write: the file in flight is finished, and the conversation
    /// is still in the cache.</summary>
    [Fact]
    public void ACancelledRequestLeavesTheConversationLive()
    {
        using Engine engine = Load();
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        using var cts = new CancellationTokenSource();
        disk.FileWrittenForTest = _ => cts.Cancel();
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 60);
        s.Sync(a, out _);
        Assert.ThrowsAny<OperationCanceledException>(() => s.Sync(b, out _, cts.Token));
        Assert.Equal(DiskNodeKind.Extent, Assert.Single(disk.Nodes).Kind);
        Assert.DoesNotContain(_log, l => l.Contains("dropped"));
        disk.FileWrittenForTest = null;
        s.Sync([.. a, 7], out int reused);
        Assert.Equal((a.Length, PrefixSource.Live), (reused, s.LastPrefixSource)); // not cut for the states that were not written
    }

    /// <summary>A reply that outgrows the temporary KV: the held conversation goes to disk, or stays held when the client
    /// leaves during the write.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AHeldConversationThatGivesWayGoesToDisk(bool cancel)
    {
        using Engine engine = Load(with: o => o with { KvFirst = true });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 100);
        int[] expected;
        using (Session alone = engine.CreateSession())
        {
            expected = HeldScenarios.Generate(alone, b, 24);
        }
        using var cts = new CancellationTokenSource();
        disk.FileWrittenForTest = cancel ? _ => cts.Cancel() : null;
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue;
        s.Sync(a, out _);
        s.FailSideGrowthAtForTest = b.Length + 9;
        int reused;
        if (cancel)
        {
            Assert.ThrowsAny<OperationCanceledException>(() => HeldScenarios.Generate(s, b, 24, cts.Token));
            s.FailSideGrowthAtForTest = null;
            s.Sync([.. a, 7], out reused);
            Assert.Equal((a.Length, PrefixSource.Live, 0), (reused, s.LastPrefixSource, s.HeldTokens));
            return;
        }
        Assert.Equal(expected, HeldScenarios.Generate(s, b, 24));
        Assert.Equal((a.Length, 0), (s.LastStats.HeldTokens, s.HeldTokens));
        Assert.DoesNotContain(_log, l => l.Contains("dropped"));
        s.Sync([.. a, 7], out reused);
        Assert.Equal((a.Length - 4, PrefixSource.Disk), (reused, s.LastPrefixSource));
    }

    private static double Prefill(int tokens) => tokens / 100.0; // the rate of an engine without a plan that measured none

    /// <summary>The bytes a write of a conversation of <paramref name="length"/> tokens takes when the folder holds
    /// <paramref name="onDisk"/> of them: its new blocks, the last partial one again, and the anchor at its end.</summary>
    private static long WriteBytes(Session s, int onDisk, int length, bool hybrid = true)
    {
        KvRowLayout[] layouts = s.Kv.Layouts;
        int blocks = (length + 255) / 256 - onDisk / 256;
        long states = layouts.Where(l => l.Kind == KvLayerKind.Recurrent).Sum(l => 4L * l.StateFloats);
        return DiskFormat.Page + blocks * DiskFormat.Pad(DiskFormat.BlockBytes(layouts, null)) +
               (hybrid ? DiskFormat.Page + DiskFormat.Pad(states) : 0);
    }

    /// <summary>An agent's conversation with 20 short sub-agents between its turns: nothing is written for them, and for it
    /// only what each turn added.</summary>
    [Fact]
    public void SubAgentsAreNotWritten()
    {
        using Engine engine = Load("qwen3");
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { SpillUnprovenSeconds = Prefill(250) };
        using Session s = engine.CreateSession();
        int[] main = LongPrompts.Random(engine, 1, 260);
        long expected = 0;
        int onDisk = 0;
        for (int turn = 0; turn < 2; turn++)
        {
            s.Sync(main, out int reused);
            Assert.Equal(onDisk, reused);
            expected += WriteBytes(s, onDisk, main.Length - 4, hybrid: false);
            onDisk = main.Length - 4;
            for (int i = 0; i < 10; i++)
            {
                s.Sync(LongPrompts.Random(engine, 10 + 10 * turn + i, 200), out _);
            }
            main = [.. main[..onDisk], .. LongPrompts.Random(engine, 50 + turn, 40)];
        }
        s.Sync(main, out _);
        output.WriteLine($"{expected >> 10} KiB for 2 turns of the main conversation, 0 for 20 sub-agents");
        Assert.Equal(expected, disk.BytesWritten);
        Assert.Equal(20, _log.Count(l => l.StartsWith("prefix-cache: dropped 200 tokens", StringComparison.Ordinal) && l.Contains("no request returned to it")));
    }

    /// <summary>The default rule: a conversation of 30 s is written unproven into the first half of the day's cap, the next one
    /// does not fit there, and the first one's new blocks may go past it once it came back.</summary>
    [Fact]
    public void TheDefaultRuleKeepsHalfOfTheCapForConversationsThatCameBack()
    {
        using Engine engine = Load("qwen3");
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        var defaults = new DiskTierOptions();
        Assert.Equal((30, 0.5), (defaults.SpillUnprovenSeconds, defaults.SpillUnprovenCapShare));
        using Session s = engine.CreateSession();
        engine.RecordPrefill(2048, 2048 / 6.0); // 6 tok/s, so that 30 s are 180 tokens
        int[] a = LongPrompts.Random(engine, 1, 200), b = LongPrompts.Random(engine, 2, 200), sub = LongPrompts.Random(engine, 3, 150);
        long first = WriteBytes(s, 0, a.Length - 4, hybrid: false);
        disk.Options = disk.Options with
        {
            SpillUnprovenSeconds = defaults.SpillUnprovenSeconds, SpillUnprovenCapShare = defaults.SpillUnprovenCapShare,
            MaxWriteBytesPerDay = 2 * first,
        };
        s.Sync(sub, out _);
        s.Sync(a, out _);
        Assert.Equal(0, disk.BytesWritten);
        Assert.Contains(_log, l => l.Contains("dropped 150 tokens") && l.Contains("takes 24.3 s, under 30 s"));
        s.Sync(b, out _);
        Assert.Equal(first, disk.BytesWritten);
        int[] a2 = [.. a[..^4], .. LongPrompts.Random(engine, 4, 30)];
        s.Sync(a2, out int reused);
        Assert.Equal((PrefixSource.Disk, a.Length - 4, first), (s.LastPrefixSource, reused, disk.BytesWritten));
        Assert.Contains(_log, l => l.Contains("dropped 200 tokens") && l.Contains("for conversations that came back"));
        s.Sync(sub, out _);
        Assert.Equal(first + WriteBytes(s, a.Length - 4, a2.Length - 4, hybrid: false), disk.BytesWritten);
    }

    /// <summary>A RAM budget for one conversation: what it evicts is written by the rule of what leaves VRAM without a budget,
    /// so the disk gets the same files: the long conversation, no sub-agent.</summary>
    [Fact]
    public void ASmallBudgetWritesWhatNoneWrites()
    {
        (HashSet<(DiskNodeKind, int, int)> Files, long Bytes, int Reused) none = Run(null);
        Assert.NotEmpty(none.Files);
        Assert.Equal(256, none.Reused);
        foreach (string how in new[] { "budget", "pressure", "resize with a full queue" })
        {
            (HashSet<(DiskNodeKind, int, int)> Files, long Bytes, int Reused) small = Run(how);
            Assert.Equal(none.Files, small.Files);
            Assert.Equal((none.Bytes, none.Reused), (small.Bytes, small.Reused));
        }

        (HashSet<(DiskNodeKind, int, int)>, long, int) Run(string? how)
        {
            bool budget = how is not null;
            _log.Clear();
            using var dir = new PrefixDiskDir(nameof(ASmallBudgetWritesWhatNoneWrites), 2L << 20);
            EngineOptions o = SpillScenarios.Options(dir, ComputeDevice.Cpu, _log.Enqueue);
            using Engine engine = Engine.Load(SyntheticModels.All["qwen35moe"](),
                o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Replaced | DiskTriggers.Evicted } });
            DiskPrefixStore disk = SpillScenarios.Disk(dir, engine);
            disk.Options = disk.Options with { SpillUnprovenSeconds = Prefill(250), MaxQueuedBytes = how?.EndsWith("full queue") == true ? 0 : 1L << 30 };
            PrefixStore store = engine.PrefixStore!;
            store.BudgetBytes = budget ? 1L << 30 : 0;
            using Session s = engine.CreateSession();
            int[] main = LongPrompts.Random(engine, 1, 260);
            s.Sync(main, out _);
            s.Sync(LongPrompts.Random(engine, 2, 200), out _);
            if (budget)
            {
                Assert.Equal((1, 0L), (store.Count, disk.BytesWritten));
                if (how == "budget")
                {
                    store.BudgetBytes = store.Entries[0].Snapshot.Bytes * 6 / 5;
                }
            }
            for (int i = 0; i < 2; i++)
            {
                s.Sync(LongPrompts.Random(engine, 3 + i, 200), out _);
            }
            if (budget && how != "budget")
            {
                Assert.Equal(3, store.Count);
                if (how == "pressure")
                {
                    store.ShrinkTo(0, null, EvictionReason.RamPressure, []);
                }
                else
                {
                    store.Resize(0, []);
                }
            }
            Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
            int mains = budget ? 1 : 0;
            Assert.Equal(mains, _log.Count(l => l.Contains("): evicted from RAM")));
            var files = disk.Nodes.Select(n => (n.Kind, n.First, n.End)).ToHashSet();
            long bytes = disk.BytesWritten;
            s.Sync([.. main, 7], out int reused);
            Assert.Equal(PrefixSource.Disk, s.LastPrefixSource);
            return (files, bytes, reused);
        }
    }

    /// <summary>A short conversation evicted from RAM is written when a request returned to it, not when another one only
    /// shared its first tokens.</summary>
    [Theory]
    [InlineData("returned")]
    [InlineData("shared")]
    [InlineData("neither")]
    public void AnEvictedConversationIsWrittenOnceItCameBack(string what)
    {
        bool returned = what == "returned";
        using Engine engine = Load("qwen3", with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Evicted } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { SpillUnprovenSeconds = Prefill(250) };
        PrefixStore store = engine.PrefixStore!;
        store.BudgetBytes = 1L << 30;
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 200);
        s.Sync(a, out _);
        s.Sync(LongPrompts.Random(engine, 2, 200), out _);
        Assert.False(Assert.Single(store.Entries).Returned);
        if (what != "neither")
        {
            s.Sync(returned ? [.. a, 7] : [.. a[..120], .. LongPrompts.Random(engine, 3, 60)], out _);
            Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
        }
        Assert.Equal(returned, store.Entries.Any(e => e.Returned));
        store.ShrinkTo(0, null, EvictionReason.RamPressure, []);
        Assert.Equal(returned, disk.BytesWritten > 0);
        Assert.Contains(_log, l => l.Contains("evicted from RAM are not on disk: no request returned to it so far"));
    }

    /// <summary>A short conversation that is read again after its eviction came back: the next eviction writes it. Another one
    /// with the same beginning did not. The same for conversations dropped without a RAM budget.</summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(false, false)]
    public void AConversationThatIsReadAgainCameBack(bool same, bool parked)
    {
        using Engine engine = Load("qwen3", with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Evicted | DiskTriggers.Replaced } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { SpillUnprovenSeconds = Prefill(1000) };
        PrefixStore store = engine.PrefixStore!;
        store.BudgetBytes = parked ? 1L << 30 : 0;
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 256), b = LongPrompts.Random(engine, 2, 256);
        s.Sync(a, out _);
        s.Sync(b, out _);
        store.ShrinkTo(0, null, EvictionReason.RamPressure, []);
        s.Sync(same ? [.. a, 7] : [.. a[..236], .. LongPrompts.Random(engine, 3, 20)], out int reused);
        Assert.Equal(0, reused);
        s.Sync(LongPrompts.Random(engine, 4, 256), out _);
        store.ShrinkTo(0, null, EvictionReason.RamPressure, []);
        Assert.Equal(same ? [253] : [], disk.Nodes.Select(n => n.End));
    }

    /// <summary>A sub-agent's prefill is cancelled right after the system prompt that all of them share, and what is left of it is
    /// dropped, evicted or restored: that shows no return to any of them.</summary>
    [Theory]
    [InlineData("dropped")]
    [InlineData("evicted")]
    [InlineData("restored")]
    public void ACancelledPrefillMakesNoSubAgentReturn(string what)
    {
        using Engine engine = Load(with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Evicted | DiskTriggers.Replaced } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { SpillUnprovenSeconds = Prefill(5000) };
        PrefixStore old = engine.PrefixStore!;
        var clock = new HookedClock();
        PrefixStore store = engine.PrefixStore = new PrefixStore(what == "dropped" ? 0 : 1L << 30, old.Options)
        {
            Chain = old.Chain, Identity = old.Identity, AnchorFloorBytes = old.AnchorFloorBytes, OnEviction = old.OnEviction, Time = clock,
        };
        using Session s = engine.CreateSession();
        int[] system = LongPrompts.SystemBlock(engine, 1, PrefixAnchor.MinPosition + 50);
        int[] Other(int i) => LongPrompts.Random(engine, 20 + i, 200);
        int[] Agent(int i) => [.. system, .. LongPrompts.Random(engine, 10 + i, 100)];
        using var cts = new CancellationTokenSource();
        clock.Asked = cts.Cancel; // when the anchor at the system prompt's end is taken
        Assert.ThrowsAny<OperationCanceledException>(() => s.Sync(Agent(0), out _, cts.Token));
        clock.Asked = null;
        Assert.Equal(PrefixAnchor.MinPosition, s.Kv.Length);
        s.Sync(Other(0), out _);
        if (what == "evicted")
        {
            store.ShrinkTo(0, null, EvictionReason.RamPressure, []);
        }
        for (int i = 1; i <= 3; i++)
        {
            s.Sync(Agent(i), out int reused);
            Assert.Equal(what == "restored" || (what == "evicted" && i > 1) ? PrefixAnchor.MinPosition : 0, reused);
            s.Sync(Other(i), out _);
        }
        store.ShrinkTo(0, null, EvictionReason.RamPressure, []);
        Assert.Equal(0, disk.BytesWritten);
    }

    /// <summary>The system's clock, which tells when it is asked.</summary>
    private sealed class HookedClock : TimeProvider
    {
        public Action? Asked { get; set; }

        public override DateTimeOffset GetUtcNow()
        {
            Asked?.Invoke();
            return base.GetUtcNow();
        }
    }

    /// <summary>Two conversations in RAM that take turns 20 times: each is written once, when it first came back, and again
    /// only when what is missing on disk takes long to read. A prefix that another conversation shares is no return.</summary>
    [Fact]
    public void ConversationsThatAlternateInRamAreWrittenOnce()
    {
        using Engine engine = Load(with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.ReturnedTo } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { SpillUnprovenSeconds = 30, ReturnWriteDelaySeconds = 0 };
        engine.PrefixStore!.BudgetBytes = 1L << 30;
        using Session s = engine.CreateSession();
        int[][] both = [LongPrompts.Random(engine, 1, 260), LongPrompts.Random(engine, 2, 260)];
        void Turn(int c, int added)
        {
            both[c] = [.. both[c][..^4], .. LongPrompts.Random(engine, 100 + both[c].Length, added + 4)];
            s.Sync(both[c], out _);
            Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
            Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
        }
        s.Sync(both[0], out _);
        s.Sync(both[1], out _);
        s.Sync([.. both[0][..200], .. LongPrompts.Random(engine, 3, 60)], out _);
        Assert.Equal(PrefixSource.Restored, s.LastPrefixSource);
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
        Assert.Equal(0, disk.BytesWritten);

        long expected = 2 * WriteBytes(s, 0, 256);
        for (int i = 0; i < 20; i++)
        {
            Turn(i % 2, 20);
        }
        Assert.Equal(expected, disk.BytesWritten);
        Assert.Equal(2, disk.Nodes.Count(n => n.Kind == DiskNodeKind.Anchor));
        // 456 tokens are parked and 256 on disk.
        disk.Options = disk.Options with { SpillUnprovenSeconds = Prefill(200) };
        Turn(0, 20);
        Assert.Equal(expected + WriteBytes(s, 256, 456), disk.BytesWritten);
        output.WriteLine($"{disk.BytesWritten >> 10} KiB for 21 switches");
    }

    /// <summary>A and B, <paramref name="length"/> tokens each, for the writes of conversations larger than the queue: A is parked, B is live, and
    /// either one's copy is over the queue's limit.</summary>
    private (DiskPrefixStore Disk, ManualClock Clock, int[] A, int[] B) Large(Engine engine, Session s, double seconds = 1, int length = 260)
    {
        var clock = new ManualClock(DateTimeOffset.UnixEpoch.AddYears(50));
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine, clock);
        disk.Options = disk.Options with { MaxQueuedBytes = 1, SpillUnprovenSeconds = seconds };
        PrefixStore store = engine.PrefixStore!;
        store.BudgetBytes = 1L << 30;
        int[] a = LongPrompts.Random(engine, 1, length), b = LongPrompts.Random(engine, 2, length);
        s.Sync(a, out _);
        s.Sync(b, out _);
        long bytes = Assert.Single(store.Entries).Snapshot.Bytes;
        store.BudgetBytes = bytes * 3;
        Assert.True(disk.Options.EvictionQueue(store.BudgetBytes) < bytes);
        return (disk, clock, a, b);
    }

    private Engine LoadFor(DiskTriggers triggers, string model = "qwen35moe") => Load(model, with: o => o with { Debug = o.Debug with { PrefixDiskWrite = triggers } });

    private static int[] Ends(DiskPrefixStore disk) =>
        [.. disk.Nodes.Where(n => n.Kind == DiskNodeKind.Extent).Select(n => n.End).Order()];

    private static int[] Anchors(DiskPrefixStore disk) =>
        [.. disk.Nodes.Where(n => n.Kind == DiskNodeKind.Anchor).Select(n => n.First).Order()];

    /// <summary>A conversation whose copy is larger than the writer's queue is written from the RAM tier's entry when it is
    /// due, the queue holding none of its bytes; not one that is read again in less time than the rule asks for.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AConversationLargerThanTheQueueIsWritten(bool worth)
    {
        using Engine engine = LoadFor(DiskTriggers.ReturnedTo, "qwen3");
        using Session s = engine.CreateSession();
        (DiskPrefixStore disk, ManualClock clock, int[] a, _) = Large(engine, s, Prefill(worth ? 196 : 197), length: 200);
        s.Sync([.. a, 7], out _);
        Assert.Equal((worth ? 1 : 0, 0L), (disk.Pending, disk.BytesWritten));
        Assert.True(disk.HasRoomFor(0, 0));
        clock.Advance(TimeSpan.FromSeconds(11));
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
        Assert.Equal(worth ? WriteBytes(s, 0, 196, hybrid: false) : 0, disk.BytesWritten);
        Assert.DoesNotContain(_log, l => l.Contains("the queue has no room"));
    }

    /// <summary>A longer copy replaces the entry before its write is due: the write moves to that copy and keeps its
    /// time.</summary>
    [Fact]
    public void AWriteMovesToTheLongerCopy()
    {
        using Engine engine = LoadFor(DiskTriggers.ReturnedTo, "qwen3");
        using Session s = engine.CreateSession();
        (DiskPrefixStore disk, ManualClock clock, int[] a, int[] b) = Large(engine, s, length: 160);
        s.Sync([.. a, .. LongPrompts.Random(engine, 3, 70)], out _);
        clock.Advance(TimeSpan.FromSeconds(6));
        s.Sync([.. b, 7], out _);
        Assert.Equal((2, 2), (engine.PrefixStore!.Count, disk.Pending)); // B's is due 6 s later
        clock.Advance(TimeSpan.FromSeconds(5));
        Assert.True(TestWait.Until(() => disk.Pending == 1, TimeSpan.FromSeconds(30)));
        Assert.Equal([226], Ends(disk));
        Assert.Equal(WriteBytes(s, 0, 226, hybrid: false), disk.BytesWritten);
    }

    /// <summary>The client sends the last reply back changed, or without its reasoning: the longer copy does not replace the
    /// entry, which keeps its write, and a return to the longer copy writes only what that one has more.</summary>
    [Fact]
    public void AConversationWhoseReplyComesBackChangedIsWrittenOnce()
    {
        using Engine engine = LoadFor(DiskTriggers.ReturnedTo, "qwen3");
        using Session s = engine.CreateSession();
        (DiskPrefixStore disk, ManualClock clock, int[] a, _) = Large(engine, s, Prefill(70), length: 160);
        PrefixStore store = engine.PrefixStore!;
        long bytes = Assert.Single(store.Entries).Snapshot.Bytes;
        store.BudgetBytes = bytes * 18 / 5; // for three, and still a queue too small for any
        Assert.True(disk.Options.EvictionQueue(store.BudgetBytes) < bytes);
        int[] changed = [.. a[..156], .. LongPrompts.Random(engine, 3, 80)]; // not the last 4 tokens of A
        s.Sync(changed, out int reused);
        Assert.Equal((156, PrefixSource.Restored), (reused, s.LastPrefixSource));
        s.Sync(LongPrompts.Random(engine, 4, 30), out _);
        Assert.Equal((3, 1), (store.Count, disk.Pending)); // A, B and the changed A; the write is still A's
        clock.Advance(TimeSpan.FromSeconds(11));
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
        long first = WriteBytes(s, 0, 156, hybrid: false);
        Assert.Equal(first, disk.BytesWritten);
        s.Sync([.. changed, 7], out _);
        clock.Advance(TimeSpan.FromSeconds(11));
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
        Assert.Equal(first + WriteBytes(s, 156, 232, hybrid: false), disk.BytesWritten);
        Assert.Contains(232, Ends(disk));
    }

    /// <summary>The entry goes while the writer is between its two files. The budget evicts it: the writer stops for good, and
    /// the eviction writes what is missing. RAM is critically short: nothing more is written, and the memory counts as on its
    /// way until the writer lets go. The states can be collected in both cases.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AnEntryThatLeavesDuringItsWriteIsLetGo(bool critical)
    {
        using Engine engine = LoadFor(DiskTriggers.ReturnedTo | DiskTriggers.Evicted);
        using Session s = engine.CreateSession();
        (DiskPrefixStore disk, ManualClock clock, int[] a, _) = Large(engine, s);
        PrefixStore store = engine.PrefixStore!;
        int released = 0;
        store.Release = () => Interlocked.Increment(ref released);
        using var atFile = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        bool late = false; // asserted below: the writer thread cannot fail the test
        disk.FileWrittenForTest = n =>
        {
            if (n.Kind == DiskNodeKind.Extent)
            {
                atFile.Set();
                late |= !release.Wait(TimeSpan.FromSeconds(60));
            }
        };
        s.Sync([.. a, 7], out _);
        (WeakReference layers, long bytes) = Entry(store, 256);
        clock.Advance(TimeSpan.FromSeconds(11));
        Assert.True(atFile.Wait(TimeSpan.FromSeconds(60)));
        Task waits = Task.Run(() =>
        {
            if (!critical)
            {
                TestWait.Until(() => disk.IsWritingNow, TimeSpan.FromSeconds(30));
                release.Set();
            }
        });
        using (engine.Gate.Enter())
        {
            if (critical)
            {
                engine.EvictForRam(ulong.MaxValue, keepNewest: false, idle: false, critical: true);
                Assert.Equal((0, bytes), (store.Count, disk.EvictedBytesQueued));
                Assert.Single(_log, l => l.Contains("1 write to disk dropped"));
                release.Set();
            }
            else
            {
                store.ShrinkTo(0, store.Entries.Single(e => !e.Returned), EvictionReason.OverBudget, []);
            }
        }
        await waits;
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
        Assert.False(late);
        Assert.Equal((0L, 0), (disk.EvictedBytesQueued, disk.Pending));
        long states = WriteBytes(s, 256, 256) - DiskFormat.Page;
        Assert.Equal(WriteBytes(s, 0, 256) - (critical ? states : 0), disk.BytesWritten);
        Assert.Equal(critical ? [] : [256], Anchors(disk));
        Assert.True(!critical || TestWait.Until(() => Volatile.Read(ref released) > 1, TimeSpan.FromSeconds(30))); // at once, and when let go
        Assert.True(TestWait.Until(() =>
        {
            GC.Collect();
            return !layers.IsAlive;
        }, TimeSpan.FromSeconds(30)));
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static (WeakReference Layers, long Bytes) Entry(PrefixStore store, int resume)
    {
        SessionSnapshot entry = store.Entries.Single(e => e.Snapshot.ResumeLength == resume && e.Returned).Snapshot;
        return (new WeakReference(entry.Main.Layers), entry.Bytes);
    }

    /// <summary>The write makes way for one that a request waits for, and a longer copy replaces the entry meanwhile: the old
    /// write does not come back, and the new one writes what is missing, so one copy is written in all.</summary>
    [Fact]
    public async Task AWriteThatMadeWayDoesNotComeBackForAReplacedCopy()
    {
        using Engine engine = LoadFor(DiskTriggers.ReturnedTo);
        using Session s = engine.CreateSession();
        (DiskPrefixStore disk, ManualClock clock, int[] a, int[] b) = Large(engine, s);
        using var atFile = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        bool late = false; // asserted below: the writer thread cannot fail the test
        disk.FileWrittenForTest = _ =>
        {
            atFile.Set();
            late |= !release.Wait(TimeSpan.FromSeconds(60));
        };
        s.Sync([.. a, .. LongPrompts.Random(engine, 3, 100)], out _);
        clock.Advance(TimeSpan.FromSeconds(11));
        Assert.True(atFile.Wait(TimeSpan.FromSeconds(60)));
        DiskWriteJob other = Session.JobFor(engine.PrefixStore!.Entries.Single(e => !e.Returned).Snapshot, disk, DiskTriggers.Unload, 100, default, out _)!;
        // It waits like any other and has no share of the cap when its turn comes: B's bytes are not what this is about.
        Task<DiskWriteResult> request = Task.Run(() => disk.WriteNow(other, new DiskWriteLimits { Seconds = 1000, CapShare = 0 }));
        Assert.True(TestWait.Until(() => disk.IsWritingNow, TimeSpan.FromSeconds(30)));
        s.Sync([.. b, 7], out _);
        release.Set();
        Assert.NotNull((await request).Refusal);
        Assert.True(TestWait.Until(() => disk.Pending == 1, TimeSpan.FromSeconds(30))); // B's, which is not due yet
        Assert.False(late);
        Assert.Equal([356], Anchors(disk));
        long states = WriteBytes(s, 256, 256) - DiskFormat.Page;
        Assert.Equal(WriteBytes(s, 0, 256) - states + WriteBytes(s, 256, 356), disk.BytesWritten);
    }

    /// <summary>Such a write takes at most half of the day's cap: refused before the first byte, and nothing counted.</summary>
    [Fact]
    public void ALargeConversationLeavesHalfOfTheCap()
    {
        using Engine engine = LoadFor(DiskTriggers.ReturnedTo);
        using Session s = engine.CreateSession();
        (DiskPrefixStore disk, ManualClock clock, int[] a, _) = Large(engine, s);
        disk.Options = disk.Options with { MaxWriteBytesPerDay = WriteBytes(s, 0, 256) * 3 / 2 };
        long today = disk.Status.WrittenToday;
        s.Sync([.. a, 7], out _);
        clock.Advance(TimeSpan.FromSeconds(11));
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
        Assert.Equal((0L, today), (disk.BytesWritten, disk.Status.WrittenToday));
        Assert.Single(_log, l => l.Contains("not written to disk (256 tokens)") && l.Contains("the rest is for other writes"));
    }

    /// <summary>An unload during the delay: the queued write ends, and the unload writes the entry once.</summary>
    [Fact]
    public void AnUnloadWritesAQueuedLargeConversationOnce()
    {
        using Engine engine = LoadFor(DiskTriggers.ReturnedTo | DiskTriggers.Unload, "qwen3");
        using Session s = engine.CreateSession();
        (DiskPrefixStore disk, _, int[] a, int[] b) = Large(engine, s, length: 160);
        s.Sync([.. a, .. LongPrompts.Random(engine, 3, 70)], out _);
        s.Sync([.. b, .. LongPrompts.Random(engine, 4, 70)], out _); // A's longer copy takes the place of the one before
        Assert.Equal(2, disk.Pending);
        engine.SaveAtUnload();
        Assert.Equal(0, disk.Pending);
        Assert.Equal([226, 226], Ends(disk));
        Assert.Equal(2, _log.Count(l => l.Contains("saving a conversation of")));
    }

    /// <summary>RAM is short when a request parks. The client leaves during the first write: the entries not evicted yet stay.
    /// The next request has a deadline of its own, which what it evicts and the conversation it replaces share.</summary>
    [Fact]
    public void ARequestWaitsOnceForAllItsWrites()
    {
        using Engine engine = Load("qwen3", with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Evicted | DiskTriggers.Replaced } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        var clock = new ManualClock(DateTimeOffset.UnixEpoch.AddYears(50));
        disk.Time = clock;
        disk.Options = disk.Options with { SpillSeconds = 1 };
        PrefixStore roomy = engine.PrefixStore!;
        roomy.BudgetBytes = 1L << 30;
        using Session s = engine.CreateSession();
        for (int i = 0; i < 4; i++)
        {
            s.Sync(LongPrompts.Random(engine, 1 + i, 200), out _);
        }
        Assert.Equal(3, roomy.Count);
        var store = new PrefixStore(1L << 30, roomy.Options with { CommitReserve = 1UL << 60 })
        {
            Chain = roomy.Chain, Identity = roomy.Identity, OnEviction = roomy.OnEviction,
        };
        foreach (PrefixEntry e in roomy.Entries)
        {
            store.Add(e.Snapshot, null, []);
        }
        engine.PrefixStore = store;
        using var cts = new CancellationTokenSource();
        disk.FileWrittenForTest = _ =>
        {
            clock.Advance(TimeSpan.FromSeconds(1.2)); // of 1 s
            cts.Cancel();
        };
        int[] next = LongPrompts.Random(engine, 9, 200);
        Assert.ThrowsAny<OperationCanceledException>(() => s.Sync(next, out _, cts.Token));
        Assert.Equal((2, 1, 200), (store.Count, disk.Nodes.Count, s.Kv.Length));
        s.Sync(next, out _);
        Assert.Equal((0, 2), (store.Count, disk.Nodes.Count));
        Assert.Single(_log, l => l.Contains("evicted from RAM are not on disk: the request waited 1 s for other writes"));
        Assert.Single(_log, l => l.Contains("dropped 200 tokens") && l.Contains("the request waited 1 s for other writes"));
    }

    /// <summary>A disk queue that does not empty holds the collection back for some tries only.</summary>
    [Fact]
    public void ReplacedCopiesDoNotWaitForeverForTheDiskQueue()
    {
        using Engine engine = Load("qwen3", with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Evicted } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        PrefixStore store = engine.PrefixStore!;
        int collected = 0;
        using var atFile = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        PrefixStore small = engine.PrefixStore = new PrefixStore(1L << 30, store.Options with { ReleaseDeadBytes = 1, MaxEntries = 1 })
        {
            Chain = store.Chain, Identity = store.Identity, OnEviction = store.OnEviction,
            Collect = () => Interlocked.Increment(ref collected),
        };
        bool late = false; // asserted below: the writer thread cannot fail the test
        disk.FileWrittenForTest = _ =>
        {
            atFile.Set();
            late |= !release.Wait(TimeSpan.FromSeconds(60));
        };
        try
        {
            using Session s = engine.CreateSession();
            for (int i = 0; i < 3; i++) // the second park evicts the first, for the writer
            {
                s.Sync(LongPrompts.Random(engine, 1 + i, 200), out _);
            }
            Assert.True(atFile.Wait(TimeSpan.FromSeconds(60)));
            BackgroundJob job = Assert.Single(engine.Background.Jobs, j => j.Name == "prefix-cache memory");
            Assert.True(TestWait.Until(() => Volatile.Read(ref collected) > 0, TimeSpan.FromSeconds(60)));
            Assert.Equal((10, true), (job.Steps, disk.Pending > 0));
            Assert.True(small.DeadBytes > 0);
        }
        finally
        {
            release.Set();
        }
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
        Assert.False(late);
    }

    /// <summary>The copy that a longer park of the same conversation replaced is collected once the engine is idle, not while
    /// a reply runs, also between its forward passes.</summary>
    [Fact]
    public void AReplacedCopyIsReleasedAfterTheTurn()
    {
        using Engine engine = Load("qwen3");
        SpillScenarios.Disk(_dir, engine);
        PrefixStore opened = engine.PrefixStore!;
        int collected = 0;
        PrefixStore store = engine.PrefixStore = new PrefixStore(1L << 30, opened.Options with { ReleaseDeadBytes = 1 })
        {
            Chain = opened.Chain, Identity = opened.Identity, Collect = () => Interlocked.Increment(ref collected),
        };
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 200), b = LongPrompts.Random(engine, 2, 200);
        s.Sync(a, out _);
        s.Sync(b, out _);
        s.Sync([.. a, .. LongPrompts.Random(engine, 3, 40)], out _);
        Assert.Equal(0, store.DeadBytes);
        using (IEnumerator<TokenPiece> reply = s.Generate(b, SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 4 }).GetEnumerator())
        {
            Assert.True(reply.MoveNext()); // parked the longer A
            Assert.True(store.DeadBytes > 0);
            BackgroundJob job = Assert.Single(engine.Background.Jobs, j => j.Name == "prefix-cache memory");
            Assert.True(TestWait.Until(() => job.Steps > 0, TimeSpan.FromSeconds(60)));
            Assert.Equal(0, Volatile.Read(ref collected));
        }
        Assert.True(TestWait.Until(() => Volatile.Read(ref collected) > 0, TimeSpan.FromSeconds(60)));
        Assert.True(TestWait.Until(() => _log.Any(l => l.Contains("of entries that left RAM")), TimeSpan.FromSeconds(60)));
        Assert.Equal(1, collected);
        Assert.Contains(_log, l => l.Contains("memory of that park") && l.Contains("ms paused"));
    }

    /// <summary>The memory governor takes the parked conversations. A reply never waits for the disk: the writer gets them, and
    /// their memory counts as on its way until they are written; without room in the queue, or when RAM is critically short,
    /// they are dropped. Between turns they are written at once.</summary>
    [Theory]
    [InlineData("reply")]
    [InlineData("full")]
    [InlineData("idle")]
    public void PressureDoesNotStallAReply(string what)
    {
        using Engine engine = Load("qwen3", with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Evicted } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        PrefixStore store = engine.PrefixStore!;
        store.BudgetBytes = 1L << 30;
        using Session s = engine.CreateSession();
        s.Sync(LongPrompts.Random(engine, 1, 200), out _);
        s.Sync(LongPrompts.Random(engine, 2, 200), out _);
        long parked = store.Bytes;
        if (what is "full" or "idle")
        {
            store.BudgetBytes = parked;
            disk.Options = disk.Options with { MaxQueuedBytes = 0 };
        }
        using var atFile = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim(what == "idle");
        bool late = false; // asserted below: the writer thread cannot fail the test
        disk.FileWrittenForTest = _ =>
        {
            atFile.Set();
            late |= !release.Wait(30_000);
        };
        ulong Evict(ulong bytes, bool critical)
        {
            using (engine.Gate.Enter())
            {
                return engine.EvictForRam(bytes, keepNewest: false, idle: true, critical);
            }
        }
        if (what == "idle")
        {
            Assert.Equal((ulong)parked, Evict(ulong.MaxValue, critical: false));
            Assert.Equal((0, 1, 0L), (store.Count, disk.Nodes.Count, disk.EvictedBytesQueued));
            return;
        }
        using (IEnumerator<TokenPiece> reply = s.Generate([.. LongPrompts.Random(engine, 2, 200), 7], SamplingOptions.Greedy,
                   new GenerationOptions { MaxTokens = 4 }).GetEnumerator())
        {
            Assert.True(reply.MoveNext());
            SessionSnapshot snapshot = store.Entries[0].Snapshot;
            Assert.Equal((ulong)parked, Evict(ulong.MaxValue, critical: false));
            if (what == "full")
            {
                Assert.Single(_log, l => l.Contains("evicted from RAM are not on disk: the queue has no room, and a reply is running"));
            }
            else
            {
                Assert.Equal((0, parked), (store.Count, disk.EvictedBytesQueued));
                Assert.True(atFile.Wait(30_000)); // that one is being written, this one is queued, and the next comes too late
                store.Add(snapshot, null, []);
                Evict(1, critical: false);
                store.Add(snapshot, null, []);
                Assert.Equal((ulong)(2 * parked), Evict(ulong.MaxValue, critical: true));
                Assert.Equal((0, parked), (store.Count, disk.EvictedBytesQueued));
                Assert.Single(_log, l => l.Contains("1 write to disk dropped"));
                Assert.Single(_log, l => l.Contains("evicted from RAM are not on disk: RAM is critically short during a reply"));
            }
            Assert.True(reply.MoveNext());
        }
        release.Set();
        Assert.True(disk.Drain(TimeSpan.FromSeconds(30)));
        Assert.False(late);
        Assert.Equal(0, disk.EvictedBytesQueued);
        Assert.Equal(what switch { "reply" => 1, _ => 0 }, disk.Nodes.Count);
    }

    /// <summary>Two long conversations that take turns write their new blocks only.</summary>
    [Fact]
    public void LongConversationsThatAlternateWriteTheirNewBlocks()
    {
        using Engine engine = Load("qwen3");
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { SpillUnprovenSeconds = Prefill(250) };
        using Session s = engine.CreateSession();
        int[][] both = [LongPrompts.Random(engine, 1, 260), LongPrompts.Random(engine, 2, 260)];
        int[] onDisk = [0, 0];
        long expected = 0;
        for (int turn = 0; turn < 3; turn++)
        {
            int c = turn % 2;
            s.Sync(both[c], out int reused);
            Assert.Equal(onDisk[c], reused);
            Assert.Equal(expected, disk.BytesWritten);
            expected += WriteBytes(s, onDisk[c], both[c].Length - 4, hybrid: false);
            onDisk[c] = both[c].Length - 4;
            both[c] = [.. both[c][..onDisk[c]], .. LongPrompts.Random(engine, 10 + turn, 40)];
        }
        // The same prompt again: its end is there already.
        int[] again = both[1][..(onDisk[1] + 4)];
        s.Sync(again, out _);
        long before = disk.BytesWritten;
        Assert.Equal(expected, before);
        s.Sync(LongPrompts.Random(engine, 30, 80), out _);
        Assert.Equal(before, disk.BytesWritten);
        Assert.Contains(_log, l => l == $"prefix-cache: kept on disk: {onDisk[1]} tokens, all of them there already");
    }

    /// <summary>A short conversation is written once a request returned to it after it was held, not for having been
    /// held.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AConversationThatCameBackIsWritten(bool cameBack)
    {
        using Engine engine = Load(with: o => o with { KvFirst = true });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { SpillUnprovenSeconds = 30 };
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue;
        int[] a = LongPrompts.Random(engine, 1, 260), title = LongPrompts.Random(engine, 2, 30), other = LongPrompts.Random(engine, 3, 100);
        s.Sync(a, out _);
        s.Sync([.. a, 5], out int reused); // turn after turn while live proves nothing
        Assert.Equal(a.Length, reused);
        HeldScenarios.Generate(s, title, 2);
        Assert.Equal(0, s.HeldTokens);
        if (cameBack)
        {
            s.Sync([.. a, 5, 6], out reused);
            Assert.Equal(a.Length + 1, reused);
        }
        s.SideKvRoomForTest = 0;
        s.Sync(other, out _);
        Assert.Equal(cameBack, disk.Nodes.Count > 0);
        Assert.Equal(!cameBack, _log.Any(l => l.Contains("no request returned to it so far")));
    }

    /// <summary>A conversation with an image comes back from disk for the same image only.</summary>
    [Fact]
    public void AConversationWithAnImageComesBack()
    {
        using Engine engine = Load();
        SpillScenarios.Disk(_dir, engine);
        const int Start = 40, Grid = 4;
        int[] text = LongPrompts.Random(engine, 1, 260), more = [.. text[..^4], .. LongPrompts.Random(engine, 3, 20)];
        Prompt With(int[] tokens, ulong key) => LongPrompts.WithImage(engine, tokens, Start, Grid, key);
        float[] expected;
        int next;
        using (Session alone = engine.CreateSession())
        {
            alone.Sync(With(text, 7), out _);
            expected = (float[])alone.Sync(With(more, 7), out int kept).Clone();
            Assert.Equal(text.Length - 4, kept);
            next = alone.Kv.NextPosition;
        }
        using Session s = engine.CreateSession();
        s.Sync(With(text, 7), out _);
        s.Sync(LongPrompts.Random(engine, 2, 80), out _);
        s.Sync(With(more, 8), out int reused);
        Assert.NotEqual(PrefixSource.Disk, s.LastPrefixSource);
        Assert.Equal(0, reused);
        s.Sync(LongPrompts.Random(engine, 2, 80), out _);
        Assert.Equal(expected, s.Sync(With(more, 7), out reused));
        Assert.Equal((PrefixSource.Disk, text.Length - 4, next), (s.LastPrefixSource, reused, s.Kv.NextPosition));
        Assert.Equal((7UL, 0UL), (s.Kv.MediaKey(Start), s.Kv.MediaKey(Start + Grid * Grid)));
    }

    private static void Flip(DiskPrefixStore disk, DiskNode n)
    {
        using FileStream f = File.Open(Path.Combine(disk.Folder, n.RelativePath), FileMode.Open);
        f.Position = n.Bytes - n.BlockBytes + 10; // its last block
        int b = f.ReadByte();
        f.Position--;
        f.WriteByte((byte)(b ^ 1));
    }

    /// <summary>Restores that end early, on the same files. The client leaves, or the device goes, between two extents: the
    /// error reaches the request, the cache is empty and the next request works. Then the second turn's file is bad: the rows
    /// before it are kept (on a hybrid model up to the first turn's anchor), the rest is read again.</summary>
    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen35moe")]
    public void ARestoreMayEndEarly(string model)
    {
        using Engine engine = Load(model);
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 80);
        int[] a2 = [.. a[..256], .. LongPrompts.Random(engine, 3, 200)];
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        s.Sync(b, out _);
        float[] expected = (float[])s.Sync(a2, out _).Clone();
        s.Sync(b, out _);
        int reused;

        using var cts = new CancellationTokenSource();
        disk.LoadedForTest = _ => cts.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => s.Sync(a2, out _, cts.Token));
        Assert.Equal(0, s.Kv.Length);
        disk.LoadedForTest = _ => throw new Gpu.DeviceRemovedException("lost by a test");
        Assert.Throws<Gpu.DeviceRemovedException>(() => s.Sync(a2, out _));
        Assert.Equal(0, s.Kv.Length);
        disk.LoadedForTest = null;
        Assert.Equal(expected, s.Sync(a2, out reused));
        Assert.Equal((PrefixSource.Disk, 452), (s.LastPrefixSource, reused));

        s.Sync(b, out _);
        Flip(disk, disk.Nodes.Where(n => n.Kind == DiskNodeKind.Extent).MaxBy(n => n.End)!);
        Assert.Equal(expected, s.Sync(a2, out reused));
        Assert.Equal((PrefixSource.Disk, 256), (s.LastPrefixSource, reused));
        Assert.Contains(_log, l => l.Contains("256 of 452 tokens restored, the rest is read again"));
    }

    /// <summary>Every anchor's file is gone, and the store still has one of them in RAM: the restore ends there.</summary>
    [Fact]
    public void ARestoreEndsOnAnAnchorInRam()
    {
        using Engine engine = Load();
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 80);
        int[] a2 = [.. a[..256], .. LongPrompts.Random(engine, 3, 200)];
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        s.Sync(b, out _);
        float[] expected = (float[])s.Sync(a2, out _).Clone(); // brings the anchor at 256 into the store
        s.Sync(b, out _);
        Assert.Equal([256], engine.PrefixStore!.Anchors.Select(x => x.Position));
        foreach (DiskNode n in disk.Nodes.Where(n => n.Kind == DiskNodeKind.Anchor))
        {
            File.Delete(Path.Combine(disk.Folder, n.RelativePath));
        }
        Assert.Equal(expected, s.Sync(a2, out int reused));
        Assert.Equal((PrefixSource.Disk, 256), (s.LastPrefixSource, reused));
        Assert.Null(s.DiskReadForTest!.States);
    }

    /// <summary>A conversation from disk runs in the temporary KV beside a held one.</summary>
    [Fact]
    public void ARestoreGoesIntoTheTemporaryKv()
    {
        using Engine engine = Load(with: o => o with { KvFirst = true });
        SpillScenarios.Disk(_dir, engine);
        int[] a = LongPrompts.Random(engine, 1, 300), c = LongPrompts.Random(engine, 2, 260);
        float[] expectedA, expectedC;
        using (Session alone = engine.CreateSession())
        {
            alone.Sync(c, out _);
            expectedC = (float[])alone.Sync([.. c[..256], 7], out _).Clone();
        }
        using (Session alone = engine.CreateSession())
        {
            alone.Sync(a, out _);
            expectedA = (float[])alone.Sync([.. a, 7], out _).Clone();
        }
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = 0;
        s.Sync(c, out _);
        s.Sync(a, out _);
        s.SideKvRoomForTest = long.MaxValue;
        Assert.Equal(expectedC, s.Sync([.. c[..256], 7], out int reused));
        Assert.Equal((PrefixSource.Disk, 256, a.Length), (s.LastPrefixSource, reused, s.HeldTokens));
        Assert.Equal(expectedA, s.Sync([.. a, 7], out reused));
        Assert.Equal((PrefixSource.Live, a.Length), (s.LastPrefixSource, reused));
    }

    /// <summary>A first file that is missing costs the live conversation nothing.</summary>
    [Fact]
    public void AMissingFirstFileLeavesTheLiveState()
    {
        using Engine engine = Load("qwen3");
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        int[] a = LongPrompts.Random(engine, 1, 260), b = [.. a[..40], .. LongPrompts.Random(engine, 2, 80)];
        using Session s = engine.CreateSession();
        float[] expected = (float[])s.Sync(a, out _).Clone();
        s.Sync(b, out _);
        File.Delete(Path.Combine(disk.Folder, Assert.Single(disk.Nodes).RelativePath));
        Assert.Equal(expected, s.Sync(a, out int reused));
        Assert.Equal((PrefixSource.Live, 40), (s.LastPrefixSource, reused));
        Assert.Contains(_log, l => l.Contains("missing") && l.Contains("0 of 256 tokens are left, the live state keeps 40"));
    }

    /// <summary>A hybrid conversation is cut to its restore point for the states there only once its rows are written: after a
    /// refusal the reply is still live.</summary>
    [Fact]
    public void ARefusedWriteKeepsTheReply()
    {
        var clock = new ManualClock(DateTimeOffset.UnixEpoch.AddYears(50));
        using Engine engine = Load(with: o => o with { KvFirst = true });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        PrefixStore old = engine.PrefixStore!;
        engine.PrefixStore = new PrefixStore(0, old.Options) { Chain = old.Chain, AnchorFloorBytes = old.AnchorFloorBytes, Time = clock };
        disk.Options = disk.Options with { MaxWriteBytesPerDay = 1 << 10 };
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue;
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 60);
        HeldScenarios.Generate(s, a, 8);
        int whole = s.Kv.Length;
        Assert.True(whole > a.Length);
        s.Sync(b, out _);
        Assert.Equal(whole, s.HeldTokens);
        clock.Advance(TimeSpan.FromMinutes(31));
        using (engine.Gate.Enter())
        {
            s.ExpireHold(default);
        }
        Assert.Contains(_log, l => l.Contains("still holding") && l.Contains("today"));
        Assert.Equal(whole, s.HeldTokens);
        Assert.Empty(disk.Nodes);
    }

    /// <summary>Without the RAM for the rows on their way the conversation is read again, and none is written that could not
    /// come back.</summary>
    [Fact]
    public void ARestoreWithoutRamReadsThePromptAgain()
    {
        using Engine engine = Load();
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 60);
        using Session s = engine.CreateSession();
        float[] expected = (float[])s.Sync(a, out _).Clone();
        s.Sync(b, out _);
        s.RamForTest = 0;
        Assert.Equal(expected, s.Sync(a, out int reused));
        Assert.Equal((0, PrefixSource.None), (reused, s.LastPrefixSource));
        Assert.Contains(_log, l => l.StartsWith("prefix-cache: not restored from disk (it takes ", StringComparison.Ordinal));
        long written = disk.BytesWritten;
        s.Sync(b, out _);
        Assert.Equal(written, disk.BytesWritten);
        Assert.Contains(_log, l => l.Contains("dropped") && l.Contains("not written to disk (it takes "));
    }

    /// <summary>The device goes while a conversation is written: the error reaches the request as from any other work, and the
    /// folder is as after any write that stopped.</summary>
    [Fact]
    public void ADeviceLostDuringTheWriteLeavesTheFolderConsistent()
    {
        using Engine engine = Load();
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 60);
        using Session s = engine.CreateSession();
        s.Sync(a, out _);
        disk.FileWrittenForTest = _ => throw new Gpu.DeviceRemovedException("lost by a test");
        Assert.Throws<Gpu.DeviceRemovedException>(() => s.Sync(b, out _));
        disk.FileWrittenForTest = null;
        Assert.False(disk.IsWritingNow);
        Assert.Equal(disk.Nodes.Sum(n => n.Bytes), disk.BytesWritten);
        Assert.Empty(Directory.EnumerateFiles(_dir.Path, "*.tmp", SearchOption.AllDirectories));
        using Session next = engine.CreateSession();
        next.Sync(a, out _);
        next.Sync(b, out _);
        next.Sync([.. a, 7], out int reused);
        Assert.Equal((PrefixSource.Disk, a.Length - 4), (next.LastPrefixSource, reused));
    }

    [Fact]
    public async Task ARequestThatWaitsIsNoticed()
    {
        var gate = new EngineGate();
        Task waiting;
        using (gate.Enter())
        {
            using var watch = new RequestWatch(gate);
            Assert.False(watch.Arrived.IsCancellationRequested);
            waiting = Task.Run(() => gate.Enter().Dispose());
            Assert.True(watch.Arrived.WaitHandle.WaitOne(10_000));
        }
        await waiting.WaitAsync(TimeSpan.FromSeconds(10));
    }

    /// <summary>Nobody returned to a held conversation for half an hour: it goes to disk and frees its caches at the idle
    /// check, and stays held when the disk does not take it, a request arrives or a reply runs. A request does not wait for
    /// it.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AHoldEndsAfterHalfAnHour(bool arrival)
    {
        using Engine engine = Load(with: o => o with { KvFirst = true });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        var clock = new ManualClock(DateTimeOffset.UnixEpoch.AddYears(50));
        PrefixStore old = engine.PrefixStore!;
        engine.PrefixStore = new PrefixStore(0, old.Options) { Chain = old.Chain, AnchorFloorBytes = old.AnchorFloorBytes, Time = clock };
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue;
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 100);
        s.Sync(a, out _);
        s.Sync(b, out _);
        void Idle(CancellationToken ct = default)
        {
            using (engine.Gate.Enter())
            {
                s.ExpireHold(ct);
            }
        }
        clock.Advance(TimeSpan.FromMinutes(29));
        Idle();
        Assert.Equal(a.Length, s.HeldTokens);
        clock.Advance(TimeSpan.FromMinutes(2));
        int reused;
        if (arrival)
        {
            using var cts = new CancellationTokenSource();
            disk.FileWrittenForTest = _ => cts.Cancel();
            Idle(cts.Token);
            disk.FileWrittenForTest = null;
            Assert.True(s.HeldTokens >= a.Length - 4);
            Idle();
        }
        else
        {
            // A request.
            s.Sync([.. b, 9], out reused);
            Assert.Equal((b.Length, PrefixSource.Live), (reused, s.LastPrefixSource));
            Assert.Equal((a.Length, 0), (s.HeldTokens, disk.Nodes.Count));

            // A reply under way.
            using (IEnumerator<TokenPiece> reply = s.Generate([.. b, 9, 9], SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 4 }).GetEnumerator())
            {
                clock.Advance(TimeSpan.FromMinutes(-31)); // the request itself does not end it
                reply.MoveNext();
                clock.Advance(TimeSpan.FromMinutes(31));
                Idle();
                Assert.Equal((a.Length, 0), (s.HeldTokens, disk.Nodes.Count));
            }

            // The disk refuses it.
            DiskTierOptions options = disk.Options;
            disk.Options = options with { MinDiskTokens = 2048 };
            Idle();
            Idle(); // not tried again at once
            Assert.Single(_log, l => l.Contains("still holding 260 tokens") && l.Contains("under 2048"));
            Assert.Equal(a.Length, s.HeldTokens);
            disk.Options = options;
            clock.Advance(TimeSpan.FromMinutes(31));

            // The write fails.
            disk.FileWrittenForTest = _ => throw new InvalidOperationException("a state a test made up");
            Idle();
            disk.FileWrittenForTest = null;
            Assert.True(s.HeldTokens >= a.Length - 4);
            clock.Advance(TimeSpan.FromMinutes(31));
            Idle();
        }
        Assert.Equal(0, s.HeldTokens);
        Assert.True(s.Kv.Length >= b.Length); // the other conversation is the current one
        Assert.DoesNotContain(_log, l => l.Contains("dropped"));
        s.Sync([.. a, 7], out reused);
        Assert.Equal((a.Length - 4, PrefixSource.Disk), (reused, s.LastPrefixSource));
    }

    /// <summary>A device loss met while a hold ends at the idle check is recorded there: the next request recovers.</summary>
    [Fact]
    public void ALossAtTheIdleCheckIsRecorded()
    {
        using Engine engine = Load(with: o => o with { KvFirst = true });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        var clock = new ManualClock(DateTimeOffset.UnixEpoch.AddYears(50));
        PrefixStore old = engine.PrefixStore!;
        engine.PrefixStore = new PrefixStore(0, old.Options) { Chain = old.Chain, AnchorFloorBytes = old.AnchorFloorBytes, Time = clock };
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue;
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 100);
        s.Sync(a, out _);
        s.Sync(b, out _);
        Assert.Equal(a.Length, s.HeldTokens);
        clock.Advance(TimeSpan.FromMinutes(31));
        disk.FileWrittenForTest = _ => throw new Gpu.DeviceRemovedException("lost by a test");
        using (engine.Gate.Enter())
        {
            s.ExpireHold(default);
        }
        disk.FileWrittenForTest = null;
        Assert.True(engine.IsDeviceLost);
        Assert.Equal(4, HeldScenarios.Generate(s, [.. b, 9], 4).Length);
        Assert.Equal((1, 0, 0), (engine.Recoveries, s.LastStats.ReusedTokens, s.HeldTokens));
    }

    /// <summary>A device loss met by a write from the idle cache, here at the unload, is no failed write: what is left in the
    /// caches is named once, and a next request recovers.</summary>
    [Fact]
    public void ALossInAnIdleWriteIsRecorded()
    {
        using Engine engine = Load(with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.StableHead | DiskTriggers.Unload } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { MaxQueuedBytesWithoutRam = 0, SpillUnprovenSeconds = 1e6 };
        int[] prompt = [.. LongPrompts.SystemBlock(engine, 1, PrefixAnchor.MinPosition + 50), .. LongPrompts.Random(engine, 2, 20)];
        using Session s = engine.CreateSession();
        int[] reply;
        using (engine.Gate.Enter())
        {
            reply = HeldScenarios.Generate(s, prompt, 4);
            disk.FileWrittenForTest = _ => throw new Gpu.DeviceRemovedException("lost by a test");
            engine.SaveAtUnload();
            disk.FileWrittenForTest = null;
            Assert.True(engine.IsDeviceLost);
            Assert.Contains("tokens was not saved whole (the device was lost)", Assert.Single(_log, l => l.StartsWith("warning: prefix-cache", StringComparison.Ordinal)));
        }
        disk.Options = disk.Options with { MaxWriteBytesPerDay = 1 }; // the rest is not needed here
        Assert.DoesNotContain(_log, l => l.Contains("not written to disk"));
        Assert.Equal(reply, HeldScenarios.Generate(s, prompt, 4));
        Assert.Equal(1, engine.Recoveries);
    }

    /// <summary>An unload writes at a rate a test makes up, in time it makes up, a conversation of 43 s of prefill, which
    /// gets a quarter of that: whole when it is estimated at 8 s and takes longer than the quarter but under 16 s; with a warning when it is cut short; not started when the disk would
    /// take 15 s, as its rows cannot be restored without the states at their end.</summary>
    [Theory]
    [InlineData("slow")]
    [InlineData("cut")]
    [InlineData("late")]
    public void AnUnloadSavesWhatIsWorthIt(string what)
    {
        int[] a;
        void Turn(Engine engine)
        {
            DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
            var clock = new ManualClock(DateTimeOffset.UnixEpoch.AddYears(50));
            disk.Time = clock;
            disk.Options = disk.Options with { SpillUnprovenSeconds = 30, SpillCostShare = new DiskTierOptions().SpillCostShare };
            engine.RecordPrefill(2048, 2048 / 6.0);
            using Session s = engine.CreateSession();
            s.Sync(a, out _);
            disk.ReadBytesPerSecond = WriteBytes(s, 0, a.Length - 4) / (what == "late" ? 15.0 : 8.0);
            disk.FileWrittenForTest = _ =>
            {
                clock.Advance(TimeSpan.FromSeconds(what == "slow" ? 12 : 4));
                if (what == "cut")
                {
                    engine.CutSaveShort();
                }
            };
            engine.SaveAtUnload();
            Assert.Equal(what == "late", disk.BytesWritten == 0);
        }
        Func<EngineOptions, EngineOptions> unload = o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Unload } };
        using (Engine engine = Load(with: unload))
        {
            a = LongPrompts.Random(engine, 1, 260);
            Turn(engine);
        }
        Assert.Equal(what != "late", _log.Contains("prefix-cache: saving a conversation of 256 tokens to disk, about 8 s"));
        if (what == "slow")
        {
            Assert.DoesNotContain(_log, l => l.StartsWith("warning: prefix-cache", StringComparison.Ordinal));
            using Engine again = Load(with: unload);
            SpillScenarios.Disk(_dir, again);
            using Session s = again.CreateSession();
            s.Sync([.. a, 7], out int reused);
            Assert.Equal((PrefixSource.Disk, 256), (s.LastPrefixSource, reused));
            return;
        }
        string why = what == "cut" ? "cut short" : "take about 15 s, and there are 11 s for it";
        string warning = Assert.Single(_log, l => l.StartsWith("warning: prefix-cache", StringComparison.Ordinal));
        Assert.StartsWith("warning: prefix-cache: a conversation of 256 tokens was not saved whole (", warning);
        Assert.Contains(why, warning);
        Assert.EndsWith("the next load can restore 0 tokens of it", warning);
    }

    /// <summary>A conversation in RAM that the live one continues is not written beside it at an unload; it is when the live
    /// one could not be saved. Another conversation in RAM is written in both cases.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void AnUnloadSkipsAParkedCopyThatTheLiveOneContinues(bool fails)
    {
        using Engine engine = LoadFor(DiskTriggers.Unload);
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        engine.PrefixStore!.BudgetBytes = 1L << 30;
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 260);
        s.Sync(a, out _);
        s.Sync(LongPrompts.Random(engine, 2, 140), out _);
        s.Sync([.. a[..^4], .. LongPrompts.Random(engine, 3, 24)], out _); // the next prompt leaves the last one before its end
        Assert.Equal((PrefixSource.Restored, 2), (s.LastPrefixSource, engine.PrefixStore.Count));
        bool failed = !fails;
        disk.FileWrittenForTest = _ =>
        {
            if (!failed)
            {
                failed = true;
                throw new IOException("a full disk");
            }
        };
        engine.SaveAtUnload();
        Assert.Equal(fails ? [136, 256] : [136, 276], Anchors(disk));
        Assert.Equal(fails ? 0 : 1, _log.Count(l => l.Contains("the parked copy of 256 tokens is not written")));
        Assert.Equal(fails ? 1 : 0, _log.Count(l => l.Contains("was not saved whole (a full disk)")));
    }

    /// <summary>The device goes while the first of three conversations is saved: it is recorded once, and one warning names all of
    /// them.</summary>
    [Fact]
    public void ALossWhileSavingIsReportedOnce()
    {
        using Engine engine = Load(with: o => o with { KvFirst = true, Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Unload } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        using Session x = engine.CreateSession(), y = engine.CreateSession();
        x.SideKvRoomForTest = long.MaxValue;
        x.Sync(LongPrompts.Random(engine, 1, 250), out _);
        x.Sync(LongPrompts.Random(engine, 2, 150), out _);
        Assert.Equal(250, x.HeldTokens);
        y.Sync(LongPrompts.Random(engine, 3, 200), out _);
        int files = 0;
        disk.FileWrittenForTest = _ =>
        {
            files++;
            throw new Gpu.DeviceRemovedException("lost by a test");
        };
        engine.SaveAtUnload();
        Assert.Equal(1, files);
        Assert.True(engine.IsDeviceLost);
        Assert.Equal((250, 150), (x.HeldTokens, x.Kv.Length)); // as before the write
        Assert.Single(_log, l => l.Contains("GPU device lost"));
        string warning = Assert.Single(_log, l => l.StartsWith("warning: prefix-cache", StringComparison.Ordinal));
        Assert.Equal("warning: prefix-cache: 3 conversations of 246, 146, 196 tokens were not saved whole (lost by a test)", warning);
    }

    /// <summary>Conversations of a few seconds of prefill have 5 s at unload together: the longer one is written, and a
    /// warning names the one there was no time for.</summary>
    [Fact]
    public void AConversationWithoutTimeAtUnloadIsNamed()
    {
        using Engine engine = Load("qwen3", o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Unload } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        var clock = new ManualClock(DateTimeOffset.UnixEpoch.AddYears(50));
        disk.Time = clock;
        disk.Options = disk.Options with { SpillUnprovenSeconds = 30 };
        disk.FileWrittenForTest = _ => clock.Advance(TimeSpan.FromSeconds(6));
        using Session x = engine.CreateSession(), y = engine.CreateSession();
        x.Sync(LongPrompts.Random(engine, 1, 150), out _);
        y.Sync(LongPrompts.Random(engine, 2, 250), out _);
        engine.SaveAtUnload();
        Assert.Equal(246, Assert.Single(disk.Nodes).End);
        Assert.Equal("warning: prefix-cache: a conversation of 146 tokens was not saved whole (no time was left for it): the next load can restore 0 tokens of it",
            Assert.Single(_log, l => l.StartsWith("warning: prefix-cache", StringComparison.Ordinal)));
    }

    /// <summary>A long system prompt that no idle moment came for goes at the unload after the conversations that are worth a
    /// wait, and before the others. The day's cap refuses both, so the order is read from the log.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AnUnloadWritesALongSystemPromptAfterWhatIsWorthAWait(bool worth)
    {
        using Engine engine = Load(with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.StableHead | DiskTriggers.Unload } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { MaxQueuedBytesWithoutRam = 0, SpillUnprovenSeconds = worth ? 0 : 1e6, MaxWriteBytesPerDay = 1, HardWriteCap = true };
        int[] prompt = [.. LongPrompts.SystemBlock(engine, 1, PrefixAnchor.MinPosition + 50), .. LongPrompts.Random(engine, 2, 20)];
        using Session s = engine.CreateSession();
        using (engine.Gate.Enter()) // no idle moment
        {
            HeldScenarios.Generate(s, prompt, 1);
            Assert.DoesNotContain(_log, l => l.Contains("write cap"));
            engine.SaveAtUnload();
        }
        string[] refused = [.. _log.Where(l => l.Contains("write cap"))];
        Assert.Equal(2, refused.Length);
        Assert.Contains("was not saved whole", refused[worth ? 0 : 1]);
        Assert.Contains($"not written to disk ({PrefixAnchor.MinPosition} tokens)", refused[worth ? 1 : 0]);
    }

    /// <summary>A conversation is held aside before its long system prompt was written: that goes to disk from the held cache, at
    /// the next idle moment or at the unload. The day's cap refuses it here, which the log shows, and it stays held.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ALongSystemPromptIsWrittenFromTheHeldCache(bool unload)
    {
        using Engine engine = Load(with: o => o with { KvFirst = true, Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.Heads } });
        DiskPrefixStore disk = SpillScenarios.Disk(_dir, engine);
        disk.Options = disk.Options with { MaxQueuedBytesWithoutRam = 0, MaxWriteBytesPerDay = 1, HardWriteCap = true };
        int[] prompt = [.. LongPrompts.SystemBlock(engine, 1, PrefixAnchor.MinPosition + 50), .. LongPrompts.Random(engine, 2, 20)];
        using Session s = engine.CreateSession();
        s.SideKvRoomForTest = long.MaxValue;
        using (engine.Gate.Enter()) // no idle moment
        {
            HeldScenarios.Generate(s, prompt, 1);
            s.Sync(LongPrompts.Random(engine, 3, 100), out _);
            int held = s.HeldTokens;
            Assert.InRange(held, prompt.Length, prompt.Length + 1);
            Assert.DoesNotContain(_log, l => l.Contains("write cap"));
            if (unload)
            {
                engine.SaveAtUnload();
            }
            else
            {
                Assert.False(s.WriteWhenIdle(default));
            }
            Assert.Contains($"not written to disk ({PrefixAnchor.MinPosition} tokens)", Assert.Single(_log, l => l.Contains("write cap")));
            Assert.Equal((held, 100), (s.HeldTokens, s.Kv.Length));
            Assert.False(s.WriteWhenIdle(default));
            Assert.Single(_log, l => l.Contains("write cap"));
        }
    }

    /// <summary>Without RAM for parked conversations the disk keeps a system prompt (T1) and the live conversation at unload
    /// (T5), from the cache itself when a host copy would take too much RAM: the system prompt when the engine is idle, not
    /// before the request ends, and again when a request interrupted it.</summary>
    [Fact]
    public void HeadsAndUnloadsNeedNoRamBudget()
    {
        Engine Open()
        {
            Engine e = Load(with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.StableHead | DiskTriggers.Unload } });
            DiskPrefixStore disk = SpillScenarios.Disk(_dir, e);
            disk.Options = disk.Options with { MaxQueuedBytesWithoutRam = 0 };
            return e;
        }
        int[] prompt, other;
        using (Engine engine = Open())
        {
            int[] system = LongPrompts.SystemBlock(engine, 1, PrefixAnchor.MinPosition + 50);
            prompt = [.. system, .. LongPrompts.Random(engine, 2, 200)];
            other = [.. system, .. LongPrompts.Random(engine, 3, 200)];
            using Session s = engine.CreateSession();
            using (engine.Gate.Enter()) // the engine is not idle
            {
                HeldScenarios.Generate(s, prompt, 1);
                Assert.Equal(0, engine.DiskStore!.BytesWritten);
                using var arrived = new CancellationTokenSource();
                engine.DiskStore.FileWrittenForTest = _ => arrived.Cancel();
                Assert.True(s.WriteWhenIdle(arrived.Token));
                engine.DiskStore.FileWrittenForTest = null;
                Assert.Equal(DiskNodeKind.Extent, Assert.Single(engine.DiskStore.Nodes).Kind);
            }
            Assert.True(TestWait.Until(() => engine.DiskStore.Nodes.Count == 2, TimeSpan.FromSeconds(60)));
            Assert.InRange(engine.PrefixStore!.Bytes, 1, PrefixStore.DiskAnchorBytes); // the anchor at the system prompt's end
            Assert.True(engine.DiskStore!.Drain(TimeSpan.FromSeconds(60), now: true));
            Assert.Contains(engine.DiskStore.Nodes, n => n.Kind == DiskNodeKind.Anchor && n.First == PrefixAnchor.MinPosition);
            Assert.Equal(new PrefixCacheStatus(0, engine.PrefixStore.Bytes, 0) { Disk = true }, engine.PrefixCacheStatus);
            engine.SaveAtUnload();
        }
        using Engine again = Open();
        using Session x = again.CreateSession();
        x.Sync([.. prompt, 7], out int reused);
        Assert.Equal((PrefixSource.Disk, prompt.Length - 4), (x.LastPrefixSource, reused));
        x.Clear();
        x.Sync(other, out reused);
        Assert.Equal((PrefixSource.Disk, PrefixAnchor.MinPosition), (x.LastPrefixSource, reused));
    }
}

/// <summary><see cref="SpillScenarios"/> on the tiny Qwen4 on the CPU: recurrent layers, QSA and the MTP draft head.</summary>
[Trait("Category", "Model")]
public sealed class ConversationSpillQsaTests(ITestOutputHelper output) : IDisposable
{
    private readonly PrefixDiskDir _dir = new(nameof(ConversationSpillQsaTests), 3L << 20);

    public void Dispose() => _dir.Dispose();

    [SkippableFact]
    public void TwoConversationsAlternateBitForBit() => SpillScenarios.TwoConversationsAlternate(output, _dir,
        TestModels.Require(TestModels.Qwen4Tiny), SpillScenarios.Options(_dir, ComputeDevice.Cpu) with
        {
            Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = 2 },
        });
}

/// <summary><see cref="SpillScenarios"/> on a D3D12 device, with every layer there and with the last ones on the CPU.</summary>
public abstract class ConversationSpillDeviceChecks(DeviceFixture fixture, string name, ITestOutputHelper output) : IDisposable
{
    private readonly PrefixDiskDir _dir = new(name, 8L << 20);

    public void Dispose()
    {
        _dir.Dispose();
        GC.SuppressFinalize(this);
    }

    private EngineOptions Options(int? gpuLayers, KvType kv = KvType.F16)
    {
        fixture.RequireAdapter();
        EngineOptions o = SpillScenarios.Options(_dir, ComputeDevice.Gpu);
        return o with { AdapterIndex = fixture.AdapterIndex, KvType = kv, Debug = o.Debug with { GpuLayers = gpuLayers } };
    }

    private void Check(string path, int? gpuLayers, bool draftHead, KvType kv)
    {
        EngineOptions o = Options(gpuLayers, kv);
        SpillScenarios.TwoConversationsAlternate(output, _dir, path,
            draftHead ? o with { Speculative = new SpeculativeOptions { Mode = SpeculativeMode.On, Depth = 2 } } : o);
    }

    /// <summary>qwen35moe: three recurrent layers and an attention layer, so a split of 2 leaves one of each on the CPU.</summary>
    [SkippableTheory]
    [InlineData("qwen3", null)]
    [InlineData("qwen3", 1)]
    [InlineData("qwen3", 1, KvType.Q8)]
    [InlineData("qwen35moe", null)]
    [InlineData("qwen35moe", 2)]
    [InlineData("qwen35moe", 2, KvType.Q8)]
    public void TwoConversationsAlternateBitForBit(string model, int? gpuLayers, KvType kv = KvType.F16) =>
        Check(SyntheticModels.All[model](), gpuLayers, draftHead: false, kv);

    [SkippableTheory]
    [InlineData("qwen3", null)]
    [InlineData("qwen3", 1)]
    [InlineData("qwen35moe", null)]
    [InlineData("qwen35moe", 2)]
    public void AnUnloadDuringAHoldSavesBothConversations(string model, int? gpuLayers) =>
        UnloadScenarios.BothConversationsComeBack(output, _dir, SyntheticModels.All[model](), Options(gpuLayers));

    /// <summary>QSA layers, recurrent ones and the draft head's rows.</summary>
    [SkippableTheory]
    [Trait("Category", "Model")]
    [InlineData(null)]
    [InlineData(1)]
    [InlineData(null, KvType.Q8)]
    public void TheTinyQwen4AlternatesBitForBit(int? gpuLayers, KvType kv = KvType.F16) =>
        Check(TestModels.Require(TestModels.Qwen4Wide), gpuLayers, draftHead: true, kv);
}

/// <summary><see cref="ConversationSpillDeviceChecks"/> on WARP (<see cref="WarpGate"/>).</summary>
[Collection("warp")]
[Trait("Category", "Warp")]
[Trait("Category", "Slow")]
public class ConversationSpillWarpTests(WarpFixture fixture, ITestOutputHelper output)
    : ConversationSpillDeviceChecks(fixture, nameof(ConversationSpillWarpTests), output);

/// <summary><see cref="ConversationSpillDeviceChecks"/> on the hardware GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public class ConversationSpillGpuTests(GpuFixture fixture, ITestOutputHelper output)
    : ConversationSpillDeviceChecks(fixture, nameof(ConversationSpillGpuTests), output);

/// <summary>A long conversation on Qwen4-35B-A3B written to disk before another prompt and read back: the times and the
/// continuation. Writes about 25 KB a token and an anchor of 63 MiB every 4096 tokens, 660 MiB at 16K: set
/// DLLM_DISK_WRITE_TESTS=1.</summary>
[Collection("gpu")]
[Trait("Category", "Slow")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
[Trait("Category", "DiskWrite")]
[Trait("Category", "Huge")]
[Trait(HugeModel.Trait, HugeModel.Qwen4)]
public sealed class ConversationSpillQwen4Tests(ITestOutputHelper output)
{
    [SkippableTheory]
    [InlineData(16384, 1L << 30)]
    [InlineData(65536, 4L << 30)]
    public void ALongConversationReturnsFromDisk(int length, long allowance)
    {
        Slow.Require();
        GpuGate.Require();
        DiskWriteTests.Require();
        using var dir = new PrefixDiskDir(nameof(ConversationSpillQwen4Tests), allowance);
        var log = new ConcurrentQueue<string>();
        using Engine engine = BigEngines.Load(TestModels.Require(TestModels.Qwen4_35B_A3B), new EngineOptions
        {
            Context = length + 4096, Device = ComputeDevice.Gpu, Log = log.Enqueue, KvFirst = false, PrefixCacheBytes = 64L << 20,
            PrefixCacheDiskBytes = 2 * allowance, PrefixCacheDirectory = dir.Path,
            Debug = new DebugOptions { PrefixDiskWrite = DiskTriggers.Replaced, PrefixDiskCap = allowance },
        });
        Assert.True(engine.DiskStore!.WaitReady(TimeSpan.FromSeconds(60)));
        // The default rules refuse the write at 16K: no request returned to the conversation yet, its prefill is short, and
        // it takes more than half of the day's cap.
        engine.DiskStore!.Options = engine.DiskStore.Options with
        {
            SpillUnprovenSeconds = 0, SpillUnprovenCapShare = 1, SpillCostShare = 1,
        };
        int[] a = LongPrompts.Random(engine, 1, length);
        using Session s = engine.CreateSession();
        (float[] Logits, int[] Reply, PrefixSource Source, int Reused) Turn(string what, int[] prompt)
        {
            var sw = Stopwatch.StartNew();
            float[] logits = (float[])s.Sync(prompt, out int reused).Clone();
            PrefixSource source = s.LastPrefixSource;
            output.WriteLine($"{what}: {sw.Elapsed.TotalSeconds:F2} s to its logits, reused {reused} ({source})");
            return (logits, HeldScenarios.Generate(s, prompt, 16), source, reused);
        }
        Turn("long prompt", a);
        int[] next = [.. a[..^4], .. LongPrompts.Random(engine, 3, 100)];
        var expected = Turn("next turn, live", next);
        s.Clear();
        Turn("long prompt", a);
        Turn("another prompt", LongPrompts.Random(engine, 2, 600));
        output.WriteLine($"KV {s.Kv.VramBytes >> 20} MiB in VRAM before the restore");
        int lines = log.Count;
        using var me = Process.GetCurrentProcess();
        long before = me.PrivateMemorySize64, peak = before, loaded = 0;
        engine.DiskStore!.LoadedForTest = end =>
        {
            me.Refresh();
            peak = Math.Max(peak, me.PrivateMemorySize64);
            loaded = end;
            output.WriteLine($"  rows to {end}: KV {s.Kv.VramBytes >> 20} MiB in VRAM, private bytes {(me.PrivateMemorySize64 - before) >> 20} MiB more");
        };
        var actual = Turn("next turn, from disk", next);
        engine.DiskStore.LoadedForTest = null;
        output.WriteLine($"restored to {loaded}, peak of private bytes {(peak - before) >> 20} MiB above the start");
        foreach (string line in log.Skip(lines).Where(l => !l.StartsWith("prefix-cache:", StringComparison.Ordinal)))
        {
            output.WriteLine("  " + line);
        }
        foreach (string line in log.Where(l => l.StartsWith("prefix-cache:", StringComparison.Ordinal)))
        {
            output.WriteLine(line);
        }
        Assert.Equal((PrefixSource.Disk, a.Length - 4), (actual.Source, actual.Reused));
        Assert.Equal(expected.Logits, actual.Logits);
        Assert.Equal(expected.Reply, actual.Reply);
    }
}
