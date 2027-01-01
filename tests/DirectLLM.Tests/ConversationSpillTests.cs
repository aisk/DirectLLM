using System.Collections.Concurrent;
using System.Diagnostics;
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
    public static DiskPrefixStore Disk(PrefixDiskDir dir, Engine engine)
    {
        PrefixStore opened = engine.PrefixStore!;
        Assert.Equal((0L, PrefixStore.DiskAnchorBytes), (opened.BudgetBytes, opened.AnchorFloorBytes));
        engine.PrefixStore = new PrefixStore(0, new PrefixCacheOptions
        {
            MinParkTokens = 64, MinRestoreGain = 32, ContinuationSlack = 8, CommitReserve = 0, NoRamHoldMinTokens = 64,
        })
        {
            Chain = opened.Chain, Identity = opened.Identity, AnchorFloorBytes = opened.AnchorFloorBytes,
        };
        DiskPrefixStore disk = dir.Watch(engine.DiskStore!);
        Assert.True(disk.WaitReady(TimeSpan.FromSeconds(120)));
        disk.Options = new DiskTierOptions
        {
            MinDiskTokens = 128, MinDiskGainSeconds = 0, MinDiskRestoreSeconds = 0, FreeSpaceFloor = 0, FreeSpaceShare = 0,
            MaxWriteBytesPerDay = dir.Allowance, HardWriteCap = true, SpillCostShare = 1000,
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
        Assert.Equal(expected3, s.Sync(a3, out reused));
        Assert.Equal((PrefixSource.Disk, a2.Length - 4), (s.LastPrefixSource, reused));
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
        return Engine.Load(SyntheticModels.All[model](), with?.Invoke(o) ?? o);
    }

    [Theory]
    [InlineData("qwen3")]
    [InlineData("qwen35moe")]
    public void TwoConversationsAlternateBitForBit(string model) => SpillScenarios.TwoConversationsAlternate(output, _dir,
        SyntheticModels.All[model](), SpillScenarios.Options(_dir, ComputeDevice.Cpu));

    /// <summary>The write did not work out: the request runs all the same, and one line says why each step refused.</summary>
    [Theory]
    [InlineData("cap", "today")]
    [InlineData("cost", "prefill")]
    [InlineData("io", "a failure injected by a test")]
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
            "short" => disk.Options with { MinDiskTokens = 2048 },
            _ => disk.Options,
        };
        if (what == "io")
        {
            disk.FileWrittenForTest = _ => throw new IOException(reason);
        }
        using Session s = engine.CreateSession();
        int[] a = LongPrompts.Random(engine, 1, 260), b = LongPrompts.Random(engine, 2, 60);
        s.Sync(a, out _);
        float[] logits = (float[])s.Sync(b, out int reused).Clone();
        Assert.Equal(0, reused);
        string line = Assert.Single(_log, l => l.Contains("dropped"));
        Assert.StartsWith($"prefix-cache: dropped {a.Length} tokens: not parked (no RAM for it); not written to disk (", line);
        Assert.Contains(reason, line);
        Assert.Equal(what == "io" ? 1 : 0, disk.Nodes.Count);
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
        Assert.Equal((a.Length - 4, PrefixSource.Live), (reused, s.LastPrefixSource));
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
            Assert.Equal((a.Length - 4, PrefixSource.Live, 0), (reused, s.LastPrefixSource, s.HeldTokens));
            return;
        }
        Assert.Equal(expected, HeldScenarios.Generate(s, b, 24));
        Assert.Equal((a.Length, 0), (s.LastStats.HeldTokens, s.HeldTokens));
        Assert.DoesNotContain(_log, l => l.Contains("dropped"));
        s.Sync([.. a, 7], out reused);
        Assert.Equal((a.Length - 4, PrefixSource.Disk), (reused, s.LastPrefixSource));
    }

    /// <summary>Nobody returned to a held conversation for half an hour: it goes to disk and frees its caches, at the idle
    /// check or the next request, and stays held when the disk does not take it, a request arrives or a reply runs.</summary>
    [Theory]
    [InlineData("idle")]
    [InlineData("request")]
    [InlineData("refused")]
    [InlineData("arrival")]
    [InlineData("turn")]
    public void AHoldEndsAfterHalfAnHour(string what)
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
                s.ExpireHoldWhenIdle(ct);
            }
        }
        clock.Advance(TimeSpan.FromMinutes(29));
        Idle();
        Assert.Equal(a.Length, s.HeldTokens);
        clock.Advance(TimeSpan.FromMinutes(2));
        int reused;
        switch (what)
        {
            case "refused":
                DiskTierOptions options = disk.Options;
                disk.Options = options with { MinDiskTokens = 2048 };
                Idle();
                Idle(); // not tried again at once
                Assert.Single(_log, l => l.Contains("still holding 260 tokens") && l.Contains("under 2048"));
                Assert.Equal(a.Length, s.HeldTokens);
                disk.Options = options;
                clock.Advance(TimeSpan.FromMinutes(31));
                Idle();
                break;
            case "arrival":
                using (var cts = new CancellationTokenSource())
                {
                    disk.FileWrittenForTest = _ => cts.Cancel();
                    Idle(cts.Token);
                    disk.FileWrittenForTest = null;
                }
                Assert.True(s.HeldTokens >= a.Length - 4);
                Idle();
                break;
            case "turn":
                using (IEnumerator<TokenPiece> reply = s.Generate([.. b, 9], SamplingOptions.Greedy, new GenerationOptions { MaxTokens = 4 }).GetEnumerator())
                {
                    clock.Advance(TimeSpan.FromMinutes(-31)); // the request itself does not end it
                    reply.MoveNext();
                    clock.Advance(TimeSpan.FromMinutes(31));
                    Idle();
                    Assert.Equal(a.Length, s.HeldTokens);
                }
                Idle();
                break;
            case "request":
                s.Sync([.. b, 9], out reused);
                Assert.Equal((b.Length - 4, PrefixSource.Live), (reused, s.LastPrefixSource));
                break;
            default:
                Idle();
                break;
        }
        Assert.Equal(0, s.HeldTokens);
        Assert.True(s.Kv.Length >= b.Length); // the other conversation is the current one
        Assert.DoesNotContain(_log, l => l.Contains("dropped"));
        s.Sync([.. a, 7], out reused);
        Assert.Equal((a.Length - 4, PrefixSource.Disk), (reused, s.LastPrefixSource));
    }

    /// <summary>Without RAM for parked conversations the disk keeps a system prompt (T1) and the live conversation at unload
    /// (T5), each from a host copy or, when that would take too much RAM, from the cache itself.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void HeadsAndUnloadsNeedNoRamBudget(bool fromTheCache)
    {
        Engine Open()
        {
            Engine e = Load(with: o => o with { Debug = o.Debug with { PrefixDiskWrite = DiskTriggers.StableHead | DiskTriggers.Unload } });
            DiskPrefixStore disk = SpillScenarios.Disk(_dir, e);
            disk.Options = disk.Options with { MaxQueuedBytes = fromTheCache ? 0 : 1L << 30 };
            return e;
        }
        int[] prompt, other;
        using (Engine engine = Open())
        {
            int[] system = LongPrompts.SystemBlock(engine, 1, PrefixAnchor.MinPosition + 50);
            prompt = [.. system, .. LongPrompts.Random(engine, 2, 200)];
            other = [.. system, .. LongPrompts.Random(engine, 3, 200)];
            using Session s = engine.CreateSession();
            HeldScenarios.Generate(s, prompt, 1);
            Assert.InRange(engine.PrefixStore!.Bytes, 1, PrefixStore.DiskAnchorBytes); // the anchor at the system prompt's end
            Assert.True(engine.DiskStore!.Drain(TimeSpan.FromSeconds(60), now: true));
            Assert.Contains(engine.DiskStore.Nodes, n => n.Kind == DiskNodeKind.Anchor && n.First == PrefixAnchor.MinPosition);
            Assert.Equal(new PrefixCacheStatus(0, engine.PrefixStore.Bytes, 0) { Disk = true }, engine.PrefixCacheStatus);
            engine.QueueUnloadWrites();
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
        TestModels.Require(TestModels.Qwen4Tiny), SpillScenarios.Options(_dir, ComputeDevice.Cpu));
}

/// <summary><see cref="SpillScenarios"/> on the GPU.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
public sealed class ConversationSpillGpuTests(ITestOutputHelper output) : IDisposable
{
    private readonly PrefixDiskDir _dir = new(nameof(ConversationSpillGpuTests), 4L << 20);

    public void Dispose() => _dir.Dispose();

    [SkippableTheory]
    [InlineData("qwen3")]
    [InlineData("qwen35moe")]
    public void TwoConversationsAlternateBitForBit(string model)
    {
        GpuGate.Require();
        SpillScenarios.TwoConversationsAlternate(output, _dir, SyntheticModels.All[model](), SpillScenarios.Options(_dir, ComputeDevice.Gpu));
    }
}

/// <summary>A long conversation on Qwen4-35B-A3B written to disk before another prompt and read back: the times and the
/// continuation. Writes about 25 KB a token: set DLLM_DISK_WRITE_TESTS=1.</summary>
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
        Assert.True(dir.Watch(engine.DiskStore!).WaitReady(TimeSpan.FromSeconds(60)));
        int[] a = LongPrompts.Random(engine, 1, length);
        using Session s = engine.CreateSession();
        int[] Turn(string what, int[] prompt)
        {
            var sw = Stopwatch.StartNew();
            int[] reply = HeldScenarios.Generate(s, prompt, 16);
            GenerationStats t = s.LastStats;
            output.WriteLine($"{what}: {sw.Elapsed.TotalSeconds:F2} s (swap {t.SwapSeconds:F2}, prefill {t.PrefillSeconds:F2}), reused {t.ReusedTokens} ({t.PrefixSource})");
            return reply;
        }
        Turn("long prompt", a);
        int[] next = [.. a[..^4], .. LongPrompts.Random(engine, 3, 100)];
        int[] expected = Turn("next turn, live", next);
        s.Clear();
        Turn("long prompt", a);
        Turn("another prompt", LongPrompts.Random(engine, 2, 600));
        int[] actual = Turn("next turn, from disk", next);
        foreach (string line in log.Where(l => l.StartsWith("prefix-cache:", StringComparison.Ordinal)))
        {
            output.WriteLine(line);
        }
        Assert.Equal((PrefixSource.Disk, a.Length - 4), (s.LastStats.PrefixSource, s.LastStats.ReusedTokens));
        Assert.Equal(expected, actual);
    }
}
