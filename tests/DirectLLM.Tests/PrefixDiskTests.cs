using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Tests;

/// <summary>The disk tier without a model (docs/design-prefix-cache.md, "Disk files"): file formats, the plan, reads
/// and their failures, the index and journals, eviction and the cost model, on synthetic states in a temporary folder.</summary>
public sealed class PrefixDiskTests : IDisposable
{
    private readonly PrefixDiskDir _dir = new(nameof(PrefixDiskTests), allowance: 2L << 20);
    private string _root => _dir.Path;
    private readonly List<string> _log = new();

    public void Dispose() => _dir.Dispose();

    private static readonly SnapshotIdentity Id = new("model", "content", "", "", "Q8_0", "rope", SnapshotIdentity.CurrentLayout,
        SnapshotIdentity.CurrentNumerics);

    // One KV layer (3 + 4 bytes a row), one QSA layer (pools of 4), one recurrent layer (6 floats): a block is one page.
    private static readonly KvRowLayout[] Layouts =
    [
        new(KvLayerKind.Kv, 3, 4, 0, 0, 0),
        new(KvLayerKind.Qsa, 2, 2, 2, 4, 0),
        new(KvLayerKind.Recurrent, 0, 0, 0, 0, 6),
    ];

    private static readonly KvRowLayout[] KvOnly = [Layouts[0], Layouts[1]];

    private DiskPrefixStore Open(long budget = 64L << 20, SnapshotIdentity? id = null)
    {
        DiskPrefixStore s = DiskPrefixStore.Open(_root, budget, id ?? Id, Options, _log.Add, _log.Add, background: false)!;
        s.ReadBytesPerSecond = 2e9;
        return s;
    }

    private static readonly DiskTierOptions Options = new()
    {
        MinDiskTokens = 256,
        MinDiskGainSeconds = 0,
        MinDiskRestoreSeconds = 0,
        FreeSpaceFloor = 0,
        FreeSpaceShare = 0,
        MaxWriteBytesPerDay = 16L << 20,
        HardWriteCap = true,
    };

    /// <summary>A fixed time for the tests of a day's count, which the real clock would split at midnight UTC.</summary>
    private static readonly DateTimeOffset Noon = new(2026, 12, 1, 12, 0, 0, TimeSpan.Zero);

    private static readonly PrefixChain Chain0 = new(new byte[16]);

    private static int[] Tokens(int seed, int count) => Enumerable.Range(0, count).Select(i => seed * 100_000 + i).ToArray();

    /// <summary>A host state of <paramref name="tokens"/> whose every row byte is a function of its layer and position.</summary>
    private static KvCacheState State(int[] tokens, KvRowLayout[] layouts)
    {
        int n = tokens.Length;
        var layers = layouts.Select((l, li) => l.Kind switch
        {
            KvLayerKind.Kv or KvLayerKind.Qsa => new KvLayerState
            {
                Length = n,
                K = Fill(n * l.KRowBytes, li, tokens, l.KRowBytes),
                V = Fill(n * l.VRowBytes, li + 10, tokens, l.VRowBytes),
                IndexRaw = l.Kind == KvLayerKind.Qsa ? Enumerable.Range(0, n * l.IndexRowElements).Select(i => (ushort)(tokens[i / l.IndexRowElements] * 7 + i)).ToArray() : null,
                IndexPooled = l.Kind == KvLayerKind.Qsa ? Enumerable.Range(0, n / l.PoolRatio * l.IndexRowElements).Select(i => (ushort)(i * 3 + 1)).ToArray() : null,
            },
            _ => new KvLayerState { Length = n, State = new float[l.StateFloats] },
        }).ToArray();
        return new KvCacheState { Length = n, Capacity = n, FirstLayer = 0, Log = tokens, Layers = layers };
    }

    private static byte[] Fill(int bytes, int layer, int[] tokens, int rowBytes)
    {
        var b = new byte[bytes];
        for (int i = 0; i < bytes; i++)
        {
            b[i] = (byte)(tokens[i / rowBytes] * 31 + layer * 17 + i % rowBytes);
        }
        return b;
    }

    private static float[]?[] States(int position, KvRowLayout[] layouts) =>
        layouts.Select(l => l.Kind == KvLayerKind.Recurrent ? Enumerable.Range(0, (int)l.StateFloats).Select(i => position + i * 0.5f).ToArray() : null).ToArray();

    private static DiskWriteJob Job(DiskPrefixStore s, int[] tokens, int length, KvRowLayout[] layouts, params int[] anchors) =>
        Job(s, tokens, length, layouts, DiskTriggers.StableHead, anchors);

    private static DiskWriteJob Job(DiskPrefixStore s, int[] tokens, int length, KvRowLayout[] layouts, DiskTriggers trigger,
        params int[] anchors)
    {
        UInt128[] b = s.Chain.Boundaries(tokens, null);
        return new DiskWriteJob
        {
            Rows = DiskWriteJob.RowsOf(State(tokens, layouts)),
            Layouts = layouts,
            Length = length,
            Root = s.Chain.Root,
            Boundaries = b,
            EndHash = s.Chain.At(b, tokens, null, length),
            Anchors = anchors.Select(p => (p, s.Chain.At(b, tokens, null, p), States(p, layouts))).ToList(),
            Trigger = trigger,
            PrefillTokensPerSecond = 100,
        };
    }

    private static Func<int, UInt128> HashOf(DiskPrefixStore s, int[] prompt)
    {
        UInt128[] b = s.Chain.Boundaries(prompt, null);
        return p => s.Chain.At(b, prompt, null, p);
    }

    private DiskReadResult ReadBest(DiskPrefixStore s, int[] prompt, KvRowLayout[] layouts, double deadline = 100,
        CancellationToken ct = default)
    {
        bool recurrent = layouts.Any(l => l.Kind == KvLayerKind.Recurrent);
        DiskPlan plan = s.Plan(HashOf(s, prompt), prompt.Length - 1, recurrent);
        Assert.False(plan.Empty);
        DiskCandidate c = plan.Candidates[^1];
        _rows = new DiskFormat.Assembly(layouts, 0, c.Position);
        _loaded.Clear();
        return s.Read(c, plan.Candidates.Where(x => x.Position < c.Position).ToList(), layouts, null, deadline, Keep(layouts), ct);
    }

    /// <summary>The ranges of rows the last <see cref="ReadBest"/> loaded, and the rows, as a cache would hold them.</summary>
    private readonly List<(int Start, int End)> _loaded = [];
    private DiskFormat.Assembly? _rows;

    private static void Ignore(KvLayerState[] main, KvLayerState[]? draft)
    {
    }

    /// <summary>Copies each range before the next one overwrites it.</summary>
    private DiskRowSink Keep(KvRowLayout[] layouts) => (main, _) =>
    {
        _loaded.Add((main[0].Start, main[0].Length));
        for (int i = 0; i < layouts.Length; i++)
        {
            KvRowLayout l = layouts[i];
            if (l.Kind == KvLayerKind.Recurrent)
            {
                continue;
            }
            int start = main[i].Start, n = main[i].Length - start;
            Assert.Equal((n * l.KRowBytes, n * l.VRowBytes), (main[i].K!.Length, main[i].V!.Length));
            main[i].K!.CopyTo(_rows!.K[i]!, start * l.KRowBytes);
            main[i].V!.CopyTo(_rows.V[i]!, start * l.VRowBytes);
            if (l.Kind == KvLayerKind.Qsa)
            {
                main[i].IndexRaw!.CopyTo(_rows.Raw[i]!, start * l.IndexRowElements);
                main[i].IndexPooled!.CopyTo(_rows.Pooled[i]!, start / l.PoolRatio * l.IndexRowElements);
            }
        }
    };

    private void AssertRows(KvCacheState expected, DiskReadResult r, KvRowLayout[] layouts)
    {
        KvLayerState[] got = _rows!.States(r.Position);
        for (int i = 0; i < layouts.Length; i++)
        {
            KvRowLayout l = layouts[i];
            if (l.Kind is KvLayerKind.Kv or KvLayerKind.Qsa)
            {
                Assert.Equal(expected.Layers[i].K.AsSpan(0, r.Position * l.KRowBytes).ToArray(), got[i].K);
                Assert.Equal(expected.Layers[i].V.AsSpan(0, r.Position * l.VRowBytes).ToArray(), got[i].V);
            }
            if (l.Kind == KvLayerKind.Qsa)
            {
                Assert.Equal(expected.Layers[i].IndexRaw.AsSpan(0, r.Position * l.IndexRowElements).ToArray(), got[i].IndexRaw);
                int complete = r.Position / l.PoolRatio * l.IndexRowElements;
                Assert.Equal(expected.Layers[i].IndexPooled.AsSpan(0, complete).ToArray(), got[i].IndexPooled.AsSpan(0, complete).ToArray());
            }
        }
    }

    [Fact]
    public void AKvOnlyPrefixRoundTripsAndAShorterPromptReadsItsBlocks()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(1, 1000);
        DiskWriteJob job = Job(s, tokens, 1000, KvOnly);
        Assert.True(s.Write(job) > 0);
        Assert.Equal(0, s.Write(job)); // the same prefix again: nothing new
        int[] prompt = [.. tokens, 5, 6];
        DiskReadResult r = ReadBest(s, prompt, KvOnly);
        Assert.Equal(1000, r.Position); // the tail block too
        AssertRows(State(tokens, KvOnly), r, KvOnly);
        // A prompt that diverges at 700 reads blocks up to 512.
        int[] other = [.. tokens[..700], .. Tokens(9, 100)];
        DiskPlan plan = s.Plan(HashOf(s, other), other.Length - 1, recurrent: false);
        Assert.Equal([256, 512], plan.Candidates.Select(c => c.Position));
    }

    /// <summary>The status counts the bytes written today: 0 once the UTC day changed, before anything is written.</summary>
    [Fact]
    public void TheStatusForgetsYesterdaysWrites()
    {
        using DiskPrefixStore s = Open();
        var clock = new ManualClock(new DateTimeOffset(2026, 12, 1, 23, 0, 0, TimeSpan.Zero));
        s.Time = clock;
        long first = s.Write(Job(s, Tokens(1, 1000), 1000, KvOnly));
        Assert.True(first > 0);
        Assert.Equal(first, s.Status.WrittenToday);
        clock.Advance(TimeSpan.FromHours(2));
        Assert.Equal(0, s.Status.WrittenToday);
        long second = s.Write(Job(s, Tokens(2, 600), 600, KvOnly));
        Assert.True(second > 0);
        Assert.Equal(second, s.Status.WrittenToday);
    }

    /// <summary>An unknown read rate, also one set to a NaN of other bits, takes the volume's calibrated rate (from a
    /// calibration folder of the test, so nothing is measured).</summary>
    [Fact]
    public void AnUnknownReadRateIsMeasured()
    {
        using var calibration = new TempDir();
        using DiskPrefixStore s = Open();
        string volume = CostModel.VolumeOf(s.Root);
        CostCalibration.SaveSsd(new SsdCalibration(volume, "test", 3e9, 1e9, true, DateTime.UtcNow), calibration.Path);
        Assert.NotNull(CostCalibration.TryLoadSsd(volume, calibration.Path));
        s.Options = Options with { CalibrationDirectory = calibration.Path };
        s.ReadBytesPerSecond = BitConverter.Int64BitsToDouble(0x7FF8_0000_0000_0001);
        Assert.Null(s.ReadBytesPerSecond);
        s.MeasureIfUnknown();
        Assert.True(TestWait.Until(() => s.ReadBytesPerSecond is not null, TimeSpan.FromSeconds(120)));
        Assert.Equal(3e9, s.ReadBytesPerSecond);
    }

    [Fact]
    public void AHybridRestoresAtAnAnchorAndAGrownConversationWritesOnlyItsNewBlocks()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(2, 3000);
        Assert.True(s.Write(Job(s, tokens, 1100, Layouts, 1024, 1100)) > 0);
        int extents = s.Nodes.Count(n => n.Kind == DiskNodeKind.Extent);
        // The conversation grew: blocks from 1024 (the last whole one on disk) on, and the new anchor.
        Assert.True(s.Write(Job(s, tokens, 2600, Layouts, 1100, 2600)) > 0);
        List<DiskNode> nodes = s.Nodes;
        Assert.Equal(extents + 1, nodes.Count(n => n.Kind == DiskNodeKind.Extent));
        Assert.Equal(1024, nodes.Where(n => n.Kind == DiskNodeKind.Extent).Max(n => n.First));
        Assert.Equal([1024, 1100, 2600], nodes.Where(n => n.Kind == DiskNodeKind.Anchor).Select(n => n.First).Order());
        DiskReadResult r = ReadBest(s, [.. tokens[..2600], 1, 2], Layouts);
        Assert.Equal(2600, r.Position);
        Assert.Equal(States(2600, Layouts)[2], r.States![2]);
        AssertRows(State(tokens, Layouts), r, Layouts);
    }

    [Fact]
    public void WhenTheLongerPrefixIsInvalidTheShorterOneIsRestored()
    {
        // "abc" and "abcde": the longer one's own extent is corrupted; the shared head and abc's anchor still restore.
        using DiskPrefixStore s = Open();
        int[] abcde = Tokens(3, 3000);
        s.Write(Job(s, abcde, 1100, Layouts, 1100));
        s.Write(Job(s, abcde, 2600, Layouts, 2600));
        DiskNode longer = s.Nodes.Where(n => n.Kind == DiskNodeKind.Extent).MaxBy(n => n.End)!;
        Flip(Path.Combine(s.Folder, longer.RelativePath), longer.Bytes - longer.BlockBytes + 10); // its last block
        DiskReadResult r = ReadBest(s, [.. abcde[..2600], 1, 2], Layouts);
        Assert.Equal(1100, r.Position);
        Assert.Equal([(0, 1024), (1024, 2560)], _loaded); // the blocks before the bad one too
        Assert.Equal(2560, r.Rows);
        AssertRows(State(abcde, Layouts), r, Layouts);
        Assert.Equal(States(1100, Layouts)[2], r.States![2]);
        Assert.Contains("checksum", r.Problem);
        Assert.False(File.Exists(Path.Combine(s.Folder, longer.RelativePath)));
        // The anchor of abcde is unreachable now; the next plan stops at abc.
        Assert.Equal(1100, s.Plan(HashOf(s, [.. abcde[..2600], 1]), 2600, recurrent: true).Candidates[^1].Position);
    }

    [Fact]
    public void WhenTheLongerPrefixFailsAtItsFirstBlockTheShorterOnesOwnTailIsRead()
    {
        // abcde's extent starts in the block abc ends in (1024); it fails at that first block, before abc's end, so
        // the restore reads abc's own tail block from abc's extent (another branch) and resumes at abc's anchor.
        using DiskPrefixStore s = Open();
        int[] abcde = Tokens(3, 3000);
        s.Write(Job(s, abcde, 1100, Layouts, 1100));
        s.Write(Job(s, abcde, 2600, Layouts, 2600));
        DiskNode longer = s.Nodes.Where(n => n.Kind == DiskNodeKind.Extent).MaxBy(n => n.End)!;
        Assert.Equal(1024, longer.First);
        Flip(Path.Combine(s.Folder, longer.RelativePath), longer.Bytes - longer.Blocks.Length * longer.BlockBytes + 10); // block 0
        DiskReadResult r = ReadBest(s, [.. abcde[..2600], 1, 2], Layouts);
        Assert.Equal(1100, r.Position);
        Assert.Equal(States(1100, Layouts)[2], r.States![2]);
        Assert.Contains("checksum", r.Problem);
        AssertRows(State(abcde, Layouts), r, Layouts);
    }

    [Fact]
    public void AFlippedByteShortensAKvOnlyRestoreToTheBlocksBeforeIt()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(4, 1024);
        s.Write(Job(s, tokens, 1024, KvOnly));
        DiskNode e = Assert.Single(s.Nodes);
        // Into block 2 (positions 512..768).
        Flip(Path.Combine(s.Folder, e.RelativePath), e.Bytes - e.BlockBytes * 2 + 10);
        DiskReadResult r = ReadBest(s, [.. tokens, 1], KvOnly);
        Assert.Equal(512, r.Position);
        AssertRows(State(tokens, KvOnly), r, KvOnly);
        Assert.Empty(s.Nodes);
    }

    // ------------------------------------------------------------------ writes a request waits for

    private static DiskWriteLimits Patient => new() { Seconds = 60 };

    /// <summary>Cancelled or out of time between two files: the prefix so far can be restored, at its last anchor on a hybrid
    /// model, and the next write goes on from there.</summary>
    [Theory]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public void AWriteThatStopsLeavesARestorablePrefix(bool cancel, bool hybrid)
    {
        using DiskPrefixStore s = Open();
        var clock = new ManualClock(Noon);
        s.Time = clock;
        using var cts = new CancellationTokenSource();
        KvRowLayout[] layouts = hybrid ? Layouts : KvOnly;
        int[] tokens = Tokens(5, 4700);
        DiskWriteJob job = Job(s, tokens, 4700, layouts, DiskTriggers.Replaced, hybrid ? [1024, 4000, 4700] : []);
        int files = 0;
        s.FileWrittenForTest = _ =>
        {
            if (++files == (hybrid ? 3 : 1)) // the first extent, and the anchors within it
            {
                if (cancel)
                {
                    cts.Cancel();
                }
                else
                {
                    clock.Advance(TimeSpan.FromSeconds(2));
                }
            }
        };
        DiskWriteResult r = s.WriteNow(job, Patient with { CostShare = 0.01, Cancellation = cts.Token });
        int position = hybrid ? 4000 : 4096;
        Assert.Equal((position, cancel ? "cancelled" : "the disk took longer than 1 s"), (r.Position, r.Refusal));
        Assert.Contains(_log, l => l.Contains($"wrote {position} of 4700 tokens") && l.Contains("replaced, stopped"));
        Assert.Equal(position, ReadBest(s, [.. tokens, 1], layouts).Position);
        Assert.Equal(s.Nodes.Sum(n => n.Bytes), s.Ledger.WrittenOn(DateOnly.FromDateTime(Noon.UtcDateTime)));
        s.FileWrittenForTest = null;
        Assert.Equal((4700, null), (s.WriteNow(job, Patient) is var rest ? (rest.Position, rest.Refusal) : default));
        Assert.Equal(4700, ReadBest(s, [.. tokens, 1], layouts).Position);
    }

    /// <summary>An unload without time for the whole of a hybrid conversation goes to its last anchor that is worth it, and says
    /// what is left out.</summary>
    [Theory]
    [InlineData(5, 768)] // 77 s of prefill up to the anchor
    [InlineData(1000, 0)] // under 1 s
    public void AnUnloadAimsAtTheLastAnchorItCanReach(double prefillRate, int position)
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(5, 2000);
        DiskWriteJob all = Job(s, tokens, 2000, Layouts, DiskTriggers.Unload, 768, 2000);
        var job = new DiskWriteJob
        {
            Rows = all.Rows, Layouts = all.Layouts, Length = all.Length, Root = all.Root, Boundaries = all.Boundaries, EndHash = all.EndHash,
            Anchors = all.Anchors, Trigger = all.Trigger, PrefillTokensPerSecond = prefillRate,
        };
        long block = DiskFormat.Pad(DiskFormat.BlockBytes(Layouts, null));
        s.ReadBytesPerSecond = block; // 8 blocks and two anchors take over 8 s, 3 blocks and an anchor under 7
        s.Options = s.Options with { MinDiskGainSeconds = double.NegativeInfinity, MinDiskRestoreSeconds = double.NegativeInfinity, RestoreCostShare = double.PositiveInfinity };
        DiskWriteResult r = s.WriteNow(job, new DiskWriteLimits { Seconds = 7, AtUnload = true });
        Assert.Equal(position, r.Position);
        Assert.Contains("and there are 7 s for it", r.Refusal);
        Assert.Equal(position == 0, s.Nodes.Count == 0);
        Assert.Equal(position, s.Restorable(job));
    }

    /// <summary>Forty anchors, of which none or the second can be reached in time: one pass over them, and a cut ends the
    /// write.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ManyAnchorsAreWeighedOnce(bool cut)
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(5, 1400), anchors = Enumerable.Range(1, 40).Select(i => 32 * i).ToArray();
        DiskWriteJob job = Job(s, tokens, 1400, Layouts, DiskTriggers.Unload, anchors);
        long block = DiskFormat.Pad(DiskFormat.BlockBytes(Layouts, null));
        long state = DiskFormat.Pad(DiskFormat.StateBytes(Layouts)) + DiskFormat.Page;
        s.Options = s.Options with
        {
            MinDiskTokens = 1, SpillUnprovenSeconds = 0, MinDiskGainSeconds = double.NegativeInfinity,
            MinDiskRestoreSeconds = double.NegativeInfinity, RestoreCostShare = double.PositiveInfinity,
        };
        s.ReadBytesPerSecond = (block + DiskFormat.Page + 2 * state) / (cut ? 7.0 : 70.0);
        using var cts = new CancellationTokenSource();
        s.FileWrittenForTest = n =>
        {
            if (n.Kind == DiskNodeKind.Anchor)
            {
                cts.Cancel();
            }
        };
        var sw = System.Diagnostics.Stopwatch.StartNew();
        DiskWriteResult r = s.WriteNow(job, new DiskWriteLimits { Seconds = 7.01, AtUnload = true, Cancellation = cts.Token });
        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(30));
        Assert.Equal(cut ? (32, "cut short") : (0, r.Refusal), (r.Position, r.Refusal));
        Assert.Equal(cut ? 2 : 0, s.Nodes.Count);
    }

    /// <summary>When the time of a close is over, the writer gives up the file at hand at its next block.</summary>
    [Fact]
    public void ACloseDoesNotWaitForTheFileAtHand()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(5, 4096);
        DiskWriteJob all = Job(s, tokens, 4096, KvOnly, DiskTriggers.Evicted);
        using var reading = new ManualResetEventSlim();
        Assert.True(s.Enqueue(new DiskWriteJob
        {
            Rows = (first, end) =>
            {
                reading.Set();
                Thread.Sleep(300); // past the end of the close
                return all.Rows(first, end);
            },
            Layouts = all.Layouts, Length = all.Length, Root = all.Root, Boundaries = all.Boundaries, EndHash = all.EndHash, Trigger = all.Trigger,
            PrefillTokensPerSecond = all.PrefillTokensPerSecond,
        }));
        Assert.True(reading.Wait(TimeSpan.FromSeconds(30)));
        s.Close(TimeSpan.Zero);
        Assert.Empty(s.Nodes);
        Assert.Contains(_log, l => l.Contains("a conversation of 4096 tokens was not saved whole (the disk cache closes): the next load can restore 0 tokens"));
    }

    /// <summary>A parked conversation still in the writer's queue when the cache closes is named too.</summary>
    [Fact]
    public void AQueuedConversationLostAtTheCloseIsNamed()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(5, 600);
        DiskWriteJob job = Job(s, tokens, 600, KvOnly, DiskTriggers.Evicted);
        Assert.Single(EnqueueLater(job));
        s.Close(TimeSpan.FromSeconds(60), new CancellationToken(canceled: true));
        Assert.Contains(_log, l => l.Contains("a conversation of 600 tokens was not saved whole (no time was left for it): the next load can restore 0 tokens"));

        List<DiskWriteJob> EnqueueLater(DiskWriteJob j)
        {
            var later = new DiskWriteJob
            {
                Rows = j.Rows, Layouts = j.Layouts, Length = j.Length, Root = j.Root, Boundaries = j.Boundaries, EndHash = j.EndHash,
                Trigger = j.Trigger, PrefillTokensPerSecond = j.PrefillTokensPerSecond, NotBefore = DateTimeOffset.MaxValue,
            };
            Assert.True(s.Enqueue(later));
            List<DiskWriteJob> taken = s.TakeConversations();
            Assert.True(s.Enqueue(later));
            return taken;
        }
    }

    /// <summary>A file that the deadline overtakes is given up, not waited for.</summary>
    [Fact]
    public void ASlowFileIsGivenUpAtTheDeadline()
    {
        using DiskPrefixStore s = Open();
        var clock = new ManualClock(Noon);
        s.Time = clock;
        int[] tokens = Tokens(5, 2048);
        DiskWriteJob job = Job(s, tokens, 2048, KvOnly, DiskTriggers.Replaced);
        DiskRowSource rows = job.Rows;
        job = new DiskWriteJob
        {
            Rows = (first, end) =>
            {
                clock.Advance(TimeSpan.FromSeconds(5));
                return rows(first, end);
            },
            Layouts = job.Layouts, Length = job.Length, Root = job.Root, Boundaries = job.Boundaries, EndHash = job.EndHash,
            Trigger = job.Trigger, PrefillTokensPerSecond = 100,
        };
        DiskWriteResult r = s.WriteNow(job, Patient with { CostShare = 0.01 });
        Assert.Equal((0, 0L, "the disk took longer than 1 s"), (r.Position, r.Bytes, r.Refusal));
        Assert.Empty(s.Nodes);
        Assert.Empty(Directory.EnumerateFiles(_root, "*.tmp", SearchOption.AllDirectories));
    }

    /// <summary>A disk that is slower than estimated has the whole share of the prefill saved (2.56 s of 10.24 s), not only
    /// twice the estimate of 1 s.</summary>
    [Theory]
    [InlineData(2.4, null)]
    [InlineData(2.7, "the disk took longer than 3 s")]
    public void ASlowWriteMayUseTheWholeCostShare(double seconds, string? refusal)
    {
        using DiskPrefixStore s = Open();
        var clock = new ManualClock(Noon);
        s.Time = clock;
        s.ReadBytesPerSecond = 4 * DiskFormat.Pad(DiskFormat.BlockBytes(KvOnly, null));
        s.Options = s.Options with { WriteRateSampleBytes = 1 };
        DiskWriteJob all = Job(s, Tokens(5, 1024), 1024, KvOnly, DiskTriggers.Replaced);
        var job = new DiskWriteJob
        {
            Rows = (first, end) =>
            {
                clock.Advance(TimeSpan.FromSeconds(seconds));
                return all.Rows(first, end);
            },
            Layouts = all.Layouts, Length = all.Length, Root = all.Root, Boundaries = all.Boundaries, EndHash = all.EndHash,
            Trigger = all.Trigger, PrefillTokensPerSecond = all.PrefillTokensPerSecond,
        };
        DiskWriteResult r = s.WriteNow(job, Patient with { CostShare = 0.25 });
        Assert.Equal((refusal is null ? 1024 : 0, refusal), (r.Position, r.Refusal));
        Assert.Equal(refusal is null, s.WriteBytesPerSecond is not null); // a file given up is no sample
    }

    /// <summary>Writes are estimated with the rate of the folder's own earlier ones, also after a restart, and before the first
    /// with the read rate. However slow the samples, never at less than half of that, so writes still run and are
    /// measured.</summary>
    [Fact]
    public void TheEstimateFollowsTheMeasuredWrites()
    {
        const long Sample = 16 << 20;
        using (DiskPrefixStore s = Open())
        {
            Assert.Equal(2e9, s.WriteRateEstimate);
            s.RecordWriteRate(Sample - 1, 1); // too small to count
            Assert.Null(s.WriteBytesPerSecond);
            s.RecordWriteRate(Sample, Sample / 1.5e9);
            Assert.Equal(1.5e9, s.WriteRateEstimate, 1e3);
            s.RecordWriteRate(Sample, Sample / 1e9);
            Assert.Equal(1.35e9, s.WriteRateEstimate, 1e3);
        }
        using DiskPrefixStore again = Open();
        Assert.Equal(1.35e9, again.WriteRateEstimate, 1e3);
        for (int i = 0; i < 20; i++)
        {
            again.RecordWriteRate(Sample, 1000);
        }
        Assert.InRange(again.WriteBytesPerSecond!.Value, DiskPrefixStore.LeastWriteRate, 30e6);
        Assert.Equal(1e9, again.WriteRateEstimate);
        again.ReadBytesPerSecond = null;
        Assert.Equal(0.1e9, again.WriteRateEstimate);

        // The refusal by the cost goes by it.
        DiskWriteJob job = Job(again, Tokens(5, 1024), 1024, KvOnly, DiskTriggers.Replaced);
        double seconds = 4 * DiskFormat.Pad(DiskFormat.BlockBytes(KvOnly, null)) / again.WriteRateEstimate;
        Assert.Contains("prefill", again.WriteNow(job, Patient with { CostShare = 0.75 * seconds / 10.24 }).Refusal);
        Assert.Equal(0, again.BytesWritten);
    }

    /// <summary>What <c>write-rate.txt</c> may hold, and what it then says.</summary>
    [Theory]
    [InlineData("337000000", 337e6)]
    [InlineData("1", DiskPrefixStore.LeastWriteRate)]
    [InlineData("99999999999999999999", DiskPrefixStore.MostWriteRate)]
    [InlineData("Infinity", null)]
    [InlineData("NaN", null)]
    [InlineData("-5", null)]
    [InlineData("", null)]
    [InlineData("0000000000000000000000000000337000000", null)]
    public void ADamagedWriteRateIsNotUsed(string text, double? rate)
    {
        Directory.CreateDirectory(_root);
        string path = Path.Combine(_root, DiskPrefixStore.WriteRateFile);
        File.WriteAllText(path, text);
        using DiskPrefixStore s = Open();
        Assert.Equal(rate, s.WriteBytesPerSecond);
        s.RecordWriteRate(long.MaxValue, 1e-300);
        Assert.InRange(s.WriteBytesPerSecond!.Value, DiskPrefixStore.LeastWriteRate, DiskPrefixStore.MostWriteRate);
        Assert.InRange(double.Parse(File.ReadAllText(path), System.Globalization.CultureInfo.InvariantCulture),
            DiskPrefixStore.LeastWriteRate, DiskPrefixStore.MostWriteRate);
    }

    /// <summary>The client leaves while a file is written: a request gives it up before the next block, other writes finish
    /// it.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ACancelledRequestGivesUpItsFile(bool inFile)
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(5, 2048);
        DiskWriteJob job = Job(s, tokens, 2048, KvOnly, DiskTriggers.Replaced);
        DiskRowSource rows = job.Rows;
        using var cts = new CancellationTokenSource();
        job = new DiskWriteJob
        {
            Rows = (first, end) =>
            {
                cts.Cancel();
                return rows(first, end);
            },
            Layouts = job.Layouts, Length = job.Length, Root = job.Root, Boundaries = job.Boundaries, EndHash = job.EndHash,
            Trigger = job.Trigger, PrefillTokensPerSecond = 100,
        };
        DiskWriteResult r = s.WriteNow(job, Patient with { Waits = new(), Cancellation = cts.Token, CancelInFile = inFile });
        Assert.Equal(inFile ? (0, "cancelled") : (2048, null), (r.Position, r.Refusal));
        Assert.Equal(inFile ? 0 : 1, s.Nodes.Count);
        Assert.Empty(Directory.EnumerateFiles(_root, "*.tmp", SearchOption.AllDirectories));
    }

    /// <summary>Two writes of one request: together at most the share of the prefill both save, and one longest wait.</summary>
    [Theory]
    [InlineData("cost", "against a 10.0 s prefill, after the request's other writes")]
    [InlineData("wait", "the request waited 8 s for other writes")]
    [InlineData("apart", null)]
    public void TheWritesOfARequestShareTheirLimits(string what, string? refusal)
    {
        using DiskPrefixStore s = Open();
        var clock = new ManualClock(Noon);
        s.Time = clock;
        s.ReadBytesPerSecond = 5_000;
        s.FileWrittenForTest = _ => clock.Advance(TimeSpan.FromSeconds(8));
        var limits = new DiskWriteLimits { CostShare = 0.5, Seconds = what == "wait" ? 7 : 60 }; // 4.1 s each, of 10
        Assert.Null(s.WriteNow(Job(s, Tokens(5, 1000), 1000, KvOnly, DiskTriggers.Evicted), limits).Refusal);
        DiskWriteResult r = s.WriteNow(Job(s, Tokens(6, 1000), 1000, KvOnly, DiskTriggers.Replaced),
            what == "apart" ? limits with { Waits = new() } : limits);
        if (refusal is null)
        {
            Assert.Null(r.Refusal);
        }
        else
        {
            Assert.Contains(refusal, r.Refusal);
        }
        Assert.Equal(refusal is null ? 2 : 1, s.Nodes.Count);
    }

    /// <summary>Cancelled while the writer is at a file: nothing is reserved or evicted for it.</summary>
    [Fact]
    public void AWriteCancelledWhileTheWriterIsBusyDoesNothing()
    {
        using DiskPrefixStore s = Open();
        using var atFile = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        bool late = false; // asserted below: on the writer thread it would only fail the write
        s.FileWrittenForTest = _ =>
        {
            atFile.Set();
            late |= !release.Wait(10_000);
        };
        Assert.True(s.Enqueue(Job(s, Tokens(5, 600), 600, KvOnly, DiskTriggers.Evicted)));
        Assert.True(atFile.Wait(10_000));
        long written = s.BytesWritten, counted = s.Ledger.WrittenOn(DateOnly.FromDateTime(DateTime.UtcNow));
        using var cts = new CancellationTokenSource(100);
        DiskWriteResult r = s.WriteNow(Job(s, Tokens(6, 600), 600, KvOnly, DiskTriggers.Replaced), Patient with { Cancellation = cts.Token });
        Assert.Equal((0L, 0, "cancelled"), (r.Bytes, r.Position, r.Refusal));
        Assert.False(s.IsWritingNow);
        Assert.Equal((written, counted), (s.BytesWritten, s.Ledger.WrittenOn(DateOnly.FromDateTime(DateTime.UtcNow))));
        release.Set();
        Assert.True(s.Drain(TimeSpan.FromSeconds(30), now: true));
        Assert.False(late);
        Assert.Equal(600, Assert.Single(s.Nodes).End);
    }

    /// <summary>A write that may take half of the day's cap leaves the other half to those that may take all of it.</summary>
    [Fact]
    public void AWriteMayBeKeptToAShareOfTheCap()
    {
        using DiskPrefixStore s = Open();
        DiskWriteJob first = Job(s, Tokens(5, 600), 600, KvOnly, DiskTriggers.Replaced), second = Job(s, Tokens(6, 600), 600, KvOnly, DiskTriggers.Replaced);
        long bytes = s.WriteNow(first, Patient).Bytes;
        s.Options = Options with { MaxWriteBytesPerDay = 3 * bytes };
        string refusal = s.WriteNow(second, Patient with { CapShare = 0.5 }).Refusal!;
        Assert.Contains("the day's write cap", refusal);
        Assert.Contains("for conversations that came back", refusal);
        Assert.Equal(bytes, s.BytesWritten);
        Assert.Null(s.WriteNow(second, Patient).Refusal);
    }

    /// <summary>A write that would take too much of the prefill it saves is not begun.</summary>
    [Fact]
    public void AWriteThatCostsTooMuchIsNotBegun()
    {
        using DiskPrefixStore s = Open();
        s.ReadBytesPerSecond = 5_000;
        DiskWriteJob job = Job(s, Tokens(5, 1000), 1000, KvOnly, DiskTriggers.Replaced); // 20 KiB, a prefill of 10 s
        Assert.Contains("against a 10.0 s prefill", s.WriteNow(job, Patient with { CostShare = 0.25 }).Refusal);
        Assert.Empty(s.Nodes);
        Assert.Null(s.WriteNow(job, Patient with { CostShare = 0.5 }).Refusal);
    }

    /// <summary>The writer thread is at a long job when a request needs to write: it makes way after the file it is at and
    /// finishes the job afterwards.</summary>
    [Fact]
    public void TheWriterMakesWayForARequest()
    {
        using DiskPrefixStore s = Open();
        s.Time = new ManualClock(Noon); // no deadline on a busy machine
        int[] background = Tokens(5, 4700), urgent = Tokens(6, 600);
        var order = new List<int>();
        using var first = new ManualResetEventSlim();
        using var waiting = new ManualResetEventSlim();
        bool met = false;
        s.FileWrittenForTest = n =>
        {
            lock (order)
            {
                order.Add(n.End);
            }
            if (!first.IsSet)
            {
                first.Set();
                met = waiting.Wait(10_000) && TestWait.Until(() => s.IsWritingNow, TimeSpan.FromSeconds(10));
            }
        };
        Assert.True(s.Enqueue(Job(s, background, 4700, KvOnly, DiskTriggers.Evicted)));
        Assert.True(first.Wait(10_000));
        waiting.Set();
        Assert.Equal(600, s.WriteNow(Job(s, urgent, 600, KvOnly, DiskTriggers.Replaced), Patient).Position);
        Assert.True(s.Drain(TimeSpan.FromSeconds(30), now: true));
        Assert.True(met);
        Assert.Equal([4096, 600, 4700], order);
    }

    [Fact]
    public void AMissingMiddleExtentEndsThePlanBeforeIt()
    {
        using (DiskPrefixStore s = Open())
        {
            int[] tokens = Tokens(5, 9000);
            s.Write(Job(s, tokens, 9000, KvOnly)); // three extents: [0, 4096), [4096, 8192), [8192, 9000)
            Assert.Equal(3, s.Nodes.Count);
            DiskNode middle = s.Nodes.Single(n => n.First == 4096);
            File.Delete(Path.Combine(s.Folder, middle.RelativePath));
            // Without reopening: the read finds it missing and stops at 4096.
            DiskReadResult r = ReadBest(s, [.. tokens, 1], KvOnly);
            Assert.Equal(4096, r.Position);
        }
        using DiskPrefixStore again = Open();
        Assert.Equal(2, again.Nodes.Count);
        Assert.Equal(4096, again.Plan(HashOf(again, [.. Tokens(5, 9000), 1]), 9000, false).Candidates[^1].Position);
    }

    [Fact]
    public void ATruncatedFileALeftoverTemporaryAndATornJournalAreHandledAtOpen()
    {
        string tmp;
        string truncated;
        using (DiskPrefixStore s = Open())
        {
            s.Write(Job(s, Tokens(6, 600), 600, KvOnly));
            s.Write(Job(s, Tokens(7, 600), 600, KvOnly));
            DiskNode victim = s.Nodes.First();
            truncated = Path.Combine(s.Folder, victim.RelativePath);
            using (var f = new FileStream(truncated, FileMode.Open))
            {
                f.SetLength(victim.Bytes - 4096);
            }
            tmp = truncated + ".123-abc.tmp";
            File.WriteAllBytes(tmp, new byte[100]);
            File.SetLastWriteTimeUtc(tmp, DateTime.UtcNow.AddHours(-1));
            s.Seen(42);
            s.Seen(42);
        }
        // A torn record at the end of a journal: the records before it count.
        string journal = Directory.EnumerateFiles(Path.Combine(_root, Id.Key), "journal-*.log").FirstOrDefault()
                         ?? WriteJournal();
        File.AppendAllBytes(journal, [40, 0, 0, 0, 1, 2, 3]);
        using DiskPrefixStore again = Open();
        Assert.Single(again.Nodes);
        Assert.False(File.Exists(truncated));
        Assert.False(File.Exists(tmp));
        Assert.Contains(_log, l => l.Contains("invalid", StringComparison.Ordinal));
        Assert.True(again.Seen(42) > 2.5); // the two sightings survived the restart

        string WriteJournal()
        {
            string p = Path.Combine(_root, Id.Key, "journal-1-dead.log");
            File.WriteAllBytes(p, DiskIndex.EncodeSeen(43, UseCount.First(DateTimeOffset.UtcNow)));
            return p;
        }
    }

    [Fact]
    public void ACorruptIndexIsRebuiltFromTheFiles()
    {
        using (DiskPrefixStore s = Open())
        {
            s.Write(Job(s, Tokens(8, 600), 600, KvOnly));
        }
        string index = Path.Combine(_root, Id.Key, DiskIndex.IndexFile);
        Assert.True(File.Exists(index));
        Flip(index, 20);
        using DiskPrefixStore again = Open();
        Assert.Single(again.Nodes);
        Assert.Contains(_log, l => l.Contains("corrupt index", StringComparison.Ordinal));
        Assert.Equal(600, ReadBest(again, [.. Tokens(8, 600), 1], KvOnly).Position);
    }

    [Fact]
    public void AFileOfAnotherIdentityIsRejected()
    {
        string copied;
        using (DiskPrefixStore s = Open())
        {
            s.Write(Job(s, Tokens(9, 600), 600, KvOnly));
            DiskNode n = Assert.Single(s.Nodes);
            SnapshotIdentity other = Id with { NumericsEpoch = Id.NumericsEpoch + 1 };
            copied = Path.Combine(_root, other.Key, n.RelativePath);
            Directory.CreateDirectory(Path.GetDirectoryName(copied)!);
            File.Copy(Path.Combine(s.Folder, n.RelativePath), copied);
        }
        using DiskPrefixStore wrong = Open(id: Id with { NumericsEpoch = Id.NumericsEpoch + 1 });
        // The index lists it (its header is valid), the read checks the identity and deletes it.
        DiskPlan plan = wrong.Plan(HashOf(wrong, [.. Tokens(9, 600), 1]), 600, false);
        DiskReadResult r = wrong.Read(plan.Candidates[^1], [], KvOnly, null, 100, Ignore);
        Assert.Equal(0, r.Position);
        Assert.False(File.Exists(copied));
    }

    [Fact]
    public void ARestoreReadsTheLayoutItWasWrittenWith()
    {
        using DiskPrefixStore s = Open();
        s.Write(Job(s, Tokens(10, 600), 600, KvOnly));
        KvRowLayout[] wider = [new(KvLayerKind.Kv, 16, 16, 0, 0, 0), Layouts[1]];
        DiskPlan plan = s.Plan(HashOf(s, [.. Tokens(10, 600), 1]), 600, false);
        Assert.Equal(0, s.Read(plan.Candidates[^1], [], wider, null, 100, Ignore).Position);
    }

    /// <summary>A prefix of three extents arrives as three ranges, in two sizes of arrays; the sink's own failure and a cancel
    /// end the read and harm no file.</summary>
    [Fact]
    public void ARestoreTakesOneExtentAtATime()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(12, 9000);
        s.Write(Job(s, tokens, 9000, Layouts, 9000));
        DiskReadResult r = ReadBest(s, [.. tokens, 1], Layouts);
        Assert.Equal([(0, 4096), (4096, 8192), (8192, 9000)], _loaded);
        Assert.Equal((9000, 9000), (r.Position, r.Rows));
        AssertRows(State(tokens, Layouts), r, Layouts);
        int files = s.Nodes.Count;

        DiskCandidate all = s.Plan(HashOf(s, [.. tokens, 1]), 9000, true).Candidates[^1];
        var arrays = new HashSet<byte[]>(ReferenceEqualityComparer.Instance);
        s.Read(all, [], Layouts, null, 100, (main, _) => arrays.Add(main[0].K!));
        Assert.Equal(2, arrays.Count);
        Assert.Throws<IOException>(() => s.Read(all, [], Layouts, null, 100, (_, _) => throw new IOException("the device")));
        using var cts = new CancellationTokenSource();
        s.LoadedForTest = _ => cts.Cancel();
        Assert.ThrowsAny<OperationCanceledException>(() => ReadBest(s, [.. tokens, 1], Layouts, ct: cts.Token));
        Assert.Equal([(0, 4096)], _loaded);
        Assert.Equal(files, s.Nodes.Count);
    }

    /// <summary>The rows end inside a block whose other rows an extent of another chain holds: that block is loaded again, from
    /// its first row.</summary>
    [Fact]
    public void AFallbackInAnotherChainLoadsTheCutBlockAgain()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(3, 3000);
        s.Write(Job(s, tokens, 1100, Layouts, 1100));
        s.Write(Job(s, tokens, 2600, Layouts, 2600));
        List<DiskCandidate> all = s.Plan(HashOf(s, [.. tokens[..2600], 1]), 2600, recurrent: true).Candidates;
        DiskCandidate shorter = all.Single(c => c.Position == 1100), longer = all.Single(c => c.Position == 2600);
        File.Delete(Path.Combine(s.Folder, shorter.Anchor!.RelativePath));
        _rows = new DiskFormat.Assembly(Layouts, 0, 2600);
        DiskReadResult r = s.Read(shorter, [longer], Layouts, null, 100, Keep(Layouts));
        Assert.Equal([(0, 1100), (1024, 2600)], _loaded);
        Assert.Equal(2600, r.Position);
        AssertRows(State(tokens, Layouts), r, Layouts);
    }

    /// <summary>What the files promise before any row is read.</summary>
    [Fact]
    public void ARestoreCanBeJudgedByTheHeaders()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(3, 3000);
        s.Write(Job(s, tokens, 1100, Layouts, 1100));
        s.Write(Job(s, tokens, 2600, Layouts, 2600));
        List<DiskCandidate> all = s.Plan(HashOf(s, [.. tokens[..2600], 1]), 2600, recurrent: true).Candidates;
        DiskCandidate best = all[^1];
        List<DiskCandidate> lower = [.. all.SkipLast(1)];
        int Expected(out string? problem, params int[] inRam) => s.Expected(best, lower, Layouts, inRam, out problem);
        Assert.Equal((2600, null), (Expected(out string? why), why));
        File.Delete(Path.Combine(s.Folder, best.Anchor!.RelativePath));
        Assert.Equal(2000, Expected(out why, 500, 2000));
        Assert.Contains("missing", why);
        Assert.Equal(1100, Expected(out _));
        DiskNode extent = best.Pieces[^1].Extent;
        using (FileStream f = File.OpenWrite(Path.Combine(s.Folder, extent.RelativePath)))
        {
            f.SetLength(f.Length - DiskFormat.Page);
        }
        Assert.Equal(1100, Expected(out _, 500, 2000));
        File.Delete(Path.Combine(s.Folder, lower[^1].Anchor!.RelativePath));
        Assert.Equal(500, Expected(out _, 500, 2000));
        Assert.Equal(0, Expected(out _));
    }

    /// <summary>A background write that a restore would refuse says so once per conversation.</summary>
    [Fact]
    public void ABackgroundRefusalIsLoggedOnce()
    {
        using DiskPrefixStore s = Open();
        s.Options = Options with { MinDiskRestoreSeconds = 60 };
        int Lines() => _log.Count(l => l.Contains("it would not be restored"));
        Assert.Equal(0, s.Write(Job(s, Tokens(5, 600), 600, KvOnly, DiskTriggers.ReturnedTo)));
        Assert.Equal(0, s.Write(Job(s, Tokens(5, 900), 900, KvOnly, DiskTriggers.ReturnedTo)));
        Assert.Equal(1, Lines());
        Assert.Equal(0, s.Write(Job(s, Tokens(6, 600), 600, KvOnly, DiskTriggers.ReturnedTo)));
        Assert.Equal(2, Lines());
        Assert.Empty(s.Nodes);
    }

    /// <summary>RAM becomes critically short while a file of a job is written that reads an entry of the RAM tier: the file is given
    /// up before its next block, and the job does not come back. One with states of its own goes on.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(0)]
    public void CriticalRamEndsABorrowedWriteWithinItsFile(long entry)
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(5, 600);
        UInt128[] b = s.Chain.Boundaries(tokens, null);
        KvCacheState state = State(tokens, KvOnly);
        int reads = 0;
        Assert.True(s.Enqueue(new DiskWriteJob
        {
            Rows = (_, _) =>
            {
                reads++;
                s.DropQueued();
                return (state.Layers, null);
            },
            Layouts = KvOnly, Length = 600, Root = s.Chain.Root, Boundaries = b, EndHash = s.Chain.At(b, tokens, null, 600),
            Trigger = DiskTriggers.ReturnedTo, PrefillTokensPerSecond = 100, EntryId = entry,
        }));
        Assert.True(s.Drain(TimeSpan.FromSeconds(30)));
        Assert.Equal((1, entry == 0 ? 1 : 0), (reads, s.Nodes.Count));
        Assert.Empty(Directory.GetFiles(s.Folder, "*.tmp", SearchOption.AllDirectories));
    }

    /// <summary>What a restore would refuse is not written.</summary>
    [Fact]
    public void AWriteARestoreWouldRefuseIsNotMade()
    {
        using DiskPrefixStore s = Open();
        s.Options = Options with { MinDiskRestoreSeconds = 7 };
        Assert.Contains("it would not be restored", s.WriteNow(Job(s, Tokens(5, 600), 600, KvOnly, DiskTriggers.Replaced), Patient).Refusal);
        Assert.Empty(s.Nodes);
        Assert.Equal(0, s.Ledger.WrittenOn(DateOnly.FromDateTime(DateTime.UtcNow)));
        Assert.Null(s.WriteNow(Job(s, Tokens(5, 800), 800, KvOnly, DiskTriggers.Replaced), Patient).Refusal);
    }

    /// <summary>The states at the end are asked for once every row is there, and not for a write that is refused.</summary>
    [Fact]
    public void TheTailStatesComeLast()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(5, 5000);
        int asked = 0;
        DiskWriteJob rows = Job(s, tokens, 5000, Layouts, DiskTriggers.Replaced, 1024);
        var job = new DiskWriteJob
        {
            Rows = rows.Rows, Layouts = Layouts, Length = 5000, Root = rows.Root, Boundaries = rows.Boundaries, EndHash = rows.EndHash,
            Anchors = rows.Anchors, Trigger = rows.Trigger, PrefillTokensPerSecond = rows.PrefillTokensPerSecond,
            TailStates = () =>
            {
                asked++;
                Assert.Equal(5000, s.Nodes.Max(n => n.End));
                return States(5000, Layouts);
            },
        };
        s.Options = Options with { MaxWriteBytesPerDay = 1000, HardWriteCap = true };
        Assert.NotNull(s.WriteNow(job, Patient).Refusal);
        Assert.Equal(0, asked);
        s.Options = Options;
        Assert.Equal((5000, null), s.WriteNow(job, Patient) is var w ? (w.Position, w.Refusal) : default);
        Assert.Equal(0, s.WriteNow(job, Patient).Bytes);
        Assert.Equal(1, asked);
        Assert.Equal(5000, ReadBest(s, [.. tokens, 1], Layouts).Position);
        AssertRows(State(tokens, Layouts), new DiskReadResult { Position = 5000 }, Layouts);
    }

    [Fact]
    public void TheDeadlineStopsAKvOnlyReadAtTheBlocksThatArrived()
    {
        using DiskPrefixStore s = Open();
        int[] tokens = Tokens(11, 2048);
        s.Write(Job(s, tokens, 2048, KvOnly));
        DiskReadResult r = ReadBest(s, [.. tokens, 1], KvOnly, deadline: 0);
        Assert.True(r.Deadline);
        Assert.Equal(256, r.Position); // one block, then the deadline
    }

    [Fact]
    public void OverTheBudgetTheLowestScoreLeavesFirstAndTailsBeforeHeads()
    {
        var clock = new ManualClock(new DateTimeOffset(2026, 12, 1, 0, 0, 0, TimeSpan.Zero));
        using DiskPrefixStore s = Open(budget: 75_000);
        s.Time = clock;
        // Each 2048-token KV-only prefix is 36 KiB (8 blocks of 4 KiB and a header): two fit.
        for (int i = 0; i < 4; i++)
        {
            s.Write(Job(s, Tokens(20 + i, 2048), 2048, KvOnly));
            clock.Advance(TimeSpan.FromDays(1));
        }
        long bytes = s.Nodes.Sum(n => n.Bytes);
        Assert.True(bytes <= 75_000, $"{bytes}");
        Assert.Equal(2, s.Nodes.Count);
        Assert.DoesNotContain(s.Nodes, n => n.Name == s.Chain.At(Tokens(20, 2048), null, [2048])[0]);
        Assert.Contains(_log, l => l.Contains("over budget", StringComparison.Ordinal));
        // Unused for MaxAgeDays: gone at the next write.
        clock.Advance(TimeSpan.FromDays(40));
        s.Write(Job(s, Tokens(30, 600), 600, KvOnly));
        Assert.Single(s.Nodes);
        Assert.Contains(_log, l => l.Contains("unused for 30 days", StringComparison.Ordinal));
    }

    /// <summary>A write that only fits by evicting a file used in the last hour is not made, and evicts nothing; once the
    /// hour is over it goes through. A read counts as a use.</summary>
    [Fact]
    public void AWriteDoesNotEvictWhatWasUsedInTheLastHour()
    {
        var clock = new ManualClock(new DateTimeOffset(2026, 12, 1, 0, 0, 0, TimeSpan.Zero));
        using DiskPrefixStore s = Open(budget: 75_000); // two prefixes of 36 KiB
        s.Time = clock;
        int[] a = Tokens(70, 2048), b = Tokens(71, 2048), c = Tokens(72, 2048);
        Assert.True(s.Write(Job(s, a, 2048, KvOnly)) > 0);
        clock.Advance(TimeSpan.FromMinutes(50));
        Assert.True(s.Write(Job(s, b, 2048, KvOnly)) > 0);
        long counted = s.Status.WrittenToday;
        ReadBest(s, [.. a, 1], KvOnly);
        clock.Advance(TimeSpan.FromMinutes(50)); // a: written 100 minutes ago, read 50 minutes ago
        Assert.Equal(0, s.Write(Job(s, c, 2048, KvOnly)));
        Assert.Equal(2, s.Nodes.Count);
        Assert.Equal(counted, s.Status.WrittenToday); // the reservation was given back
        Assert.Contains(_log, l => l.Contains("used in the last 60 minutes", StringComparison.Ordinal));
        clock.Advance(TimeSpan.FromMinutes(11));
        Assert.True(s.Write(Job(s, c, 2048, KvOnly)) > 0);
        Assert.Equal(2, s.Nodes.Count);
    }

    /// <summary>What another process restored in the last hour is not evicted either: its journal says so.</summary>
    [Fact]
    public void AWriteDoesNotEvictWhatAnotherProcessUsed()
    {
        var clock = new ManualClock(Noon);
        int[] a = Tokens(76, 2048), b = Tokens(77, 2048), c = Tokens(78, 2048);
        using DiskPrefixStore s = Open(budget: 75_000); // two prefixes of 36 KiB
        s.Time = clock;
        Assert.True(s.Write(Job(s, a, 2048, KvOnly)) > 0);
        Assert.True(s.Write(Job(s, b, 2048, KvOnly)) > 0);
        using DiskPrefixStore other = Open(budget: 75_000);
        other.Time = clock;
        clock.Advance(TimeSpan.FromHours(3));
        ReadBest(other, [.. a, 1], KvOnly);
        ReadBest(other, [.. b, 1], KvOnly);
        clock.Advance(TimeSpan.FromMinutes(10));
        Assert.Equal(0, s.Write(Job(s, c, 2048, KvOnly)));
        Assert.Equal(2, s.Nodes.Count);
        clock.Advance(TimeSpan.FromHours(1));
        Assert.True(s.Write(Job(s, c, 2048, KvOnly)) > 0);
    }

    /// <summary>A probed drive kind is kept per volume, so the probe file is written once; an unknown one is not.</summary>
    [Fact]
    public void ADriveIsProbedOnce()
    {
        using var calibration = new TempDir();
        int probes = 0;
        bool? Ask(string volume, bool? answer) => VolumeProbe.Remembered(volume, calibration.Path, () =>
        {
            probes++;
            return answer;
        });
        Assert.Null(Ask("X:", null));
        Assert.True(Ask("X:", true));
        Assert.True(Ask("X:", null));
        Assert.False(Ask("Y:", false));
        Assert.False(Ask("Y:", null));
        Assert.Equal(3, probes);
    }

    /// <summary>What a recently used file extends stays with it, and so does what the write itself extends, however long
    /// ago it was used; an unrelated old file goes instead.</summary>
    [Fact]
    public void TheHeadOfARecentFileAndOfTheWriteStay()
    {
        var clock = new ManualClock(new DateTimeOffset(2026, 12, 1, 0, 0, 0, TimeSpan.Zero));
        using DiskPrefixStore s = Open(budget: 86_000);
        s.Time = clock;
        int[] a = Tokens(73, 4096), other = Tokens(74, 2048);
        s.Write(Job(s, a, 2048, KvOnly)); // 36 KiB
        s.Write(Job(s, other, 2048, KvOnly)); // 36 KiB
        DiskNode head = s.Nodes.Single(n => n.Name == s.Chain.At(a, null, [2048])[0]);
        head.Saved = 1e-6; // the lowest score, so only the rule keeps it
        clock.Advance(TimeSpan.FromHours(3));
        Assert.True(s.Write(Job(s, a, 3072, KvOnly)) > 0); // 20 KiB more: over the budget with other
        Assert.Equal([0, 2048], s.Nodes.Select(n => n.First).Order());
        Assert.Contains(head, s.Nodes);
        clock.Advance(TimeSpan.FromMinutes(10));
        // The head was last used hours ago, but the part written just now needs it: another conversation does not fit.
        Assert.Equal(0, s.Write(Job(s, Tokens(75, 3072), 3072, KvOnly)));
        Assert.Equal([0, 2048], s.Nodes.Select(n => n.First).Order());
    }

    // ------------------------------------------------------------------ the day's write cap

    /// <summary>Past the day's cap nothing is written but stable heads; a hard cap (the debug key) stops those too, and
    /// only the new blocks of a grown conversation count.</summary>
    [Fact]
    public void PastTheDaysCapOnlyStableHeadsAreWritten()
    {
        using DiskPrefixStore s = Open();
        s.Time = new ManualClock(Noon);
        s.Options = Options with { MaxWriteBytesPerDay = 62_000, HardWriteCap = false };
        int[] a = Tokens(80, 3072), b = Tokens(81, 2048);
        Assert.True(s.Write(Job(s, a, 2048, KvOnly, DiskTriggers.Evicted)) > 0); // 36 KiB
        Assert.True(s.Write(Job(s, a, 3072, KvOnly, DiskTriggers.Evicted)) > 0); // 20 KiB more
        Assert.Equal(0, s.Write(Job(s, b, 2048, KvOnly, DiskTriggers.Evicted)));
        Assert.Contains(_log, l => l.Contains("write cap", StringComparison.Ordinal));
        s.Options = s.Options with { HardWriteCap = true };
        Assert.Equal(0, s.Write(Job(s, b, 2048, KvOnly)));
        s.Options = s.Options with { HardWriteCap = false };
        Assert.True(s.Write(Job(s, b, 2048, KvOnly)) > 0);
        Assert.Equal(s.BytesWritten, s.Status.WrittenToday);
    }

    /// <summary>A restart does not give the day a new allowance, and two stores on one folder share it.</summary>
    [Fact]
    public void TheDaysCountSurvivesARestartAndIsShared()
    {
        var clock = new ManualClock(Noon);
        long first;
        using (DiskPrefixStore s = Open())
        {
            s.Time = clock;
            first = s.Write(Job(s, Tokens(82, 2048), 2048, KvOnly));
        }
        using DiskPrefixStore a = Open(), b = Open();
        a.Time = b.Time = clock;
        a.Options = b.Options = Options with { MaxWriteBytesPerDay = 2 * first };
        Assert.Equal(first, a.Status.WrittenToday);
        Assert.True(a.Write(Job(a, Tokens(83, 2048), 2048, KvOnly)) > 0);
        Assert.Equal(0, b.Write(Job(b, Tokens(84, 2048), 2048, KvOnly)));
        Assert.Equal(2 * first, b.Status.WrittenToday);
        a.Clear(); // emptying the cache gives nothing back either
        Assert.Equal(0, b.Write(Job(b, Tokens(84, 2048), 2048, KvOnly)));
    }

    /// <summary>A measurement's 256 MiB scratch file is not written past the cap; the rate stays unknown.</summary>
    [Fact]
    public void TheReadSpeedIsNotMeasuredPastTheCap()
    {
        using var calibration = new TempDir();
        using DiskPrefixStore s = Open();
        s.Options = Options with { CalibrationDirectory = calibration.Path };
        s.ReadBytesPerSecond = null;
        s.MeasureIfUnknown();
        Assert.True(TestWait.Until(() => _log.ToArray().Any(l => l.Contains("not measured", StringComparison.Ordinal)),
            TimeSpan.FromSeconds(60)));
        Assert.Null(s.ReadBytesPerSecond);
        Assert.Equal(0, s.BytesWritten);
    }

    /// <summary>One model's fp16 and q8 files: the statistics tell them apart, and one budget covers both.</summary>
    [Fact]
    public void FilesOfBothKvTypesAreListedApartAndShareTheBudget()
    {
        var clock = new ManualClock(DateTimeOffset.UtcNow.AddDays(-3));
        using DiskPrefixStore f16 = Open(budget: 20_000); // two prefixes of 8 KiB
        using DiskPrefixStore q8 = Open(budget: 20_000, id: Id with { KvFormat = KvFormats.Q8Head.Id });
        f16.Time = q8.Time = clock;
        Assert.NotEqual(f16.Folder, q8.Folder);
        f16.Write(Job(f16, Tokens(70, 256), 256, KvOnly));
        clock.Advance(TimeSpan.FromDays(1));
        q8.Write(Job(q8, Tokens(70, 256), 256, KvOnly));
        Assert.Equal([("f16", 1), ("q8", 1)], Listed());

        // A third prefix does not fit: the oldest leaves, the other type's.
        clock.Advance(TimeSpan.FromDays(1));
        q8.Write(Job(q8, Tokens(71, 256), 256, KvOnly));
        Assert.Equal([("f16", 0), ("q8", 2)], Listed());
        Assert.Equal(0, ReadBest(f16, [.. Tokens(70, 256), 1], KvOnly).Position);
        Assert.Equal(256, ReadBest(q8, [.. Tokens(70, 256), 1], KvOnly).Position);

        (string?, int)[] Listed() => [.. PrefixDiskCache.Stat(_root).Models.Select(m => (m.KvType, m.Entries.Count)).Order()];
    }

    [Fact]
    public async Task TwoWritersOnOneFolderNeitherCorruptNorLoseEachOthersFiles()
    {
        // Two stores on one folder stand for two processes (each with its own journal and handles; sharing modes act
        // per handle): the same prefix and different ones, written at once.
        using DiskPrefixStore a = Open(), b = Open();
        int[] shared = Tokens(40, 3000);
        var tasks = new List<Task>();
        for (int i = 0; i < 4; i++)
        {
            int k = i;
            tasks.Add(Task.Run(() => a.Write(Job(a, k % 2 == 0 ? shared : Tokens(41 + k, 3000), 3000, KvOnly))));
            tasks.Add(Task.Run(() => b.Write(Job(b, k % 2 == 0 ? shared : Tokens(51 + k, 3000), 3000, KvOnly))));
        }
        await Task.WhenAll(tasks);
        Assert.Empty(Directory.EnumerateFiles(_root, "*.tmp", SearchOption.AllDirectories));
        a.Dispose();
        b.Dispose();
        using DiskPrefixStore c = Open();
        foreach (int[] t in new[] { shared, Tokens(42, 3000), Tokens(52, 3000) })
        {
            DiskReadResult r = ReadBest(c, [.. t, 1], KvOnly);
            Assert.Equal(3000, r.Position);
            AssertRows(State(t, KvOnly), r, KvOnly);
        }
    }

    [Fact]
    public void ClearDeletesTheModelsFiles()
    {
        using DiskPrefixStore s = Open();
        s.Write(Job(s, Tokens(60, 600), 600, KvOnly));
        s.Clear();
        Assert.Empty(s.Nodes);
        Assert.Empty(Directory.EnumerateFiles(s.Folder, "*.kvx", SearchOption.AllDirectories));
    }

    [Fact]
    public void TheSaltIsTheFoldersAndSurvivesARestart()
    {
        UInt128 root;
        using (DiskPrefixStore s = Open())
        {
            root = s.Chain.Root;
        }
        using DiskPrefixStore again = Open();
        Assert.Equal(root, again.Chain.Root);
        Assert.NotEqual(Chain0.Root, root);
    }

    // ------------------------------------------------------------------ policy

    [Fact]
    public void TheCostModelRefusesASlowDiskAndPicksTheLargestGain()
    {
        var plan = new DiskPlan();
        plan.Candidates.Add(new DiskCandidate(4096, 144L << 20, 1, null));
        plan.Candidates.Add(new DiskCandidate(20480, 720L << 20, 5, null));
        var o = new DiskTierOptions();
        // The 9B: 900 tokens/s; an NVMe at 3 GB/s restores 20K in 0.3 s against a 23 s prefill.
        DiskCandidate? c = DiskRestorePolicy.Choose(plan, 0, 512, new PrefixRates(900, 5e9, 3e9), o, out double cost, out double prefill, out _);
        Assert.Equal(20480, c!.Value.Position);
        Assert.InRange(cost, 0.2, 0.3);
        Assert.InRange(prefill, 22, 23);
        // A hard disk at 150 MB/s: 5 s against 23 s passes; at 40 MB/s (19 s) it is refused.
        Assert.NotNull(DiskRestorePolicy.Choose(plan, 0, 512, new PrefixRates(900, 5e9, 150e6), o, out _, out _, out _));
        Assert.Null(DiskRestorePolicy.Choose(plan, 0, 512, new PrefixRates(900, 5e9, 40e6), o, out _, out _, out string? why));
        Assert.Contains("against", why);
        // What the live state keeps already: nothing to gain.
        Assert.Null(DiskRestorePolicy.Choose(plan, 20000, 512, new PrefixRates(900, 5e9, 3e9), o, out _, out _, out _));
    }

    [Fact]
    public void WritesNeedLengthAndAGain()
    {
        var o = new DiskTierOptions();
        Assert.False(DiskPrefixStore.Admits(1500, 50L << 20, 900, 3e9, o, out string? why));
        Assert.Contains("2048", why);
        Assert.True(DiskPrefixStore.Admits(20480, 720L << 20, 900, 3e9, o, out _));
        // A fast prefill (a small model on the GPU) gains too little.
        Assert.False(DiskPrefixStore.Admits(4096, 100L << 20, 20000, 3e9, o, out _));
    }

    [Fact]
    public void TheFormatRejectsWhatItDidNotWrite()
    {
        var h = new ExtentHeader(1, 0, 2, 100, 0, 0, KvOnly, null, [1, 2], [3, 4], false);
        byte[] bytes = h.Encode();
        ExtentHeader back = ExtentHeader.Decode(bytes, h.FileBytes);
        Assert.Equal(356, back.End);
        Assert.Equal(KvOnly, back.Layers);
        Assert.Throws<InvalidDataException>(() => ExtentHeader.Decode(bytes, h.FileBytes - 1));
        bytes[200] ^= 1;
        Assert.Throws<InvalidDataException>(() => ExtentHeader.Decode(bytes, h.FileBytes));
    }

    private static void Flip(string path, long offset)
    {
        using var f = new FileStream(path, FileMode.Open, FileAccess.ReadWrite);
        f.Position = offset;
        int b = f.ReadByte();
        f.Position = offset;
        f.WriteByte((byte)(b ^ 0x5A));
    }
}
