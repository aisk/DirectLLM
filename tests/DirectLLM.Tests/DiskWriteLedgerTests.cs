using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Tests;

/// <summary>The cache folder's count of a day's writes (docs/design-prefix-cache.md, "Daily write cap"): shared,
/// kept across restarts, and never lifting the cap when its file is missing, damaged or held.</summary>
public sealed class DiskWriteLedgerTests : IDisposable
{
    private static readonly DateOnly Day = new(2026, 12, 1);

    private readonly TempDir _dir = new();
    private readonly List<string> _warnings = new();

    private string FilePath => _dir[DiskWriteLedger.FileName];

    public void Dispose() => _dir.Dispose();

    private DiskWriteLedger Open() => new(_dir.Path, _warnings.Add) { Timeout = TimeSpan.FromMilliseconds(20) };

    private static bool Reserve(DiskWriteLedger l, long bytes, long cap = 100, DateOnly? day = null, bool exempt = false) =>
        l.TryReserve(bytes, cap, day ?? Day, exempt, out _);

    [Fact]
    public void ACountSurvivesAReopenIsSharedAndEndsWithTheDay()
    {
        DiskWriteLedger a = Open(), b = Open();
        Assert.True(Reserve(a, 60));
        Assert.True(Reserve(b, 30));
        Assert.False(Reserve(a, 20));
        Assert.True(Reserve(a, 20, exempt: true));
        Assert.Equal((110, 110), (a.WrittenOn(Day), Open().WrittenOn(Day)));
        b.Settle(-30, Day);
        Assert.Equal(80, a.WrittenOn(Day));
        // A new day starts at 0; a correction of yesterday's reservation does not touch it.
        Assert.Equal(0, a.WrittenOn(Day.AddDays(1)));
        Assert.True(Reserve(a, 100, day: Day.AddDays(1)));
        b.Settle(-80, Day);
        Assert.Equal(100, b.WrittenOn(Day.AddDays(1)));
        // A clock set back does not lift the cap.
        Assert.False(Reserve(a, 1, day: Day));
        Assert.Empty(_warnings);
    }

    /// <summary>A writer that read the clock just before midnight does not take the new day's count back: the count
    /// neither starts again nor is lost. A day further ahead (the clock was set back) does not bind until it
    /// comes.</summary>
    [Fact]
    public void AWriterFromBeforeMidnightCountsOnTheNewDay()
    {
        DiskWriteLedger early = Open(), late = Open();
        DateOnly next = Day.AddDays(1);
        Assert.True(Reserve(early, 90));
        Assert.True(Reserve(late, 60, day: next));
        Assert.False(Reserve(early, 50));
        Assert.True(Reserve(early, 30));
        Assert.Equal(90, late.WrittenOn(next));
        Assert.False(Reserve(late, 20, day: next));
        Assert.True(Reserve(late, 10, day: next));
        Assert.False(Reserve(early, 1, day: Day.AddDays(-5)));
        Assert.True(Reserve(early, 1, day: Day.AddDays(-4)));
    }

    [Fact]
    public async Task ManyWritersLoseNoCount()
    {
        DiskWriteLedger[] ledgers = [.. Enumerable.Range(0, 4).Select(_ => new DiskWriteLedger(_dir.Path, _ => { }) { Timeout = TimeSpan.FromSeconds(30) })];
        int granted = 0;
        await Task.WhenAll(ledgers.Select(l => Task.Run(() =>
        {
            for (int i = 0; i < 10; i++)
            {
                if (Reserve(l, 1, cap: 25))
                {
                    Interlocked.Increment(ref granted);
                }
            }
        })));
        Assert.Equal((25, 25), (granted, ledgers[0].WrittenOn(Day)));
    }

    /// <summary>A file whose count is lost makes the day full, across restarts, until the next one; exempt writes go
    /// on.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ADamagedFileMakesTheDayFull(bool truncated)
    {
        Assert.True(Reserve(Open(), 10));
        byte[] data = File.ReadAllBytes(FilePath);
        data[17] ^= 1;
        File.WriteAllBytes(FilePath, truncated ? data[..20] : data);
        Assert.False(Reserve(Open(), 1));
        Assert.Contains("damaged", Assert.Single(_warnings));
        Assert.False(Reserve(Open(), 1));
        Assert.True(Reserve(Open(), 1, exempt: true));
        Assert.True(Reserve(Open(), 1, day: Day.AddDays(1)));
        Assert.Single(_warnings);
    }

    /// <summary>A deleted file is counted again from the files the folder holds from that day.</summary>
    [Fact]
    public void AMissingFileIsCountedFromTheDaysFiles()
    {
        Directory.CreateDirectory(_dir["model"]);
        foreach ((string name, int hours) in new[] { ("a.kvx", 1), ("b.anc", 23), ("c.kvx", -1), ("d.tmp", 1) })
        {
            string path = Path.Combine(_dir["model"], name);
            File.WriteAllBytes(path, new byte[40]);
            File.SetCreationTimeUtc(path, Day.ToDateTime(TimeOnly.MinValue, DateTimeKind.Utc).AddHours(hours));
        }
        Assert.False(Reserve(Open(), 21));
        Assert.Contains("missing", Assert.Single(_warnings));
        Assert.True(Reserve(Open(), 20));
        Assert.Equal(100, Open().WrittenOn(Day));
    }

    /// <summary>While the file is held, a capped write is refused; an exempt one goes on and is counted once the file is
    /// free.</summary>
    [Fact]
    public void AHeldFileRefusesCappedWritesAndForgetsNone()
    {
        DiskWriteLedger l = Open();
        Assert.True(Reserve(l, 10));
        using (new FileStream(FilePath, FileMode.Open, FileAccess.ReadWrite, FileShare.None))
        {
            Assert.False(Reserve(l, 1));
            Assert.True(Reserve(l, 50, exempt: true));
            l.Settle(-5, Day);
            Assert.Equal(55, l.WrittenOn(Day));
            Assert.Single(_warnings);
        }
        Assert.Equal(10, Open().WrittenOn(Day));
        l.Flush();
        Assert.Equal(55, Open().WrittenOn(Day));
        Assert.False(Reserve(l, 46));
        Assert.True(Reserve(l, 45));
    }

    /// <summary>A file that cannot be written at all (here: read-only) refuses capped writes too, and throws nothing.</summary>
    [Fact]
    public void AReadOnlyFileRefusesCappedWrites()
    {
        Assert.True(Reserve(Open(), 10));
        File.SetAttributes(FilePath, FileAttributes.ReadOnly);
        try
        {
            Assert.False(Reserve(Open(), 1));
            Assert.True(Reserve(Open(), 1, exempt: true));
        }
        finally
        {
            File.SetAttributes(FilePath, FileAttributes.Normal);
        }
    }
}
