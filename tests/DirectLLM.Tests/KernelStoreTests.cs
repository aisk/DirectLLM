using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Vortice.Direct3D12;

namespace DirectLLM.Tests;

/// <summary>The per-adapter selection file: the crash guard, the cross-process lock, malformed files and the
/// cache-file writes.</summary>
[Collection(KernelSelectionHarness.Collection)]
public class KernelStoreTests : KernelSelectionHarness
{
    /// <summary>The marker a process that ended inside <paramref name="candidate"/> leaves (this process's id with
    /// another start time: not alive).</summary>
    private static TryingMarker DeadMarker(string selector, string candidate)
    {
        TryingMarker m = TryingMarker.ForThisProcess(selector, candidate);
        m.ProcessStartTicks = 1;
        return m;
    }

    private void Crash(string selector, string candidate)
    {
        KernelFile f = KernelStore.Read(Key, _dir)!;
        f.Trying = DeadMarker(selector, candidate);
        KernelStore.Save(f, _dir);
    }

    [Fact]
    public void TheCrashGuardBlacklistsACandidateAfterTwoCrashesInARow()
    {
        TryingMarker? seen = null;
        var s = new Fake("s", ["a", "b", "c"])
        {
            CheckFn = c =>
            {
                if (c == "c")
                {
                    seen = KernelStore.Read(Key, _dir)!.Trying; // written before the candidate runs
                }
                return new CheckResult(true, 0, null);
            },
        };
        Run(new KernelCalibration.Request(), s);
        Assert.Equal(("s", "c", Environment.ProcessId), (seen!.Selector, seen.Candidate, seen.ProcessId));
        Assert.True(seen.OwnerAlive());
        Assert.Null(KernelStore.Read(Key, _dir)!.Trying);

        // One crash (a kill, a closed app) is retried; the second in a row blacklists, whatever the stamp.
        var log = new List<string>();
        Crash("s", "c");
        KernelFile? loaded = KernelStore.Load(Key, _dir, log.Add);
        Assert.Equal((CandidateStatus.Measured, 1), (loaded!.Selector("s")!.Candidate("c")!.Status, loaded.Selector("s")!.Candidate("c")!.Crashes));
        Assert.Null(loaded.Trying);
        Assert.Contains(log, l => l.Contains("trying it again"));
        Crash("s", "c");
        loaded = KernelStore.Load(Key, _dir, log.Add);
        Assert.Equal(CandidateStatus.Blacklisted, loaded!.Selector("s")!.Candidate("c")!.Status);
        Assert.Contains(log, l => l.Contains("blacklisted"));
        var changed = new Fake("s", ["a", "b", "c"]) { VersionText = "3", TimeFn = c => c == "c" ? 1e-6 : 1e-3 };
        KernelFile again = Run(new KernelCalibration.Request(), changed);
        Assert.Equal(CandidateStatus.Blacklisted, again.Selector("s")!.Candidate("c")!.Status);
        Assert.DoesNotContain("c", changed.Checked);
        Assert.Equal("b", again.Selector("s")!.Chosen);
        Assert.Equal("b", Resolve(new DebugOptions(), null, changed).Choices.Single().Candidate);

        // `dllm calibrate` (fresh) tries it once more.
        again = Run(new KernelCalibration.Request { Fresh = true }, changed);
        Assert.Equal("c", again.Selector("s")!.Chosen);
        Assert.Equal(0, again.Selector("s")!.Candidate("c")!.Crashes);
    }

    /// <summary>A new version of the timed loops measures again but runs no blacklisted candidate: a safe one keeps the
    /// GPU unusable.</summary>
    [Fact]
    public void ANewTimingVersionMeasuresAgainAndKeepsTheBlacklist()
    {
        static string Old(IKernelSelector s) => KernelSelectors.Stamp(s, timing: AdaptiveTiming.Version - 1);
        var s = new Fake("s", ["a", "b", "c"]);
        var bad = new Fake("bad", ["a", "b"]);
        KernelCalibration.Run(new CalibrationContext(null), Rx6800, Key, new KernelCalibration.Request(), _dir, _ => { }, Old, [s, bad]);
        for (int i = 0; i < KernelCalibration.MaxCrashes; i++)
        {
            Crash("s", "c");
            KernelStore.Load(Key, _dir);
        }
        var again = new Fake("s", ["a", "b", "c"]) { TimeFn = c => c == "c" ? 1e-6 : 1e-3 };
        Assert.True(KernelCalibration.NeedsWork(KernelStore.Read(Key, _dir), CalibrationMode.Auto, StampOf, [again]));
        KernelFile f = Run(new KernelCalibration.Request(), again);
        Assert.Equal(["a", "b"], again.Checked);
        Assert.DoesNotContain("c", again.Timed);
        Assert.Contains("b", again.Timed);
        Assert.Equal(CandidateStatus.Blacklisted, f.Selector("s")!.Candidate("c")!.Status);

        for (int i = 0; i < KernelCalibration.MaxCrashes; i++)
        {
            Crash("bad", "a");
            KernelStore.Load(Key, _dir);
        }
        var badAgain = new Fake("bad", ["a", "b"]);
        f = Run(new KernelCalibration.Request(), badAgain);
        Assert.Contains("does not run", f.Unusable);
        Assert.Empty(badAgain.Checked);
    }

    [Fact]
    public void TheCrashGuardLeavesALiveProcesssMarkerAlone()
    {
        var s = new Fake("s", ["a", "b"]);
        Run(new KernelCalibration.Request(), s);
        KernelFile f = KernelStore.Read(Key, _dir)!;
        f.Trying = TryingMarker.ForThisProcess("s", "b"); // another process calibrating right now
        KernelStore.Save(f, _dir);
        KernelFile loaded = KernelStore.Load(Key, _dir)!;
        Assert.NotNull(loaded.Trying);
        Assert.Equal(0, loaded.Selector("s")!.Candidate("b")!.Crashes);
    }

    [Fact]
    public void ACrashingSafeCandidateIsReportedAsCrashingNotWrong()
    {
        var s = new Fake("s", ["a", "b"]);
        Run(new KernelCalibration.Request { Mode = CalibrationMode.Quick }, s);
        var fresh = new Fake("s", ["a", "b"]) { VersionText = "2" };
        Run(new KernelCalibration.Request { BudgetSeconds = 0 }, fresh);
        for (int i = 0; i < KernelCalibration.MaxCrashes; i++)
        {
            Crash("s", "a");
            KernelStore.Load(Key, _dir);
        }
        var next = new Fake("s", ["a", "b"]) { VersionText = "3" };
        KernelFile f = Run(new KernelCalibration.Request(), next);
        Assert.Contains("does not run", f.Unusable);
        Assert.DoesNotContain("wrong", f.Unusable);
    }

    [Fact]
    public void AnotherProcesssCalibrationIsNotJoined()
    {
        var s = new Fake("s", ["a", "b"]);
        using var held = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var owner = new Thread(() =>
        {
            using IDisposable? l = KernelStore.Lock(Key, _dir);
            held.Set();
            release.Wait();
        });
        owner.Start();
        held.Wait();
        try
        {
            Assert.Throws<KernelCalibration.BusyException>(() => Run(new KernelCalibration.Request(), s));
            Assert.Empty(s.Checked);
        }
        finally
        {
            release.Set();
            owner.Join();
        }
        Assert.Equal(SelectorState.Measured, Run(new KernelCalibration.Request(), s).Selector("s")!.State);
    }

    [Fact]
    public void AWholeCalibrationKeepsOutAnotherCalibrationsCostModelAndKernelPaths()
    {
        static T OnOtherThread<T>(Func<T> f)
        {
            T result = default!;
            var t = new Thread(() => result = f());
            t.Start();
            t.Join();
            return result;
        }
        bool Free(Func<IDisposable?> take) => OnOtherThread(() =>
        {
            using IDisposable? l = take();
            return l is not null;
        });
        TimeSpan wait = TimeSpan.FromMilliseconds(50);
        IDisposable? all = CostCalibration.LockAll(null, 7, Key, _dir, TimeSpan.Zero);
        Assert.NotNull(all);
        try
        {
            // The kernel stage takes its lock again on the thread that holds them all (dllm calibrate).
            var s = new Fake("s", ["a", "b"]);
            Assert.Equal(SelectorState.Measured,
                Run(new KernelCalibration.Request { LockWait = TimeSpan.Zero }, s).Selector("s")!.State);
            // Another calibration waits for both: its cost model, its kernel paths and its reset of their file.
            Assert.False(Free(() => CostCalibration.Lock(null, 7, _dir, wait)));
            Assert.False(Free(() => KernelStore.Lock(Key, _dir, wait)));
            // Of another thread count too (the kernel-path file is per adapter), and it gives back the cost-model lock
            // it took.
            Assert.False(Free(() => CostCalibration.LockAll(null, 9, Key, _dir, wait)));
            Assert.True(Free(() => CostCalibration.Lock(null, 9, _dir, wait)));
        }
        finally
        {
            all!.Dispose();
        }
        Assert.True(Free(() => CostCalibration.LockAll(null, 7, Key, _dir, wait)));
        Assert.True(Free(() => KernelStore.Lock(Key, _dir, wait)));
    }

    [Fact]
    public void AMalformedFileReadsAsMissingOrIsNormalised()
    {
        Directory.CreateDirectory(_dir);
        var s = new Fake("s", ["a", "b"]);
        Run(new KernelCalibration.Request(), s);
        string path = KernelStore.PathFor(Key, _dir);
        string json = File.ReadAllText(path);
        File.WriteAllText(path, json.Replace("\"Candidates\": [", "\"Candidates\": null, \"X\": ["));
        KernelFile? f = KernelStore.Read(Key, _dir);
        Assert.NotNull(f);
        Assert.Empty(f!.Selector("s")!.Candidates);
        File.WriteAllText(path, "{\"Schema\": 5}");
        Assert.Null(KernelStore.Read(Key, _dir));
        Assert.Empty(Directory.GetFiles(_dir, "*.tmp"));
    }

    [Fact]
    public void ACacheFileLockKeepsOutOtherThreadsUntilReleased()
    {
        string path = Path.Combine(_dir, "locked.json");
        IDisposable? held = CacheFile.Lock(path);
        Assert.NotNull(held);
        bool TryOnOtherThread()
        {
            bool got = false;
            var t = new Thread(() =>
            {
                using IDisposable? other = CacheFile.Lock(path, TimeSpan.FromMilliseconds(50));
                got = other is not null;
            });
            t.Start();
            t.Join();
            return got;
        }
        Assert.False(TryOnOtherThread());
        held!.Dispose();
        Assert.True(TryOnOtherThread());
    }

    [Fact]
    public void ACacheFileIsReplacedOnceAReaderClosesIt()
    {
        string path = Path.Combine(_dir, "shared.json");
        CacheFile.WriteText(path, "one");
        var reader = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        var close = new Thread(() =>
        {
            Thread.Sleep(15);
            reader.Dispose();
        });
        close.Start();
        CacheFile.WriteText(path, "two"); // the first move fails while the reader has the file open
        close.Join();
        Assert.Equal("two", File.ReadAllText(path));
        Assert.Equal(["shared.json"], Directory.GetFiles(_dir).Select(Path.GetFileName));
    }
}
