using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Vortice.Direct3D12;

namespace DirectLLM.Tests;

/// <summary>The kernel-path selection framework without a device: resolution order, the per-adapter cache file
/// (source stamps, statuses, crash guard), the stages and budget, with fake selectors; the wave-reduction selector's
/// rules; parallel shader compiles.</summary>
public class KernelSelectionTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "dllm-kernels-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        try
        {
            Directory.Delete(_dir, recursive: true);
        }
        catch (DirectoryNotFoundException)
        {
        }
    }

    private const string Key = "Fake GPU [1002:73bf:00000000:c3] driver 1.2.3.4, DirectML 1.15.2";

    private static readonly DeviceCaps Rx6800 = new()
    {
        AdapterName = "AMD Radeon RX 6800",
        VendorId = DeviceCaps.Amd,
        WaveOps = true,
        WaveLaneCountMin = 32,
        WaveLaneCountMax = 64,
        TotalLaneCount = 3840,
        ShaderModel = ShaderModel.Model6_8,
    };

    /// <summary>A selector whose check, time and gate are functions; it counts its calls.</summary>
    private sealed class Fake(string id, string[] candidates, string safe = "a", string prior = "b") : IKernelSelector
    {
        public Func<string, CheckResult> CheckFn { get; init; } = _ => new CheckResult(true, 1e-7, null);
        public Func<string, double> TimeFn { get; init; } = _ => 1e-3;
        public Func<string, string?> GateFn { get; init; } = _ => null;
        public string DefaultCandidate { get; init; } = prior;
        public string VersionText { get; init; } = "1";
        public double Estimate { get; init; } = 0.01;
        public List<string> Checked { get; } = [];
        public List<string> Timed { get; } = [];
        public Action<CalibrationContext>? OnMeasure { get; init; }
        public Func<string, IEnumerable<KernelSpec>> KernelsFn { get; init; } = _ => [];

        public string Id => id;
        public string Description => "fake";
        public string Version => VersionText;
        public IReadOnlyList<string> Candidates => candidates;
        public string Safe => safe;
        public IReadOnlyList<string> ShaderFiles => [];
        public double Margin => 1.05;
        public double EstimatedSeconds => Estimate;
        public string? Gate(DeviceCaps caps, string candidate) => GateFn(candidate);
        public string Default(DeviceCaps caps) => DefaultCandidate;
        public string Prior(DeviceCaps caps) => PriorCandidate;
        private string PriorCandidate { get; } = prior;
        public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate) => KernelsFn(candidate);

        public CheckResult Check(CalibrationContext context, string candidate)
        {
            Checked.Add(candidate);
            return CheckFn(candidate);
        }

        public double Measure(CalibrationContext context, string candidate)
        {
            Timed.Add(candidate);
            OnMeasure?.Invoke(context);
            return TimeFn(candidate);
        }
    }

    private static string StampOf(IKernelSelector s) => KernelSelectors.Stamp(s);

    private GpuCalibration Run(KernelCalibration.Request request, params IKernelSelector[] selectors) =>
        KernelCalibration.Run(new CalibrationContext(null), Rx6800, Key, request, _dir, _ => { }, StampOf, selectors);

    private KernelTuning Resolve(TuningOptions tuning, IReadOnlyList<AdapterRow>? rows = null, params IKernelSelector[] selectors) =>
        KernelTuning.Resolve(Rx6800, Rx6800.AdapterName, "1002:73bf:00000000:c3", tuning, KernelStore.Read(Key, _dir),
            StampOf, selectors, rows ?? []);

    [Fact]
    public void ATimedCandidateReplacesThePriorOnlyWhenFasterByTheMargin()
    {
        var s = new Fake("s", ["a", "b", "c"]) { TimeFn = c => c switch { "a" => 2e-3, "b" => 1e-3, _ => 0.97e-3 } };
        GpuCalibration f = Run(new KernelCalibration.Request(), s);
        Assert.Equal("b", f.Selector("s")!.Chosen); // c is 3% faster: under the 5% margin
        Assert.Equal(SelectorState.Measured, f.Selector("s")!.State);
        Assert.Equal(CandidateStatus.Chosen, f.Selector("s")!.Candidate("b")!.Status);
        Assert.Equal(0.5, f.Selector("s")!.Candidate("a")!.Ratio!.Value, 6);
        KernelChoice choice = Resolve(new TuningOptions(), null, s).Choices.Single();
        Assert.Equal(("b", ChoiceSource.Measured), (choice.Candidate, choice.Source));
        Assert.Contains("the prior", choice.SourceText);

        var fast = new Fake("s", ["a", "b", "c"]) { TimeFn = c => c == "c" ? 0.8e-3 : 1e-3, VersionText = "2" };
        f = Run(new KernelCalibration.Request(), fast);
        Assert.Equal("c", f.Selector("s")!.Chosen);
        choice = Resolve(new TuningOptions(), null, fast).Choices.Single();
        Assert.Equal(("c", ChoiceSource.Measured), (choice.Candidate, choice.Source));
        Assert.Contains("1.25x over b", choice.SourceText);
    }

    [Fact]
    public void AWrongCandidateIsRejectedAndNeverChosen()
    {
        var s = new Fake("s", ["a", "b", "c"])
        {
            CheckFn = c => c == "c" ? CheckResult.Within(0.3, 1e-5, "x") : new CheckResult(true, 0, null),
            TimeFn = c => c == "c" ? 1e-6 : 1e-3,
        };
        GpuCalibration f = Run(new KernelCalibration.Request(), s);
        Assert.Equal(CandidateStatus.Rejected, f.Selector("s")!.Candidate("c")!.Status);
        Assert.Contains("wrong result", f.Selector("s")!.Candidate("c")!.Reason);
        Assert.DoesNotContain("c", s.Timed);
        Assert.Equal("b", f.Selector("s")!.Chosen);
        // A candidate that throws is retried at later loads (and not used meanwhile), rejected after the cap.
        var throws = new Fake("t", ["a", "b"]) { CheckFn = c => c == "b" ? throw new InvalidOperationException("no PSO") : new(true, 0, null) };
        f = Run(new KernelCalibration.Request(), throws);
        CandidateRecord b = f.Selector("t")!.Candidate("b")!;
        Assert.Equal((CandidateStatus.Pending, 1), (b.Status, b.Failures));
        Assert.Contains("threw", b.Reason);
        Assert.DoesNotContain("wrong", b.Reason);
        Assert.Equal(SelectorState.Pending, f.Selector("t")!.State);
        Assert.Equal(("a", ChoiceSource.OnlyCandidate),
            Resolve(new TuningOptions(), null, throws).Choices.Select(c => (c.Candidate, c.Source)).Single());
        for (int i = 1; i < KernelCalibration.MaxFailures; i++)
        {
            f = Run(new KernelCalibration.Request(), throws);
        }
        b = f.Selector("t")!.Candidate("b")!;
        Assert.Equal(CandidateStatus.Rejected, b.Status);
        Assert.Contains($"threw {KernelCalibration.MaxFailures} times", b.Reason);
        Assert.Equal("a", f.Selector("t")!.Chosen);
    }

    [Fact]
    public void AMeasurementThatThrowsKeepsTheCheckedCandidate()
    {
        bool busy = true;
        var s = new Fake("s", ["a", "b", "c"])
        {
            TimeFn = c => c == "c" ? throw new TimeoutException("GPU busy") : c == "b" && busy ? throw new TimeoutException("GPU busy") : 1e-3,
        };
        GpuCalibration f = Run(new KernelCalibration.Request(), s);
        Assert.Equal(CandidateStatus.Checked, f.Selector("s")!.Candidate("c")!.Status);
        Assert.Equal(SelectorState.Checked, f.Selector("s")!.State); // the prior could not be timed: measured again later
        Assert.True(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [s]));
        busy = false;
        f = Run(new KernelCalibration.Request(), s);
        Assert.Equal(SelectorState.Measured, f.Selector("s")!.State);
        Assert.Equal(CandidateStatus.Checked, f.Selector("s")!.Candidate("c")!.Status);
        Assert.Equal("b", f.Selector("s")!.Chosen);
    }

    [Fact]
    public void ThePriorIsTimedTwiceAndACandidateMustBeatItsFasterRun()
    {
        int priorRuns = 0;
        var s = new Fake("s", ["a", "b", "c"])
        {
            TimeFn = c => c switch { "b" => ++priorRuns == 1 ? 1.2e-3 : 0.98e-3, "c" => 1e-3, _ => 2e-3 },
        };
        GpuCalibration f = Run(new KernelCalibration.Request(), s);
        Assert.Equal(2, priorRuns);
        Assert.Equal("b", f.Selector("s")!.Chosen); // c beat the first run by 20% but not the second
        Assert.Equal(0.98e-3, f.Selector("s")!.Candidate("b")!.Seconds!.Value, 9);
    }
    [Fact]
    public void AFailingSafeCandidateMakesTheGpuUnusableUntilItsKernelsChange()
    {
        var s = new Fake("s", ["a", "b"]) { CheckFn = c => c == "a" ? CheckResult.Within(double.NaN, 1e-5, "x") : new(true, 0, null) };
        GpuCalibration f = Run(new KernelCalibration.Request(), s);
        Assert.Contains("wrong results", f.Unusable);
        Assert.Empty(s.Timed);
        Assert.NotNull(Resolve(new TuningOptions(), null, s).Unusable);
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [s]));
        // A kernel= key loads anyway, with a warning.
        KernelTuning forced = Resolve(new TuningOptions { Kernels = [new("s", "b")] }, null, s);
        Assert.Null(forced.Unusable);
        Assert.NotNull(forced.Warning);
        // New kernels: the verdict no longer stands, and the next calibration checks again.
        var fixedKernels = new Fake("s", ["a", "b"]) { VersionText = "2" };
        Assert.Null(Resolve(new TuningOptions(), null, fixedKernels).Unusable);
        Assert.True(KernelCalibration.NeedsWork(KernelStore.Read(Key, _dir), CalibrationMode.Auto, StampOf, [fixedKernels]));
        Assert.Null(Run(new KernelCalibration.Request(), fixedKernels).Unusable);
    }

    [Fact]
    public void ASafeCandidateThatThrowsIsRetriedAndNeverCalledWrong()
    {
        var s = new Fake("s", ["a", "b"]) { CheckFn = c => c == "a" ? throw new OutOfMemoryException("no VRAM") : new(true, 0, null) };
        GpuCalibration f = Run(new KernelCalibration.Request(), s);
        Assert.Null(f.Unusable);
        Assert.Equal(SelectorState.Pending, f.Selector("s")!.State);
        for (int i = 1; i < KernelCalibration.MaxFailures; i++)
        {
            f = Run(new KernelCalibration.Request(), s);
        }
        Assert.Contains("does not run", f.Unusable);
        Assert.DoesNotContain("wrong", f.Unusable);
    }

    [Fact]
    public void ASelectorOverTheBudgetStaysPendingAndTheNextLoadContinues()
    {
        var s = new Fake("s", ["a", "b", "c"]) { TimeFn = c => c == "c" ? 0.5e-3 : 1e-3 };
        GpuCalibration f = Run(new KernelCalibration.Request { BudgetSeconds = 0 }, s);
        Assert.Equal(SelectorState.Checked, f.Selector("s")!.State); // stage 1 ran: the prior is checked
        Assert.Equal(["a", "b"], s.Checked);
        Assert.Empty(s.Timed);
        KernelChoice pending = Resolve(new TuningOptions(), null, s).Choices.Single();
        Assert.Equal(("b", ChoiceSource.Prior), (pending.Candidate, pending.Source));
        Assert.Contains("not timed yet", pending.SourceText);
        Assert.True(KernelCalibration.NeedsWork(KernelStore.Read(Key, _dir), CalibrationMode.Auto, StampOf, [s]));
        Assert.False(KernelCalibration.NeedsWork(KernelStore.Read(Key, _dir), CalibrationMode.Quick, StampOf, [s]));

        f = Run(new KernelCalibration.Request(), s);
        Assert.Equal("c", f.Selector("s")!.Chosen);
        Assert.Equal(["a", "b", "c"], s.Checked); // a and b were not checked again
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [s]));

        // The first selector of a load runs even when its estimate exceeds the whole budget; the next waits.
        var t = new Fake("t", ["a", "b"]) { Estimate = 1000 };
        var u = new Fake("u", ["a", "b"]) { Estimate = 1000 };
        f = Run(new KernelCalibration.Request(), t, u);
        Assert.Equal((SelectorState.Measured, SelectorState.Checked), (f.Selector("t")!.State, f.Selector("u")!.State));
        Assert.Equal(SelectorState.Measured, Run(new KernelCalibration.Request(), t, u).Selector("u")!.State);
        // Full ignores the budget; quick stops after stage 1; off does nothing.
        var v = new Fake("v", ["a", "b"]) { Estimate = 1000 };
        var w = new Fake("w", ["a", "b"]) { Estimate = 1000 };
        f = Run(new KernelCalibration.Request { Mode = CalibrationMode.Full }, v, w);
        Assert.Equal((SelectorState.Measured, SelectorState.Measured), (f.Selector("v")!.State, f.Selector("w")!.State));
        Assert.False(KernelCalibration.NeedsWork(null, CalibrationMode.Off, StampOf, [t]));
        var q = new Fake("q", ["a", "b"]);
        Assert.Equal(SelectorState.Checked, Run(new KernelCalibration.Request { Mode = CalibrationMode.Quick }, q).Selector("q")!.State);
        Assert.Empty(q.Timed);
    }

    [Fact]
    public void ASourceChangeMeasuresThatSelectorAgainOnly()
    {
        var s = new Fake("s", ["a", "b"]);
        var t = new Fake("t", ["a", "b"]);
        Run(new KernelCalibration.Request(), s, t);
        var s2 = new Fake("s", ["a", "b"]) { VersionText = "2" };
        Assert.NotEqual(StampOf(s), StampOf(s2));
        Assert.True(KernelCalibration.NeedsWork(KernelStore.Read(Key, _dir), CalibrationMode.Auto, StampOf, [s2, t]));
        // The stale record is not used: the prior until measured again.
        Assert.Equal(ChoiceSource.Prior, Resolve(new TuningOptions(), null, s2).Choices.Single().Source);
        var t2 = new Fake("t", ["a", "b"]);
        Run(new KernelCalibration.Request(), s2, t2);
        Assert.NotEmpty(s2.Checked);
        Assert.Empty(t2.Checked);
        // The stamp also covers the shader sources.
        var hlsl = new Fake("h", ["a"]);
        Assert.NotEqual(KernelSelectors.Stamp(new WaveReductionSelector(), _ => "x"),
            KernelSelectors.Stamp(new WaveReductionSelector(), _ => "y"));
        Assert.Equal(KernelSelectors.Stamp(hlsl, _ => "x"), KernelSelectors.Stamp(hlsl, _ => "y")); // no shader files
    }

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
        GpuCalibration f = KernelStore.Read(Key, _dir)!;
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
        GpuCalibration? loaded = KernelStore.Load(Key, _dir, log.Add);
        Assert.Equal((CandidateStatus.Measured, 1), (loaded!.Selector("s")!.Candidate("c")!.Status, loaded.Selector("s")!.Candidate("c")!.Crashes));
        Assert.Null(loaded.Trying);
        Assert.Contains(log, l => l.Contains("trying it again"));
        Crash("s", "c");
        loaded = KernelStore.Load(Key, _dir, log.Add);
        Assert.Equal(CandidateStatus.Blacklisted, loaded!.Selector("s")!.Candidate("c")!.Status);
        Assert.Contains(log, l => l.Contains("blacklisted"));
        var changed = new Fake("s", ["a", "b", "c"]) { VersionText = "3", TimeFn = c => c == "c" ? 1e-6 : 1e-3 };
        GpuCalibration again = Run(new KernelCalibration.Request(), changed);
        Assert.Equal(CandidateStatus.Blacklisted, again.Selector("s")!.Candidate("c")!.Status);
        Assert.DoesNotContain("c", changed.Checked);
        Assert.Equal("b", again.Selector("s")!.Chosen);
        Assert.Equal("b", Resolve(new TuningOptions(), null, changed).Choices.Single().Candidate);

        // `dllm calibrate` (fresh) tries it once more.
        again = Run(new KernelCalibration.Request { Fresh = true }, changed);
        Assert.Equal("c", again.Selector("s")!.Chosen);
        Assert.Equal(0, again.Selector("s")!.Candidate("c")!.Crashes);
    }

    [Fact]
    public void TheCrashGuardLeavesALiveProcesssMarkerAlone()
    {
        var s = new Fake("s", ["a", "b"]);
        Run(new KernelCalibration.Request(), s);
        GpuCalibration f = KernelStore.Read(Key, _dir)!;
        f.Trying = TryingMarker.ForThisProcess("s", "b"); // another process calibrating right now
        KernelStore.Save(f, _dir);
        GpuCalibration loaded = KernelStore.Load(Key, _dir)!;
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
        GpuCalibration f = Run(new KernelCalibration.Request(), next);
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
    public void AMalformedFileReadsAsMissingOrIsNormalised()
    {
        Directory.CreateDirectory(_dir);
        var s = new Fake("s", ["a", "b"]);
        Run(new KernelCalibration.Request(), s);
        string path = KernelStore.PathFor(Key, _dir);
        string json = File.ReadAllText(path);
        File.WriteAllText(path, json.Replace("\"Candidates\": [", "\"Candidates\": null, \"X\": ["));
        GpuCalibration? f = KernelStore.Read(Key, _dir);
        Assert.NotNull(f);
        Assert.Empty(f!.Selector("s")!.Candidates);
        File.WriteAllText(path, "{\"Schema\": 5}");
        Assert.Null(KernelStore.Read(Key, _dir));
        Assert.Empty(Directory.GetFiles(_dir, "*.tmp"));
    }

    [Fact]
    public void ResolutionOrderIsKeyThenMeasurementThenRowThenPriorThenDefault()
    {
        var s = new Fake("s", ["a", "b", "c", "d"]) { DefaultCandidate = "d", GateFn = c => c == "c" ? "needs shader model 9.9" : null };
        // Nothing measured: the prior.
        Assert.Equal(("b", ChoiceSource.Prior), One(Resolve(new TuningOptions(), null, s)));
        // An adapter row beats the prior.
        AdapterRow[] rows = [new("RX 6800") { Kernels = new Dictionary<string, string> { ["s"] = "a" } }];
        Assert.Equal(("a", ChoiceSource.AdapterRow), One(Resolve(new TuningOptions(), rows, s)));
        // kernel=default and kernel=s:x.
        Assert.Equal(("d", ChoiceSource.Defaults), One(Resolve(new TuningOptions { KernelDefaults = true }, rows, s)));
        Assert.Equal(("a", ChoiceSource.Forced), One(Resolve(new TuningOptions { Kernels = [new("s", "a")], KernelDefaults = true }, rows, s)));
        ArgumentException e = Assert.Throws<ArgumentException>(() => Resolve(new TuningOptions { Kernels = [new("s", "c")] }, rows, s));
        Assert.Contains("shader model 9.9", e.Message);
        // A measurement beats the row.
        var timed = new Fake("s", ["a", "b", "c", "d"]) { DefaultCandidate = "d", GateFn = s.GateFn, TimeFn = c => c == "d" ? 0.5e-3 : 1e-3 };
        Run(new KernelCalibration.Request(), timed);
        Assert.Equal(("d", ChoiceSource.Measured), One(Resolve(new TuningOptions(), rows, timed)));
        Assert.Equal(CandidateStatus.Gated, KernelStore.Read(Key, _dir)!.Selector("s")!.Candidate("c")!.Status);
        // A rejected prior falls to the default.
        var badPrior = new Fake("p", ["a", "b", "d"]) { DefaultCandidate = "d", CheckFn = c => new CheckResult(c != "b", 0, c == "b" ? "wrong" : null) };
        Run(new KernelCalibration.Request { BudgetSeconds = 0 }, badPrior);
        Assert.Equal("a", KernelStore.Read(Key, _dir)!.Selector("p")!.Chosen); // stage 1 fell back to the safe one
        Assert.Equal(("d", ChoiceSource.Default), One(Resolve(new TuningOptions(), [], badPrior)));
        Assert.Contains("  p ", string.Join("\n", Resolve(new TuningOptions(), [], badPrior).Lines()));

        static (string, ChoiceSource) One(KernelTuning t) => (t.Choices.Single().Candidate, t.Choices.Single().Source);
    }

    [Fact]
    public void TheTableListsEveryCandidate()
    {
        var s = new Fake("s", ["a", "b", "c"]) { GateFn = c => c == "c" ? "no lanes" : null };
        GpuCalibration f = Run(new KernelCalibration.Request(), s);
        string[] lines = KernelCalibration.Table(f, [s]).ToArray();
        Assert.StartsWith("s: b (measured", lines[0]);
        Assert.Contains(lines, l => l.Contains("gated") && l.Contains("no lanes"));
        Assert.Contains(lines, l => l.TrimStart().StartsWith("b ", StringComparison.Ordinal) && l.Contains("chosen") && l.Contains("1000.0 us"));
        Assert.Contains("\"Status\": \"Gated\"", KernelStore.ToJson(f));
        Assert.True(KernelStore.Delete(Key, _dir));
        Assert.Null(KernelStore.Read(Key, _dir));
    }

    [Fact]
    public void WaveReductionKeepsTheRoundZeroChoiceAsDefaultAndPrior()
    {
        var w = new WaveReductionSelector();
        Assert.Equal("wave32", w.Default(Rx6800));
        Assert.Equal("wave32", w.Prior(Rx6800));
        Assert.All(w.Candidates, c => Assert.Null(w.Gate(Rx6800, c)));
        DeviceCaps warp = Rx6800 with { VendorId = DeviceCaps.Microsoft, Software = true, WaveLaneCountMin = 4, WaveLaneCountMax = 4 };
        Assert.Equal("tree", w.Default(warp));
        Assert.NotNull(w.Gate(warp, "wave32"));
        DeviceCaps arc = Rx6800 with { VendorId = DeviceCaps.Intel, WaveLaneCountMin = 8, WaveLaneCountMax = 32 };
        Assert.Equal("tree", w.Prior(arc)); // llama.cpp's evidence against pinning on Intel
        // The RX 6800 with nothing measured resolves to today's value.
        KernelTuning t = KernelTuning.Resolve(Rx6800, Rx6800.AdapterName, "1002:73bf:00000000:c3", new TuningOptions(), null,
            s => KernelSelectors.Stamp(s));
        Assert.Equal(WaveReduction.Wave32, t.WaveReduction);
        Assert.Equal(WaveReduction.Wave64, KernelTuning.Resolve(Rx6800, "x", "x",
            DebugKeys.Apply(["kernel=wave-reduction:wave64"]), null, s => KernelSelectors.Stamp(s)).WaveReduction);
        Assert.Throws<ArgumentException>(() => KernelTuning.Resolve(warp, "x", "x",
            DebugKeys.Apply(["kernel=wave-reduction:wave32"]), null, s => KernelSelectors.Stamp(s)));
    }

    [Fact]
    public void Int8GemmKeepsTheShaderModelRuleAsDefaultAndPrior()
    {
        Assert.Equal(["gemm-q4k", "gemm-q6k", "gemm-q8"], Int8GemmSelector.All.Select(s => s.Id));
        foreach (Int8GemmSelector s in Int8GemmSelector.All)
        {
            Assert.Equal("int8", s.Default(Rx6800));
            Assert.Equal("int8", s.Prior(Rx6800));
            Assert.Equal("fp32", s.Safe);
            Assert.All(s.Candidates, c => Assert.Null(s.Gate(Rx6800, c)));
            DeviceCaps sm62 = Rx6800 with { ShaderModel = ShaderModel.Model6_2 };
            Assert.Contains("shader model 6.4", s.Gate(sm62, "int8"));
            Assert.Equal("fp32", s.Default(sm62));
            Assert.All(s.Types, t => Assert.Equal(s.Class, GpuKernels.ClassOf(t)));
        }
        Assert.Equal(Int8GemmClass.None, GpuKernels.ClassOf(Gguf.GgmlType.F16));
        Assert.All(Enum.GetValues<Gguf.GgmlType>().Where(GpuKernels.SupportsInt8Gemm),
            t => Assert.NotEqual(Int8GemmClass.None, GpuKernels.ClassOf(t)));
        // Nothing measured on the RX 6800: int8 everywhere, the planner's GEMM rate unchanged.
        KernelTuning t = KernelTuning.Resolve(Rx6800, Rx6800.AdapterName, "1002:73bf:00000000:c3", new TuningOptions(), null,
            s => KernelSelectors.Stamp(s));
        Assert.Equal(Int8GemmClass.All, t.Int8GemmClasses);
        Assert.Equal(1.0, t.GemmPathScale);
        Assert.Equal(Int8GemmClass.All, KernelTuning.None.Int8GemmClasses);
        // A class forced to fp32 leaves the others on int8; fp32 on the K-quants lowers the planner's rate.
        t = KernelTuning.Resolve(Rx6800, "x", "x", DebugKeys.Apply(["kernel=gemm-q6k:fp32", "kernel=gemm-q4k:fp32"]), null,
            s => KernelSelectors.Stamp(s));
        Assert.Equal(Int8GemmClass.Block32, t.Int8GemmClasses);
        Assert.Equal(1 / KernelTuning.Rx6800Int8Speedup, t.GemmPathScale, 9);
    }

    [Fact]
    public void TheGemmPathScaleDependsOnlyOnTheChosenPath()
    {
        KernelTuning Measured(string candidate, double? speedup) => new()
        {
            Choices = [new KernelChoice("gemm-q4k", candidate, ChoiceSource.Measured, "") { SpeedOverSafe = speedup }],
        };
        // A measured int8 speed-up does not move the plan (the same before and after the calibration).
        Assert.Equal(1, Measured("int8", 2).GemmPathScale);
        Assert.Equal(1, Measured("int8", null).GemmPathScale);
        Assert.Equal(1 / KernelTuning.Rx6800Int8Speedup, Measured("fp32", 1).GemmPathScale, 9);
        var m = new CostModel { GpuGemmFlops = 8e12, GpuGemmPathScale = 0.5 };
        Assert.Equal(4e12, m.GpuMatmulFlops);
        Assert.Equal(CostModel.DefaultGpuGemmFlops, new CostModel().GpuMatmulFlops);
        Assert.DoesNotContain("PathScale", System.Text.Json.JsonSerializer.Serialize(m));
    }

    [Fact]
    public void AMeasuredChoiceCarriesItsSpeedOverTheSafeCandidate()
    {
        int safeRuns = 0;
        var s = new Fake("s", ["a", "b"]) { TimeFn = c => c == "a" ? ++safeRuns == 1 ? 3.5e-3 : 3e-3 : 1e-3 };
        Run(new KernelCalibration.Request(), s);
        Assert.Equal(2, safeRuns); // the safe candidate is timed twice too, its faster run kept
        KernelChoice c = Resolve(new TuningOptions(), null, s).Choices.Single();
        Assert.Equal("b", c.Candidate);
        Assert.Equal(3, c.SpeedOverSafe!.Value, 6);
        var wild = new Fake("w", ["a", "b"]) { TimeFn = c => c == "a" ? 100e-3 : 1e-3 };
        Run(new KernelCalibration.Request(), wild);
        Assert.Equal(KernelChoice.MaxSpeedOverSafe, Resolve(new TuningOptions(), null, wild).Choices.Single().SpeedOverSafe);
        Assert.Null(Resolve(new TuningOptions { Kernels = [new("s", "b")] }, null, s).Choices.Single().SpeedOverSafe);
    }

    [Fact]
    public void Int8GemmCheckDataIsValid()
    {
        var rng = new Random(5);
        foreach (Gguf.GgmlType type in Int8GemmSelector.All.SelectMany(s => s.Types))
        {
            byte[] w = Int8GemmSelector.Weights(type, 512, 3, rng);
            float[] row = Quant.Dequant.Row(type, w, 512);
            Assert.All(row, v => Assert.True(float.IsFinite(v) && Math.Abs(v) < 100, $"{type}: {v}"));
        }
        float[] x = Int8GemmSelector.GridActivations(512, 256, rng);
        for (int b = 0; b < 2; b++)
        {
            float max = x.Skip(b * 256).Take(256).Max(Math.Abs);
            float d = max / 127;
            Assert.All(x.Skip(b * 256).Take(256), v => Assert.Equal(Math.Round(v / d), v / d, 3));
        }
    }

    [Fact]
    public void GdnLanesKeepsFourAsDefaultAndPrior()
    {
        var g = new GdnLanesSelector();
        Assert.Equal("lanes4", g.Default(Rx6800));
        Assert.Equal("lanes4", g.Prior(Rx6800));
        Assert.Equal("lanes4", g.Safe);
        Assert.Equal([2, 4, 8], g.Candidates.Select(GdnLanesSelector.ToLanes));
        Assert.Equal(4, KernelTuning.Resolve(Rx6800, "x", "x", new TuningOptions(), null, s => KernelSelectors.Stamp(s)).GdnLanes);
        Assert.Equal(8, KernelTuning.Resolve(Rx6800, "x", "x", DebugKeys.Apply(["kernel=gdn-lanes:lanes8"]), null,
            s => KernelSelectors.Stamp(s)).GdnLanes);
        Assert.Null(KernelTuning.None.GdnLanes);
    }

    [Fact]
    public void WeightBuffersStageOnDiscreteCardsAndMayGoDirectOnUma()
    {
        var w = new WeightBufferSelector();
        DeviceCaps igpu = Rx6800 with { AdapterName = "AMD Radeon(TM) Graphics", Uma = true };
        DeviceCaps coherent = igpu with { CacheCoherentUma = true };
        Assert.Equal("staging", w.Safe);
        Assert.Equal("staging", w.Default(Rx6800));
        Assert.Equal("staging", w.Prior(Rx6800));
        Assert.Equal("staging", w.Prior(coherent));
        Assert.Contains("UMA", w.Gate(Rx6800, "direct"));
        Assert.Null(w.Gate(igpu, "direct"));
        Assert.Equal(GpuBufferKind.Device, WeightBufferSelector.KindOf("staging", coherent));
        Assert.Equal(GpuBufferKind.HostVisible, WeightBufferSelector.KindOf("direct", igpu));
        Assert.Equal(GpuBufferKind.HostCached, WeightBufferSelector.KindOf("direct", coherent));

        // The RX 6800 runs one candidate; a UMA adapter starts on the prior; the key forces direct only where it runs.
        KernelTuning discrete = KernelTuning.Resolve(Rx6800, "x", "x", new TuningOptions(), null, s => KernelSelectors.Stamp(s));
        Assert.Equal("staging", discrete.WeightBuffers);
        Assert.Equal(ChoiceSource.OnlyCandidate, discrete.Choices.Single(c => c.Selector == "weight-buffers").Source);
        Assert.Equal("staging", KernelTuning.Resolve(coherent, "x", "x", new TuningOptions(), null, s => KernelSelectors.Stamp(s)).WeightBuffers);
        TuningOptions direct = DebugKeys.Apply(["kernel=weight-buffers:direct"]);
        Assert.Equal("direct", KernelTuning.Resolve(coherent, "x", "x", direct, null, s => KernelSelectors.Stamp(s)).WeightBuffers);
        Assert.Throws<ArgumentException>(() => KernelTuning.Resolve(Rx6800, "x", "x", direct, null, s => KernelSelectors.Stamp(s)));
        Assert.Equal("staging", KernelTuning.None.WeightBuffers);

        // WARP reports cache-coherent UMA: direct is never chosen there, but the key still forces it (the WARP tests).
        DeviceCaps warp = coherent with { AdapterName = "Microsoft Basic Render Driver", Software = true };
        Assert.Contains("software", w.Gate(warp, "direct"));
        Assert.Null(w.ForceGate(warp, "direct"));
        KernelTuning onWarp = KernelTuning.Resolve(warp, "x", "x", new TuningOptions(), null, s => KernelSelectors.Stamp(s));
        Assert.Equal(ChoiceSource.OnlyCandidate, onWarp.Choices.Single(c => c.Selector == "weight-buffers").Source);
        Assert.Equal("direct", KernelTuning.Resolve(warp, "x", "x", direct, null, s => KernelSelectors.Stamp(s)).WeightBuffers);
    }

    [Fact]
    public void SingleDispatchTimestampsAreTrustedUnlessMeasuredOff()
    {
        Assert.True(new CostModel().SingleDispatchTimestamps);
        Assert.True(new CostModel { TimestampError = 0.05 }.SingleDispatchTimestamps);
        Assert.False(new CostModel { TimestampError = 0.5 }.SingleDispatchTimestamps);
        string json = System.Text.Json.JsonSerializer.Serialize(new CostModel());
        Assert.Null(System.Text.Json.JsonSerializer.Deserialize<CostModel>(json)!.TimestampError);
    }

    [Fact]
    public void EveryCandidatesKernelsCompileInParallelIntoTheCache()
    {
        var compiler = new ShaderCompiler(cacheDirectory: _dir);
        KernelSpec[] specs = KernelSelectors.All
            .SelectMany(s => s.Candidates.SelectMany(c => s.Kernels(Rx6800, c))).ToArray();
        Assert.NotEmpty(specs);
        int compiled = compiler.Precompile(specs, threads: 4);
        Assert.Equal(specs.Distinct().Count(), compiled);
        Assert.Equal(0, compiler.Precompile(specs, threads: 4)); // all cached now
        foreach (KernelSpec k in specs)
        {
            Assert.True(compiler.CompileShader(k.File, k.EntryPoint, k.Profile, k.Defines).FromCache);
        }
    }

    [Fact]
    public void APrecompileSkipsKernelsThatCannotCompile()
    {
        var compiler = new ShaderCompiler(cacheDirectory: _dir);
        KernelSpec good = KernelSelectors.All.SelectMany(s => s.Candidates.SelectMany(c => s.Kernels(Rx6800, c)))
            .OrderBy(k => k.CompileCost).First();
        Assert.Equal(1, compiler.Precompile([new KernelSpec("no-such-kernel.hlsl"), good], threads: 2));
        Assert.True(compiler.CompileShader(good.File, good.EntryPoint, good.Profile, good.Defines).FromCache);
        Assert.Throws<FileNotFoundException>(() => compiler.CompileShader("no-such-kernel.hlsl"));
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

    /// <summary>Records when it is made and disposed.</summary>
    private sealed class Tracked(string name, List<string> log) : IDisposable
    {
        public string Name { get; } = Track(name, log);

        private static string Track(string name, List<string> log)
        {
            log.Add("make " + name);
            return name;
        }

        public void Dispose() => log.Add("dispose " + Name);
    }

    [Fact]
    public void AWorkloadIsBuiltOncePerSelectorAndReleasedBeforeTheNext()
    {
        var log = new List<string>();
        Fake Make(string id) => new(id, ["a", "b", "c"])
        {
            OnMeasure = context => Assert.Equal(id, context.Shared(id, () => new Tracked(id, log)).Name),
        };
        Fake s1 = Make("s1"), s2 = Make("s2");
        Run(new KernelCalibration.Request(), s1, s2);
        // a, b, c, then the prior (b) again and the safe candidate (a) again: one workload for the five.
        Assert.Equal(5, s1.Timed.Count);
        Assert.Equal(["make s1", "dispose s1", "make s2", "dispose s2"], log);
    }

    [Fact]
    public void OnlySelectorsWithWorkLeftAreCompiledAhead()
    {
        static KernelSpec Spec(string id, string c) => new($"{id}.hlsl", new Dictionary<string, string> { ["C"] = c });
        Fake Make(string id, string version = "1") => new(id, ["a", "b", "c"])
        {
            KernelsFn = c => [Spec(id, c)],
            GateFn = c => c == "c" ? "no" : null,
            CheckFn = c => c == "b" && id == "s1" ? CheckResult.Within(1, 1e-5, "x") : new CheckResult(true, 0, null),
            VersionText = version,
        };
        Fake s1 = Make("s1"), s2 = Make("s2");
        // Nothing measured yet: every runnable candidate (c is gated).
        Assert.Equal([Spec("s1", "a"), Spec("s1", "b"), Spec("s2", "a"), Spec("s2", "b")],
            KernelCalibration.KernelsToCompile(Rx6800, [s1, s2], null, StampOf));
        GpuCalibration f = Run(new KernelCalibration.Request(), s1, s2);
        Assert.Empty(KernelCalibration.KernelsToCompile(Rx6800, [s1, s2], f, StampOf));
        // A changed selector compiles again, without its rejected candidates; a pending one too.
        Fake s1Changed = Make("s1", "2");
        f.Selector("s2")!.State = SelectorState.Checked;
        Assert.Equal([Spec("s1", "a"), Spec("s2", "a"), Spec("s2", "b")],
            KernelCalibration.KernelsToCompile(Rx6800, [s1Changed, s2], f, StampOf).ToArray()
                .Where(k => k.File != "s1.hlsl" || k.Defines!["C"] != "b"));
        Assert.Contains(Spec("s1", "b"), KernelCalibration.KernelsToCompile(Rx6800, [s1Changed], null, StampOf));
        Assert.DoesNotContain(Spec("s1", "b"), KernelCalibration.KernelsToCompile(Rx6800, [s1Changed], f, StampOf));
    }

    [Fact]
    public void PrecompileStartsWithTheLongestKernels()
    {
        // The 128 x 128 fp32 GEMM tiles compile about 3x longer than a 64 x 64 one, the attention tiles about 2x.
        KernelSpec[] specs = KernelSelectors.All.SelectMany(s => s.Candidates.SelectMany(c => s.Kernels(Rx6800, c)))
            .Distinct().OrderByDescending(k => k.CompileCost).ToArray();
        Assert.Equal("gemm.hlsl", specs[0].File);
        Assert.Equal("128", specs[0].Defines!["BM"]);
        Assert.True(specs[^1].CompileCost <= 1);
        // The cost is not part of a kernel's identity.
        Assert.Equal(new KernelSpec("x.hlsl"), new KernelSpec("x.hlsl", CompileCost: 4));
    }

    [Fact]
    public void AdapterRowsCarryKernelChoices()
    {
        AdapterRow[] rows =
        [
            new("pci:8086") { Kernels = new Dictionary<string, string> { ["s"] = "tree" } },
            new("Arc A770") { Kernels = new Dictionary<string, string> { ["s"] = "wave32" } },
        ];
        Assert.Equal("wave32", AdapterDefaults.KernelFor("s", "Intel(R) Arc(TM) A770 Graphics", "8086:56a0", rows));
        Assert.Equal("tree", AdapterDefaults.KernelFor("s", "Intel(R) Arc(TM) A380 Graphics", "8086:56a5", rows));
        Assert.Null(AdapterDefaults.KernelFor("other", "Intel(R) Arc(TM) A770 Graphics", "8086:56a0", rows));
    }
}
