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
        public IEnumerable<KernelSpec> Kernels(DeviceCaps caps, string candidate) => [];

        public CheckResult Check(CalibrationContext context, string candidate)
        {
            Checked.Add(candidate);
            return CheckFn(candidate);
        }

        public double Measure(CalibrationContext context, string candidate)
        {
            Timed.Add(candidate);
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
        // A candidate that throws is rejected too.
        var throws = new Fake("t", ["a", "b"]) { CheckFn = c => c == "b" ? throw new InvalidOperationException("no PSO") : new(true, 0, null) };
        f = Run(new KernelCalibration.Request(), throws);
        Assert.Equal(CandidateStatus.Rejected, f.Selector("t")!.Candidate("b")!.Status);
        Assert.Equal(("a", ChoiceSource.OnlyCandidate),
            Resolve(new TuningOptions(), null, throws).Choices.Select(c => (c.Candidate, c.Source)).Single());
    }

    [Fact]
    public void AFailingSafeCandidateMakesTheGpuUnusable()
    {
        var s = new Fake("s", ["a", "b"]) { CheckFn = c => c == "a" ? CheckResult.Within(double.NaN, 1e-5, "x") : new(true, 0, null) };
        GpuCalibration f = Run(new KernelCalibration.Request(), s);
        Assert.NotNull(f.Unusable);
        Assert.Empty(s.Timed);
        Assert.NotNull(Resolve(new TuningOptions(), null, s).Unusable);
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [s]));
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

        // Full ignores the budget; quick stops after stage 1; off does nothing.
        var t = new Fake("t", ["a", "b"]) { Estimate = 1000 };
        Assert.Equal(SelectorState.Checked, Run(new KernelCalibration.Request(), t).Selector("t")!.State);
        Assert.Equal(SelectorState.Measured, Run(new KernelCalibration.Request { Mode = CalibrationMode.Full }, t).Selector("t")!.State);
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

    [Fact]
    public void TheCrashGuardBlacklistsTheCandidateAProcessDiedIn()
    {
        string? seen = null;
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
        Assert.Equal("s/c", seen);
        Assert.Null(KernelStore.Read(Key, _dir)!.Trying);

        // A process that died in s/c left the marker: the next start blacklists c, whatever the stamp.
        GpuCalibration f = KernelStore.Read(Key, _dir)!;
        f.Trying = "s/c";
        KernelStore.Save(f, _dir);
        var excluded = new Fake("s", ["a", "b", "c"]) { TimeFn = c => c == "c" ? 1e-6 : 1e-3 };
        Assert.Equal("b", Resolve(new TuningOptions(), null, excluded).Choices.Single().Candidate); // excluded before the next calibration
        var log = new List<string>();
        GpuCalibration? loaded = KernelStore.Load(Key, _dir, log.Add);
        Assert.Equal(CandidateStatus.Blacklisted, loaded!.Selector("s")!.Candidate("c")!.Status);
        Assert.Contains(log, l => l.Contains("blacklisted"));
        var changed = new Fake("s", ["a", "b", "c"]) { VersionText = "3", TimeFn = c => c == "c" ? 1e-6 : 1e-3 };
        GpuCalibration again = Run(new KernelCalibration.Request(), changed);
        Assert.Equal(CandidateStatus.Blacklisted, again.Selector("s")!.Candidate("c")!.Status);
        Assert.DoesNotContain("c", changed.Checked);
        Assert.Equal("b", again.Selector("s")!.Chosen);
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
