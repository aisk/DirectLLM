using DirectLLM.Gpu;
using DirectLLM.Runtime;
using DirectLLM.Runtime.Selection;
using Vortice.Direct3D12;

namespace DirectLLM.Tests;

/// <summary>The kernel-path selection framework without a device, with fake selectors: the stages, budget and
/// margins of a calibration, source stamps, and the resolution order.</summary>
[Collection(KernelSelectionHarness.Collection)]
public class KernelSelectionTests : KernelSelectionHarness
{
    [Fact]
    public void ATimedCandidateReplacesThePriorOnlyWhenFasterByTheMargin()
    {
        var s = new Fake("s", ["a", "b", "c"]) { TimeFn = c => c switch { "a" => 2e-3, "b" => 1e-3, _ => 0.97e-3 } };
        KernelFile f = Run(new KernelCalibration.Request(), s);
        Assert.Equal("b", f.Selector("s")!.Chosen); // c is 3% faster: under the 5% margin
        Assert.Equal(SelectorState.Measured, f.Selector("s")!.State);
        Assert.Equal(CandidateStatus.Chosen, f.Selector("s")!.Candidate("b")!.Status);
        Assert.Equal(0.5, f.Selector("s")!.Candidate("a")!.Ratio!.Value, 6);
        KernelChoice choice = Resolve(new DebugOptions(), null, s).Choices.Single();
        Assert.Equal(("b", ChoiceSource.Measured), (choice.Candidate, choice.Source));
        Assert.Contains("the prior", choice.SourceText);

        var fast = new Fake("s", ["a", "b", "c"]) { TimeFn = c => c == "c" ? 0.8e-3 : 1e-3, VersionText = "2" };
        f = Run(new KernelCalibration.Request(), fast);
        Assert.Equal("c", f.Selector("s")!.Chosen);
        choice = Resolve(new DebugOptions(), null, fast).Choices.Single();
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
        KernelFile f = Run(new KernelCalibration.Request(), s);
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
            Resolve(new DebugOptions(), null, throws).Choices.Select(c => (c.Candidate, c.Source)).Single());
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
        KernelFile f = Run(new KernelCalibration.Request(), s);
        Assert.Equal(CandidateStatus.Checked, f.Selector("s")!.Candidate("c")!.Status);
        Assert.Equal(SelectorState.Checked, f.Selector("s")!.State); // the prior could not be timed: measured again later
        Assert.True(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [s]));
        busy = false;
        f = Run(new KernelCalibration.Request(), s);
        Assert.Equal(SelectorState.Measured, f.Selector("s")!.State);
        Assert.Equal(CandidateStatus.Checked, f.Selector("s")!.Candidate("c")!.Status);
        Assert.Equal("b", f.Selector("s")!.Chosen);
    }

    /// <summary>A fresh calibration of the same kernels does not time again a candidate the last one found far slower
    /// than the prior (<see cref="IKernelSelector.SkipBelowRatio"/>); new kernels time it again.</summary>
    [Fact]
    public void AFarSlowerCandidateIsNotTimedAgainForTheSameKernels()
    {
        Fake Make(string version) => new("s", ["a", "b", "c"])
        {
            TimeFn = c => c == "c" ? 3e-3 : 1e-3, SkipBelow = 0.5, VersionText = version,
        };
        KernelFile f = Run(new KernelCalibration.Request(), Make("1"));
        Assert.Equal(CandidateStatus.Measured, f.Selector("s")!.Candidate("c")!.Status);

        Fake again = Make("1");
        f = Run(new KernelCalibration.Request { Fresh = true }, again);
        Assert.DoesNotContain("c", again.Timed);
        Assert.DoesNotContain("c", again.Checked);
        Assert.Contains("a", again.Timed);
        CandidateRecord c = f.Selector("s")!.Candidate("c")!;
        Assert.Equal((CandidateStatus.Measured, 3e-3), (c.Status, c.Seconds!.Value));
        Assert.Contains("not timed again", c.Reason);
        Assert.Equal(("b", SelectorState.Measured), (f.Selector("s")!.Chosen, f.Selector("s")!.State));

        Fake changed = Make("2");
        Run(new KernelCalibration.Request { Fresh = true }, changed);
        Assert.Contains("c", changed.Timed);
    }

    [Fact]
    public void ThePriorIsTimedTwiceAndACandidateMustBeatItsFasterRun()
    {
        int priorRuns = 0;
        var s = new Fake("s", ["a", "b", "c"])
        {
            TimeFn = c => c switch { "b" => ++priorRuns == 1 ? 1.2e-3 : 0.98e-3, "c" => 1e-3, _ => 2e-3 },
        };
        KernelFile f = Run(new KernelCalibration.Request(), s);
        Assert.Equal(2, priorRuns);
        Assert.Equal("b", f.Selector("s")!.Chosen); // c beat the first run by 20% but not the second
        Assert.Equal(0.98e-3, f.Selector("s")!.Candidate("b")!.Seconds!.Value, 9);
    }

    [Fact]
    public void AFailingSafeCandidateMakesTheGpuUnusableUntilItsKernelsChange()
    {
        var s = new Fake("s", ["a", "b"]) { CheckFn = c => c == "a" ? CheckResult.Within(double.NaN, 1e-5, "x") : new(true, 0, null) };
        KernelFile f = Run(new KernelCalibration.Request(), s);
        Assert.Contains("wrong results", f.Unusable);
        Assert.Empty(s.Timed);
        Assert.NotNull(Resolve(new DebugOptions(), null, s).Unusable);
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [s]));
        // A kernel= key loads anyway, with a warning.
        KernelChoices forced = Resolve(new DebugOptions { Kernels = [new("s", "b")] }, null, s);
        Assert.Null(forced.Unusable);
        Assert.NotNull(forced.Warning);
        // New kernels: the verdict no longer stands, and the next calibration checks again.
        var fixedKernels = new Fake("s", ["a", "b"]) { VersionText = "2" };
        Assert.Null(Resolve(new DebugOptions(), null, fixedKernels).Unusable);
        Assert.True(KernelCalibration.NeedsWork(KernelStore.Read(Key, _dir), CalibrationMode.Auto, StampOf, [fixedKernels]));
        Assert.Null(Run(new KernelCalibration.Request(), fixedKernels).Unusable);
    }

    [Fact]
    public void ASafeCandidateThatThrowsIsRetriedAndNeverCalledWrong()
    {
        var s = new Fake("s", ["a", "b"]) { CheckFn = c => c == "a" ? throw new OutOfMemoryException("no VRAM") : new(true, 0, null) };
        KernelFile f = Run(new KernelCalibration.Request(), s);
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
        KernelFile f = Run(new KernelCalibration.Request { BudgetSeconds = 0 }, s);
        Assert.Equal(SelectorState.Checked, f.Selector("s")!.State); // stage 1 ran: the prior is checked
        Assert.Equal(["a", "b"], s.Checked);
        Assert.Empty(s.Timed);
        KernelChoice pending = Resolve(new DebugOptions(), null, s).Choices.Single();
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

    /// <summary>The budget counts the settling of the loops that do, the repeats of the prior and the safe candidate
    /// included, and does not scale it with the device's slowness.</summary>
    [Fact]
    public void TheBudgetCountsTheSettling()
    {
        const double settle = AdaptiveTiming.SettleEstimateSeconds;
        IKernelSelector s = new Fake("s", ["a", "b", "c"]) { Estimate = 0.1 }, attn = new AttnWaveSelector(), gdn = new GdnLanesSelector();
        Assert.Equal(0.6 + 5 * settle, KernelCalibration.EstimateSeconds(s, 3, "b", 2), 9);
        Assert.Equal(0.6 + 4 * settle, KernelCalibration.EstimateSeconds(s, 3, "a", 2), 9);
        Assert.Equal(2 * attn.EstimatedSeconds + 3 * 2 * settle, KernelCalibration.EstimateSeconds(attn, 2, attn.Safe, 1), 9);
        Assert.Equal(3 * gdn.EstimatedSeconds, KernelCalibration.EstimateSeconds(gdn, 3, "lanes8", 1), 9);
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
        Assert.Equal(ChoiceSource.Prior, Resolve(new DebugOptions(), null, s2).Choices.Single().Source);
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

    /// <summary>A result holds against the prior it was compared with. With another prior the selector is checked and
    /// measured again: a candidate kept only because the new prior did not beat it by the margin gives way.</summary>
    [Fact]
    public void AChangedPriorMeasuresTheSelectorAgain()
    {
        AdapterRow[] rows = [new("RX 6800") { Kernels = new Dictionary<string, string> { ["s"] = "b" } }];
        static string Stamp(IKernelSelector s) => KernelSelectors.Stamp(s, null, Rx6800);
        Fake Selector(string prior) => new("s", ["a", "b", "c"], prior: prior) { TimeFn = c => c == "b" ? 0.98e-3 : 1e-3 };
        KernelFile Calibrate(CalibrationMode mode, Fake s) => KernelCalibration.Run(new CalibrationContext(null), Rx6800, Key,
            new KernelCalibration.Request { Mode = mode }, _dir, _ => { }, Stamp, [s]);
        KernelChoice Chosen(Fake s) => KernelChoices.Resolve(Rx6800, Rx6800.AdapterName, "1002:73bf:00000000:c3",
            new DebugOptions(), KernelStore.Read(Key, _dir), Stamp, [s], []).Choices.Single();

        // Checked, not timed: the new prior is checked before it is used.
        KernelFile f = Calibrate(CalibrationMode.Quick, Selector("a"));
        Assert.Equal((SelectorState.Checked, "a"), (f.Selector("s")!.State, f.Selector("s")!.Prior));
        Fake b = Selector("b");
        Assert.True(KernelCalibration.NeedsWork(f, CalibrationMode.Quick, Stamp, [b]));
        f = Calibrate(CalibrationMode.Quick, b);
        Assert.Contains("b", b.Checked);
        Assert.Equal("b", f.Selector("s")!.Prior);

        // Measured: b is faster than a by less than the margin, so each keeps itself as the prior.
        f = Calibrate(CalibrationMode.Auto, Selector("a"));
        Assert.Equal((SelectorState.Measured, "a", "a"), (f.Selector("s")!.State, f.Selector("s")!.Prior, f.Selector("s")!.Chosen));
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, Stamp, [Selector("a")]));
        Assert.True(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, Stamp, [Selector("b")]));
        Assert.Equal(("b", ChoiceSource.Prior), (Chosen(Selector("b")).Candidate, Chosen(Selector("b")).Source));
        f = Calibrate(CalibrationMode.Auto, Selector("b"));
        Assert.Equal((SelectorState.Measured, "b", "b"), (f.Selector("s")!.State, f.Selector("s")!.Prior, f.Selector("s")!.Chosen));

        // An adapter row is the prior where it applies, and only there; one the device cannot run counts too.
        Fake gated = new("s", ["a", "b"], prior: "a") { GateFn = c => c == "b" ? "no DirectML" : null };
        Fake open = new("s", ["a", "b"], prior: "a");
        Assert.NotEqual(Stamp(open), KernelSelectors.Stamp(open, null, Rx6800, rows));
        Assert.Equal(KernelSelectors.Stamp(gated, null, Rx6800, rows), KernelSelectors.Stamp(open, null, Rx6800, rows));
        Assert.Equal(Stamp(open), KernelSelectors.Stamp(open, null, Rx6800 with { AdapterName = "Other" }, rows));
        // The RX 6000 rows name split16-long, the class prior is split16.
        var tiles = new Int8GemmTilesSelector();
        Assert.NotEqual(Stamp(tiles), KernelSelectors.Stamp(tiles, null, Rx6800 with { AdapterName = "AMD Radeon RX 7800 XT" }));
    }

    /// <summary>A selector timed on another's choice is measured again when that choice changes, and only then.</summary>
    [Fact]
    public void AChangedChoiceMeasuresTheSelectorsThatDependOnItAgain()
    {
        bool bFast = false;
        Fake Base(string version) => new("base", ["a", "b"], prior: "a")
        {
            VersionText = version, TimeFn = c => c == "b" && bFast ? 0.5e-3 : 1e-3,
        };
        Fake Dependent() => new("dep", ["a", "b", "c"], prior: "a")
        {
            DependsOn = ["base"], TimeFn = c => c == (bFast ? "c" : "b") ? 0.5e-3 : 1e-3,
            KernelsFn = c => [new KernelSpec(c)],
        };
        KernelFile f = Run(new KernelCalibration.Request(), Base("1"), Dependent());
        Assert.Equal(("b", "base:a"), (f.Selector("dep")!.Chosen, f.Selector("dep")!.Inputs));
        Assert.Null(f.Selector("base")!.Inputs);

        // New kernels, the same choice: the dependent result stands.
        Fake dep = Dependent();
        f = Run(new KernelCalibration.Request(), Base("2"), dep);
        Assert.Empty(dep.Timed);

        // Another choice, measured alone: the next load measures the dependent one.
        bFast = true;
        IKernelSelector[] both = [Base("3"), Dependent()];
        f = Run(new KernelCalibration.Request { Selector = "base" }, both);
        Assert.Equal(("b", "b"), (f.Selector("base")!.Chosen, f.Selector("dep")!.Chosen));
        Assert.True(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, both));
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Quick, StampOf, both));
        Assert.Equal(["a", "b", "c"], KernelCalibration.KernelsToCompile(Rx6800, both, f, StampOf).Select(k => k.File));
        dep = Dependent();
        f = Run(new KernelCalibration.Request { BudgetSeconds = 0 }, Base("3"), dep); // no time: the checked prior
        Assert.Equal((SelectorState.Checked, "a"), (f.Selector("dep")!.State, f.Selector("dep")!.Chosen));
        Assert.Empty(dep.Timed);
        f = Run(new KernelCalibration.Request(), Base("3"), dep);
        Assert.Equal(["b", "c"], dep.Checked); // the safe prior's check stands
        Assert.Equal(("c", "base:b"), (f.Selector("dep")!.Chosen, f.Selector("dep")!.Inputs));
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [Base("3"), dep]));

        // A file from before the choices were stored stays current.
        f.Selector("dep")!.Inputs = null;
        f.Selector("base")!.Chosen = "a";
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [Base("3"), dep]));
    }

    /// <summary>A candidate whose measurement gives no time (its kernels are another candidate's, or the driver
    /// rejected one) stays checked, and the selector is done.</summary>
    [Fact]
    public void ACandidateWithoutATimeIsNotChosenNorMeasuredAgain()
    {
        var s = new Fake("s", ["a", "b", "c"], prior: "a") { TimeFn = c => c == "c" ? double.NaN : 1e-3 };
        KernelFile f = Run(new KernelCalibration.Request(), s);
        Assert.Equal((SelectorState.Measured, "a"), (f.Selector("s")!.State, f.Selector("s")!.Chosen));
        Assert.Equal((CandidateStatus.Checked, 0), (f.Selector("s")!.Candidate("c")!.Status, f.Selector("s")!.Candidate("c")!.Failures));
        Assert.Contains("not timed", f.Selector("s")!.Candidate("c")!.Reason);
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [s]));
    }

    [Fact]
    public void StampsAreHashedOncePerSelectorAndKeptForTheProcess()
    {
        Func<IKernelSelector, string> stamps = KernelSelectors.StampsOf(null);
        foreach (IKernelSelector s in KernelSelectors.All)
        {
            Assert.Equal(KernelSelectors.Stamp(s), stamps(s));
            Assert.Same(stamps(s), KernelSelectors.StampsOf(null)(s));
        }
    }

    [Fact]
    public void ACheckReferenceIsComputedOncePerKeyInARun()
    {
        var context = new CalibrationContext(null);
        int computed = 0;
        double[] Compute()
        {
            computed++;
            return [computed];
        }
        double[] a = context.CachedReference("s/check", Compute), b = context.CachedReference("s/check", Compute);
        Assert.Same(a, b);
        Assert.Equal(1, computed);
        Assert.NotSame(a, context.CachedReference("t/check", Compute));
        Assert.Equal(2, computed);
    }

    [Fact]
    public void TheAttentionReferenceIsSoftmaxAttentionInDouble()
    {
        // One query over two keys of one head of 2: weights softmax(q.k / sqrt 2).
        float[] q = [1, 0], k = [1, 0, 0, 1], v = [1, 2, 3, 4];
        double w0 = Math.Exp(1 / Math.Sqrt(2)), w1 = 1;
        double[] o = Reference.Attention(q, k, v, 1, 1, 1, 1, 2);
        Assert.Equal((w0 * 1 + w1 * 3) / (w0 + w1), o[0], 12);
        Assert.Equal((w0 * 2 + w1 * 4) / (w0 + w1), o[1], 12);
        // Causal: the first of two queries sees only the first key; non-causal both.
        float[] q2 = [1, 0, 1, 0];
        Assert.Equal(1, Reference.Attention(q2, k, v, 2, 0, 1, 1, 2)[0], 12);
        Assert.Equal(o[0], Reference.Attention(q2, k, v, 2, 0, 1, 1, 2, causal: false)[0], 12);
        // The product over quantized weights is the product over their values.
        var rng = new Random(3);
        byte[] w = CheckData.QuantWeights(Gguf.GgmlType.Q8_0, 64, 3, rng);
        float[] x = CheckData.Floats(2 * 64, rng);
        Assert.Equal(Reference.Gemm(Reference.Dequantize(Gguf.GgmlType.Q8_0, w, 64, 3), x, 2, 64, 3),
            Reference.Gemm(Gguf.GgmlType.Q8_0, w, x, 2, 64, 3));
    }

    [Fact]
    public void AMeasuredChoiceCarriesItsSpeedOverTheSafeCandidate()
    {
        int safeRuns = 0;
        var s = new Fake("s", ["a", "b"]) { TimeFn = c => c == "a" ? ++safeRuns == 1 ? 3.5e-3 : 3e-3 : 1e-3 };
        Run(new KernelCalibration.Request(), s);
        Assert.Equal(2, safeRuns); // the safe candidate is timed twice too, its faster run kept
        KernelChoice c = Resolve(new DebugOptions(), null, s).Choices.Single();
        Assert.Equal("b", c.Candidate);
        Assert.Equal(3, c.SpeedOverSafe!.Value, 6);
        // The seconds it saves count for a forced candidate too, and are nothing for the safe one.
        Assert.Equal(2e-3, c.SavedSeconds, 9);
        Assert.Equal(2e-3, Resolve(new DebugOptions { Kernels = [new("s", "b")] }, null, s).Choices.Single().SavedSeconds, 9);
        Assert.Equal(0, Resolve(new DebugOptions { Kernels = [new("s", "a")] }, null, s).Choices.Single().SavedSeconds, 9);
        var wild = new Fake("w", ["a", "b"]) { TimeFn = c => c == "a" ? 100e-3 : 1e-3 };
        Run(new KernelCalibration.Request(), wild);
        Assert.Equal(KernelChoice.MaxSpeedOverSafe, Resolve(new DebugOptions(), null, wild).Choices.Single().SpeedOverSafe);
        Assert.Null(Resolve(new DebugOptions { Kernels = [new("s", "b")] }, null, s).Choices.Single().SpeedOverSafe);
    }

    [Fact]
    public void ResolutionOrderIsKeyThenMeasurementThenRowThenPriorThenDefault()
    {
        var s = new Fake("s", ["a", "b", "c", "d"]) { DefaultCandidate = "d", GateFn = c => c == "c" ? "needs shader model 9.9" : null };
        // Nothing measured: the prior.
        Assert.Equal(("b", ChoiceSource.Prior), One(Resolve(new DebugOptions(), null, s)));
        // An adapter row beats the prior.
        AdapterRow[] rows = [new("RX 6800") { Kernels = new Dictionary<string, string> { ["s"] = "a" } }];
        Assert.Equal(("a", ChoiceSource.AdapterRow), One(Resolve(new DebugOptions(), rows, s)));
        // kernel=default and kernel=s:x.
        Assert.Equal(("d", ChoiceSource.Defaults), One(Resolve(new DebugOptions { KernelDefaults = true }, rows, s)));
        Assert.Equal(("a", ChoiceSource.Forced), One(Resolve(new DebugOptions { Kernels = [new("s", "a")], KernelDefaults = true }, rows, s)));
        ArgumentException e = Assert.Throws<ArgumentException>(() => Resolve(new DebugOptions { Kernels = [new("s", "c")] }, rows, s));
        Assert.Contains("shader model 9.9", e.Message);
        // A measurement beats the row.
        var timed = new Fake("s", ["a", "b", "c", "d"]) { DefaultCandidate = "d", GateFn = s.GateFn, TimeFn = c => c == "d" ? 0.5e-3 : 1e-3 };
        Run(new KernelCalibration.Request(), timed);
        Assert.Equal(("d", ChoiceSource.Measured), One(Resolve(new DebugOptions(), rows, timed)));
        Assert.Equal(CandidateStatus.Gated, KernelStore.Read(Key, _dir)!.Selector("s")!.Candidate("c")!.Status);
        // A rejected prior falls to the default.
        var badPrior = new Fake("p", ["a", "b", "d"]) { DefaultCandidate = "d", CheckFn = c => new CheckResult(c != "b", 0, c == "b" ? "wrong" : null) };
        Run(new KernelCalibration.Request { BudgetSeconds = 0 }, badPrior);
        Assert.Equal("a", KernelStore.Read(Key, _dir)!.Selector("p")!.Chosen); // stage 1 fell back to the safe one
        Assert.Equal(("d", ChoiceSource.Default), One(Resolve(new DebugOptions(), [], badPrior)));
        Assert.Contains("  p ", string.Join("\n", Resolve(new DebugOptions(), [], badPrior).Lines()));

        static (string, ChoiceSource) One(KernelChoices t) => (t.Choices.Single().Candidate, t.Choices.Single().Source);
    }

    [Fact]
    public void TheTableListsEveryCandidate()
    {
        var s = new Fake("s", ["a", "b", "c"]) { GateFn = c => c == "c" ? "no lanes" : null };
        KernelFile f = Run(new KernelCalibration.Request(), s);
        string[] lines = KernelCalibration.Table(f, [s]).ToArray();
        Assert.StartsWith("s: b (measured", lines[0]);
        Assert.Contains(lines, l => l.Contains("gated") && l.Contains("no lanes"));
        Assert.Contains(lines, l => l.TrimStart().StartsWith("b ", StringComparison.Ordinal) && l.Contains("chosen") && l.Contains("1000.0 us"));
        Assert.Contains("\"Status\": \"Gated\"", KernelStore.ToJson(f));
        Assert.True(KernelStore.Delete(Key, _dir));
        Assert.Null(KernelStore.Read(Key, _dir));
    }

    /// <summary>Each candidate has to beat the prior by its own margin; the fastest of those that do is chosen, also when
    /// a faster one misses its margin.</summary>
    [Fact]
    public void ACandidateIsHeldToItsOwnMargin()
    {
        Fake Selector(string id, double c) => new(id, ["a", "b", "c"], prior: "a")
        {
            MarginFn = n => n == "b" ? 1.015 : 1.05,
            TimeFn = n => n switch { "a" => 1.02e-3, "b" => 1e-3, _ => c },
        };
        Fake close = Selector("close", 0.98e-3), fast = Selector("fast", 0.9e-3), none = new("none", ["a", "b"], prior: "a")
        {
            MarginFn = _ => 1.015, TimeFn = n => n == "a" ? 1.01e-3 : 1e-3,
        };
        KernelFile f = Run(new KernelCalibration.Request(), close, fast, none);
        Assert.Equal("b", f.Selector("close")!.Chosen);
        Assert.Equal("c", f.Selector("fast")!.Chosen);
        Assert.Equal("a", f.Selector("none")!.Chosen);
        Assert.Contains("margin 1.015-1.05x", KernelCalibration.Table(f, [close]).First());
    }

    /// <summary>A selector whose candidates do not run on the choices made keeps its prior untimed, needs no further
    /// work, and is timed when a choice changes that.</summary>
    [Fact]
    public void ASelectorWithNothingToTimeIsTimedWhenTheChoiceChanges()
    {
        bool bFast = false;
        Fake Base(string version) => new("base", ["a", "b"], prior: "a")
        {
            VersionText = version, TimeFn = c => c == "b" && bFast ? 0.5e-3 : 1e-3,
        };
        Fake Dependent() => new("dep", ["a", "b"], prior: "a")
        {
            DependsOn = ["base"], TimeFn = c => c == "b" ? 0.5e-3 : 1e-3,
            NothingToTimeFn = x => x.Chosen!("base") == "a" ? "base runs a" : null,
        };
        Fake dep = Dependent();
        KernelFile f = Run(new KernelCalibration.Request(), Base("1"), dep);
        SelectorRecord rec = f.Selector("dep")!;
        Assert.Empty(dep.Timed);
        Assert.Equal((SelectorState.Measured, "a", "base:a"), (rec.State, rec.Chosen, rec.Inputs));
        Assert.Equal((CandidateStatus.Pending, "base runs a"), (rec.Candidate("b")!.Status, rec.Candidate("b")!.Reason));
        Assert.False(KernelCalibration.NeedsWork(f, CalibrationMode.Auto, StampOf, [Base("1"), dep]));

        bFast = true;
        f = Run(new KernelCalibration.Request(), Base("2"), dep = Dependent());
        Assert.NotEmpty(dep.Timed);
        Assert.Equal(("b", "base:b"), (f.Selector("dep")!.Chosen, f.Selector("dep")!.Inputs));
    }

    /// <summary>The calibration starts from the adapter row's choice where the device runs it, else the class prior.</summary>
    [Fact]
    public void AnAdapterRowIsTheCalibrationsPrior()
    {
        AdapterRow[] rows = [new("RX 6800") { Kernels = new Dictionary<string, string> { ["s"] = "c", ["t"] = "gone" } }];
        Assert.Equal("c", KernelSelectors.PriorOf(new Fake("s", ["a", "b", "c"]), Rx6800, rows));
        Assert.Equal("b", KernelSelectors.PriorOf(new Fake("s", ["a", "b", "c"]) { GateFn = c => c == "c" ? "no" : null }, Rx6800, rows));
        Assert.Equal("b", KernelSelectors.PriorOf(new Fake("t", ["a", "b"]), Rx6800, rows));
        Assert.Equal("b", KernelSelectors.PriorOf(new Fake("s", ["a", "b", "c"]), Rx6800 with { AdapterName = "AMD Radeon RX 6800M" }, rows));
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
