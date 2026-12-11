using DirectLLM.Runtime;

namespace DirectLLM.Tests;

public class LoadProgressTests
{
    /// <summary>Collects reports on the reporting thread (Progress&lt;T&gt; would post them elsewhere).</summary>
    private sealed class Recorder : IProgress<LoadProgress>
    {
        public List<LoadProgress> Reports { get; } = [];
        public void Report(LoadProgress value) => Reports.Add(value);
    }

    [Fact]
    public void TheFractionNeverGoesBack()
    {
        var r = new Recorder();
        var reporter = new LoadReporter(r);
        reporter.Report(LoadStage.Planning, 0.02, "Planning");
        reporter.Layer(10, 20);
        // A GPU build that failed and is retried, or falls back to the CPU, starts its layers again.
        reporter.Layer(1, 20);
        reporter.Report(LoadStage.Done, 1.5, "Loaded");
        Assert.Equal([0.02, 0.475, 0.475, 1.0], r.Reports.Select(p => Math.Round(p.Fraction, 3)));
        Assert.Equal("Layer 1 of 20", r.Reports[2].Text);
        new LoadReporter(null).Layer(1, 2); // no target: nothing to do
    }

    [Trait("Category", "Model")]
    [SkippableFact]
    public void ALoadReportsEveryLayerInOrder()
    {
        string path = TestModels.Require(TestModels.Qwen3_06B);
        var r = new Recorder();
        using Engine engine = Engine.Load(path, new EngineOptions
        {
            Device = ComputeDevice.Cpu, Context = 512, Log = _ => { }, LoadProgress = r,
        });
        IReadOnlyList<LoadProgress> p = r.Reports;
        Assert.Equal(LoadStage.Planning, p[0].Stage);
        Assert.Equal(LoadStage.Done, p[^1].Stage);
        Assert.Equal(1.0, p[^1].Fraction);
        for (int i = 1; i < p.Count; i++)
        {
            Assert.True(p[i].Fraction >= p[i - 1].Fraction, $"{p[i - 1]} then {p[i]}");
        }
        LoadProgress[] layers = p.Where(x => x.Stage == LoadStage.Layers).ToArray();
        Assert.Equal(engine.Config.LayerCount, layers.Length);
        Assert.Equal($"Layer {engine.Config.LayerCount} of {engine.Config.LayerCount}", layers[^1].Text);
    }
}
