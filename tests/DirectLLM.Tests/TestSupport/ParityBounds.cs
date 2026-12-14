using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>The thresholds of one teacher-forced comparison (a model on a backend against llama.cpp): top-1
/// agreement at least <see cref="MinTop1"/>, mean KL below <see cref="MaxMeanKl"/>, median KL below
/// <see cref="MaxMedianKl"/> (no bound on either KL by default).</summary>
public readonly record struct ParityBounds(double MinTop1, double MaxMeanKl = double.PositiveInfinity,
    double MaxMedianKl = double.PositiveInfinity)
{
    internal void Check(ParityReport r)
    {
        Assert.True(r.Top1Agreement >= MinTop1, $"top-1 below {MinTop1}: {r}");
        Assert.True(r.MeanKl < MaxMeanKl, $"mean KL above {MaxMeanKl}: {r}");
        Assert.True(r.MedianKl < MaxMedianKl, $"median KL above {MaxMedianKl}: {r}");
    }
}
