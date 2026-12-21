using System.Diagnostics;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The preload's pause count (<see cref="PreloadPauses"/>): only the gaps after a foreground lease was released
/// count, and the log names a pause only when it is longer than a host's calls right after the load.</summary>
public class PreloadPausesTests
{
    private static long At(double seconds) => (long)(seconds * Stopwatch.Frequency);

    [Fact]
    public void ASessionCreatedAfterTheFirstStepIsNotAPause()
    {
        var p = new PreloadPauses();
        p.StepStarting(release: 100, At(0));
        p.StepDone(At(0.1));
        // The host creates its session: one foreground release, then the idle threshold.
        p.StepStarting(release: 200, At(0.7));
        p.StepDone(At(0.8));
        p.StepStarting(release: 200, At(0.8));
        p.StepDone(At(0.9));

        Assert.Equal(0.6, p.Paused.TotalSeconds, 3);
        Assert.Equal("", p.Describe());
    }

    [Fact]
    public void ARequestDuringThePreloadIsAPause()
    {
        var p = new PreloadPauses();
        // Releases before the first step (the load) do not count.
        p.StepStarting(release: 100, At(0));
        p.StepDone(At(0.1));
        p.StepStarting(release: 100, At(0.1));
        p.StepDone(At(0.2));
        // A 20-second reply.
        p.StepStarting(release: 300, At(20.7));
        p.StepDone(At(20.8));

        Assert.Equal(20.5, p.Paused.TotalSeconds, 3);
        Assert.Equal(", 20.5 s of it paused while the engine was busy", p.Describe());
    }
}
