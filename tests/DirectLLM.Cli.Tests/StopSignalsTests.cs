using DirectLLM.Cli.Commands;

namespace DirectLLM.Cli.Tests;

/// <summary>How <c>dllm serve</c> ends, without real signals.</summary>
public class StopSignalsTests
{
    [Fact]
    public void TheSecondCtrlCCutsTheSavingShortAndTheThirdEndsTheProcess()
    {
        int cuts = 0;
        using var signals = new StopSignals(CancellationToken.None, () => cuts++);
        Assert.False(signals.Stop.IsCancellationRequested);
        Assert.True(signals.Interrupt());
        Assert.True(signals.Stop.IsCancellationRequested);
        Assert.Equal(0, cuts);
        Assert.True(signals.Interrupt());
        Assert.Equal(1, cuts);
        Assert.False(signals.Interrupt());
    }

    /// <summary>Windows closes the console or shuts down: the saving is cut short after the grace, unless it is done by
    /// then.</summary>
    [Theory]
    [InlineData(false, 1)]
    [InlineData(true, 0)]
    public void ClosingTheConsoleCutsTheSavingShort(bool ended, int expected)
    {
        int cuts = 0;
        var signals = new StopSignals(CancellationToken.None, () => cuts++);
        if (ended)
        {
            signals.Dispose();
        }
        signals.Close(TimeSpan.FromMilliseconds(10));
        Assert.True(signals.Stop.IsCancellationRequested);
        Assert.Equal(expected, cuts);
        signals.Dispose();
    }
}
