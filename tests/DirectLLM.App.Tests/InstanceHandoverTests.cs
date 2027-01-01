using DirectLLM.App.Services;

namespace DirectLLM.App.Tests;

/// <summary>Two instances in one process, each on a thread of its own as the turn belongs to one.</summary>
public class InstanceHandoverTests
{
    [Fact]
    public void ANewInstanceHurriesTheOldOneAndWaitsForIt()
    {
        string key = "DirectLLM-test-" + Guid.NewGuid().ToString("N");
        using var old = new InstanceHandover(key);
        Assert.True(old.Take(TimeSpan.Zero));
        using var hurried = new ManualResetEventSlim();
        old.OnHurry(hurried.Set);
        bool early = true, started = false;
        var next = new Thread(() =>
        {
            using var mine = new InstanceHandover(key);
            early = mine.Take(TimeSpan.FromMilliseconds(50));
            started = mine.Take(TimeSpan.FromSeconds(30));
        });
        next.Start();
        Assert.True(hurried.Wait(TimeSpan.FromSeconds(30)));
        Assert.True(next.Join(200) is false); // it waits
        old.Dispose();
        Assert.True(next.Join(TimeSpan.FromSeconds(60)));
        Assert.Equal((false, true), (early, started));
    }
}
