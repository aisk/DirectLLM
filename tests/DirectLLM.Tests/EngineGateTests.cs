using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The FIFO engine gate that serializes forward passes: arrival order, no starvation, reentrancy,
/// cancellation.</summary>
public class EngineGateTests
{
    [Fact]
    public async Task GateServesWaitersInArrivalOrder()
    {
        var gate = new EngineGate();
        var order = new List<int>();
        var holder = gate.Enter();
        var tasks = new List<Task>();
        for (int i = 0; i < 6; i++)
        {
            int id = i;
            if (i % 2 == 0)
            {
                // Blocking waiter on its own thread.
                tasks.Add(Task.Factory.StartNew(() =>
                {
                    using (gate.Enter())
                    {
                        lock (order)
                        {
                            order.Add(id);
                        }
                    }
                }, TaskCreationOptions.LongRunning));
            }
            else
            {
                // Async waiter: no thread blocked while queued.
                tasks.Add(Task.Run(async () =>
                {
                    using EngineGate.Lease lease = await gate.EnterAsync();
                    lock (order)
                    {
                        order.Add(id);
                    }
                }));
            }
            await WaitUntil(() => gate.Waiting == id + 1);
        }
        holder.Dispose();
        await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(10));
        Assert.Equal(Enumerable.Range(0, 6), order);
        Assert.False(gate.IsHeld);
    }

    [Fact]
    public async Task GateDoesNotLetAHotLoopStarveOthers()
    {
        var gate = new EngineGate();
        int hotTurns = 0;
        using var stop = new CancellationTokenSource();
        Task hot = Task.Factory.StartNew(() =>
        {
            while (!stop.IsCancellationRequested)
            {
                using (gate.Enter())
                {
                    Interlocked.Increment(ref hotTurns);
                    Thread.SpinWait(200);
                }
            }
        }, TaskCreationOptions.LongRunning);
        await WaitUntil(() => Volatile.Read(ref hotTurns) > 10);
        // A FIFO gate hands over to a queued waiter at the hot loop's next release.
        for (int i = 0; i < 20; i++)
        {
            Task<EngineGate.Lease> turn = gate.EnterAsync();
            using EngineGate.Lease lease = await turn.WaitAsync(TimeSpan.FromSeconds(5));
        }
        stop.Cancel();
        await hot.WaitAsync(TimeSpan.FromSeconds(5));
    }

    [Fact]
    public async Task GateIsReentrantAndCancellable()
    {
        var gate = new EngineGate();
        using (gate.Enter())
        {
            Assert.True(gate.IsHeldByCurrentContext);
            using (gate.Enter())
            {
                Assert.True(gate.IsHeld);
            }
            Assert.True(gate.IsHeldByCurrentContext); // the nested release kept it
        }
        Assert.False(gate.IsHeld);

        // A lease taken asynchronously is reentrant inside Lease.Run (on another thread).
        EngineGate.Lease lease = await gate.EnterAsync();
        bool nested = await Task.Run(() => lease.Run(() =>
        {
            using (gate.Enter())
            {
                return gate.IsHeldByCurrentContext;
            }
        }));
        Assert.True(nested);
        Assert.False(gate.IsHeldByCurrentContext);

        // A cancelled waiter leaves the queue; the next one still gets its turn.
        using var cts = new CancellationTokenSource();
        Task<EngineGate.Lease> cancelled = gate.EnterAsync(cts.Token);
        Task<EngineGate.Lease> next = gate.EnterAsync();
        Assert.Equal(2, gate.Waiting);
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelled);
        Assert.Equal(1, gate.Waiting);
        lease.Dispose();
        using EngineGate.Lease second = await next.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(gate.IsHeld);
    }

    private static async Task WaitUntil(Func<bool> condition)
    {
        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(10);
        while (!condition())
        {
            Assert.True(DateTime.UtcNow < deadline, "timed out");
            await Task.Delay(5);
        }
    }
}
