using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The FIFO engine gate that serializes forward passes: arrival order, no starvation, reentrancy,
/// cancellation.
///
/// Every thread these tests wait for is their own, at the CPU workers' priority, and every wait is a kernel wait
/// (<see cref="WorkerThreads"/>). They used to queue async waiters through <c>Task.Run</c>, poll with
/// <c>Task.Delay</c> and await turns on the thread pool: under a parallel test run the CPU tests' above-normal
/// workers kept the cores, those normal-priority pool threads ran only after seconds of starvation, and the 5-10 s
/// limits failed although the gate had granted every turn in order. An async waiter is now queued by calling
/// <see cref="EngineGate.EnterAsync"/> on the test's thread (its place in the queue is fixed by that call) and its
/// turn is taken with a synchronous wait on the task.</summary>
public class EngineGateTests
{
    /// <summary>The memory governor's idle timer takes the gate only when nobody holds it or waits for it.</summary>
    [Fact]
    public void TryEnterTakesOnlyAFreeGate()
    {
        var gate = new EngineGate();
        Assert.True(gate.TryEnter(out EngineGate.Releaser held));
        Assert.True(gate.IsHeldByCurrentContext);
        Assert.True(gate.TryEnter(out EngineGate.Releaser nested)); // reentrant: releases nothing
        nested.Dispose();
        Assert.True(gate.IsHeld);
        held.Dispose();
        Assert.False(gate.IsHeld);

        // Held by a lease that is not this context's: no.
        EngineGate.Lease other = WorkerThreads.Wait(gate.EnterAsync(), "the first lease");
        Assert.False(gate.TryEnter(out _));
        // A waiter queued behind it gets the gate next; the try does not jump the queue.
        Task<EngineGate.Lease> waiter = gate.EnterAsync();
        other.Dispose();
        using (EngineGate.Lease next = WorkerThreads.Wait(waiter, "the waiter's turn"))
        {
            Assert.False(gate.TryEnter(out _));
        }
        Assert.True(gate.TryEnter(out EngineGate.Releaser again));
        again.Dispose();
        Assert.False(gate.IsHeld);
    }

    [Fact]
    public async Task BackgroundLeasesDoNotCountAsTheEnginesLastWork()
    {
        var gate = new EngineGate();
        long before = gate.LastRelease;
        EngineGate.Lease background = await gate.EnterAsync();
        background.Background = true;
        background.Dispose();
        Assert.Equal(before, gate.LastRelease);
        long start = Environment.TickCount64;
        using (gate.Enter())
        {
        }
        Assert.InRange(gate.LastRelease, start, Environment.TickCount64);
    }

    [Fact]
    public void GateServesWaitersInArrivalOrder() => WorkerThreads.Run(() =>
    {
        var gate = new EngineGate();
        var order = new List<int>();
        EngineGate.Releaser holder = gate.Enter();
        var blocking = new List<Thread>();
        var turns = new List<(int Id, Task<EngineGate.Lease> Turn)>();
        for (int i = 0; i < 6; i++)
        {
            int id = i;
            if (i % 2 == 0)
            {
                // Blocking waiter on its own thread.
                blocking.Add(WorkerThreads.Start(() =>
                {
                    using (gate.Enter())
                    {
                        lock (order)
                        {
                            order.Add(id);
                        }
                    }
                }, $"gate-waiter-{id}"));
                WorkerThreads.WaitUntil(() => gate.Waiting == id + 1, $"waiter {id} to queue");
            }
            else
            {
                // Async waiter: queued by the call, no thread blocked while it waits.
                turns.Add((id, gate.EnterAsync()));
                Assert.Equal(id + 1, gate.Waiting);
            }
        }
        holder.Dispose();
        foreach ((int id, Task<EngineGate.Lease> turn) in turns)
        {
            using EngineGate.Lease lease = WorkerThreads.Wait(turn, $"waiter {id}'s turn");
            lock (order)
            {
                order.Add(id);
            }
        }
        foreach (Thread t in blocking)
        {
            Assert.True(t.Join(WorkerThreads.Hang), $"{t.Name} hung");
        }
        Assert.Equal(Enumerable.Range(0, 6), order);
        Assert.False(gate.IsHeld);
    });

    [Fact]
    public void GateDoesNotLetAHotLoopStarveOthers() => WorkerThreads.Run(() =>
    {
        var gate = new EngineGate();
        int hotTurns = 0;
        bool stop = false;
        Thread hot = WorkerThreads.Start(() =>
        {
            while (!Volatile.Read(ref stop))
            {
                using (gate.Enter())
                {
                    Interlocked.Increment(ref hotTurns);
                    Thread.SpinWait(200);
                }
            }
        }, "gate-hot-loop");
        WorkerThreads.WaitUntil(() => Volatile.Read(ref hotTurns) > 10, "the hot loop to run");
        // A FIFO gate hands over to a queued waiter at the hot loop's next release.
        for (int i = 0; i < 20; i++)
        {
            using EngineGate.Lease lease = WorkerThreads.Wait(gate.EnterAsync(), $"turn {i} next to the hot loop");
        }
        Volatile.Write(ref stop, true);
        Assert.True(hot.Join(WorkerThreads.Hang), "the hot loop hung");
    });

    [Fact]
    public void GateIsReentrantAndCancellable() => WorkerThreads.Run(() =>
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
        EngineGate.Lease lease = WorkerThreads.Wait(gate.EnterAsync(), "a free gate");
        bool nested = false;
        Thread other = WorkerThreads.Start(() => nested = lease.Run(() =>
        {
            using (gate.Enter())
            {
                return gate.IsHeldByCurrentContext;
            }
        }), "gate-lease-run");
        Assert.True(other.Join(WorkerThreads.Hang), "Lease.Run on another thread hung");
        Assert.True(nested);
        Assert.False(gate.IsHeldByCurrentContext);

        // A cancelled waiter leaves the queue; the next one still gets its turn.
        using var cts = new CancellationTokenSource();
        Task<EngineGate.Lease> cancelled = gate.EnterAsync(cts.Token);
        Task<EngineGate.Lease> next = gate.EnterAsync();
        Assert.Equal(2, gate.Waiting);
        cts.Cancel();
        Assert.True(cancelled.IsCanceled); // the registration ran in Cancel
        Assert.Equal(1, gate.Waiting);
        lease.Dispose();
        using EngineGate.Lease second = WorkerThreads.Wait(next, "the waiter after the cancelled one");
        Assert.True(gate.IsHeld);
    });
}
