using System.Diagnostics;
using System.Runtime.ExceptionServices;

namespace DirectLLM.TestSupport;

/// <summary>Threads for tests that wait on other threads with a limit.
///
/// The engine's CPU workers (<see cref="Cpu.CpuThreadPool"/>) run above normal priority and spin between jobs. When a
/// test run has CPU tests in parallel, or another process runs a model, they keep every core busy, and a
/// normal-priority thread (a thread-pool task, a <c>Task.Delay</c> continuation, xunit's own thread) gets a core only
/// when Windows boosts it after seconds of starvation. A test whose progress needs such a thread then fails its time
/// limit although the code under test did nothing wrong. So these tests run their own threads at the workers'
/// priority and wait with kernel waits (a join, an event, a task's synchronous wait), never on the .NET thread pool:
/// the limits then measure only threads that compete on equal terms, and still catch a real hang.</summary>
public static class WorkerThreads
{
    /// <summary>How long a step may take before the test calls it a hang.</summary>
    public static readonly TimeSpan Hang = TimeSpan.FromSeconds(10);

    /// <summary>Starts <paramref name="body"/> on a background thread at the workers' priority.</summary>
    public static Thread Start(Action body, string name)
    {
        var t = new Thread(() => body()) { IsBackground = true, Priority = ThreadPriority.AboveNormal, Name = name };
        t.Start();
        return t;
    }

    /// <summary>Runs <paramref name="body"/> on a thread of the workers' priority and waits for it; its exception (an
    /// assertion) is rethrown here. A body that does not finish within <paramref name="hang"/> (default
    /// <see cref="Hang"/>) fails the test as hung.</summary>
    public static void Run(Action body, string name = "test-body", TimeSpan? hang = null)
    {
        ExceptionDispatchInfo? failure = null;
        Thread t = Start(() =>
        {
            try
            {
                body();
            }
            catch (Exception e)
            {
                failure = ExceptionDispatchInfo.Capture(e);
            }
        }, name);
        Assert.True(t.Join(hang ?? Hang), $"{name} hung");
        failure?.Throw();
    }

    /// <summary>Runs <paramref name="body"/> on a thread of the workers' priority and waits for it as long as
    /// <paramref name="progress"/> keeps moving: it fails only when the count has not changed for
    /// <paramref name="stall"/> (default <see cref="Hang"/>), a livelock or a deadlock. Work whose every step needs
    /// many threads to be scheduled (a barrier over more threads than cores) takes as long as the machine's load
    /// makes it, so a limit on the whole run would measure the load. The body's exception is rethrown here.</summary>
    public static void RunWhileProgressing(Action body, Func<long> progress, string name, TimeSpan? stall = null)
    {
        ExceptionDispatchInfo? failure = null;
        Thread t = Start(() =>
        {
            try
            {
                body();
            }
            catch (Exception e)
            {
                failure = ExceptionDispatchInfo.Capture(e);
            }
        }, name);
        TimeSpan limit = stall ?? Hang;
        long last = progress(), moved = Stopwatch.GetTimestamp();
        while (!t.Join(TimeSpan.FromMilliseconds(20)))
        {
            long now = progress();
            if (now != last)
            {
                (last, moved) = (now, Stopwatch.GetTimestamp());
            }
            else
            {
                Assert.True(Stopwatch.GetElapsedTime(moved) < limit, $"{name} made no progress for {limit.TotalSeconds:F0} s (at {now})");
            }
        }
        failure?.Throw();
    }

    /// <summary>Polls <paramref name="condition"/> from the calling thread (one of these threads) until it holds;
    /// fails after <see cref="Hang"/>.</summary>
    public static void WaitUntil(Func<bool> condition, string what)
    {
        long start = Stopwatch.GetTimestamp();
        while (!condition())
        {
            Assert.True(Stopwatch.GetElapsedTime(start) < Hang, $"timed out waiting for {what}");
            Thread.Sleep(1);
        }
    }

    /// <summary>Waits for <paramref name="task"/> with a kernel wait (no continuation, so no thread-pool thread is
    /// needed for it to complete); fails after <see cref="Hang"/>.</summary>
    public static T Wait<T>(Task<T> task, string what)
    {
        Assert.True(((IAsyncResult)task).AsyncWaitHandle.WaitOne(Hang), $"timed out waiting for {what}");
        return task.GetAwaiter().GetResult();
    }
}
