using System.Diagnostics;
using DirectLLM.Runtime;

namespace DirectLLM.Tests;

/// <summary>The engine's background scheduler on a fake clock with fake jobs: one idle definition (the gate's last
/// foreground release, per job threshold), priority order, background leases that never queue and never delay each
/// other, a request that takes the gate after at most one step, removal and stop that wait for what runs, and a loop
/// that sleeps instead of polling.
///
/// Most tests drive single passes (<see cref="EngineBackground.RunPassAsync"/>) from the test thread, so nothing
/// depends on thread scheduling; those with outside work that is not over at once run <see cref="OnPlainThread"/>, where
/// completing it also completes the pass, never on a pool thread. The loop tests wait on
/// the thread pool (the loop's own continuations); their limits are long because a parallel test run can starve pool
/// threads for seconds (<see cref="WorkerThreads"/>), and their "nothing happened" checks only get stronger under that
/// load.</summary>
public class EngineBackgroundTests
{
    private static readonly TimeSpan Limit = TimeSpan.FromSeconds(60);

    /// <summary>Milliseconds moved by hand; delays complete when the clock passes them.</summary>
    private sealed class FakeClock : IBackgroundClock
    {
        private readonly object _sync = new();
        private readonly List<(long At, TaskCompletionSource Done)> _delays = new();
        private long _now = 1_000_000;

        public int Delays;

        /// <summary>Reads of <see cref="Now"/> that throw, as a broken clock would (the loop's own failure).</summary>
        public int Throws;

        public long Now
        {
            get
            {
                lock (_sync)
                {
                    if (Throws > 0)
                    {
                        Throws--;
                        throw new InvalidOperationException("clock failed");
                    }
                    return _now;
                }
            }
        }

        /// <summary>Delays that neither fired nor were cancelled.</summary>
        public int Pending
        {
            get
            {
                lock (_sync)
                {
                    return _delays.Count(d => !d.Done.Task.IsCompleted);
                }
            }
        }

        public Task Delay(long milliseconds, CancellationToken ct)
        {
            var done = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            lock (_sync)
            {
                Delays++;
                _delays.Add((_now + milliseconds, done));
            }
            ct.Register(() => done.TrySetCanceled(ct));
            return done.Task;
        }

        public void Advance(long milliseconds)
        {
            List<TaskCompletionSource> fire;
            lock (_sync)
            {
                _now += milliseconds;
                fire = _delays.Where(d => d.At <= _now).Select(d => d.Done).ToList();
                _delays.RemoveAll(d => d.At <= _now);
            }
            foreach (TaskCompletionSource d in fire)
            {
                d.TrySetResult();
            }
        }
    }

    private static (EngineBackground Background, EngineGate Gate, FakeClock Clock, List<string> Log) Create(
        bool throwingLog = false)
    {
        var clock = new FakeClock();
        var gate = new EngineGate(() => clock.Now);
        var log = new List<string>();
        return (new EngineBackground(gate, clock, line =>
        {
            lock (log)
            {
                log.Add(line);
            }
            if (throwingLog)
            {
                throw new IOException("the log sink failed");
            }
        }), gate, clock, log);
    }

    private static BackgroundJob Job(string name, int priority, double idleMs, List<string> ran, double againMs = 1000) =>
        new(name, priority, TimeSpan.FromMilliseconds(idleMs), _ =>
        {
            lock (ran)
            {
                ran.Add(name);
            }
            return BackgroundStep.Again(TimeSpan.FromMilliseconds(againMs));
        });

    /// <summary>A foreground request's turn at the gate, taken and given back at once (its release starts the idle
    /// period).</summary>
    private static void Request(EngineGate gate) => WorkerThreads.Wait(gate.EnterAsync(), "a request's turn").Dispose();

    private static BackgroundPass Pass(EngineBackground b) => WorkerThreads.Wait(b.RunPassAsync(), "a pass");

    private static void WaitUntil(Func<bool> condition, string what)
    {
        var sw = Stopwatch.StartNew();
        while (!condition())
        {
            Assert.True(sw.Elapsed < Limit, $"timed out waiting for {what}");
            Thread.Sleep(1);
        }
    }

    /// <summary>Runs a test body on a thread without a synchronization context. On xunit's threads, which have one, the
    /// runtime completes no awaiting method inline (not even after ConfigureAwait(false)): it queues the rest to the
    /// thread pool, which a loaded test run can starve for longer than any limit.</summary>
    private static void OnPlainThread(Action body) => WorkerThreads.Run(body, hang: 2 * Limit);

    [Fact]
    public void DueJobsRunOneStepPerPassInPriorityOrderAndBackgroundLeasesDoNotDelayEachOther()
    {
        var (b, gate, clock, _) = Create();
        var ran = new List<string>();
        // Added in the reverse order: the priority decides, not the order of registration.
        b.Add(Job("list", EngineBackground.Priorities.HotList, 500, ran));
        b.Add(Job("preload", EngineBackground.Priorities.Preload, 500, ran));
        b.Add(Job("memory", EngineBackground.Priorities.Memory, 3000, ran));
        Assert.Equal(["memory", "preload", "list"], b.Jobs.Select(j => j.Name));
        long release = gate.LastRelease;
        for (int i = 0; i < 3; i++)
        {
            Assert.NotNull(Pass(b).Ran);
        }
        // Each step was a background lease: none of them counts as the engine's work, so the next job did not wait.
        Assert.Equal(["memory", "preload", "list"], ran);
        Assert.Equal(release, gate.LastRelease);
        Assert.False(gate.IsHeld);
        BackgroundPass idle = Pass(b);
        Assert.Null(idle.Ran);
        Assert.Equal(clock.Now + 1000, idle.WakeAt); // every job asked for its next step in a second
    }

    [Fact]
    public void EachJobWaitsForItsOwnIdleThresholdAfterTheLastRequest()
    {
        var (b, gate, clock, _) = Create();
        var ran = new List<string>();
        b.Add(Job("memory", EngineBackground.Priorities.Memory, 3000, ran, againMs: 500));
        b.Add(Job("preload", EngineBackground.Priorities.Preload, 500, ran, againMs: 60_000));
        Request(gate);
        long end = clock.Now;
        clock.Advance(100);
        BackgroundPass pass = Pass(b);
        Assert.Null(pass.Ran);
        Assert.Equal(end + 500, pass.WakeAt);
        clock.Advance(400);
        Assert.Equal("preload", Pass(b).Ran?.Name);
        Assert.Equal(end + 3000, Pass(b).WakeAt); // the preload asked for its next step in a minute
        clock.Advance(2500);
        Assert.Equal("memory", Pass(b).Ran?.Name);
        // A request resets both thresholds.
        Request(gate);
        clock.Advance(2999);
        Assert.Null(Pass(b).Ran);
        Assert.Equal(["preload", "memory"], ran);
        clock.Advance(1);
        Assert.Equal("memory", Pass(b).Ran?.Name);
    }

    [Fact]
    public void ARequestTakesTheGateAfterAtMostOneStepAndHoldsTheNextOneOff()
    {
        var (b, gate, clock, _) = Create();
        int steps = 0;
        Task<EngineGate.Lease>? request = null;
        b.Add(new BackgroundJob("preload", EngineBackground.Priorities.Preload, TimeSpan.FromMilliseconds(500), _ =>
        {
            if (++steps == 2)
            {
                // A request arrives while the step holds the gate: it queues, the step finishes.
                request = gate.EnterAsync();
                Assert.False(request.IsCompleted);
            }
            return BackgroundStep.Again();
        }));
        Assert.NotNull(Pass(b).Ran);
        Assert.NotNull(Pass(b).Ran);
        Assert.Equal(2, steps);
        // The step's lease went to the request at once.
        EngineGate.Lease lease = WorkerThreads.Wait(request!, "the request's turn");
        Assert.Equal(BackgroundPass.WhenFree, Pass(b).WakeAt);
        Assert.Equal(2, steps);
        lease.Dispose();
        // The release starts the idle period: no step until it is the job's threshold old.
        Assert.Equal(clock.Now + 500, Pass(b).WakeAt);
        clock.Advance(500);
        Assert.NotNull(Pass(b).Ran);
        Assert.Equal(3, steps);
    }

    [Fact]
    public void OutsideWorkRunsAfterTheGateIsReleasedAndRemoveWaitsForIt() => OnPlainThread(() =>
    {
        var (b, gate, _, _) = Create();
        // Continuations run inline: SetResult finishes the pass on this thread (OnPlainThread), not on a pool thread.
        var copies = new TaskCompletionSource();
        bool? heldOutside = null;
        BackgroundJob job = new("preload", EngineBackground.Priorities.Preload, TimeSpan.Zero,
            _ => BackgroundStep.Again(TimeSpan.Zero, async _ =>
            {
                heldOutside = gate.IsHeld;
                await copies.Task;
            }));
        b.Add(job);
        Task<BackgroundPass> pass = b.RunPassAsync();
        WaitUntil(() => heldOutside is not null, "the outside work");
        Assert.False(heldOutside); // outside the gate
        Assert.False(pass.IsCompleted);

        // A model swap: under the gate, the job is taken out; that waits for the copies.
        EngineGate.Lease swap = WorkerThreads.Wait(gate.EnterAsync(), "the swap's turn");
        bool removed = false;
        Thread remover = WorkerThreads.Start(() => removed = b.Remove(job, Limit), "remove");
        Assert.False(remover.Join(200));
        copies.SetResult();
        Assert.True(remover.Join(Limit));
        Assert.True(removed);
        Assert.True(pass.IsCompletedSuccessfully, "the pass did not finish with its outside work");
        swap.Dispose();
        Assert.Empty(b.Jobs);
        Assert.Null(Pass(b).Ran);
        Assert.Equal(1, job.Steps);
    });

    [Fact]
    public void AJobRemovedUnderTheGateNeverRunsAgainAndAStepMayRemoveItself()
    {
        var (b, gate, _, _) = Create();
        var ran = new List<string>();
        BackgroundJob preload = Job("preload", EngineBackground.Priorities.Preload, 0, ran, againMs: 0);
        b.Add(preload);
        BackgroundJob? memory = null;
        memory = new BackgroundJob("memory", EngineBackground.Priorities.Memory, TimeSpan.Zero, _ =>
        {
            // A step that swaps jobs as a model swap does: it removes the preload and itself without waiting for
            // itself, and adds the new model's jobs.
            Assert.True(b.Remove(preload, TimeSpan.Zero));
            Assert.True(b.Remove(memory, TimeSpan.Zero));
            Assert.True(b.InStep);
            b.Add(Job("new preload", EngineBackground.Priorities.Preload, 0, ran));
            return BackgroundStep.Again();
        });
        b.Add(memory);
        Assert.Equal("memory", Pass(b).Ran?.Name);
        Assert.Equal(["new preload"], b.Jobs.Select(j => j.Name));
        Assert.Equal("new preload", Pass(b).Ran?.Name);
        Assert.Null(Pass(b).Ran);
        Assert.Equal(["new preload"], ran);
        Assert.Equal(0, preload.Steps);
        Assert.False(b.InStep);
        Assert.False(gate.IsHeld);
    }

    [Fact]
    public void AFailingStepIsDroppedWithAWarningAndTheOthersGoOn()
    {
        var (b, _, _, log) = Create();
        var ran = new List<string>();
        b.Add(new BackgroundJob("broken", EngineBackground.Priorities.Memory, TimeSpan.Zero,
            _ => throw new InvalidOperationException("boom")));
        b.Add(Job("preload", EngineBackground.Priorities.Preload, 0, ran));
        Assert.Equal("broken", Pass(b).Ran?.Name);
        Assert.Equal("preload", Pass(b).Ran?.Name);
        Assert.Equal(["preload"], b.Jobs.Select(j => j.Name));
        Assert.Contains(log, l => l.Contains("background: broken stopped") && l.Contains("boom"));
        // A job that ends is dropped silently.
        b.Add(new BackgroundJob("once", EngineBackground.Priorities.Memory, TimeSpan.Zero, _ => BackgroundStep.Done));
        Assert.Equal("once", Pass(b).Ran?.Name);
        Assert.Equal(["preload"], b.Jobs.Select(j => j.Name));
    }

    [Fact]
    public void TheLoopSleepsUntilTheNextJobIsDueInsteadOfPolling()
    {
        var (b, _, clock, _) = Create();
        using var ran = new ManualResetEventSlim();
        b.Add(new BackgroundJob("list", EngineBackground.Priorities.HotList, TimeSpan.Zero, _ =>
        {
            ran.Set();
            return BackgroundStep.Done;
        }), TimeSpan.FromMinutes(5));
        b.Start();
        try
        {
            WaitUntil(() => clock.Pending == 1, "the loop's sleep");
            int passes = b.Passes;
            Thread.Sleep(300);
            Assert.Equal(passes, b.Passes); // asleep: no pass while nothing is due
            Assert.Equal(1, clock.Delays);
            clock.Advance(5 * 60 * 1000);
            Assert.True(ran.Wait(Limit));
            // No job left: the loop waits for one to be added, on no timer.
            WaitUntil(() => b.Jobs.Count == 0, "the job's end");
            passes = b.Passes;
            Thread.Sleep(300);
            Assert.True(b.Passes <= passes + 1);
            Assert.Equal(1, clock.Delays);
            Assert.Equal(0, clock.Pending);

            // Adding a job wakes it.
            using var added = new ManualResetEventSlim();
            b.Add(new BackgroundJob("memory", EngineBackground.Priorities.Memory, TimeSpan.Zero, _ =>
            {
                added.Set();
                return BackgroundStep.Done;
            }));
            Assert.True(added.Wait(Limit));
        }
        finally
        {
            Assert.True(b.Stop(Limit));
        }
    }

    [Fact]
    public void TheLoopWaitsForAHeldGateWithoutATimerAndRunsOnceTheEngineIsIdle()
    {
        var (b, gate, clock, _) = Create();
        using var ran = new ManualResetEventSlim();
        b.Add(new BackgroundJob("preload", EngineBackground.Priorities.Preload, TimeSpan.FromMilliseconds(500), _ =>
        {
            ran.Set();
            return BackgroundStep.Done;
        }));
        EngineGate.Lease request = WorkerThreads.Wait(gate.EnterAsync(), "a long request");
        b.Start();
        try
        {
            WaitUntil(() => b.Passes >= 1, "the first pass");
            Thread.Sleep(300);
            Assert.True(b.Passes <= 2);
            Assert.Equal(0, clock.Delays);
            Assert.False(ran.IsSet);
            request.Dispose();
            // Free now, but the request ended a moment ago: the loop sleeps until the job's threshold.
            WaitUntil(() => clock.Pending == 1, "the idle wait");
            Assert.False(ran.IsSet);
            clock.Advance(500);
            Assert.True(ran.Wait(Limit));
        }
        finally
        {
            Assert.True(b.Stop(Limit));
        }
    }

    [Fact]
    public void StopWaitsForAStepUnderWayAndEndsEveryJob()
    {
        var (b, gate, _, _) = Create();
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        CancellationToken stepToken = default;
        b.Add(new BackgroundJob("rebuild", EngineBackground.Priorities.Memory, TimeSpan.Zero, ct =>
        {
            stepToken = ct;
            entered.Set();
            release.Wait(Limit);
            return BackgroundStep.Again();
        }));
        b.Start();
        Assert.True(entered.Wait(Limit));
        bool stopped = false;
        Thread stopper = WorkerThreads.Start(() => stopped = b.Stop(Limit), "stop");
        WaitUntil(() => stepToken.IsCancellationRequested, "the step's cancellation"); // told to finish
        Assert.False(stopper.Join(200)); // and waited for
        release.Set();
        Assert.True(stopper.Join(Limit));
        Assert.True(stopped);
        Assert.Empty(b.Jobs);
        Assert.False(gate.IsHeld);
        // Nothing runs after a stop, and nothing can be added.
        var ran = new List<string>();
        b.Add(Job("late", EngineBackground.Priorities.Preload, 0, ran));
        Assert.Empty(b.Jobs);
        Assert.True(b.Stop(Limit));
    }

    [Fact]
    public void StopUnderTheGateWaitsForOutsideWorkAndAStepCannotStopTheScheduler()
    {
        var (b, gate, _, _) = Create();
        var copies = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var outside = new ManualResetEventSlim();
        Exception? fromStep = null;
        b.Add(new BackgroundJob("preload", EngineBackground.Priorities.Preload, TimeSpan.Zero, _ =>
        {
            fromStep = Record.Exception(() => b.Stop(TimeSpan.Zero));
            return BackgroundStep.Again(TimeSpan.Zero, async _ =>
            {
                outside.Set();
                await copies.Task;
            });
        }));
        b.Start();
        Assert.True(outside.Wait(Limit));
        Assert.IsType<InvalidOperationException>(fromStep);
        // The engine's dispose: under the gate, then stop.
        EngineGate.Lease dispose = WorkerThreads.Wait(gate.EnterAsync(), "the dispose's turn");
        bool stopped = false;
        Thread stopper = WorkerThreads.Start(() => stopped = b.Stop(Limit), "stop");
        Assert.False(stopper.Join(200));
        copies.SetResult();
        Assert.True(stopper.Join(Limit));
        Assert.True(stopped);
        dispose.Dispose();
    }

    [Fact]
    public void AJobWithoutIdleThresholdRunsInTheGapBetweenTwoRequests()
    {
        var (b, gate, _, _) = Create();
        var ran = new List<string>();
        b.Add(Job("list", EngineBackground.Priorities.HotList, 0, ran));
        b.Add(Job("preload", EngineBackground.Priorities.Preload, 500, ran));
        // A server that is never idle for 0.5 s: between two steps the gate is free for a moment.
        Request(gate);
        Assert.Equal("list", Pass(b).Ran?.Name);
        Request(gate);
        Assert.Null(Pass(b).Ran);
        Assert.Equal(["list"], ran);
    }

    [Fact]
    public void AJobEndsOnceHoweverItLeavesTheScheduler() => OnPlainThread(() =>
    {
        var (b, gate, _, _) = Create();
        var ended = new List<string>();
        BackgroundJob Make(string name, Func<CancellationToken, BackgroundStep> step) =>
            new(name, EngineBackground.Priorities.Preload, TimeSpan.Zero, step, () =>
            {
                lock (ended)
                {
                    ended.Add(name);
                }
            });

        // Its step says it is done, or throws.
        b.Add(Make("done", _ => BackgroundStep.Done));
        b.Add(Make("throws", _ => throw new InvalidOperationException("boom")));
        Pass(b);
        Pass(b);
        Assert.Equal(["done", "throws"], ended);

        // Its outside work throws: it ends after that work.
        b.Add(Make("outside throws", _ => BackgroundStep.Again(TimeSpan.Zero, _ => throw new IOException("disk"))));
        Pass(b);
        Assert.Equal("outside throws", ended[^1]);

        // It is removed under the gate, while its outside work runs: it ends when that work is over.
        // Continuations run inline: SetResult finishes the pass on this thread (OnPlainThread), not on a pool thread.
        var copies = new TaskCompletionSource();
        BackgroundJob removed = Make("removed", _ => BackgroundStep.Again(TimeSpan.Zero, _ => copies.Task));
        b.Add(removed);
        Task<BackgroundPass> pass = b.RunPassAsync();
        Assert.False(removed.HasEnded);
        Assert.False(b.Remove(removed, TimeSpan.FromMilliseconds(50))); // timed out: not ended yet
        Assert.False(removed.HasEnded);
        copies.SetResult();
        Assert.True(pass.IsCompletedSuccessfully, "the pass did not finish with its outside work");
        Assert.True(removed.HasEnded);

        // The scheduler stops.
        b.Add(Make("stopped", _ => BackgroundStep.Again(TimeSpan.FromMinutes(1))));
        Assert.True(b.Stop(Limit));
        Assert.Equal(["done", "throws", "outside throws", "removed", "stopped"], ended);
        Assert.False(gate.IsHeld);
    });

    [Fact]
    public void AThrowingLogSinkDoesNotStopTheLoopNorAFailureOfTheLoopItself()
    {
        var (b, _, clock, log) = Create(throwingLog: true);
        using var ran = new ManualResetEventSlim();
        b.Add(new BackgroundJob("broken", EngineBackground.Priorities.Memory, TimeSpan.Zero,
            _ => throw new InvalidOperationException("boom")));
        b.Add(new BackgroundJob("memory", EngineBackground.Priorities.Preload, TimeSpan.Zero, _ =>
        {
            ran.Set();
            return BackgroundStep.Done;
        }));
        clock.Throws = 1; // the first pass fails before any step
        b.Start();
        try
        {
            Assert.True(ran.Wait(Limit));
            lock (log)
            {
                Assert.Contains(log, l => l.Contains("background: a pass failed") && l.Contains("clock failed"));
                Assert.Contains(log, l => l.Contains("background: broken stopped"));
            }
            // Still running: a job added now runs.
            using var later = new ManualResetEventSlim();
            b.Add(new BackgroundJob("later", EngineBackground.Priorities.Preload, TimeSpan.Zero, _ =>
            {
                later.Set();
                return BackgroundStep.Done;
            }));
            Assert.True(later.Wait(Limit));
        }
        finally
        {
            Assert.True(b.Stop(Limit));
        }
    }

    [Fact]
    public void TheHotListIsWrittenFiveMinutesAfterTheFirstUseSinceTheLastWrite()
    {
        // Unused since the last write: look again soon, so the first write follows the first use by the interval.
        Assert.Equal(Engine.HotExpertCheckInterval, Engine.HotListWait(null));
        Assert.True(Engine.HotExpertCheckInterval < TimeSpan.FromMinutes(1));
        Assert.Equal(TimeSpan.FromMinutes(4), Engine.HotListWait(TimeSpan.FromMinutes(1)));
        Assert.Null(Engine.HotListWait(Engine.HotExpertSaveInterval));
        Assert.Null(Engine.HotListWait(TimeSpan.FromHours(1)));
    }
}
