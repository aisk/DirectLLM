namespace DirectLLM.Runtime;

/// <summary>Milliseconds and delays for <see cref="EngineBackground"/> (tests pass a fake one).</summary>
internal interface IBackgroundClock
{
    /// <summary>Milliseconds on a monotonic clock (the one the gate's <see cref="EngineGate.LastRelease"/> uses).</summary>
    long Now { get; }

    /// <summary>Completes <paramref name="milliseconds"/> from now, or is cancelled by <paramref name="ct"/>.</summary>
    Task Delay(long milliseconds, CancellationToken ct);
}

/// <summary><see cref="Environment.TickCount64"/> and <see cref="Task.Delay(TimeSpan, CancellationToken)"/>.</summary>
internal sealed class SystemBackgroundClock : IBackgroundClock
{
    public static readonly SystemBackgroundClock Instance = new();

    public long Now => Environment.TickCount64;

    public Task Delay(long milliseconds, CancellationToken ct) => Task.Delay(TimeSpan.FromMilliseconds(milliseconds), ct);
}

/// <summary>What a <see cref="BackgroundJob"/> step asks for next: to run again after <see cref="Next"/> (and once the
/// engine is idle for the job's threshold), or nothing more (<see cref="Done"/>). <see cref="Outside"/>: work that
/// follows the step outside the gate (waiting for copies, reading ahead); the scheduler runs it after it released
/// the gate and before any other step, and <see cref="EngineBackground.Remove"/> waits for it. It must never take the
/// gate.</summary>
internal readonly record struct BackgroundStep(TimeSpan? Next, Func<CancellationToken, Task>? Outside = null)
{
    /// <summary>The job is over: the scheduler drops it.</summary>
    public static BackgroundStep Done => new(null);

    /// <summary>Run again after <paramref name="after"/> (zero: as soon as the engine is idle).</summary>
    public static BackgroundStep Again(TimeSpan after = default, Func<CancellationToken, Task>? outside = null) =>
        new(after, outside);

    public bool IsDone => Next is null;
}

/// <summary>A piece of background work of <see cref="EngineBackground"/>: a step run under the gate (a background
/// lease) whenever the engine has been idle for <see cref="IdleAfter"/> and the step's own delay has passed.
/// <see cref="Priority"/> orders jobs due at the same time (lower first). A step is short: a request that arrives
/// while it runs waits for it. <paramref name="ended"/> runs once when the job leaves the scheduler, however it
/// leaves (its step said <see cref="BackgroundStep.Done"/> or threw, it was removed, the scheduler stopped), after its
/// outside-the-gate work.</summary>
internal sealed class BackgroundJob(string name, int priority, TimeSpan idleAfter,
    Func<CancellationToken, BackgroundStep> step, Action? ended = null)
{
    public string Name { get; } = name;
    public int Priority { get; } = priority;
    public TimeSpan IdleAfter { get; } = idleAfter;

    internal Func<CancellationToken, BackgroundStep> StepFunc { get; } = step;

    // The scheduler's bookkeeping, under its lock.
    internal long DueAt;
    internal bool Removed;
    internal TaskCompletionSource? Outside;
    internal int Runs;
    private int _ended;

    /// <summary>Whether the job has left the scheduler (its ended callback ran).</summary>
    public bool HasEnded => Volatile.Read(ref _ended) != 0;

    /// <summary>Runs the ended callback, once; outside the scheduler's lock.</summary>
    internal void End()
    {
        if (Interlocked.Exchange(ref _ended, 1) == 0)
        {
            ended?.Invoke();
        }
    }

    /// <summary>Steps run so far (tests).</summary>
    public int Steps => Volatile.Read(ref Runs);

    public override string ToString() => Name;
}

/// <summary>The engine's background work, on one loop: the memory governor's idle check, the disk
/// tier's writes from a live cache, the collection of replaced parked copies, the hot-expert preload and
/// the hot-expert list write (<see cref="Priorities"/>).
///
/// <list type="bullet">
/// <item><b>One idle definition.</b> The engine is idle when nobody holds or waits for <see cref="EngineGate"/> and its
/// last foreground lease was released at least a job's <see cref="BackgroundJob.IdleAfter"/> ago
/// (<see cref="EngineGate.LastRelease"/>; background leases do not count, so one job never holds another off). Every
/// forward pass runs under a foreground lease, so a long prefill is not idle and its end starts the idle period.</item>
/// <item><b>One way to take the gate.</b> A step runs under <see cref="EngineGate.TryEnter"/> with a background lease:
/// it never waits in the gate's queue, so a request is never behind background work that has not started, and
/// behind at most one step that has.</item>
/// <item><b>One way to stop.</b> <see cref="Remove"/> takes a job out and waits for its outside-the-gate work;
/// <see cref="Stop"/> cancels the loop and waits for it. Both are called under the gate (a model swap, the engine's
/// dispose), so no step runs while they wait, and when they return nothing of the job runs any more.</item>
/// <item><b>One step at a time.</b> A step's outside-the-gate work runs before the loop looks at any other job, so it
/// delays them: an idle check that is due waits for the preload step's copies in flight (tens of milliseconds, one
/// step's staging buffers). Outside work must stay that short and must never take the gate.</item>
/// <item><b>No polling.</b> The loop sleeps until the next job is due, or until the gate is free when it is held
/// (<see cref="EngineGate.WhenFree"/>), or until a job is added.</item>
/// </list></summary>
internal sealed class EngineBackground
{
    /// <summary>Job priorities (lower runs first when several are due).</summary>
    public static class Priorities
    {
        public const int Memory = 0;
        public const int DiskWrites = 1;
        public const int DeadCopies = 2;
        public const int Preload = 3;
        public const int HotList = 4;
    }

    private readonly EngineGate _gate;
    private readonly IBackgroundClock _clock;
    private readonly Action<string> _log;
    private readonly object _sync = new();
    private readonly List<BackgroundJob> _jobs = new();
    private readonly CancellationTokenSource _cts = new();
    private TaskCompletionSource _wake = NewSignal();
    private Task _loop = Task.CompletedTask;
    private bool _started, _stopped;
    private int _passes;

    [ThreadStatic]
    private static EngineBackground? t_inStep;

    public EngineBackground(EngineGate gate, IBackgroundClock? clock = null, Action<string>? log = null)
    {
        _gate = gate;
        _clock = clock ?? SystemBackgroundClock.Instance;
        Action<string> sink = log ?? (_ => { });
        // A failing log sink must not end the loop or a job.
        _log = line =>
        {
            try
            {
                sink(line);
            }
            catch (Exception)
            {
                // nothing to report it to
            }
        };
    }

    /// <summary>Passes of the loop so far: a step run, or a look that found nothing due (tests).</summary>
    public int Passes => Volatile.Read(ref _passes);

    /// <summary>The jobs registered now, in priority order (tests, diagnostics).</summary>
    public IReadOnlyList<BackgroundJob> Jobs
    {
        get
        {
            lock (_sync)
            {
                return _jobs.ToArray();
            }
        }
    }

    /// <summary>Whether the calling thread is inside a step of this scheduler.</summary>
    public bool InStep => ReferenceEquals(t_inStep, this);

    /// <summary>Registers <paramref name="job"/>, first due <paramref name="delay"/> from now (and once the engine is
    /// idle for the job's threshold). Ignored after <see cref="Stop"/>.</summary>
    public void Add(BackgroundJob job, TimeSpan delay = default)
    {
        lock (_sync)
        {
            if (_stopped || job.Removed || _jobs.Contains(job))
            {
                return;
            }
            job.DueAt = _clock.Now + Milliseconds(delay);
            int at = _jobs.FindIndex(j => j.Priority > job.Priority);
            _jobs.Insert(at < 0 ? _jobs.Count : at, job);
            _wake.TrySetResult();
        }
    }

    /// <summary>Takes <paramref name="job"/> out: it runs no step from now on (call it under the gate, or from a step),
    /// and its outside-the-gate work, if any runs, is waited for up to <paramref name="timeout"/>. Returns false when
    /// that wait timed out.</summary>
    public bool Remove(BackgroundJob? job, TimeSpan timeout)
    {
        if (job is null)
        {
            return true;
        }
        Task? outside;
        lock (_sync)
        {
            job.Removed = true;
            _jobs.Remove(job);
            outside = job.Outside?.Task;
        }
        if (outside is not null && !outside.Wait(timeout))
        {
            return false; // the outside work's end ends the job
        }
        job.End();
        return true;
    }

    /// <summary>Starts the loop. From here on background work may take the gate and use the device.</summary>
    public void Start()
    {
        lock (_sync)
        {
            if (_started || _stopped)
            {
                return;
            }
            _started = true;
        }
        _loop = Task.Run(LoopAsync);
    }

    /// <summary>Cancels the loop and waits for it up to <paramref name="timeout"/>: a step under way (when the caller
    /// does not hold the gate) and outside-the-gate work finish first. Every job is dropped. Returns false when the
    /// wait timed out. Must not be called from a step.</summary>
    public bool Stop(TimeSpan timeout)
    {
        if (InStep)
        {
            throw new InvalidOperationException("the background scheduler cannot stop itself from a step");
        }
        BackgroundJob[] jobs;
        lock (_sync)
        {
            _stopped = true;
            jobs = _jobs.ToArray();
            foreach (BackgroundJob j in jobs)
            {
                j.Removed = true;
            }
            _jobs.Clear();
            _wake.TrySetResult();
        }
        _cts.Cancel();
        bool stopped;
        try
        {
            stopped = _loop.Wait(timeout);
        }
        catch (AggregateException)
        {
            stopped = true; // the loop ended (it does not fault; a cancellation is an end too)
        }
        if (stopped)
        {
            foreach (BackgroundJob j in jobs)
            {
                j.End();
            }
        }
        return stopped;
    }

    /// <summary>How long the loop waits after a failure of its own before it looks again.</summary>
    internal static readonly TimeSpan RetryAfterFailure = TimeSpan.FromSeconds(1);

    private async Task LoopAsync()
    {
        CancellationToken ct = _cts.Token;
        while (!ct.IsCancellationRequested)
        {
            try
            {
                await TurnAsync(ct).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                break;
            }
            catch (Exception e)
            {
                // The scheduler's own failure: never expected (a job's failure is handled in RunPassAsync). The loop
                // goes on after a pause, so background work does not stop for good.
                _log($"warning: background: a pass failed ({e.GetType().Name}: {e.Message})");
                try
                {
                    await Task.Delay(RetryAfterFailure, ct).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
            }
        }
    }

    /// <summary>One turn of the loop: a pass, then, when nothing ran, the wait until the next job is due, the gate is
    /// free, or a job is added.</summary>
    private async Task TurnAsync(CancellationToken ct)
    {
        Task wake;
        lock (_sync)
        {
            if (_wake.Task.IsCompleted)
            {
                _wake = NewSignal();
            }
            wake = _wake.Task;
        }
        BackgroundPass pass = await RunPassAsync().ConfigureAwait(false);
        if (pass.Ran is not null)
        {
            return;
        }
        using var delay = CancellationTokenSource.CreateLinkedTokenSource(ct);
        try
        {
            Task until = pass.WakeAt switch
            {
                BackgroundPass.WhenFree => _gate.WhenFree(),
                BackgroundPass.Never => Task.Delay(Timeout.Infinite, delay.Token),
                long at => _clock.Delay(Math.Max(1, at - _clock.Now), delay.Token),
            };
            await Task.WhenAny(wake, until, Task.Delay(Timeout.Infinite, delay.Token)).ConfigureAwait(false);
        }
        finally
        {
            delay.Cancel(); // drops the timer of a delay that did not fire
        }
    }

    /// <summary>One pass of the loop: when the engine is idle long enough for the most urgent due job, takes the gate
    /// as background work and runs that job's step, then its outside-the-gate work. Returns the job that ran, or when
    /// to look again.</summary>
    internal async Task<BackgroundPass> RunPassAsync()
    {
        Interlocked.Increment(ref _passes);
        CancellationToken ct = _cts.Token;
        ct.ThrowIfCancellationRequested();
        if (_gate.IsHeld)
        {
            return new BackgroundPass(null, BackgroundPass.WhenFree);
        }
        long now = _clock.Now;
        long due = NextDue(now, out _);
        if (due > now)
        {
            return new BackgroundPass(null, due);
        }
        if (!_gate.TryEnter(out EngineGate.Releaser held, background: true))
        {
            return new BackgroundPass(null, BackgroundPass.WhenFree);
        }
        BackgroundJob? job;
        BackgroundStep step;
        TaskCompletionSource? outside = null;
        bool ended = false;
        using (held)
        {
            // Under the gate: a job removed meanwhile (a model swap) is gone from the list.
            now = _clock.Now;
            due = NextDue(now, out job);
            if (job is null || due > now)
            {
                return new BackgroundPass(null, due);
            }
            t_inStep = this;
            try
            {
                Interlocked.Increment(ref job.Runs);
                step = job.StepFunc(ct);
            }
            catch (Exception e)
            {
                if (e is not OperationCanceledException)
                {
                    _log($"warning: background: {job.Name} stopped ({e.GetType().Name}: {e.Message})");
                }
                step = BackgroundStep.Done;
            }
            finally
            {
                t_inStep = null;
            }
            lock (_sync)
            {
                if (step.IsDone || job.Removed)
                {
                    job.Removed = true;
                    _jobs.Remove(job);
                    ended = true;
                }
                else
                {
                    job.DueAt = _clock.Now + Milliseconds(step.Next!.Value);
                }
                if (step.Outside is not null && !job.Removed)
                {
                    // Registered before the gate is released: a Remove under the gate from then on waits for it.
                    outside = job.Outside = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                }
            }
        }
        if (outside is not null)
        {
            try
            {
                await step.Outside!(ct).ConfigureAwait(false);
            }
            catch (Exception e)
            {
                if (e is not OperationCanceledException)
                {
                    _log($"warning: background: {job.Name} stopped ({e.GetType().Name}: {e.Message})");
                }
                lock (_sync)
                {
                    job.Removed = true;
                    _jobs.Remove(job);
                }
            }
            finally
            {
                lock (_sync)
                {
                    job.Outside = null;
                    ended = job.Removed;
                }
                outside.TrySetResult();
            }
        }
        if (ended)
        {
            job.End();
        }
        return new BackgroundPass(job, now);
    }

    /// <summary>When the next job may run (<see cref="BackgroundPass.Never"/>: no job), and the job due first, by
    /// priority among those due at <paramref name="now"/>.</summary>
    private long NextDue(long now, out BackgroundJob? first)
    {
        long idleSince = _gate.LastRelease;
        long next = BackgroundPass.Never;
        first = null;
        lock (_sync)
        {
            foreach (BackgroundJob j in _jobs)
            {
                long at = Math.Max(j.DueAt, idleSince + Milliseconds(j.IdleAfter));
                if (at <= now)
                {
                    // In priority order: the first one due wins.
                    first = j;
                    return at;
                }
                next = Math.Min(next, at);
            }
        }
        return next;
    }

    private static long Milliseconds(TimeSpan t) => (long)Math.Ceiling(t.TotalMilliseconds);

    private static TaskCompletionSource NewSignal() => new(TaskCreationOptions.RunContinuationsAsynchronously);
}

/// <summary>The result of <see cref="EngineBackground.RunPassAsync"/>: the job whose step ran, else when to look again
/// (a clock time, <see cref="WhenFree"/> or <see cref="Never"/>).</summary>
internal readonly record struct BackgroundPass(BackgroundJob? Ran, long WakeAt)
{
    public const long Never = long.MaxValue;
    public const long WhenFree = long.MinValue;
}
