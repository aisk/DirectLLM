using System.Threading.Channels;

namespace DirectLLM.Hosting;

/// <summary>A single worker that runs jobs one at a time against a state it owns (the inference session), fed by a
/// queue. Admission is counted here: at most one running job plus <c>capacity</c> waiting ones; <see cref="TryEnqueue"/>
/// fails beyond that so the caller can answer 503. A job cancelled while it waits gives its slot back at once.</summary>
public sealed class InferenceQueue<TState> : IAsyncDisposable
{
    private const int Queued = 0, Claimed = 1, Abandoned = 2;

    private sealed class Job(Func<TState, CancellationToken, Task> work, CancellationToken ct)
    {
        public readonly Func<TState, CancellationToken, Task> Work = work;
        public readonly CancellationToken Ct = ct;
        public readonly TaskCompletionSource Done = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public readonly TaskCompletionSource Started = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public int State = Queued;
        public CancellationTokenRegistration Registration;
    }

    private readonly TState _state;
    private readonly int _capacity;
    private readonly Channel<Job> _channel = Channel.CreateUnbounded<Job>(new UnboundedChannelOptions { SingleReader = true });
    private readonly Task _worker;
    private int _admitted; // queued + running
    private int _waiting;
    private int _busy;
    private bool _disposed;

    /// <param name="capacity">Jobs that may wait while one runs (0: only when idle).</param>
    public InferenceQueue(TState state, int capacity)
    {
        _state = state;
        _capacity = Math.Max(0, capacity);
        _worker = Task.Run(RunAsync);
    }

    /// <summary>Jobs waiting for the worker.</summary>
    public int Waiting => Volatile.Read(ref _waiting);

    /// <summary>True while a job runs.</summary>
    public bool Busy => Volatile.Read(ref _busy) != 0;

    /// <summary>True when <see cref="TryEnqueue"/> would currently fail (a cheap pre-check before costly parsing).</summary>
    public bool IsFull => Volatile.Read(ref _admitted) >= _capacity + 1;

    /// <summary>Queues <paramref name="work"/>. Returns false when the queue is full. <paramref name="completion"/>
    /// completes when the job has run (or faults / is cancelled like the job); <paramref name="started"/> completes when
    /// the worker picks it up. A job whose token is cancelled while it waits is cancelled at once and never runs.</summary>
    public bool TryEnqueue(Func<TState, CancellationToken, Task> work, CancellationToken ct, out Task completion, out Task started) =>
        Admit(work, ct, ignoreCapacity: false, out completion, out started);

    /// <summary>Queues <paramref name="work"/> whatever the capacity (the app's own chat turn, which must never get a
    /// 503; it counts towards <see cref="IsFull"/> like any job). Otherwise as <see cref="TryEnqueue(Func{TState,
    /// CancellationToken, Task}, CancellationToken, out Task, out Task)"/>.</summary>
    public void Enqueue(Func<TState, CancellationToken, Task> work, CancellationToken ct, out Task completion, out Task started) =>
        Admit(work, ct, ignoreCapacity: true, out completion, out started);

    private bool Admit(Func<TState, CancellationToken, Task> work, CancellationToken ct, bool ignoreCapacity, out Task completion, out Task started)
    {
        if (Interlocked.Increment(ref _admitted) > _capacity + 1 && !ignoreCapacity)
        {
            Interlocked.Decrement(ref _admitted);
            completion = started = Task.CompletedTask;
            return false;
        }
        var job = new Job(work, ct);
        Interlocked.Increment(ref _waiting);
        completion = job.Done.Task;
        started = job.Started.Task;
        if (!_channel.Writer.TryWrite(job))
        {
            // Disposed.
            Abandon(job);
            return true;
        }
        job.Registration = ct.Register(static j => ((InferenceQueue<TState>)((object[])j!)[0]).Abandon((Job)((object[])j)[1]), new object[] { this, job });
        return true;
    }

    /// <inheritdoc cref="TryEnqueue(Func{TState, CancellationToken, Task}, CancellationToken, out Task, out Task)"/>
    public bool TryEnqueue(Func<TState, CancellationToken, Task> work, CancellationToken ct, out Task completion) =>
        TryEnqueue(work, ct, out completion, out _);

    /// <summary>Releases a job that has not started (cancelled while queued, or the queue shut down).</summary>
    private void Abandon(Job job)
    {
        if (Interlocked.CompareExchange(ref job.State, Abandoned, Queued) != Queued)
        {
            return;
        }
        Interlocked.Decrement(ref _waiting);
        Interlocked.Decrement(ref _admitted);
        if (job.Ct.IsCancellationRequested)
        {
            job.Done.TrySetCanceled(job.Ct);
            job.Started.TrySetCanceled(job.Ct);
        }
        else
        {
            job.Done.TrySetCanceled();
            job.Started.TrySetCanceled();
        }
    }

    private async Task RunAsync()
    {
        await foreach (Job job in _channel.Reader.ReadAllAsync().ConfigureAwait(false))
        {
            if (Volatile.Read(ref _disposed))
            {
                Abandon(job);
                continue;
            }
            if (Interlocked.CompareExchange(ref job.State, Claimed, Queued) != Queued)
            {
                continue; // abandoned while queued; its slot is already free
            }
            Interlocked.Decrement(ref _waiting);
            await job.Registration.DisposeAsync().ConfigureAwait(false);
            Volatile.Write(ref _busy, 1);
            job.Started.TrySetResult();
            Exception? error = null;
            CancellationToken? cancelled = null;
            try
            {
                job.Ct.ThrowIfCancellationRequested();
                await job.Work(_state, job.Ct).ConfigureAwait(false);
            }
            catch (OperationCanceledException e) when (job.Ct.IsCancellationRequested)
            {
                cancelled = e.CancellationToken;
            }
            catch (Exception e)
            {
                error = e;
            }
            // The slot is free before the job's end is reported, so a caller that awaited it can queue the next job.
            Volatile.Write(ref _busy, 0);
            Interlocked.Decrement(ref _admitted);
            if (cancelled is { } token)
            {
                job.Done.TrySetCanceled(token);
            }
            else if (error is not null)
            {
                job.Done.TrySetException(error);
            }
            else
            {
                job.Done.TrySetResult();
            }
        }
    }

    /// <summary>Stops accepting jobs, abandons the queued ones and waits for the running one (cancel its token first).</summary>
    public async ValueTask DisposeAsync()
    {
        Volatile.Write(ref _disposed, true);
        _channel.Writer.TryComplete();
        await _worker.ConfigureAwait(false);
    }
}
