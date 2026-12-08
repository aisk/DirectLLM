using System.Threading.Channels;

namespace DirectLLM.Server;

/// <summary>A single worker that runs jobs one at a time against a state it owns (the inference session), fed by a
/// bounded queue. <see cref="TryEnqueue"/> fails when the queue is full so the caller can answer 503.</summary>
public sealed class InferenceQueue<TState> : IAsyncDisposable
{
    private sealed record Job(Func<TState, CancellationToken, Task> Work, CancellationToken Ct, TaskCompletionSource Done);

    private readonly TState _state;
    private readonly Channel<Job> _channel;
    private readonly Task _worker;
    private int _waiting;
    private int _busy;

    /// <param name="capacity">Jobs that may wait while one runs.</param>
    public InferenceQueue(TState state, int capacity)
    {
        _state = state;
        _channel = Channel.CreateBounded<Job>(new BoundedChannelOptions(Math.Max(1, capacity))
        {
            SingleReader = true,
            FullMode = BoundedChannelFullMode.Wait,
        });
        _worker = Task.Run(RunAsync);
    }

    /// <summary>Jobs waiting for the worker.</summary>
    public int Waiting => Volatile.Read(ref _waiting);

    /// <summary>True while a job runs.</summary>
    public bool Busy => Volatile.Read(ref _busy) != 0;

    /// <summary>Queues <paramref name="work"/>. Returns false when the queue is full. The returned task completes when the
    /// job has run (or faults / is cancelled like the job). A job whose token is cancelled while it waits is skipped.</summary>
    public bool TryEnqueue(Func<TState, CancellationToken, Task> work, CancellationToken ct, out Task completion)
    {
        var job = new Job(work, ct, new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
        Interlocked.Increment(ref _waiting);
        if (!_channel.Writer.TryWrite(job))
        {
            Interlocked.Decrement(ref _waiting);
            completion = Task.CompletedTask;
            return false;
        }
        completion = job.Done.Task;
        return true;
    }

    private async Task RunAsync()
    {
        await foreach (Job job in _channel.Reader.ReadAllAsync().ConfigureAwait(false))
        {
            Interlocked.Decrement(ref _waiting);
            if (job.Ct.IsCancellationRequested)
            {
                job.Done.TrySetCanceled(job.Ct);
                continue;
            }
            Volatile.Write(ref _busy, 1);
            try
            {
                await job.Work(_state, job.Ct).ConfigureAwait(false);
                job.Done.TrySetResult();
            }
            catch (OperationCanceledException e) when (job.Ct.IsCancellationRequested)
            {
                job.Done.TrySetCanceled(e.CancellationToken);
            }
            catch (Exception e)
            {
                job.Done.TrySetException(e);
            }
            finally
            {
                Volatile.Write(ref _busy, 0);
            }
        }
    }

    public async ValueTask DisposeAsync()
    {
        _channel.Writer.TryComplete();
        await _worker.ConfigureAwait(false);
    }
}
