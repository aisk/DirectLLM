using System.Diagnostics;

namespace DirectLLM.Cpu;

/// <summary>A persistent pool of worker threads for data-parallel kernels.
/// <see cref="Run"/> calls the job once per worker (the caller is worker 0) and returns when all are done.
/// Workers hot-spin for a short while after each job (decode issues hundreds of small jobs per token), then spin
/// politely (yielding), then sleep on a monitor until the next job. The caller waits the same way, so an
/// oversubscribed machine degrades instead of collapsing.</summary>
public sealed class CpuThreadPool : IDisposable
{
    /// <summary>A job: (worker index, worker count).</summary>
    public delegate void Job(int worker, int workers);

    private readonly Thread[] _threads;
    private readonly object _lock = new();
    private Job? _job;
    private int _generation;
    private int _pending;
    private int _sleepers;
    private volatile bool _disposed;
    private Exception? _error;
    private static readonly long SpinTicks = Stopwatch.Frequency / 500; // 2 ms: workers block after this
    private static readonly long HotSpinTicks = Stopwatch.Frequency / 20_000; // 50 us of pure spinning, then yield

    public int Threads { get; }

    // State of the running For / ForDynamic call (Run is not reentrant either), read by cached jobs so the loops
    // allocate no closures (they run hundreds of times per decoded token).
    private Action<int, int>? _forBody;
    private int _forCount, _forGrain, _forNext;
    private readonly Job _forJob, _forDynamicJob;

    public CpuThreadPool(int threads)
    {
        _forJob = ForWorker;
        _forDynamicJob = ForDynamicWorker;
        Threads = Math.Max(1, threads);
        _threads = new Thread[Threads - 1];
        for (int i = 0; i < _threads.Length; i++)
        {
            int index = i + 1;
            _threads[i] = new Thread(() => WorkerLoop(index))
            {
                IsBackground = true,
                Name = $"dllm-cpu-{index}",
                Priority = ThreadPriority.AboveNormal,
            };
            _threads[i].Start();
        }
    }

    /// <summary>Default worker count: physical performance cores (P-cores on hybrid CPUs) where the OS reports
    /// them, else half the logical processors.</summary>
    public static int DefaultThreads { get; } = CpuTopology.PerformanceCoreCount() is int n and > 0
        ? Math.Min(n, Environment.ProcessorCount)
        : Math.Max(1, Environment.ProcessorCount / 2);

    public void Run(Job job)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (Threads == 1)
        {
            job(0, 1);
            return;
        }
        _job = job;
        _error = null;
        Volatile.Write(ref _pending, Threads - 1);
        Interlocked.Increment(ref _generation);
        if (Volatile.Read(ref _sleepers) > 0)
        {
            lock (_lock)
            {
                Monitor.PulseAll(_lock);
            }
        }

        Exception? local = null;
        try
        {
            job(0, Threads);
        }
        catch (Exception e)
        {
            local = e;
        }

        long start = Stopwatch.GetTimestamp();
        int spins = 0;
        while (Volatile.Read(ref _pending) != 0)
        {
            if (_disposed)
            {
                WaitForWorkersAfterDispose();
                break;
            }
            // Bounded hot spin, then give the time slice to other ready threads (the workers, when oversubscribed).
            if (++spins < 64 || Stopwatch.GetTimestamp() - start < HotSpinTicks)
            {
                Thread.SpinWait(20);
            }
            else if ((spins & 1) == 0)
            {
                Thread.Yield();
            }
            else
            {
                Thread.Sleep(0);
            }
        }
        _job = null;
        if (Volatile.Read(ref _pending) != 0)
        {
            throw new ObjectDisposedException(nameof(CpuThreadPool), "The pool was disposed while a job was running");
        }
        if (local != null)
        {
            throw local;
        }
        if (_error != null)
        {
            throw new AggregateException("A CPU worker failed", _error);
        }
    }

    /// <summary>Runs <paramref name="body"/>(start, end) over [0, count) split into contiguous chunks, one per worker.</summary>
    public void For(int count, Action<int, int> body)
    {
        if (count <= 0)
        {
            return;
        }
        if (count == 1 || Threads == 1)
        {
            body(0, count);
            return;
        }
        _forBody = body;
        _forCount = count;
        try
        {
            Run(_forJob);
        }
        finally
        {
            _forBody = null;
        }
    }

    private void ForWorker(int w, int n)
    {
        (int s, int e) = Split(_forCount, w, n);
        if (s < e)
        {
            _forBody!(s, e);
        }
    }

    /// <summary>Runs <paramref name="body"/>(item, worker) for items [0, count), handed out in chunks of
    /// <paramref name="grain"/> from a shared counter (for uneven work such as causal attention).</summary>
    public void ForDynamic(int count, int grain, Action<int, int> body)
    {
        if (count <= 0)
        {
            return;
        }
        if (Threads == 1 || count <= grain)
        {
            for (int i = 0; i < count; i++)
            {
                body(i, 0);
            }
            return;
        }
        _forBody = body;
        _forCount = count;
        _forGrain = grain;
        _forNext = 0;
        try
        {
            Run(_forDynamicJob);
        }
        finally
        {
            _forBody = null;
        }
    }

    private void ForDynamicWorker(int w, int n)
    {
        Action<int, int> body = _forBody!;
        int count = _forCount, grain = _forGrain;
        while (true)
        {
            int s = Interlocked.Add(ref _forNext, grain) - grain;
            if (s >= count)
            {
                break;
            }
            int e = Math.Min(s + grain, count);
            for (int i = s; i < e; i++)
            {
                body(i, w);
            }
        }
    }

    /// <summary>Contiguous range of worker <paramref name="w"/> of <paramref name="n"/> over [0, count).</summary>
    public static (int Start, int End) Split(int count, int w, int n)
    {
        long s = (long)count * w / n;
        long e = (long)count * (w + 1) / n;
        return ((int)s, (int)e);
    }

    private void WorkerLoop(int index)
    {
        int seen = 0;
        while (true)
        {
            // Hot spin for a while, then sleep.
            long start = Stopwatch.GetTimestamp();
            int spins = 0;
            bool polite = false;
            while (Volatile.Read(ref _generation) == seen && !_disposed)
            {
                if (polite)
                {
                    Thread.Yield();
                }
                else
                {
                    Thread.SpinWait(30);
                }
                if ((++spins & 63) != 0)
                {
                    continue;
                }
                long elapsed = Stopwatch.GetTimestamp() - start;
                polite = elapsed > HotSpinTicks;
                if (elapsed > SpinTicks)
                {
                    lock (_lock)
                    {
                        Interlocked.Increment(ref _sleepers);
                        while (Volatile.Read(ref _generation) == seen && !_disposed)
                        {
                            Monitor.Wait(_lock);
                        }
                        Interlocked.Decrement(ref _sleepers);
                    }
                    break;
                }
            }
            // A job published before Dispose is still run, so a concurrent Run completes instead of hanging.
            if (Volatile.Read(ref _generation) == seen)
            {
                return; // disposed and idle
            }
            seen = Volatile.Read(ref _generation);
            Job? job = _job;
            try
            {
                job?.Invoke(index, Threads);
            }
            catch (Exception e)
            {
                _error = e;
            }
            Interlocked.Decrement(ref _pending);
            if (_disposed)
            {
                return;
            }
        }
    }

    /// <summary>Run saw Dispose: wait until every worker has exited so none still runs the job when Run returns.</summary>
    private void WaitForWorkersAfterDispose()
    {
        foreach (Thread t in _threads)
        {
            if (t != Thread.CurrentThread)
            {
                t.Join();
            }
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        lock (_lock)
        {
            Monitor.PulseAll(_lock);
        }
        foreach (Thread t in _threads)
        {
            if (t != Thread.CurrentThread)
            {
                t.Join();
            }
        }
    }
}
