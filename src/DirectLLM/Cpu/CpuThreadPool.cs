using System.Diagnostics;

namespace DirectLLM.Cpu;

/// <summary>A persistent pool of worker threads for data-parallel kernels.
/// <see cref="Run"/> calls the job once per worker (the caller is worker 0) and returns when all are done.
/// Workers hot-spin for a short while after each job (decode issues hundreds of small jobs per token),
/// then sleep on a monitor until the next job.</summary>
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
    private static readonly long SpinTicks = Stopwatch.Frequency / 500; // 2 ms

    public int Threads { get; }

    public CpuThreadPool(int threads)
    {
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

    /// <summary>Default worker count: physical cores (logical / 2 when SMT is likely).</summary>
    public static int DefaultThreads => Math.Max(1, Environment.ProcessorCount >= 8 ? Environment.ProcessorCount / 2 : Environment.ProcessorCount);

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

        var spin = new SpinWait();
        while (Volatile.Read(ref _pending) != 0)
        {
            if (spin.Count < 64)
            {
                Thread.SpinWait(20);
                spin.SpinOnce(-1);
            }
            else
            {
                Thread.SpinWait(50);
            }
        }
        _job = null;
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
        Run((w, n) =>
        {
            (int s, int e) = Split(count, w, n);
            if (s < e)
            {
                body(s, e);
            }
        });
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
        int next = 0;
        Run((w, n) =>
        {
            while (true)
            {
                int s = Interlocked.Add(ref next, grain) - grain;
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
        });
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
            while (Volatile.Read(ref _generation) == seen && !_disposed)
            {
                Thread.SpinWait(30);
                if ((++spins & 255) == 0 && Stopwatch.GetTimestamp() - start > SpinTicks)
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
            if (_disposed)
            {
                return;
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
            t.Join();
        }
    }
}
