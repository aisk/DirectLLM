using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace DirectLLM.Cpu;

/// <summary>A persistent pool of worker threads for data-parallel kernels.
/// <see cref="Run"/> calls the job once per worker (the caller is worker 0) and returns when all are done.
/// Workers hot-spin for a short while after each job (decode issues hundreds of small jobs per token), then spin
/// politely (yielding), then sleep on a monitor until the next job. The caller waits the same way, so an
/// oversubscribed machine degrades instead of collapsing.
///
/// Idle prefetch: <see cref="QueuePrefetch"/> lists memory (weights a later step reads) that idle threads pull into
/// the CPU caches in small chunks while they wait: workers between jobs, and the caller while it waits for the
/// workers. Decode is bound by DRAM bandwidth, which is otherwise unused at the end of each job (workers that are
/// done wait for the last one) and during work that reads little memory.
///
/// Core pinning (<see cref="PinsCores"/>): with no more workers than physical performance cores, worker i is bound to
/// the logical processors of core i (both SMT siblings), and <see cref="PinCaller"/> binds the caller, worker 0, to
/// core 0 for a forward pass (a smaller pool takes its turn of cores, see <see cref="Rotated"/>). Left to the
/// scheduler, two workers often shared a core: Qwen3-30B-A3B's CPU-only prefill ran at 32 tok/s on the Ryzen 7 5700X
/// instead of 41.5 pinned, decode the same. Only CPU-only models pin (<see cref="CpuTuning.PinCores"/>).</summary>
internal sealed unsafe class CpuThreadPool : IDisposable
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

    // Idle prefetch queue: chunks [0, _pfCount) of (_pfPtr, _pfLen), handed out by _pfNext. Written by the owner
    // thread, read by any idle thread. A thread racing with ClearPrefetch may prefetch a stale chunk, which is
    // harmless: prefetch instructions never fault.
    private const int PrefetchChunkBytes = 8 << 10;
    private nint[] _pfPtr = new nint[256];
    private int[] _pfLen = new int[256];
    private int _pfCount, _pfNext;

    /// <param name="pinCores">Bind the workers to physical cores (<see cref="PinsCores"/>) when there are enough.</param>
    public CpuThreadPool(int threads, bool pinCores = false)
    {
        _forJob = ForWorker;
        _forDynamicJob = ForDynamicWorker;
        Threads = Math.Max(1, threads);
        _cores = pinCores && Threads > 1 && Threads <= Cores.Count ? Rotated(Threads) : null;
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
            if (TryPrefetchChunk())
            {
                continue;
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

    /// <summary>Empties the idle prefetch queue (chunks already handed out still complete).</summary>
    public void ClearPrefetch()
    {
        Volatile.Write(ref _pfCount, 0);
        Volatile.Write(ref _pfNext, 0);
    }

    /// <summary>Appends <paramref name="bytes"/> bytes at <paramref name="p"/> to the idle prefetch queue: threads
    /// waiting for work pull them into the CPU caches, in queue order, until the queue is cleared. Advisory: the
    /// memory is only read by prefetch instructions, so any address is safe. Same thread as <see cref="Run"/>.</summary>
    public void QueuePrefetch(byte* p, long bytes)
    {
        if (Threads == 1 || bytes <= 0 || !Sse.IsSupported)
        {
            return;
        }
        int count = _pfCount;
        int add = (int)((bytes + PrefetchChunkBytes - 1) / PrefetchChunkBytes);
        if (count + add > _pfPtr.Length)
        {
            int size = Math.Max(count + add, _pfPtr.Length * 2);
            var ptr = new nint[size];
            var len = new int[size];
            Array.Copy(_pfPtr, ptr, count);
            Array.Copy(_pfLen, len, count);
            _pfPtr = ptr;
            _pfLen = len;
        }
        for (long o = 0; o < bytes; o += PrefetchChunkBytes)
        {
            _pfPtr[count] = (nint)(p + o);
            _pfLen[count] = (int)Math.Min(PrefetchChunkBytes, bytes - o);
            count++;
        }
        Volatile.Write(ref _pfCount, count);
        if (Volatile.Read(ref _sleepers) > 0)
        {
            lock (_lock)
            {
                Monitor.PulseAll(_lock);
            }
        }
    }

    private bool PrefetchPending => Volatile.Read(ref _pfNext) < Volatile.Read(ref _pfCount);

    /// <summary>Prefetches the next queued chunk, if any.</summary>
    private bool TryPrefetchChunk()
    {
        int count = Volatile.Read(ref _pfCount);
        if (Volatile.Read(ref _pfNext) >= count)
        {
            return false;
        }
        int i = Interlocked.Increment(ref _pfNext) - 1;
        nint[] ptrs = _pfPtr;
        int[] lens = _pfLen;
        if (i >= count || i >= ptrs.Length || i >= lens.Length)
        {
            return false;
        }
        byte* p = (byte*)ptrs[i];
        int n = lens[i];
        for (int o = 0; o < n; o += 64)
        {
            Sse.Prefetch1(p + o);
        }
        return true;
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

    /// <summary>The physical performance cores (<see cref="CpuTopology.Cores"/>).</summary>
    private static readonly IReadOnlyList<CpuTopology.Core> Cores = CpuTopology.Cores();

    // The cores the workers are bound to (worker i to core i), null when the pool does not pin.
    private readonly IReadOnlyList<CpuTopology.Core>? _cores;

    // Where the next pinning pool starts in Cores: pools smaller than the machine take turns over the cores instead of
    // all binding to the first ones (two models loaded at once, the tests' small pools).
    private static int _nextCore;

    /// <summary><paramref name="count"/> cores of <see cref="Cores"/> from the next pool's turn on.</summary>
    private static CpuTopology.Core[] Rotated(int count)
    {
        int start = (int)((uint)(Interlocked.Add(ref _nextCore, count) - count) % (uint)Cores.Count);
        var cores = new CpuTopology.Core[count];
        for (int i = 0; i < count; i++)
        {
            cores[i] = Cores[(start + i) % Cores.Count];
        }
        return cores;
    }

    /// <summary>Whether the workers are bound to physical cores: asked for, more than one worker and no more workers
    /// than physical performance cores (otherwise the scheduler places them).</summary>
    public bool PinsCores => _cores is not null;

    /// <summary>Binds the calling thread to the pool's first core, worker 0's, which no pool thread takes, until the
    /// scope is disposed, which restores its previous affinity. For a forward pass (<see cref="Model.Transformer"/>):
    /// two system calls per pass, not per job. A no-op when the pool does not pin or the call fails.</summary>
    public CallerPin PinCaller()
    {
        if (_cores is null || !OperatingSystem.IsWindows())
        {
            return default;
        }
        GroupAffinity previous;
        GroupAffinity core = Affinity(_cores[0]);
        return SetThreadGroupAffinity(GetCurrentThread(), &core, &previous) != 0 ? new CallerPin(previous) : default;
    }

    /// <summary>The scope of <see cref="PinCaller"/>.</summary>
    public readonly struct CallerPin(GroupAffinity previous) : IDisposable
    {
        private readonly GroupAffinity _previous = previous;

        public void Dispose()
        {
            if (_previous.Mask != 0)
            {
                GroupAffinity p = _previous;
                SetThreadGroupAffinity(GetCurrentThread(), &p, null);
            }
        }
    }

    private static GroupAffinity Affinity(CpuTopology.Core core) => new() { Mask = core.Mask, Group = core.Group };

    /// <summary>GROUP_AFFINITY.</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct GroupAffinity
    {
        public ulong Mask;
        public ushort Group;
        private readonly ushort _r0, _r1, _r2;
    }

    [DllImport("kernel32.dll")]
    private static extern nint GetCurrentThread();

    [DllImport("kernel32.dll")]
    private static extern int SetThreadGroupAffinity(nint thread, GroupAffinity* affinity, GroupAffinity* previous);

    private void WorkerLoop(int index)
    {
        if (_cores is not null && OperatingSystem.IsWindows())
        {
            // Failure (a process affinity that excludes the core) leaves the worker to the scheduler.
            GroupAffinity core = Affinity(_cores[index]);
            SetThreadGroupAffinity(GetCurrentThread(), &core, null);
        }
        int seen = 0;
        while (true)
        {
            // Prefetch queued chunks, hot spin for a while, then sleep.
            long start = Stopwatch.GetTimestamp();
            int spins = 0;
            bool polite = false;
            while (Volatile.Read(ref _generation) == seen && !_disposed)
            {
                if (TryPrefetchChunk())
                {
                    start = Stopwatch.GetTimestamp();
                    polite = false;
                    continue;
                }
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
                        while (Volatile.Read(ref _generation) == seen && !_disposed && !PrefetchPending)
                        {
                            Monitor.Wait(_lock);
                        }
                        Interlocked.Decrement(ref _sleepers);
                    }
                    start = Stopwatch.GetTimestamp();
                    polite = false;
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
