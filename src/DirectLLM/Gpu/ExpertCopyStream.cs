using System.Diagnostics;
using DirectLLM.Cpu;
using DirectLLM.Model;

namespace DirectLLM.Gpu;

/// <summary>The device side of an <see cref="ExpertCopyStream"/>: staging buffers and the GPU copies out of them. Every
/// member is called on the thread that called <see cref="ExpertCopyStream.Run"/>, experts in order.</summary>
internal unsafe interface IExpertCopyTarget
{
    /// <summary>Experts that may be between <see cref="TryOpen"/> and <see cref="Queue"/> at once (the staging
    /// ring).</summary>
    int Capacity { get; }

    /// <summary>The staging buffer of expert <paramref name="index"/>, or null while the GPU still reads it. Never
    /// blocks.</summary>
    byte* TryOpen(int index);

    /// <summary>Waits until <see cref="TryOpen"/> of <paramref name="index"/> succeeds; called only when no expert is
    /// open, so nothing on the CPU is held up.</summary>
    void WaitOpen(int index);

    /// <summary>Every byte of expert <paramref name="index"/> is in its staging buffer: records its GPU copy, and then
    /// whatever may read it.</summary>
    void Queue(int index);
}

/// <summary>One parallel copy of many experts through a ring of staging buffers, in a single job of the pool: threads take
/// pieces (<see cref="ExpertPieces"/>) from one counter that runs over all the experts, so no thread waits for the
/// slowest at the end of every few experts and nobody is woken in between.
///
/// The calling thread is worker 0 and the only one that uses the target (D3D12 calls stay on it). Between pieces of
/// its own it opens the experts whose staging buffer is free, in order, and queues the finished ones, in order. An expert's
/// pieces can be taken only once it is open (<see cref="_open"/> is written after its item), and it is queued only
/// once its last piece is copied (<see cref="_left"/> reaches 0 after the bytes are written), so a staging buffer is
/// never written while the GPU reads it, and never read before it is full. At most
/// <see cref="IExpertCopyTarget.Capacity"/> experts are open and not queued, so a ring smaller than the experts wraps
/// around behind the queue. The calling thread copies too: the stream ends even when no other worker gets a core.
///
/// While the ring is full the workers spin for a short while and then block (<see cref="Block"/>): opening an expert
/// and the end of the stream wake them.
///
/// When anything throws (a worker, the target, the cancellation), no further piece is taken, and <see cref="Run"/>
/// throws after every worker has left the job, so the caller may release the sources and the staging buffers. The
/// experts from <see cref="Queued"/> on were not queued.</summary>
internal sealed unsafe class ExpertCopyStream
{
    private readonly ExpertPieces _pieces = new();
    private readonly CpuThreadPool.Job _job;

    // Pieces not copied yet, per open expert.
    private int[] _left = [];

    // Pieces: open for taking, taken, and of all the experts.
    private int _open, _taken, _planned;
    private int _threads;
    private volatile bool _closed;
    private volatile Exception? _error;

    // Workers that found nothing to take for this long block on _gate; _blocked counts them.
    private static readonly long SpinTicks = Stopwatch.Frequency / 500; // 2 ms, as the pool's workers between jobs
    private readonly object _gate = new();
    private int _blocked;

    // The running call.
    private IExpertCopyTarget _target = null!;
    private ExpertWeights[] _weights = [];
    private int _count;
    private CancellationToken _ct;

    public ExpertCopyStream() => _job = Work;

    /// <summary>Experts the target was asked to queue without an exception in the last <see cref="Run"/>.</summary>
    public int Queued { get; private set; }

    /// <summary>The bytes of the last <see cref="Run"/>'s opened experts.</summary>
    public long Bytes => _pieces.Bytes;

    /// <summary>For tests: called before a piece is copied, on the thread that took it.</summary>
    internal Action<int>? BeforePiece { get; set; }

    /// <summary>For tests: the workers blocked now.</summary>
    internal int Blocked => Volatile.Read(ref _blocked);

    /// <summary>Copies the first <paramref name="count"/> experts of <paramref name="weights"/> through
    /// <paramref name="target"/> on <paramref name="threads"/> threads, the calling one included (at most the
    /// pool's); returns once the last one is queued.</summary>
    public void Run(CpuThreadPool pool, ExpertWeights[] weights, int count, IExpertCopyTarget target,
        CancellationToken ct = default, int threads = int.MaxValue)
    {
        Queued = 0;
        int planned = 0;
        for (int i = 0; i < count; i++)
        {
            planned += ExpertPieces.Of(weights[i].Bytes);
        }
        _pieces.Clear(count, planned);
        if (_left.Length < count)
        {
            _left = new int[Math.Max(count, 2 * _left.Length)];
        }
        (_open, _taken, _planned) = (0, 0, planned);
        (_target, _weights, _count, _ct) = (target, weights, count, ct);
        _threads = threads;
        _error = null;
        _closed = false;
        try
        {
            pool.Run(_job);
        }
        finally
        {
            _target = null!;
            _weights = [];
        }
    }

    private void Work(int worker, int workers)
    {
        if (worker == 0)
        {
            try
            {
                Lead();
            }
            finally
            {
                _closed = true;
                Wake();
            }
            return;
        }
        if (worker >= _threads)
        {
            return;
        }
        try
        {
            var spin = new SpinWait();
            long idle = 0; // since when there has been nothing to take (0: there was)
            while (!_closed && Volatile.Read(ref _taken) < _planned)
            {
                if (TryCopyPiece())
                {
                    spin.Reset();
                    idle = 0;
                }
                else if (idle == 0)
                {
                    idle = Stopwatch.GetTimestamp();
                }
                else if (Stopwatch.GetTimestamp() - idle < SpinTicks)
                {
                    spin.SpinOnce(sleep1Threshold: -1); // every open piece is taken: the ring is full
                }
                else
                {
                    Block();
                    spin.Reset();
                    idle = 0;
                }
            }
        }
        catch (Exception e)
        {
            _error = e; // the calling thread sees it and closes the stream
        }
    }

    /// <summary>Blocks the worker until there is a piece to take or none will come. No wake-up is lost: the worker counts
    /// itself before it looks at what is open, and the calling thread opens pieces (or closes the stream) before it looks
    /// at the count (<see cref="Wake"/>), with a full fence between the two on both sides. So either the worker sees
    /// the pieces, or the calling thread sees the worker and pulses, for which it needs the lock that the worker gives
    /// up only by waiting.</summary>
    private void Block()
    {
        lock (_gate)
        {
            Interlocked.Increment(ref _blocked);
            try
            {
                while (!_closed && Volatile.Read(ref _taken) >= Volatile.Read(ref _open) && Volatile.Read(ref _taken) < _planned)
                {
                    Monitor.Wait(_gate);
                }
            }
            finally
            {
                Interlocked.Decrement(ref _blocked);
            }
        }
    }

    /// <summary>Wakes the blocked workers, after <see cref="_open"/> or <see cref="_closed"/> was written.</summary>
    private void Wake()
    {
        Interlocked.MemoryBarrier();
        if (Volatile.Read(ref _blocked) > 0)
        {
            lock (_gate)
            {
                Monitor.PulseAll(_gate);
            }
        }
    }

    /// <summary>The calling thread's part: opens and queues experts in order, copies pieces in between.</summary>
    private void Lead()
    {
        int opened = 0, queued = 0, capacity = Math.Max(1, _target.Capacity);
        long start = CpuProfiler.Start(), blocked = 0;
        var spin = new SpinWait();
        while (queued < _count)
        {
            _ct.ThrowIfCancellationRequested();
            if (_error is { } error)
            {
                throw new AggregateException("A CPU worker failed", error);
            }
            while (opened < _count && opened - queued < capacity)
            {
                byte* staging = _target.TryOpen(opened);
                if (staging is null)
                {
                    break;
                }
                int pieces = _pieces.Add(staging, _weights[opened]);
                Volatile.Write(ref _left[opened], pieces);
                opened++;
                Volatile.Write(ref _open, _pieces.Count); // publishes the item above
                Wake();
            }
            if (queued < opened && Volatile.Read(ref _left[queued]) == 0)
            {
                if (queued == _count - 1)
                {
                    CpuProfiler.Stop("moe.upload-memcpy", start + blocked);
                }
                _target.Queue(queued);
                Queued = ++queued;
                spin.Reset();
            }
            else if (TryCopyPiece())
            {
                spin.Reset();
            }
            else if (opened == queued)
            {
                // The GPU still reads every staging buffer the next experts could take.
                long wait = CpuProfiler.Start();
                _target.WaitOpen(opened);
                if (wait != 0)
                {
                    CpuProfiler.Stop("moe.upload-wait", wait);
                    blocked += Stopwatch.GetTimestamp() - wait;
                }
            }
            else
            {
                spin.SpinOnce(sleep1Threshold: -1); // other threads copy the last open pieces
            }
        }
    }

    /// <summary>Takes the next open piece and copies it; false when there is none.</summary>
    private bool TryCopyPiece()
    {
        int piece;
        do
        {
            piece = Volatile.Read(ref _taken);
            if (piece >= Volatile.Read(ref _open))
            {
                return false;
            }
        }
        while (Interlocked.CompareExchange(ref _taken, piece + 1, piece) != piece);
        BeforePiece?.Invoke(piece);
        _pieces.Copy(piece);
        // A locked operation: it also drains the write-combining buffers before the count can be seen.
        Interlocked.Decrement(ref _left[_pieces.ExpertOf(piece)]);
        return true;
    }
}
