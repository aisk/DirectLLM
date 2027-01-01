namespace DirectLLM.Runtime;

/// <summary>The engine-wide lock around forward passes (see <see cref="Engine"/>): a FIFO ticket gate. Waiters are
/// served strictly in arrival order (a Monitor lets one thread win repeatedly, so a busy session could starve the
/// others), and <see cref="EnterAsync"/> waits without blocking a thread (server requests queued behind a long
/// prefill do not pin thread-pool threads).
///
/// Holding the gate is tied to a <see cref="Lease"/>. <see cref="Enter"/> makes the lease current for the calling
/// thread, so nested <see cref="Enter"/> calls on that thread are free (reentrant); a lease taken with
/// <see cref="EnterAsync"/> is made current for synchronous work, on whatever thread runs it, with
/// <see cref="Lease.Run{T}"/>. The current lease is thread-local on purpose: it must not flow into tasks started
/// while holding the gate (those wait their turn). Do not await while holding the gate through
/// <see cref="Enter"/>.</summary>
internal sealed class EngineGate
{
    private readonly object _sync = new();
    private readonly Func<long> _clock;
    private TaskCompletionSource? _free;

    /// <param name="clock">Milliseconds for <see cref="LastRelease"/> (default <see cref="Environment.TickCount64"/>;
    /// tests pass a fake clock).</param>
    public EngineGate(Func<long>? clock = null) => _clock = clock ?? (() => Environment.TickCount64);
    private readonly LinkedList<TaskCompletionSource<Lease>> _queue = new();
    [ThreadStatic]
    private static Lease? t_current;
    private Lease? _owner;

    /// <summary>Waiters queued behind the current holder.</summary>
    public int Waiting
    {
        get
        {
            lock (_sync)
            {
                return _queue.Count;
            }
        }
    }

    private long _lastRelease = long.MinValue / 2;

    /// <summary>The clock's milliseconds when a lease was last released, background leases
    /// (<see cref="Lease.Background"/>) not counted: when the engine's last work ended. The engine is idle when nobody
    /// holds or waits for the gate and this is old enough (<see cref="EngineBackground"/>).</summary>
    public long LastRelease => Volatile.Read(ref _lastRelease);

    /// <summary>Whether the gate is held (by anyone).</summary>
    public bool IsHeld
    {
        get
        {
            lock (_sync)
            {
                return _owner is not null;
            }
        }
    }

    /// <summary>A task that completes when the gate is next free (at once when it is free now): the background
    /// scheduler waits on it instead of polling while a request runs.</summary>
    public Task WhenFree()
    {
        lock (_sync)
        {
            if (_owner is null)
            {
                return Task.CompletedTask;
            }
            _free ??= new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            return _free.Task;
        }
    }

    /// <summary>Whether the calling context holds the gate (inside <see cref="Enter"/> or <see cref="Lease.Run{T}"/>).</summary>
    public bool IsHeldByCurrentContext => t_current is { } l && ReferenceEquals(Volatile.Read(ref _owner), l);

    /// <summary>Blocks until it is this caller's turn (FIFO) and holds the gate until the result is disposed.
    /// Reentrant: returns at once (and releases nothing) when the calling context already holds it.</summary>
    public Releaser Enter(CancellationToken ct = default)
    {
        if (IsHeldByCurrentContext)
        {
            return default;
        }
        Lease lease = Acquire(ct).GetAwaiter().GetResult();
        Lease? previous = t_current;
        t_current = lease;
        return new Releaser(lease, previous);
    }

    /// <summary>Takes the gate only if nobody holds it or waits for it (never blocks, never jumps the queue); the
    /// caller then holds it until <paramref name="releaser"/> is disposed. Reentrant like <see cref="Enter"/>.
    /// <paramref name="background"/>: the lease is <see cref="Lease.Background"/> (housekeeping that yields to
    /// everything else: <see cref="EngineBackground"/>'s work).</summary>
    public bool TryEnter(out Releaser releaser, bool background = false)
    {
        releaser = default;
        if (IsHeldByCurrentContext)
        {
            return true;
        }
        Lease lease;
        lock (_sync)
        {
            if (_owner is not null || _queue.Count > 0)
            {
                return false;
            }
            _owner = lease = new Lease(this) { Background = background };
        }
        Lease? previous = t_current;
        t_current = lease;
        releaser = new Releaser(lease, previous);
        return true;
    }

    /// <summary>Waits asynchronously for this caller's turn (FIFO). Dispose the lease to release the gate; run
    /// synchronous work that takes the gate again with <see cref="Lease.Run{T}"/>.</summary>
    public Task<Lease> EnterAsync(CancellationToken ct = default) => Acquire(ct);

    private Task<Lease> Acquire(CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        TaskCompletionSource<Lease> tcs;
        LinkedListNode<TaskCompletionSource<Lease>> node;
        lock (_sync)
        {
            if (_owner is null)
            {
                _owner = new Lease(this);
                return Task.FromResult(_owner);
            }
            tcs = new TaskCompletionSource<Lease>(TaskCreationOptions.RunContinuationsAsynchronously);
            node = _queue.AddLast(tcs);
        }
        if (ct.CanBeCanceled)
        {
            CancellationTokenRegistration registration = ct.Register(() =>
            {
                lock (_sync)
                {
                    // Still queued: leave the queue. Already granted: the caller owns the gate and releases it.
                    if (node.List is not null)
                    {
                        _queue.Remove(node);
                        tcs.TrySetCanceled(ct);
                    }
                }
            });
            tcs.Task.ContinueWith(static (_, r) => ((CancellationTokenRegistration)r!).Dispose(), registration,
                TaskScheduler.Default);
        }
        return tcs.Task;
    }

    private void Release(Lease lease)
    {
        TaskCompletionSource? free = null;
        lock (_sync)
        {
            if (!ReferenceEquals(_owner, lease))
            {
                return; // released twice
            }
            if (!lease.Background)
            {
                Volatile.Write(ref _lastRelease, _clock());
            }
            if (_queue.First is { } next)
            {
                _queue.RemoveFirst();
                _owner = new Lease(this);
                next.Value.TrySetResult(_owner);
            }
            else
            {
                _owner = null;
                (free, _free) = (_free, null);
            }
        }
        free?.TrySetResult();
    }

    /// <summary>A turn at the gate. Disposing it hands the gate to the next waiter.</summary>
    public sealed class Lease : IDisposable
    {
        private readonly EngineGate _gate;

        internal Lease(EngineGate gate) => _gate = gate;

        /// <summary>Work that yields to everything else (<see cref="EngineBackground"/>'s): its release does not count
        /// as the engine's last work (<see cref="LastRelease"/>).</summary>
        public bool Background { get; set; }

        /// <summary>Runs <paramref name="work"/> with this lease current, so the gate taken inside it (e.g. by
        /// <see cref="Session"/> methods) is this lease (reentrant) instead of a new wait.</summary>
        public T Run<T>(Func<T> work)
        {
            Lease? previous = t_current;
            t_current = this;
            try
            {
                return work();
            }
            finally
            {
                t_current = previous;
            }
        }

        internal static void RestoreCurrent(Lease? previous) => t_current = previous;

        public void Dispose() => _gate.Release(this);
    }

    /// <summary>Releases a gate taken by <see cref="Enter"/> (a no-op for a reentrant enter).</summary>
    public readonly struct Releaser : IDisposable
    {
        private readonly Lease? _lease;
        private readonly Lease? _previous;

        internal Releaser(Lease lease, Lease? previous)
        {
            _lease = lease;
            _previous = previous;
        }

        public void Dispose()
        {
            if (_lease is null)
            {
                return;
            }
            Lease.RestoreCurrent(_previous);
            _lease.Dispose();
        }
    }
}

/// <summary>Says when a request waits for the gate, to the work that holds it and can stop early.</summary>
internal sealed class RequestWatch : IDisposable
{
    // Not disposed: a last tick of the timer may still use it.
    private readonly CancellationTokenSource _arrived = new();
    private readonly Timer _timer;

    public RequestWatch(EngineGate gate) => _timer = new Timer(_ =>
    {
        if (gate.Waiting > 0)
        {
            _arrived.Cancel();
        }
    }, null, 0, 50);

    /// <summary>Cancelled once a request waits.</summary>
    public CancellationToken Arrived => _arrived.Token;

    public void Dispose() => _timer.Dispose();
}
