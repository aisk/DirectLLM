using System.Diagnostics;
using System.Runtime.InteropServices;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Storage;

/// <summary>Where the host copy of the routed experts comes from.</summary>
public enum ExpertSource
{
    /// <summary>The planner decides (arena when the experts do not fit comfortably in free RAM or a RAM budget is
    /// set, else the mmap).</summary>
    Auto,

    /// <summary>The memory-mapped GGUF: the OS page cache is the RAM tier (implicit, unbounded), the file the SSD
    /// tier.</summary>
    Mmap,

    /// <summary>The host expert arena: fixed RAM budget, filled by unbuffered reads of the file.</summary>
    Arena,
}

/// <summary>Advisory read-ahead of the next layer's experts.</summary>
public enum PrefetchMode
{
    /// <summary>On in decode when the SSD is fast (<see cref="ExpertStoreOptions.PrefetchMinSsdBandwidth"/>) and the
    /// measured demand volume is high enough to be worth hiding. On a bandwidth-bound SSD prefetch only adds reads
    /// (measured on a SATA SSD: 6% slower), so auto leaves it off there. An SSD that was never calibrated
    /// (<see cref="ExpertStoreOptions.SsdBandwidth"/> 0) counts as unknown and auto leaves prefetch off too, with a
    /// note at load: guessing "fast" would cost the measured 6% on the SATA SSDs where that guess is wrong.</summary>
    Auto,
    On,
    Off,
}

public sealed record ExpertStoreOptions
{
    /// <summary>Arena slots (one expert each).</summary>
    public required int Slots { get; init; }

    /// <summary>Reads in flight (reader threads).</summary>
    public int QueueDepth { get; init; } = 4;

    /// <summary>Largest single read after merging adjacent extents.</summary>
    public int MaxReadBytes { get; init; } = 8 << 20;

    /// <summary>Bypass the OS page cache (falls back to buffered reads with a warning if refused).</summary>
    public bool Unbuffered { get; init; } = true;

    public PrefetchMode Prefetch { get; init; } = PrefetchMode.Auto;

    /// <summary>Auto prefetch turns on when the demand reads average at least this many bytes per decoded token.</summary>
    public long PrefetchMinBytesPerToken { get; init; } = 16L << 20;

    /// <summary>Random read rate of the SSD (bytes/s, from the calibration; 0 = unknown: auto prefetch stays off).</summary>
    public double SsdBandwidth { get; init; }

    /// <summary>Auto prefetch needs at least this SSD random read rate: below it the SSD is saturated by the demand
    /// reads alone, and a prefetch's wrong guesses and evictions only add traffic.</summary>
    public double PrefetchMinSsdBandwidth { get; init; } = 2e9;

    /// <summary>Experts predicted per layer by the lookahead router (top-k of the next layer's router).</summary>
    public int PrefetchPerLayer { get; init; }

    /// <summary>Prefetch reads in flight at most (loading slots cannot be evicted).</summary>
    public int MaxPrefetchInFlight { get; init; } = ExpertStore.DefaultMaxPrefetchInFlight;

    /// <summary>How long a demand reservation waits for prefetches in flight and background-upload holds to release
    /// a slot before it gives up (the arena is too small for the step).</summary>
    public TimeSpan SlotWaitTimeout { get; init; } = TimeSpan.FromSeconds(30);

    /// <summary>How long <see cref="ExpertStore.Dispose"/> waits for background-upload holds before it gives up and
    /// leaks the arena memory instead of freeing memory a copy may still read.</summary>
    public TimeSpan HoldDisposeTimeout { get; init; } = TimeSpan.FromSeconds(10);

    /// <summary>Demote experts of large (prefill) batches to the eviction end. Off by default: the experts of the
    /// last prefill chunk are the ones the following decode is most likely to need, and the arena (unlike the VRAM
    /// cache) only sees each prefill expert once per chunk anyway.</summary>
    public bool ScanDemotion { get; init; }

    public Action<string>? Log { get; init; }
}

/// <summary>The host tiers of the routed experts: a <see cref="HostExpertArena"/> (RAM, fixed budget) over an
/// <see cref="ExpertFileReader"/> (the GGUF file on the SSD, read without the page cache). One per model, shared by
/// the MoE blocks of every device; each block reads through its layer's <see cref="ArenaExpertWeights"/>.
///
/// An arena slot holds one expert as [gate | up | down] in GGUF layout (the same packing as a VRAM slot), so the CPU
/// kernels compute straight from it and uploads copy it in one piece. Misses of one step are read together: their
/// extents (three per expert; consecutive experts of a matrix are adjacent in the file and merge) go to the reader as
/// one group, several reads in flight.
///
/// Prefetch (advisory, decode): before a layer waits for its own misses, the next layer's router is applied to its
/// input as predicted from the current hidden state (<see cref="IRouterInput"/>; ds4's lookahead: the residual changes
/// little in one layer) and the predicted experts that are
/// neither in RAM nor (for GPU layers) in VRAM are read in the background. Prefetch reservations never evict pinned,
/// loading or recently used entries, and demand reads are queued ahead of them.
///
/// Not thread safe except where noted: the forward pass (under the engine gate) drives it (<see cref="BeginStep"/>,
/// <see cref="Acquire"/>, <see cref="Lookahead"/>, <see cref="IssuePrefetch"/>, <see cref="Prefetch"/> and the
/// <c>_loading</c> / <c>_prefetched</c> tables; debug builds assert that no two threads are inside them at once);
/// reader threads only publish finished reads and background uploads only release their holds.</summary>
public sealed unsafe class ExpertStore : IDisposable
{
    private readonly ExpertStoreOptions _o;
    private readonly ModelConfig _c;
    private readonly LayerInfo[] _layers;
    private readonly ReadGroup?[] _loading;
    private readonly bool[] _prefetched;
    private readonly Action<string> _log;
    private readonly CpuBackend? _cpu;
    private readonly WeightRef[] _routers;
    private int _prefetchInFlight;
    private int _holds;
    private int _disposed;
    private readonly object _releaseSignal = new();
    private bool _prefetchErrorLogged;

    // Per-step scratch of Acquire / Prefetch (forward thread only), reused to avoid allocations per step.
    private readonly List<FileExtent> _extents = new(), _retryExtents = new(), _pfExtents = new();
    private readonly List<int> _reserved = new(), _pfSlots = new();
    private readonly List<(int Slot, ReadGroup? Group, int Expert)> _waits = new();
    private long _stamp = 1;
    private long _demandBytes, _demandBytesAtStep;
    private int _stepTokens;
    private double _demandPerToken;
    private bool _tokenSeen;

    // Pending lookahead (issued once the current layer's demand reads are queued).
    private int _pendingLayer = -1;
    private int[] _pendingExperts = [];
    private int _pendingCount;
    private float[] _laNorm = [], _laLogits = [];

    private readonly record struct LayerInfo(long GateOffset, long UpOffset, long DownOffset, long GateBytes,
        long UpBytes, long DownBytes, GgmlType GateType, GgmlType UpType, GgmlType DownType, int GateFile,
        int UpFile, int DownFile)
    {
        public long Bytes => GateBytes + UpBytes + DownBytes;
    }

    /// <summary><paramref name="cpu"/> and <paramref name="routerInput"/> (the family's router-input predictor)
    /// enable the decode lookahead (<see cref="Lookahead"/>).</summary>
    public ExpertStore(GgufFile file, ModelConfig config, ExpertStoreOptions options, ExpertStats? stats = null,
        CpuBackend? cpu = null, IRouterInput? routerInput = null)
    {
        _o = options;
        _c = config;
        RouterInput = routerInput;
        _cpu = cpu;
        _log = options.Log ?? (_ => { });
        Stats = stats ?? new ExpertStats();
        Stats.ArenaEnabled = true;
        int n = config.LayerCount, nExp = config.ExpertCount;
        _layers = new LayerInfo[n];
        _routers = new WeightRef[n];
        long slotBytes = 0;
        for (int l = 0; l < n; l++)
        {
            string p = $"blk.{l}.";
            GgufTensor gate = file.GetTensor(p + "ffn_gate_exps.weight");
            GgufTensor up = file.GetTensor(p + "ffn_up_exps.weight");
            GgufTensor down = file.GetTensor(p + "ffn_down_exps.weight");
            int nEmbd = config.EmbeddingLength, nff = config.ExpertFeedForwardLength;
            MmapExpertWeights.CheckExperts(gate, nEmbd, nff, nExp);
            MmapExpertWeights.CheckExperts(up, nEmbd, nff, nExp);
            MmapExpertWeights.CheckExperts(down, nff, nEmbd, nExp);
            _layers[l] = new LayerInfo(gate.FileOffset, up.FileOffset, down.FileOffset,
                GgmlTypeInfo.RowSize(gate.Type, nEmbd) * nff, GgmlTypeInfo.RowSize(up.Type, nEmbd) * nff,
                GgmlTypeInfo.RowSize(down.Type, nff) * nEmbd, gate.Type, up.Type, down.Type, gate.Shard, up.Shard,
                down.Shard);
            slotBytes = Math.Max(slotBytes, _layers[l].Bytes);
            if (file.FindTensor(p + "ffn_gate_inp.weight") is { Dims.Length: 2 } router &&
                routerInput?.Covers(l) == true)
            {
                _routers[l] = WeightRef.From(file, router);
            }
        }
        int minSlots = MinSlots(config);
        if (options.Slots < minSlots)
        {
            throw new ArgumentOutOfRangeException(nameof(options), options.Slots,
                $"the expert arena needs at least {minSlots} slots ({(minSlots * slotBytes) >> 20} MiB)");
        }
        int slots = (int)Math.Min(options.Slots, (long)n * nExp);
        Arena = new HostExpertArena(slots, slotBytes, n * nExp);
        try
        {
            Reader = new ExpertFileReader(file.Shards.Select(s => s.Path).ToArray(), options.QueueDepth, options.MaxReadBytes, options.Unbuffered,
                _log);
        }
        catch
        {
            Arena.Dispose();
            throw;
        }
        _loading = new ReadGroup?[slots];
        _prefetched = new bool[slots];
        _providers = new ArenaExpertWeights?[n];
        _bytesAtStart = Reader.BytesRead;
        if (options.Prefetch == PrefetchMode.Auto && options.SsdBandwidth <= 0)
        {
            _log("note: prefetch auto stays off: the SSD holding the model is not calibrated " +
                 "(calibrating the model's drive measures it; the debug key ssd-prefetch=on forces it)");
        }
    }

    /// <summary>Default of <see cref="ExpertStoreOptions.MaxPrefetchInFlight"/>.</summary>
    public const int DefaultMaxPrefetchInFlight = 24;

    /// <summary>Holds in flight at most (background uploads of the GPU MoE path): at least the GPU uploader's
    /// async slots (Gpu.ExpertUploader.AsyncSlots, checked by a test). A literal, so Storage does not depend on Gpu.</summary>
    public const int MaxHolds = 2;

    /// <summary>Fewest arena slots that work: every expert of one layer (a prefill batch) plus headroom for a
    /// decode step's experts, the prefetches in flight (loading slots cannot be evicted) and the holds:
    /// max(4k, <see cref="DefaultMaxPrefetchInFlight"/> + <see cref="MaxHolds"/>).</summary>
    public static int MinSlots(ModelConfig c) =>
        c.ExpertCount + Math.Max(4 * c.ExpertUsedCount, DefaultMaxPrefetchInFlight + MaxHolds);

    public HostExpertArena Arena { get; }

    public ExpertFileReader Reader { get; }

    public ExpertStats Stats { get; }

    public ExpertStoreOptions Options => _o;

    public bool IsDisposed => Volatile.Read(ref _disposed) != 0;

    /// <summary>Prefetch reads in flight.</summary>
    public int PrefetchesInFlight => Volatile.Read(ref _prefetchInFlight);

    /// <summary>Holds (background uploads) not yet released.</summary>
    public int HoldsInFlight => Volatile.Read(ref _holds);

    // ------------------------------------------------------------------ forward-thread assertion (debug builds)

    private int _forwardThread, _forwardDepth;

    [Conditional("DEBUG")]
    private void EnterForward()
    {
        int me = Environment.CurrentManagedThreadId;
        int owner = Interlocked.CompareExchange(ref _forwardThread, me, 0);
        Debug.Assert(owner == 0 || owner == me,
            $"ExpertStore: forward-thread member entered by thread {me} while thread {owner} is inside");
        _forwardDepth++;
    }

    [Conditional("DEBUG")]
    private void ExitForward()
    {
        if (--_forwardDepth == 0)
        {
            Volatile.Write(ref _forwardThread, 0);
        }
    }

    private void SignalRelease()
    {
        lock (_releaseSignal)
        {
            Monitor.PulseAll(_releaseSignal);
        }
    }

    /// <summary>Waits until a prefetch completes or a hold is released (either may free a slot). Returns false at
    /// once when none is outstanding (nothing will free a slot by itself), or after <paramref name="timeout"/>.</summary>
    private bool WaitForRelease(TimeSpan timeout)
    {
        lock (_releaseSignal)
        {
            if (Volatile.Read(ref _prefetchInFlight) == 0 && Volatile.Read(ref _holds) == 0)
            {
                return false;
            }
            return Monitor.Wait(_releaseSignal, timeout > TimeSpan.Zero ? timeout : TimeSpan.Zero);
        }
    }

    private readonly ArenaExpertWeights?[] _providers;
    private readonly long _bytesAtStart;

    /// <summary>The weight provider of MoE layer <paramref name="layer"/> (one per layer, cached).</summary>
    public ArenaExpertWeights ForLayer(int layer) =>
        _providers[layer] ??= new ArenaExpertWeights(this, layer, _c.ExpertCount, _c.EmbeddingLength,
            _c.ExpertFeedForwardLength, _layers[layer].GateType, _layers[layer].UpType, _layers[layer].DownType,
            _layers[layer].GateBytes, _layers[layer].UpBytes);

    /// <summary>Predicts a layer's router input for <see cref="Lookahead"/> (null: no lookahead).</summary>
    public IRouterInput? RouterInput { get; }

    /// <summary>Whether prefetch is active for the current step (decode, and with Auto enough measured misses).</summary>
    public bool PrefetchActive => _o.Prefetch switch
    {
        PrefetchMode.On => _stepTokens == 1,
        PrefetchMode.Off => false,
        _ => _stepTokens == 1 && _o.SsdBandwidth >= _o.PrefetchMinSsdBandwidth &&
             _demandPerToken >= _o.PrefetchMinBytesPerToken,
    };

    /// <summary>Called by the first MoE layer of every forward step: advances the use stamp (prefetch protects the
    /// entries of the current and the previous step) and updates the measured demand volume per token.</summary>
    public void BeginStep(int tokens)
    {
        EnterForward();
        if (_tokenSeen && _stepTokens > 0)
        {
            double perToken = (double)(_demandBytes - _demandBytesAtStep) / _stepTokens;
            _demandPerToken = _stepTokens == 1 ? 0.8 * _demandPerToken + 0.2 * perToken : _demandPerToken;
        }
        _tokenSeen = true;
        _demandBytesAtStep = _demandBytes;
        _stepTokens = tokens;
        _stamp++;
        SyncReaderStats();
        ExitForward();
    }

    /// <summary>Copies the reader's byte and read counters into <see cref="Stats"/>.</summary>
    public void SyncReaderStats()
    {
        Interlocked.Exchange(ref Stats.SsdBytes, Reader.BytesRead - _bytesAtStart);
        Interlocked.Exchange(ref Stats.SsdReads, Reader.Reads);
    }

    private int Key(int layer, int expert) => layer * _c.ExpertCount + expert;

    private void AddExtents(List<FileExtent> extents, int layer, int expert, int slot)
    {
        LayerInfo l = _layers[layer];
        byte* dst = Arena.Slot(slot);
        extents.Add(new FileExtent(l.GateOffset + expert * l.GateBytes, l.GateBytes, (nint)dst, l.GateFile));
        extents.Add(new FileExtent(l.UpOffset + expert * l.UpBytes, l.UpBytes, (nint)(dst + l.GateBytes), l.UpFile));
        extents.Add(new FileExtent(l.DownOffset + expert * l.DownBytes, l.DownBytes,
            (nint)(dst + l.GateBytes + l.UpBytes), l.DownFile));
    }

    /// <summary>Pins <paramref name="experts"/> of <paramref name="layer"/> in the arena, reading the missing ones
    /// from the file (one group, several reads in flight) and waiting for prefetches in flight; writes their slots
    /// to <paramref name="slots"/>. A pending lookahead prefetch is queued behind the demand reads. When every slot is
    /// pinned or loading, waits for prefetches and holds to release one (up to
    /// <see cref="ExpertStoreOptions.SlotWaitTimeout"/>). On failure every pin taken here is released, after the
    /// reads into the slots reserved here have finished. <paramref name="count"/> = false leaves the hit / miss
    /// statistics alone (holds).</summary>
    public void Acquire(int layer, ReadOnlySpan<int> experts, Span<int> slots, bool scan = false, bool count = true)
    {
        EnterForward();
        long t0 = CpuProfiler.Start();
        List<FileExtent> extents = _extents;
        List<int> reserved = _reserved;
        List<(int Slot, ReadGroup? Group, int Expert)> waits = _waits;
        extents.Clear();
        reserved.Clear();
        waits.Clear();
        ReadGroup? demand = null;
        int pinned = 0;
        try
        {
            for (int i = 0; i < experts.Length; i++)
            {
                int e = experts[i];
                int key = Key(layer, e);
                if (Arena.TryPin(key, _stamp, out int slot, out bool ready))
                {
                    pinned = i + 1;
                    if (count)
                    {
                        Interlocked.Increment(ref Stats.ArenaHits);
                    }
                    if (_prefetched[slot])
                    {
                        _prefetched[slot] = false;
                        Interlocked.Increment(ref Stats.PrefetchUsed);
                    }
                    if (!ready)
                    {
                        waits.Add((slot, _loading[slot], e));
                    }
                }
                else
                {
                    slot = ReserveDemand(layer, e, scan);
                    pinned = i + 1;
                    _prefetched[slot] = false;
                    _loading[slot] = null;
                    reserved.Add(slot);
                    AddExtents(extents, layer, e, slot);
                    if (count)
                    {
                        Interlocked.Increment(ref Stats.ArenaMisses);
                    }
                    _demandBytes += _layers[layer].Bytes;
                }
                slots[i] = slot;
            }
            demand = extents.Count > 0 ? Reader.Submit(CollectionsMarshal.AsSpan(extents)) : null;
            IssuePrefetch();
            demand?.Wait();
            demand?.ThrowIfFailed();
            foreach ((int slot, ReadGroup? group, int e) in waits)
            {
                group?.Wait();
                if (!Arena.IsReady(slot))
                {
                    // The prefetch failed while we held a pin (the slot is orphaned): read it ourselves. If this read
                    // fails too, releasing our pin below frees the slot.
                    _retryExtents.Clear();
                    AddExtents(_retryExtents, layer, e, slot);
                    Reader.Read(CollectionsMarshal.AsSpan(_retryExtents));
                    Arena.Publish(slot);
                }
            }
            foreach (int s in reserved)
            {
                Arena.Publish(s);
            }
        }
        catch
        {
            // A lane may still be copying into a slot reserved here: never free one before its group is done.
            demand?.Wait();
            for (int i = 0; i < pinned; i++)
            {
                if (reserved.Contains(slots[i]) && !Arena.IsReady(slots[i]))
                {
                    Arena.Abort(slots[i], force: true);
                }
                else
                {
                    Arena.Unpin(slots[i]); // an orphaned slot (failed prefetch, failed re-read) goes with its last pin
                }
            }
            throw;
        }
        finally
        {
            SyncReaderStats();
            CpuProfiler.Stop("moe.arena-acquire", t0);
            ExitForward();
        }
    }

    /// <summary>Reserves a slot for a demand miss. Running out is usually transient: prefetch fills (loading) and
    /// background-upload holds (pinned) release their slots on their own, so this waits for them and retries. It
    /// fails only when nothing is outstanding (the step itself pins every slot) or the wait times out.</summary>
    private int ReserveDemand(int layer, int expert, bool scan)
    {
        int key = Key(layer, expert);
        long t0 = Stopwatch.GetTimestamp();
        while (true)
        {
            int slot = Arena.Reserve(key, _stamp, scan: scan);
            if (slot >= 0)
            {
                return slot;
            }
            TimeSpan left = _o.SlotWaitTimeout - Stopwatch.GetElapsedTime(t0);
            if (left <= TimeSpan.Zero || !WaitForRelease(left))
            {
                // Nothing outstanding, or the wait timed out. One more try: a release may have just happened.
                slot = Arena.Reserve(key, _stamp, scan: scan);
                if (slot >= 0)
                {
                    return slot;
                }
                throw new InvalidOperationException(
                    $"the expert arena ({Arena.Slots} slots) has no unpinned slot left for blk.{layer} expert {expert} " +
                    $"({PrefetchesInFlight} prefetches and {HoldsInFlight} holds outstanding)");
            }
        }
    }

    /// <summary>Pins one expert (read if missing) until the returned lease is disposed, from any thread (background
    /// uploads). Not counted in the hit / miss statistics.</summary>
    public IDisposable Hold(int layer, int expert)
    {
        Span<int> slot = stackalloc int[1];
        Acquire(layer, [expert], slot, count: false);
        Interlocked.Increment(ref _holds);
        return new Lease(this, slot[0]);
    }

    private sealed class Lease(ExpertStore store, int slot) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
            {
                store.Arena.Unpin(slot);
                Interlocked.Decrement(ref store._holds);
                store.SignalRelease();
            }
        }
    }

    public void Unpin(int slot) => Arena.Unpin(slot);

    /// <summary>Lookahead for decode: predicts layer <paramref name="layer"/> + 1's router input from the residual
    /// <paramref name="hidden"/> (one token, <see cref="IRouterInput.Width"/> floats; <see cref="RouterInput"/>),
    /// applies its router and remembers its top experts for prefetch, skipping those
    /// <paramref name="skip"/> says are cached elsewhere (VRAM). The reads are issued by the next
    /// <see cref="Acquire"/> (behind its demand reads) or by <see cref="IssuePrefetch"/>.</summary>
    public void Lookahead(int layer, float* hidden, Func<int, int, bool>? skip = null)
    {
        EnterForward();
        try
        {
            LookaheadCore(layer, hidden, skip);
        }
        finally
        {
            ExitForward();
        }
    }

    private void LookaheadCore(int layer, float* hidden, Func<int, int, bool>? skip)
    {
        _pendingLayer = -1;
        int next = layer + 1;
        if (!PrefetchActive || _cpu is null || next >= _c.LayerCount || _routers[next].Data == null)
        {
            return;
        }
        long t0 = CpuProfiler.Start();
        int nEmbd = _c.EmbeddingLength, nExp = _c.ExpertCount;
        if (_laNorm.Length < nEmbd)
        {
            _laNorm = new float[nEmbd];
        }
        if (_laLogits.Length < nExp)
        {
            _laLogits = new float[nExp];
        }
        fixed (float* norm = _laNorm, logits = _laLogits)
        {
            RouterInput!.Predict(next, hidden, norm);
            _cpu.MatMul.Run(_routers[next], norm, 1, logits);
        }
        int want = Math.Min(nExp, _o.PrefetchPerLayer > 0 ? _o.PrefetchPerLayer : _c.ExpertUsedCount);
        if (_pendingExperts.Length < want)
        {
            _pendingExperts = new int[want];
        }
        _pendingCount = 0;
        Span<bool> taken = stackalloc bool[nExp];
        for (int j = 0; j < want; j++)
        {
            int best = -1;
            for (int e = 0; e < nExp; e++)
            {
                if (!taken[e] && (best < 0 || _laLogits[e] > _laLogits[best]))
                {
                    best = e;
                }
            }
            taken[best] = true;
            if (skip?.Invoke(next, best) != true)
            {
                _pendingExperts[_pendingCount++] = best;
            }
        }
        _pendingLayer = _pendingCount > 0 ? next : -1;
        CpuProfiler.Stop("moe.lookahead", t0);
    }

    /// <summary>Issues the pending lookahead prefetch, if any (advisory; never blocks).</summary>
    public void IssuePrefetch()
    {
        if (_pendingLayer < 0)
        {
            return;
        }
        int layer = _pendingLayer;
        _pendingLayer = -1;
        Prefetch(layer, _pendingExperts.AsSpan(0, _pendingCount));
    }

    /// <summary>Starts background reads of the experts of <paramref name="layer"/> that are not in the arena. Only
    /// free slots or entries unused in the current and previous step are taken; at most
    /// <see cref="ExpertStoreOptions.MaxPrefetchInFlight"/> are in flight. Returns the number of reads started.
    /// Advisory: a failure to queue the reads (e.g. the reader is closed) drops them and returns 0.</summary>
    public int Prefetch(int layer, ReadOnlySpan<int> experts)
    {
        EnterForward();
        try
        {
            return PrefetchCore(layer, experts);
        }
        finally
        {
            ExitForward();
        }
    }

    private int PrefetchCore(int layer, ReadOnlySpan<int> experts)
    {
        if (IsDisposed)
        {
            return 0;
        }
        List<FileExtent> extents = _pfExtents;
        List<int> slots = _pfSlots;
        extents.Clear();
        slots.Clear();
        foreach (int e in experts)
        {
            if (Volatile.Read(ref _prefetchInFlight) + slots.Count >= _o.MaxPrefetchInFlight)
            {
                break;
            }
            int key = Key(layer, e);
            if (Arena.Find(key) >= 0)
            {
                continue;
            }
            int slot = Arena.Reserve(key, _stamp, advisory: true, protectFrom: _stamp - 1);
            if (slot < 0)
            {
                break; // nothing old enough to evict
            }
            slots.Add(slot);
            _prefetched[slot] = true;
            AddExtents(extents, layer, e, slot);
        }
        if (slots.Count == 0)
        {
            return 0;
        }
        int[] filled = slots.ToArray();
        Interlocked.Add(ref _prefetchInFlight, filled.Length);
        ReadGroup g;
        try
        {
            g = Reader.Submit(CollectionsMarshal.AsSpan(extents), advisory: true, onComplete: grp =>
            {
                foreach (int s in filled)
                {
                    if (grp.Failed)
                    {
                        Arena.Abort(s); // a pinned slot stays reserved (orphaned): its waiter reads it again
                    }
                    else
                    {
                        Arena.Publish(s);
                    }
                }
                Interlocked.Add(ref _prefetchInFlight, -filled.Length);
                SignalRelease();
            });
        }
        catch (Exception ex)
        {
            // Nothing was queued: nobody else knows these slots yet (only this thread pins), so drop them.
            foreach (int s in filled)
            {
                _prefetched[s] = false;
                Arena.Abort(s);
            }
            Interlocked.Add(ref _prefetchInFlight, -filled.Length);
            SignalRelease();
            if (!_prefetchErrorLogged)
            {
                _prefetchErrorLogged = true;
                _log($"warning: expert prefetch failed ({ex.Message}); continuing without it");
            }
            return 0;
        }
        Interlocked.Add(ref Stats.Prefetched, filled.Length);
        foreach (int s in filled)
        {
            _loading[s] = g;
        }
        return filled.Length;
    }

    /// <summary>Waits until no prefetch is in flight (tests, shutdown), at most <paramref name="timeout"/> (default
    /// 30 s). Returns whether none is left.</summary>
    public bool WaitForPrefetches(TimeSpan? timeout = null)
    {
        TimeSpan limit = timeout ?? TimeSpan.FromSeconds(30);
        long t0 = Stopwatch.GetTimestamp();
        lock (_releaseSignal)
        {
            while (Volatile.Read(ref _prefetchInFlight) > 0)
            {
                TimeSpan left = limit - Stopwatch.GetElapsedTime(t0);
                if (left <= TimeSpan.Zero)
                {
                    return false;
                }
                Monitor.Wait(_releaseSignal, left);
            }
        }
        return true;
    }

    /// <summary>Closes the reader (queued reads fail, reads in flight finish or are cancelled), waits for the holds of
    /// background uploads (up to <see cref="ExpertStoreOptions.HoldDisposeTimeout"/>), then frees the arena. If a
    /// hold is still out after that, the arena memory is leaked rather than freed under a running copy.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        _pendingLayer = -1;
        Reader.Dispose(); // fails queued reads, joins (or cancels) the reads in flight
        long t0 = Stopwatch.GetTimestamp();
        lock (_releaseSignal)
        {
            while (Volatile.Read(ref _holds) > 0)
            {
                TimeSpan left = _o.HoldDisposeTimeout - Stopwatch.GetElapsedTime(t0);
                if (left <= TimeSpan.Zero)
                {
                    _log($"warning: {Volatile.Read(ref _holds)} expert hold(s) still out after " +
                         $"{_o.HoldDisposeTimeout.TotalSeconds:F0} s; the arena memory is not freed");
                    return;
                }
                Monitor.Wait(_releaseSignal, left);
            }
        }
        Arena.Dispose();
    }
}

/// <summary>The experts of one MoE layer served from the host arena (see <see cref="IExpertWeightProvider"/>).
/// Pointers from <see cref="Get"/> stay valid while the expert is acquired.</summary>
public sealed unsafe class ArenaExpertWeights : IExpertWeightProvider
{
    private readonly ExpertStore _store;
    private readonly int[] _slotOf;
    private readonly List<int> _held = new();
    private int[] _want = [], _slots = [];
    private readonly string _gateName, _upName, _downName;

    internal ArenaExpertWeights(ExpertStore store, int layer, int nExp, int nEmbd, int nff, GgmlType gate,
        GgmlType up, GgmlType down, long gateBytes, long upBytes)
    {
        _store = store;
        Layer = layer;
        ExpertCount = nExp;
        NEmbd = nEmbd;
        Nff = nff;
        GateType = gate;
        UpType = up;
        DownType = down;
        UpOffset = gateBytes;
        DownOffset = gateBytes + upBytes;
        _slotOf = new int[nExp];
        Array.Fill(_slotOf, -1);
        string p = $"blk.{layer}.";
        _gateName = p + "ffn_gate_exps";
        _upName = p + "ffn_up_exps";
        _downName = p + "ffn_down_exps";
    }

    public int Layer { get; }
    public int ExpertCount { get; }
    public int NEmbd { get; }
    public int Nff { get; }
    public GgmlType GateType { get; }
    public GgmlType UpType { get; }
    public GgmlType DownType { get; }
    public long UpOffset { get; }
    public long DownOffset { get; }

    public bool NeedsAcquire => true;

    /// <summary>Whether the expert is acquired (readable through <see cref="Get"/>).</summary>
    public bool IsAcquired(int expert) => _slotOf[expert] >= 0;

    public ExpertWeights Get(int expert)
    {
        if ((uint)expert >= (uint)ExpertCount)
        {
            throw new ArgumentOutOfRangeException(nameof(expert));
        }
        int slot = _slotOf[expert];
        if (slot < 0)
        {
            throw new InvalidOperationException($"blk.{Layer} expert {expert} was not acquired from the arena");
        }
        return At(_store.Arena.Slot(slot));
    }

    private ExpertWeights At(byte* p) => new(
        new WeightRef(_gateName, GateType, NEmbd, Nff, p),
        new WeightRef(_upName, UpType, NEmbd, Nff, p + UpOffset),
        new WeightRef(_downName, DownType, Nff, NEmbd, p + DownOffset));

    public void Acquire(ReadOnlySpan<int> experts, bool scan = false)
    {
        if (_want.Length < experts.Length)
        {
            _want = new int[experts.Length];
            _slots = new int[experts.Length];
        }
        int n = 0;
        foreach (int e in experts)
        {
            if (_slotOf[e] < 0 && _want.AsSpan(0, n).IndexOf(e) < 0)
            {
                _want[n++] = e;
            }
        }
        if (n == 0)
        {
            _store.IssuePrefetch();
            return;
        }
        _store.Acquire(Layer, _want.AsSpan(0, n), _slots.AsSpan(0, n), scan && _store.Options.ScanDemotion);
        for (int i = 0; i < n; i++)
        {
            _slotOf[_want[i]] = _slots[i];
            _held.Add(_want[i]);
        }
    }

    public void Release()
    {
        foreach (int e in _held)
        {
            _store.Unpin(_slotOf[e]);
            _slotOf[e] = -1;
        }
        _held.Clear();
    }

    public IDisposable? Hold(int expert) => _store.Hold(Layer, expert);
}
