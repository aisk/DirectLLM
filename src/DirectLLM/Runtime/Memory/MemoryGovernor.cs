using System.Diagnostics;

namespace DirectLLM.Runtime.Memory;

/// <summary>Watches the memory signals at step boundaries and shrinks elastic memory that Windows demoted
/// (docs/design-memory.md 4.2, 4.3 level 1). Runs on the forward thread under the engine gate, so it never
/// races the device: <see cref="OnStepBoundary"/> is a timestamp compare except about once a second, when it samples
/// the probe and asks <see cref="MemoryPolicy.Decide"/> whether a read probe is due; a probe releases the
/// expert-cache pages found in system memory at once (a demoted page is worse than none: its hits read over PCIe at
/// about 10 GB/s, a miss runs on the CPU at 25). It never touches KV or recurrent state.
///
/// When no forward pass ran for <see cref="MemoryPolicy.IdleAfter"/>, a timer (<see cref="StartIdleTimer"/>) has the
/// engine take the gate and run the same check (<see cref="OnIdle"/>), so an idle server gives way to another program
/// and grows back after it without waiting for a request. When buffers the cache cannot cover stay demoted for
/// <see cref="MemoryPolicy.RebuildSamples"/> samples, the optional items (<see cref="IElasticMemory.Optional"/>: the
/// DirectML attention reservation, the prefill stream, a prefill-only cache) go whole before a layer rebuild is asked
/// (4.3 level 3).
///
/// Growing back (4.4) is slow on purpose: one unit per <see cref="MemoryPolicy.GrowInterval"/>, only after a quiet
/// period without a shrink, only while the item misses, and only with a dead band of free memory above the unit
/// (<see cref="MemoryPolicy.GrowRefusal"/>). A grow that fails, or a unit shrunk again soon after it was added,
/// doubles the quiet period (up to <see cref="MemoryPolicy.MaxGrowQuiet"/>); a unit that survives
/// <see cref="MemoryPolicy.GrowSurvival"/> resets it. Instant decrease and slow increase also keep two adaptive
/// programs from chasing each other. Every action is logged and counted in <see cref="Status"/>.
///
/// Limits the user sets (a VRAM limit or reserve, docs/decisions.md, "Load options are goals and limits") enter
/// through the policy's
/// <see cref="MemoryPolicy.PhysicalFreeFloor"/> and the planner's <see cref="HardwareInfo"/>; the governor itself
/// only reacts to what the machine reports.</summary>
internal sealed class MemoryGovernor : IDisposable
{
    private readonly IMemoryProbe _probe;
    private readonly Action<string> _log;
    private readonly Func<long> _clock;
    private readonly List<IElasticMemory> _items = new();
    private readonly Dictionary<IElasticMemory, GrowState> _grow = new();
    private volatile object _last; // the last MemorySnapshot, boxed: Status reads it from any thread
    private MemorySnapshot _best;
    private long _nextSample;
    private long _lastVerify;
    private bool _failed;
    private volatile bool _disposed;
    private long _lastActive; // stopwatch ticks of the last forward pass's start or end (read by the idle timer)
    private int _forwarding; // forward passes running (ForwardInto may be called without the gate by tests)
    private int _criticalStreak;
    private long _criticalSince;
    private Timer? _idleTimer;
    private int _idleRunning;

    /// <param name="clock">Stopwatch ticks (tests pass a fake clock).</param>
    public MemoryGovernor(IMemoryProbe probe, MemoryPolicy policy, Action<string> log, Func<long>? clock = null)
    {
        _probe = probe;
        Policy = policy;
        _log = log;
        _clock = clock ?? Stopwatch.GetTimestamp;
        _best = probe.Sample();
        _last = _best;
        _lastVerify = _clock();
        _lastActive = _lastVerify;
        _nextSample = _lastVerify + Ticks(policy.SampleInterval);
    }

    public MemoryPolicy Policy { get; }

    /// <summary>Called with each sample after the governor acted on it (the engine's layer rebuild monitor).</summary>
    public Action<MemorySnapshot>? Sampled { get; set; }

    /// <summary>A fresh sample of the signals.</summary>
    public MemorySnapshot Sample()
    {
        MemorySnapshot s = _probe.Sample();
        _last = s;
        return s;
    }

    public IReadOnlyList<IElasticMemory> Items => _items;

    /// <summary>Probes run, and pages (units) released by them or by <see cref="Release"/>.</summary>
    public int Checks { get; private set; }
    public int UnitsReleased { get; private set; }
    public ulong BytesReleased { get; private set; }

    /// <summary>The last action with its reason (null = none yet) and the last probe's bandwidths per item.</summary>
    public string? LastAction { get; private set; }
    public DateTime? LastActionTime { get; private set; }
    // Replaced, never mutated, so Status can read it from another thread.
    private volatile IReadOnlyDictionary<string, IReadOnlyList<double>> _lastBandwidth =
        new Dictionary<string, IReadOnlyList<double>>();

    /// <summary>Units added back by grows, and grows that failed (no memory, or the unit did not stay in VRAM).</summary>
    public int UnitsGrown { get; private set; }
    public ulong BytesGrown { get; private set; }
    public int FailedGrows { get; private set; }

    /// <summary>Checks that released the optional items (shrink level 3): the layer rebuild monitor starts its count
    /// of demoted samples again after each.</summary>
    public int OptionalReleases { get; private set; }

    /// <summary>Live units of the VRAM items the read probe checks (the expert cache's pages; not the
    /// reservations).</summary>
    public int LiveCachePages => _items.Where(i => i.Tier == MemoryTier.Vram && i is not ReservationMemory).Sum(i => i.LiveUnits);

    /// <summary>Grow bookkeeping of one item (stopwatch ticks; long.MinValue = never). <see cref="Owed"/>: units a
    /// pressure shrink took and no grow has given back yet; the item wants them back whether or not it missed since
    /// (the pages held experts that the next request will miss).</summary>
    private sealed class GrowState(TimeSpan quiet, long now)
    {
        public TimeSpan Quiet = quiet;
        public long LastShrink = now;
        public long LastGrow = long.MinValue;
        public int Owed;
    }

    public void Register(IElasticMemory item)
    {
        _items.Add(item);
        _grow[item] = new GrowState(Policy.GrowQuiet, _clock());
    }

    /// <summary>The quiet period <paramref name="item"/> waits after a shrink before it grows.</summary>
    public TimeSpan GrowQuiet(IElasticMemory item) => _grow[item].Quiet;

    /// <summary>Called before every forward step (<c>Session.BeginForward</c>) and between two chunks of a prompt.</summary>
    public void OnStepBoundary()
    {
        if (!Policy.Enabled || _failed)
        {
            return;
        }
        long now = _clock();
        Volatile.Write(ref _lastActive, now);
        if (now < _nextSample && !_probe.TakeSignal())
        {
            return;
        }
        Check(now, idle: false);
    }

    /// <summary>Called when a forward pass starts (<c>Transformer.ForwardInto</c>): not idle until it ends.</summary>
    public void ForwardStarted()
    {
        Interlocked.Increment(ref _forwarding);
        Volatile.Write(ref _lastActive, _clock());
    }

    /// <summary>Called when a forward pass ends: the idle period starts from here.</summary>
    public void ForwardEnded()
    {
        Volatile.Write(ref _lastActive, _clock());
        Interlocked.Decrement(ref _forwarding);
    }

    /// <summary>Whether no forward pass runs or ran for <see cref="MemoryPolicy.IdleAfter"/> (any thread).</summary>
    public bool IsIdle => Volatile.Read(ref _forwarding) == 0 &&
                          _clock() - Volatile.Read(ref _lastActive) >= Ticks(Policy.IdleAfter);

    /// <summary>The idle check, under the gate (the engine's idle timer, <see cref="StartIdleTimer"/>): when no
    /// forward pass ran for <see cref="MemoryPolicy.IdleAfter"/>, samples once per interval (or at a signal) and acts
    /// as at a step boundary, except that no periodic probe runs (an idle engine reads nothing it could slow).
    /// Returns whether the engine is idle (the engine then acts on a pending layer rebuild).</summary>
    public bool OnIdle()
    {
        if (_disposed || !Policy.Enabled || _failed || !IsIdle)
        {
            return false;
        }
        long now = _clock();
        if (now >= _nextSample || _probe.TakeSignal())
        {
            Check(now, idle: true);
        }
        return true;
    }

    /// <summary>Starts the idle timer: twice per <see cref="MemoryPolicy.SampleInterval"/> (so a sample is at most half an
    /// interval late), while
    /// <see cref="IsIdle"/>, it calls <paramref name="tick"/> on a pool thread, which takes the engine gate if it is
    /// free and calls <see cref="OnIdle"/> (a busy gate means a forward pass: not idle). Stopped by
    /// <see cref="Dispose"/>.</summary>
    public void StartIdleTimer(Action tick)
    {
        if (_idleTimer is not null || !Policy.Enabled)
        {
            return;
        }
        _idleTimer = new Timer(_ =>
        {
            if (_disposed || _failed || !IsIdle || Interlocked.Exchange(ref _idleRunning, 1) != 0)
            {
                return;
            }
            try
            {
                tick();
            }
            catch (Exception e)
            {
                _log($"warning: memory: the idle check failed ({e.GetType().Name}: {e.Message})");
            }
            finally
            {
                Volatile.Write(ref _idleRunning, 0);
            }
        }, null, Policy.SampleInterval / 2, Policy.SampleInterval / 2);
    }

    /// <summary>One sample and what follows from it: a read probe when <see cref="MemoryPolicy.Decide"/> asks for one
    /// (level 1), the RAM check (level 2), the optional items under persistent demotion (level 3), else a grow.</summary>
    private void Check(long now, bool idle)
    {
        _nextSample = now + Ticks(Policy.SampleInterval);
        try
        {
            MemorySnapshot s = _probe.Sample();
            _last = s;
            // Idle: the signals alone decide; the periodic probe is for a forward pass that may be slowed.
            TimeSpan sinceVerify = idle ? TimeSpan.Zero : TimeSpan.FromSeconds((now - _lastVerify) / (double)Stopwatch.Frequency);
            string? reason = !_items.Any(i => i.Tier == MemoryTier.Vram && i is not ReservationMemory) ? null
                : Policy.Decide(s, _best, sinceVerify);
            ulong released = 0;
            if (reason is null)
            {
                _best = MemoryPolicy.Best(_best, s);
            }
            else
            {
                released = Verify(reason, s);
            }
            // VRAM first: dropping demoted pages also returns the RAM they took.
            released += CheckRam(released > 0 ? _probe.Sample() : s);
            released += ReleaseOptional(now, s);
            if (released == 0)
            {
                TryGrow(now, s, idle);
            }
            Sampled?.Invoke(s);
        }
        catch (Exception e)
        {
            // A failing probe must not fail generation: stop governing this model. Device loss surfaces in the
            // forward pass that follows.
            _failed = true;
            _log($"warning: memory governor stopped ({e.GetType().Name}: {e.Message})");
        }
    }

    /// <summary>Probes every item now and releases what is demoted (after load). Returns the bytes released. Pages
    /// dropped here are not owed (<see cref="GrowState.Owed"/>): after load they show what the plan could not place,
    /// not memory another program took for a while (on the RX 6800, with another program holding 4.4 GiB, the tenth
    /// page went to system memory at load and again within a second of each idle grow).</summary>
    public ulong Verify(string reason) => Verify(reason, _probe.Sample(), owe: false);

    private ulong Verify(string reason, MemorySnapshot s, bool owe = true)
    {
        _last = s;
        Checks++;
        ulong released = 0;
        // D3DKMT reads exactly 0 when nothing of ours is demoted: then a slow probe is noise, not placement.
        bool trust = s.KmtDemoted is not 0UL;
        foreach (IElasticMemory item in _items)
        {
            if (item.LiveUnits == 0 || item.Tier != MemoryTier.Vram)
            {
                continue;
            }
            ElasticCheck c = item.DropDemoted(trust);
            if (c.Bandwidth.Count > 0)
            {
                _lastBandwidth = new Dictionary<string, IReadOnlyList<double>>(_lastBandwidth) { [item.Name] = c.Bandwidth };
            }
            if (c.Released.Count > 0)
            {
                released += c.ReleasedBytes;
                UnitsReleased += c.Released.Count;
                BytesReleased += c.ReleasedBytes;
                Shrunk(item, owed: owe ? c.Released.Count : 0);
                Act(MemoryEventKind.Shrink, item, c.ReleasedBytes, $"dropped {item.Name} pages {string.Join(",", c.Released)} ({Gib(c.ReleasedBytes)} in system " +
                    $"memory; {reason}{Others(s)}); {item.LiveUnits}/{item.Units} pages left");
            }
            else if (!trust && c.Bandwidth.Any(b => b < Gpu.ResidencyProbe.MaxSystemMemoryBandwidth))
            {
                _log($"memory: {item.Name}: a probe read slowly but D3DKMT reports nothing demoted; kept " +
                     $"({string.Join(" ", c.Bandwidth.Select(b => $"{b / 1e9:F0}"))} GB/s)");
            }
        }
        WarnCritical(s);
        _lastVerify = _clock();
        // The state after this check is the new reference.
        _best = released > 0 ? _probe.Sample() : s;
        return released;
    }

    private bool _ramLowBefore;

    /// <summary>Shrinks the RAM items when available RAM or commit headroom stays under the reserve
    /// (<see cref="MemoryPolicy.RamShrinkBytes"/>). Returns the bytes released.</summary>
    private ulong CheckRam(MemorySnapshot s)
    {
        ulong bytes = Policy.RamShrinkBytes(s, _ramLowBefore);
        _ramLowBefore = Policy.RamLow(s);
        ulong released = 0;
        if (bytes == 0)
        {
            return 0;
        }
        // Parked conversations go first (one costs a prefill to lose, an arena slot decode speed for the rest of the
        // session), all but the newest; the newest goes after the arena.
        released += ReleaseHostCache(bytes, keepNewest: true);
        foreach (IElasticMemory item in _items)
        {
            if (item.Tier != MemoryTier.Ram || released >= bytes)
            {
                continue;
            }
            int before = item.LiveUnits;
            ulong r = item.Shrink(bytes - released, "RAM pressure");
            if (r > 0)
            {
                released += r;
                UnitsReleased += before - item.LiveUnits;
                BytesReleased += r;
                Shrunk(item, owed: before - item.LiveUnits);
                Act(MemoryEventKind.Shrink, item, r, $"released {Gib(r)} of {item.Name} (RAM {Gib(s.RamAvailable)} available, commit headroom " +
                    $"{Gib(s.CommitAvailable)}, reserve {Gib(Policy.RamReserve)}); {item.LiveUnits}/{item.Units} {Unit(item)}s");
            }
        }
        if (released < bytes)
        {
            released += ReleaseHostCache(bytes - released, keepNewest: false);
        }
        return released;
    }

    /// <summary>Shrink level 3: when <see cref="MemoryPolicy.RebuildSignal"/> holds for
    /// <see cref="MemoryPolicy.RebuildSamples"/> samples in a row over at least two sample intervals (signals can
    /// force samples close together; buffers the cache cannot cover are demoted),
    /// releases every optional item whole, so the VRAM they held goes to the demoted buffers before the model loses a
    /// layer. Returns the bytes released.</summary>
    private ulong ReleaseOptional(long now, MemorySnapshot s)
    {
        if (Policy.RebuildSignal(s, LiveCachePages) is not { } why)
        {
            _criticalStreak = 0;
            return 0;
        }
        if (_criticalStreak++ == 0)
        {
            _criticalSince = now;
        }
        if (_criticalStreak < Policy.RebuildSamples || now - _criticalSince < 2 * Ticks(Policy.SampleInterval))
        {
            return 0;
        }
        ulong released = 0;
        foreach (IElasticMemory item in _items)
        {
            if (!item.Optional || item.Tier != MemoryTier.Vram || item.LiveUnits == 0)
            {
                continue;
            }
            int before = item.LiveUnits;
            ulong r = item.Shrink(item.Bytes, why);
            if (r > 0)
            {
                released += r;
                UnitsReleased += before - item.LiveUnits;
                BytesReleased += r;
                Shrunk(item, owed: before - item.LiveUnits);
                Act(MemoryEventKind.Shrink, item, r, $"released {item.Name} ({Gib(r)}; {why} for {_criticalStreak} " +
                    $"samples{Others(s)}) before any GPU layer goes; {item.LiveUnits}/{item.Units} {Unit(item)}s");
            }
        }
        if (released > 0)
        {
            OptionalReleases++;
            _criticalStreak = 0;
            _best = _probe.Sample();
        }
        return released;
    }

    /// <summary>The prefix cache's parked conversations in RAM (the engine's): releases at least the bytes asked (or
    /// all it may), keeping the newest entry when told; returns the bytes released. Null: none.</summary>
    public Func<ulong, bool, ulong>? HostCache { get; set; }

    private ulong ReleaseHostCache(ulong bytes, bool keepNewest)
    {
        ulong r = HostCache?.Invoke(bytes, keepNewest) ?? 0;
        if (r > 0)
        {
            BytesReleased += r;
            Act(MemoryEventKind.Shrink, null, r, $"released {Gib(r)} of parked conversations (prefix cache; RAM pressure)");
        }
        return r;
    }

    private static string Unit(IElasticMemory item) =>
        item is ReservationMemory ? "reservation" : item.Tier == MemoryTier.Vram ? "page" : "slot";

    /// <summary>Records a shrink of <paramref name="item"/>: the quiet period restarts, and doubles when the item grew
    /// within <see cref="MemoryPolicy.GrowSurvival"/> (what it added did not last). <paramref name="owed"/>: units a
    /// pressure shrink took, which the item wants back (<see cref="GrowState.Owed"/>).</summary>
    private void Shrunk(IElasticMemory item, int owed = 0)
    {
        GrowState g = _grow[item];
        g.Owed += Math.Max(0, owed);
        long now = _clock();
        if (g.LastGrow != long.MinValue && now - g.LastGrow < Ticks(Policy.GrowSurvival))
        {
            g.Quiet = Policy.Longer(g.Quiet);
        }
        g.LastShrink = now;
    }

    /// <summary>Grows at most one item by one step when the policy allows it (4.4).</summary>
    private void TryGrow(long now, MemorySnapshot s, bool idle)
    {
        foreach (IElasticMemory item in _items)
        {
            GrowState g = _grow[item];
            ulong bytes = item.GrowBytes;
            if (bytes == 0 || item.LiveUnits >= item.Units ||
                (item.Tier == MemoryTier.Vram && item is not ReservationMemory && VramFits is { } fits && !fits(bytes)))
            {
                continue;
            }
            if (g.LastGrow != long.MinValue && g.LastShrink < g.LastGrow && now - g.LastGrow >= Ticks(Policy.GrowSurvival))
            {
                g.Quiet = Policy.GrowQuiet; // the last unit added stayed
            }
            if (now - g.LastShrink < Ticks(g.Quiet) ||
                (g.LastGrow != long.MinValue && now - g.LastGrow < Ticks(Policy.GrowInterval)) ||
                Policy.GrowRefusal(item.Tier, s, bytes) is not null || (!item.WantsMore && !Owes(item, g, s, idle)))
            {
                continue;
            }
            g.LastGrow = now;
            ElasticGrow r = item.Grow();
            string unit = Unit(item);
            if (r.Bytes > 0)
            {
                g.Owed = Math.Max(0, g.Owed - r.Count);
                UnitsGrown += r.Count;
                BytesGrown += r.Bytes;
                string which = r.Count == 1 ? $"{unit} {r.First}" : $"{r.Count} {unit}s from {r.First}";
                Act(MemoryEventKind.Grow, item, r.Bytes, $"grew {item.Name} by {which} ({Gib(r.Bytes)}; {Gib(Free(item.Tier, s))} free); " +
                    $"{item.LiveUnits}/{item.Units} {unit}s");
            }
            else
            {
                FailedGrows++;
                g.LastShrink = now;
                g.Quiet = Policy.Longer(g.Quiet);
                Act(MemoryEventKind.GrowFailed, item, 0, $"could not grow {item.Name} ({r.Failure}); next try in {g.Quiet.TotalSeconds:F0} s");
            }
            _best = _probe.Sample();
            return;
        }
    }

    /// <summary>Whether <paramref name="item"/> owes units a pressure shrink took (<see cref="GrowState.Owed"/>, at most
    /// its dropped units). An idle engine without PDH's physically free figure grows on misses only: the DXGI headroom
    /// alone does not show another program that still holds the memory.</summary>
    private static bool Owes(IElasticMemory item, GrowState g, MemorySnapshot s, bool idle)
    {
        g.Owed = Math.Min(g.Owed, item.Units - item.LiveUnits);
        return g.Owed > 0 && !(idle && item.Tier == MemoryTier.Vram && s.PhysicalFree is null);
    }

    private static ulong Free(MemoryTier tier, MemorySnapshot s) =>
        tier == MemoryTier.Ram ? s.RamAvailable : s.PhysicalFree ?? (s.VramBudget > s.VramUsage ? s.VramBudget - s.VramUsage : 0);

    /// <summary>The high-priority bytes D3DKMT reported demoted at the last warning (0 = none).</summary>
    private ulong _criticalWarned;

    /// <summary>Warns once per rise when buffers of the high priority classes (dense weights, KV, scratch) sit in
    /// system memory: the expert cache, below normal priority, should have gone first, and dropping its pages cannot
    /// bring them back. A layer rebuild is the remedy (docs/design-memory.md 4.3 level 4).</summary>
    private void WarnCritical(MemorySnapshot s)
    {
        if (s.KmtDemotedCritical is not { } c)
        {
            return;
        }
        if (c < _criticalWarned)
        {
            _criticalWarned = c;
        }
        if (c >= _criticalWarned + Policy.DemotedStep)
        {
            _criticalWarned = c;
            Act(MemoryEventKind.Warning, null, c, $"{Gib(c)} of high-priority buffers (dense weights, KV) are in system memory{Others(s)}; " +
                "the expert cache cannot absorb it");
        }
    }

    /// <summary>Whether <c>bytes</c> more VRAM stay within what the plan gave the model (null: no limit but the
    /// policy's). A grown KV cache holds VRAM the plan lent it from the expert cache, so the cache does not grow back
    /// into it (<see cref="GrowBack"/> returns it when the KV cache shrinks).</summary>
    public Func<ulong, bool>? VramFits { get; set; }

    /// <summary>A KV cache gave back VRAM it had taken from the elastic items (<see cref="Release"/>): grows the VRAM
    /// items back, a unit at a time while <see cref="VramFits"/> holds, without the quiet period and dead band of a
    /// grow into memory another program may want (this memory was ours). Returns the bytes added.</summary>
    public ulong GrowBack(string reason)
    {
        ulong added = 0;
        foreach (IElasticMemory item in _items)
        {
            // The reservations were not lent to the KV cache: they come back through TryGrow.
            if (item.Tier != MemoryTier.Vram || item is ReservationMemory)
            {
                continue;
            }
            while (item.GrowBytes is var bytes and > 0 && item.LiveUnits < item.Units &&
                   (VramFits is not { } fits || fits(bytes)))
            {
                ElasticGrow r = item.Grow();
                if (r.Bytes == 0)
                {
                    FailedGrows++;
                    Act(MemoryEventKind.GrowFailed, item, 0, $"could not grow {item.Name} back ({r.Failure})");
                    break;
                }
                added += r.Bytes;
                _grow[item].Owed = Math.Max(0, _grow[item].Owed - r.Count);
                UnitsGrown += r.Count;
                BytesGrown += r.Bytes;
                Act(MemoryEventKind.Grow, item, r.Bytes, $"grew {item.Name} back by {Gib(r.Bytes)} ({reason}); " +
                    $"{item.LiveUnits}/{item.Units} {Unit(item)}s");
            }
        }
        if (added > 0)
        {
            _best = _probe.Sample();
        }
        return added;
    }

    /// <summary>Releases elastic VRAM for an allocation that failed (a new session's KV): up to
    /// <paramref name="bytes"/> from the items' ends. Returns the bytes released (0 = nothing left).</summary>
    public ulong Release(ulong bytes, string reason)
    {
        ulong released = 0;
        foreach (IElasticMemory item in _items)
        {
            if (item.Tier != MemoryTier.Vram)
            {
                continue;
            }
            if (released >= bytes)
            {
                break;
            }
            int before = item.LiveUnits;
            ulong r = item.Shrink(bytes - released, reason);
            if (r > 0)
            {
                released += r;
                UnitsReleased += before - item.LiveUnits;
                BytesReleased += r;
                Shrunk(item);
                // The memory is lent to a KV cache now (GrowBack returns it): nothing the item lost before is owed.
                _grow[item].Owed = 0;
                Act(MemoryEventKind.Shrink, item, r, $"released {Gib(r)} of {item.Name} ({reason}); {item.LiveUnits}/{item.Units} {Unit(item)}s left");
            }
        }
        _best = _probe.Sample();
        return released;
    }

    /// <summary>The current state with a fresh sample (reporting: load, <c>/stats</c>, the server's /health). Safe to
    /// call from any thread: the probe's sampling is (it takes its own lock), and the governor's record is read, not
    /// changed.</summary>
    public MemoryStatus Status()
    {
        var snapshot = (MemorySnapshot)_last;
        try
        {
            snapshot = _probe.Sample();
        }
        catch (Exception)
        {
            // keep the last sample
        }
        return new MemoryStatus
        {
            Snapshot = snapshot,
            Sources = _probe.Sources,
            Enabled = Policy.Enabled && !_failed,
            Items = _items.Select(i => new ElasticStatus(i.Name, i.Tier, i.Bytes, i.MaxBytes, i.LiveUnits, i.Units,
                _lastBandwidth.GetValueOrDefault(i.Name))).ToArray(),
            Checks = Checks,
            UnitsReleased = UnitsReleased,
            BytesReleased = BytesReleased,
            UnitsGrown = UnitsGrown,
            BytesGrown = BytesGrown,
            FailedGrows = FailedGrows,
            Events = Events(),
            LastAction = LastAction,
            LastActionTime = LastActionTime,
        };
    }

    /// <summary>Events kept for <see cref="Status"/> (the most recent <see cref="MaxEvents"/>).</summary>
    public const int MaxEvents = 32;

    private readonly Queue<MemoryEvent> _events = new();
    private long _sequence;

    /// <summary>Raised under the gate (on the forward thread, or the idle timer's pool thread) after each action is
    /// logged (a GUI status bar subscribes through <c>Engine.MemoryEvent</c>). A handler must not block or call into
    /// the engine.</summary>
    public event Action<MemoryEvent>? Event;

    /// <summary>Records an action of the engine itself (a layer rebuild) as an event of this governor: logged, kept and
    /// raised like the governor's own.</summary>
    public void Record(MemoryEventKind kind, ulong bytes, int liveUnits, int units, string message) =>
        Act(kind, null, bytes, message, liveUnits, units);

    /// <summary>Takes over the events of the governor of the model this one replaces (a rebuild), so the list and
    /// the sequence numbers continue.</summary>
    public void Inherit(MemoryGovernor previous)
    {
        lock (_events)
        {
            // This governor's own events (a check after its load) follow the previous ones, numbered after them.
            MemoryEvent[] mine = _events.ToArray();
            _events.Clear();
            foreach (MemoryEvent e in previous.Events())
            {
                _events.Enqueue(e);
            }
            _sequence = previous._sequence;
            foreach (MemoryEvent e in mine)
            {
                _events.Enqueue(e with { Sequence = ++_sequence });
            }
            while (_events.Count > MaxEvents)
            {
                _events.Dequeue();
            }
        }
        LastAction ??= previous.LastAction;
        LastActionTime ??= previous.LastActionTime;
    }

    private void Act(MemoryEventKind kind, IElasticMemory? item, ulong bytes, string message, int liveUnits = 0,
        int units = 0)
    {
        DateTime now = DateTime.Now;
        LastAction = message;
        LastActionTime = now;
        _log(kind == MemoryEventKind.Warning ? "warning: memory: " + message : "memory: " + message);
        var e = new MemoryEvent(++_sequence, now, kind, item?.Name, item?.Tier ?? (kind == MemoryEventKind.Rebuild ? MemoryTier.Vram : null),
            bytes, item?.LiveUnits ?? liveUnits, item?.Units ?? units, message);
        lock (_events)
        {
            _events.Enqueue(e);
            if (_events.Count > MaxEvents)
            {
                _events.Dequeue();
            }
        }
        try
        {
            Event?.Invoke(e);
        }
        catch (Exception ex)
        {
            _log($"warning: a memory event handler failed ({ex.GetType().Name}: {ex.Message})");
        }
    }

    /// <summary>The last events, oldest first.</summary>
    public IReadOnlyList<MemoryEvent> Events()
    {
        lock (_events)
        {
            return _events.ToArray();
        }
    }

    private static string Others(MemorySnapshot s) =>
        s.OthersDedicated is { } o ? $"; {Gib(o)} of VRAM held by other processes" : "";

    private static string Gib(ulong b) => $"{b / (double)(1UL << 30):F1} GiB";

    private static long Ticks(TimeSpan t) => (long)(t.TotalSeconds * Stopwatch.Frequency);

    /// <summary>Stops the idle timer (a tick already under the gate sees <see cref="OnIdle"/> return at once) and the
    /// probe. Called under the gate with the model's disposal.</summary>
    public void Dispose()
    {
        _disposed = true;
        _idleTimer?.Dispose();
        _probe.Dispose();
    }
}

/// <summary>One elastic item in <see cref="MemoryStatus"/>: live and built bytes and units, the last probe's
/// bandwidth per unit (bytes/s; null = never probed).</summary>
internal sealed record ElasticStatus(string Name, MemoryTier Tier, ulong Bytes, ulong MaxBytes, int LiveUnits, int Units,
    IReadOnlyList<double>? LastBandwidth);

/// <summary>What the memory governor knows: the last snapshot, the elastic items and what it did.</summary>
internal sealed record MemoryStatus
{
    public required MemorySnapshot Snapshot { get; init; }
    public required string Sources { get; init; }
    public bool Enabled { get; init; }
    public IReadOnlyList<ElasticStatus> Items { get; init; } = [];
    public int Checks { get; init; }
    public int UnitsReleased { get; init; }
    public ulong BytesReleased { get; init; }
    public int UnitsGrown { get; init; }
    public ulong BytesGrown { get; init; }
    public int FailedGrows { get; init; }

    /// <summary>The governor's last actions, oldest first (at most <see cref="MemoryGovernor.MaxEvents"/>).</summary>
    public IReadOnlyList<MemoryEvent> Events { get; init; } = [];
    public string? LastAction { get; init; }
    public DateTime? LastActionTime { get; init; }

    /// <summary>Whether something of ours is in system memory: D3DKMT's demoted bytes, or a probed unit below the
    /// system-memory bandwidth.</summary>
    public bool Demoted => Snapshot.KmtDemoted > 0 ||
                           Items.Any(i => i.LastBandwidth?.Any(b => b < Gpu.ResidencyProbe.MaxSystemMemoryBandwidth) == true);

    /// <summary>Lines for logs and <c>/stats</c>: the signals, then the items and the governor's record.</summary>
    public string Describe()
    {
        var lines = new List<string> { "memory: " + Snapshot.Describe() };
        foreach (ElasticStatus i in Items)
        {
            string probe = i.LastBandwidth is { Count: > 0 } bw
                ? $", last probe {string.Join(" ", bw.Select(b => double.IsNaN(b) ? "-" : $"{b / 1e9:F0}"))} GB/s"
                : "";
            lines.Add($"memory: {i.Name} {i.LiveUnits}/{i.Units} {(i.Tier == MemoryTier.Vram ? "pages" : "slots")} ({i.Bytes >> 20}/{i.MaxBytes >> 20} MiB){probe}");
        }
        lines.Add($"memory: governor {(Enabled ? "on" : "off")} ({Sources}), {Checks} checks, " +
                  $"{UnitsReleased} units released ({BytesReleased >> 20} MiB), {UnitsGrown} grown ({BytesGrown >> 20} MiB)" +
                  (FailedGrows > 0 ? $", {FailedGrows} failed grows" : "") +
                  (LastAction is { } a ? $"; last: {a} at {LastActionTime:HH:mm:ss}" : ""));
        foreach (MemoryEvent e in Events.Skip(Math.Max(0, Events.Count - 5)).SkipLast(1))
        {
            lines.Add($"memory: earlier: {e.Message} at {e.Time:HH:mm:ss}");
        }
        return string.Join(Environment.NewLine, lines);
    }
}
