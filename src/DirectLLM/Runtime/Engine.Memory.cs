using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime.Memory;

namespace DirectLLM.Runtime;

/// <summary>Replacing the model at run time: layer rebuilds under memory pressure, device-loss recovery, and the
/// rollback when a replacement fails to build.</summary>
public sealed partial class Engine
{
    /// <summary>The memory signals and what the memory governor did (<see cref="Memory.MemoryGovernor"/>), with a
    /// fresh sample; null when the model has no governor, the engine is disposed or faulted. Does not wait for the
    /// gate (the server's /health reads it while a request runs).</summary>
    internal Memory.MemoryStatus? MemoryStatus => _disposed || _fault is not null ? null : Model.Memory?.Status();

    /// <summary>Raised for each action of the memory governor (<see cref="Memory.MemoryEvent"/>: pages dropped or
    /// added, arena slots released under RAM pressure, warnings), on the thread that holds the gate: the one running
    /// the forward pass, or the background scheduler's (<see cref="EngineBackground"/>) while no request runs; a
    /// handler must not block or call into the engine. Survives device-loss rebuilds. The last
    /// events are also in <see cref="MemoryStatus"/>.</summary>
    internal event Action<Memory.MemoryEvent>? MemoryEvent;

    /// <summary>The idle check of the current model's governor (<see cref="EngineBackground.Priorities.Memory"/>).</summary>
    private BackgroundJob? _memoryJob;

    /// <summary>Under the gate, or before the scheduler starts: hooks the model's governor up and replaces the idle
    /// check of the model before (none without a governor, or with the governor off).</summary>
    private void WatchMemory()
    {
        Background.Remove(_memoryJob, BackgroundStopTimeout);
        _memoryJob = null;
        if (Model.Memory is { } m)
        {
            m.Event += e => MemoryEvent?.Invoke(e);
            m.Sampled = OnMemorySample;
            m.HostCache = PrefixStore is null ? null : (bytes, keepNewest) => ReleasePrefixCache(m, bytes, keepNewest);
            m.HostCacheComing = () => (ulong)(DiskStore?.EvictedBytesQueued ?? 0);
            if (m.Policy.Enabled)
            {
                // Twice per sample interval, so a sample is at most half an interval late; first after IdleAfter.
                TimeSpan period = m.Policy.SampleInterval / 2;
                _memoryJob = new BackgroundJob("memory", EngineBackground.Priorities.Memory, m.Policy.IdleAfter,
                    _ => OnMemoryIdle(m) ? BackgroundStep.Again(period) : BackgroundStep.Done);
                Background.Add(_memoryJob, m.Policy.IdleAfter);
            }
        }
    }

    /// <summary>The memory governor's idle check, a background step (under a background lease, once no foreground
    /// lease was released for <see cref="Memory.MemoryPolicy.IdleAfter"/>): runs <paramref name="governor"/>'s idle
    /// check. Its samples may raise a layer rebuild request, which waits for the next turn's start
    /// (<see cref="EnsureReady"/>): a rebuild holds the gate for seconds, which a request arriving meanwhile would wait
    /// for. Returns false when the governor is gone (the model was replaced or released) or stopped.</summary>
    private bool OnMemoryIdle(Memory.MemoryGovernor governor)
    {
        if (_disposed || _fault is not null || !ReferenceEquals(Model.Memory, governor))
        {
            return false;
        }
        if (_deviceLost)
        {
            return true; // the next request recovers the device; the new model's governor takes over
        }
        try
        {
            ExpireHolds();
            return _deviceLost || governor.OnIdle();
        }
        catch (Exception e)
        {
            _log($"warning: memory: the idle check failed ({e.GetType().Name}: {e.Message})");
        }
        return true;
    }

    /// <summary>Under a background lease: held conversations that nobody returned to leave VRAM
    /// (<see cref="Session.ExpireHold"/>). Writing one may take many seconds, so a request that arrives ends it.</summary>
    private void ExpireHolds()
    {
        if (PrefixStore is null)
        {
            return;
        }
        List<Session> holding = LiveSessions().Where(s => s.HeldTokens > 0).ToList();
        if (holding.Count == 0)
        {
            return;
        }
        using var watch = new RequestWatch(Gate);
        foreach (Session s in holding)
        {
            s.ExpireHold(watch.Arrived);
        }
    }

    /// <summary>The governor's RAM pressure hook (under the gate): <see cref="EvictForRam"/>, unless the pressure is none for
    /// the parked conversations.</summary>
    private ulong ReleasePrefixCache(Memory.MemoryGovernor governor, ulong bytes, bool keepNewest)
    {
        if (PrefixStore is not { } store)
        {
            return 0;
        }
        // RAM that is low only because our mapped model pages fill it is not pressure the parked conversations should
        // give way to: the OS reclaims those pages first. Commit headroom is never reclaimed that way.
        bool Enough(SystemMemory.Info m) => m.Total > 0 && m.CommitAvailable >= store.Options.CommitReserve &&
            m.Available + m.SharedWorkingSet >= store.Options.CommitReserve;
        SystemMemory.Info ram = store.Ram();
        if (Enough(ram))
        {
            return 0;
        }
        // The memory of entries that left goes before an entry that is there.
        ulong returned = store.ReturnDeadOnce(ref ram);
        if (returned >= bytes || Enough(ram))
        {
            return returned;
        }
        return returned + EvictForRam(bytes - returned, keepNewest, idle: governor.IsIdleCheck,
            critical: governor.Policy.RamCritical(governor.Last with
            {
                RamAvailable = ram.Total > 0 ? ram.Available + ram.SharedWorkingSet : governor.Last.RamAvailable,
            }));
    }

    /// <summary>Under the gate: evicts parked conversations, the lowest score first
    /// (<see cref="PrefixCache.PrefixStore.ShrinkTo"/>), until <paramref name="bytes"/> are freed, keeping the newest when
    /// <paramref name="keepNewest"/>. A reply does not wait for the disk: those worth it go to the writer, which frees
    /// their memory, and when its queue has no room or RAM is <paramref name="critical"/>, nowhere. Critical also drops
    /// what is queued. Only between turns (<paramref name="idle"/>) they are written here instead, for at most
    /// <see cref="PrefixCache.DiskTierOptions.WaitedWriteSeconds"/> together, and a request that arrives ends the write
    /// before its next block.</summary>
    internal ulong EvictForRam(ulong bytes, bool keepNewest, bool idle, bool critical)
    {
        PrefixCache.PrefixStore store = PrefixStore!;
        long freed = critical ? DiskStore?.DropQueued() ?? 0 : 0;
        if (store.Count == 0)
        {
            if (freed > 0)
            {
                store.ReturnDead();
            }
            return (ulong)freed;
        }
        var evicted = new List<PrefixCache.Eviction>();
        long target = Math.Max(0, store.Bytes - Math.Max(0, (long)Math.Min(bytes, long.MaxValue) - freed));
        bool waits = idle && !LiveSessions().Any(s => s.InTurn);
        using RequestWatch? watch = waits ? new RequestWatch(Gate) : null;
        using WriteScope wait = watch is null ? default
            : WaitForWrites(watch.Arrived, new PrefixCache.DiskWaits(), inFile: true, DiskStore?.Options.WaitedWriteSeconds);
        _pressure = (critical, watch is null ? null : Waits);
        try
        {
            freed += store.ShrinkTo(target, keepNewest ? store.Newest : null, PrefixCache.EvictionReason.RamPressure, evicted);
        }
        finally
        {
            _pressure = null;
        }
        if (freed > 0)
        {
            store.ReturnDead();
            LogEvictions(evicted, freed, "RAM pressure");
        }
        return (ulong)freed;
    }

    // ------------------------------------------------------------------ sessions

    private readonly List<WeakReference<Session>> _sessions = new();

    internal void Register(Session session)
    {
        lock (_sessions)
        {
            _sessions.Add(new WeakReference<Session>(session));
        }
    }

    internal void Unregister(Session session)
    {
        lock (_sessions)
        {
            _sessions.RemoveAll(w => !w.TryGetTarget(out Session? s) || ReferenceEquals(s, session));
        }
    }

    private List<Session> LiveSessions()
    {
        lock (_sessions)
        {
            _sessions.RemoveAll(w => !w.TryGetTarget(out _));
            var live = new List<Session>();
            foreach (WeakReference<Session> w in _sessions)
            {
                if (w.TryGetTarget(out Session? s))
                {
                    live.Add(s);
                }
            }
            return live;
        }
    }

    // ------------------------------------------------------------------ replacing the model

    /// <summary>Set when every build of a replacement model failed (<see cref="SwapModel"/>): the engine has no
    /// model until <see cref="RecoverDevice"/> builds one.</summary>
    private EngineFaultedException? _fault;

    /// <summary>True when a model replacement failed on every fallback and the engine has no model: calls that need
    /// one throw <see cref="EngineFaultedException"/>; <see cref="RecoverDevice"/> tries again.</summary>
    public bool IsFaulted => _fault is not null;

    /// <summary>Test hook: the next this many model builds (any device) throw, as an out-of-memory or a driver
    /// failure would.</summary>
    internal int FailBuildsForTest { get; set; }

    /// <summary>Test hook: makes the next GPU model build fail (to exercise the CPU fallback of recovery).</summary>
    internal bool FailGpuBuildForTest { get; set; }

    /// <summary>Replaces the model, under the gate. The old model goes first (its VRAM is what the new plan counts
    /// on), then the new one is built, rolling back on failure: the build for the memory free now (with VRAM capped
    /// at <paramref name="vramCap"/>, 0 = as free), else <paramref name="previous"/>'s GPU layers and output head (a layer
    /// rebuild keeps the placement it had), else the CPU. When all of them fail the engine is faulted
    /// (<see cref="IsFaulted"/>) and this throws <see cref="EngineFaultedException"/>. Every KV cache is
    /// invalidated; <paramref name="inheritMemory"/> carries the memory governor's history over.</summary>
    private void SwapModel(string what, ulong vramCap, PlacementPlan? previous, bool inheritMemory)
    {
        Interlocked.Increment(ref _generation);
        Memory.MemoryGovernor? governor = inheritMemory && _fault is null ? Model.Memory : null;
        DisposeGpuVision();
        StopHotExperts(save: true);
        if (_fault is null)
        {
            try
            {
                Model.Dispose();
            }
            catch (Exception e)
            {
                _log($"warning: releasing the model for {what} failed: {e.Message}");
            }
        }
        (Transformer model, PlacementPlan? placement) = BuildReplacement(what, vramCap, previous);
        _fault = null;
        (Model, Placement) = (model, placement);
        if (governor is not null)
        {
            Model.Memory?.Inherit(governor);
        }
        WatchMemory();
        Backend = Placement is null ? ComputeDevice.Cpu : ComputeDevice.Gpu;
        BuildGpuVision();
        StartHotExperts();
    }

    /// <summary>The builds of <see cref="SwapModel"/>, in order, until one succeeds.</summary>
    private (Transformer, PlacementPlan?) BuildReplacement(string what, ulong vramCap, PlacementPlan? previous)
    {
        bool rollback = previous is { GpuLayers: > 0 };
        Exception first;
        ulong limit = _build.VramLimit;
        try
        {
            _build = _build with { VramLimit = vramCap == 0 ? limit : limit > 0 ? Math.Min(limit, vramCap) : vramCap };
            // With a placement to return to, a GPU failure rolls back to it instead of going to the CPU.
            return BuildModel(Options.Device, rollback ? GpuFallback.Throw : GpuFallback.Cpu);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            first = e;
            _log($"warning: {what}: building the model failed ({e.Message})");
        }
        finally
        {
            _build = _build with { VramLimit = limit };
        }
        if (rollback)
        {
            DebugOptions debug = _build.Debug;
            try
            {
                _build = _build with { Debug = debug with { GpuLayers = previous!.GpuLayers, HeadOnGpu = previous.HeadOnGpu } };
                (Transformer, PlacementPlan?) kept = BuildModel(Options.Device, GpuFallback.Throw);
                _log($"warning: {what}: kept {previous.PlacedText}");
                return kept;
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                _log($"warning: {what}: building the previous {previous!.PlacedText} failed ({e.Message})");
            }
            finally
            {
                _build = _build with { Debug = debug with { VramBudgetShare = _build.Debug.VramBudgetShare } };
            }
        }
        try
        {
            (Transformer, PlacementPlan?) cpu = BuildModel(ComputeDevice.Cpu, GpuFallback.Throw);
            _log($"warning: {what}: running on the CPU");
            return cpu;
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            _log($"warning: {what}: building the model on the CPU failed ({e.Message})");
        }
        _fault = new EngineFaultedException(
            $"{what} failed and no fallback could be built: the engine has no model ({first.Message}); " +
            "call Engine.RecoverDevice() to try again", first);
        _log("error: " + _fault.Message);
        throw _fault;
    }

    // ------------------------------------------------------------------ layer rebuilds

    private Memory.LayerRebuildMonitor? _rebuild;

    /// <summary>The layer rebuild monitor (debug key memory-rebuild; null when off or the model loaded on the CPU).</summary>
    internal Memory.LayerRebuildMonitor? LayerRebuild
    {
        get => _rebuild;
        set => _rebuild = value; // tests
    }

    /// <summary>Rebuilds of the model with another number of GPU layers under memory pressure or after it.</summary>
    internal int LayerRebuilds => (_rebuild?.Fewer ?? 0) + (_rebuild?.More ?? 0);

    /// <summary>The decode speed of a finished reply: the layer rebuild's guard.</summary>
    internal void RecordDecode(GenerationStats stats)
    {
        if (_rebuild is { } r && stats.DecodeEvals >= 16 && stats.DecodeTokensPerSecond > 0)
        {
            r.Measured = stats.DecodeTokensPerSecond;
        }
    }

    private void OnMemorySample(Memory.MemorySnapshot s)
    {
        if (_rebuild is not { } r || Model.Memory is not { } governor)
        {
            return;
        }
        bool before = r.Pending is not null;
        r.OnSample(s, governor.LiveCachePages, Placement?.GpuLayers ?? 0, Config.LayerCount,
            Placement?.HeadOnGpu ?? false, governor.OptionalReleases, Placement?.MovableHeadBytes ?? 0);
        if (!before && r.Pending is { Again: false } request)
        {
            if (request.More)
            {
                _log($"memory: {request.Reason}; checking for more GPU layers at the next turn");
            }
            else
            {
                governor.Record(Memory.MemoryEventKind.Warning, s.KmtDemotedCritical ?? 0, Placement?.GpuLayers ?? 0,
                    Config.LayerCount, $"{request.Reason}; the model is rebuilt with fewer GPU layers at the next turn");
            }
        }
    }

    /// <summary>The free RAM a re-plan on a UMA adapter sees: what <paramref name="s"/> reports free plus what this
    /// process holds (its working set and its GPU buffers, system RAM there; the plan replaces both), less the
    /// in-process VRAM hog, like the VRAM side counts only others' usage. Elsewhere, or with the free RAM unknown, the
    /// load's figure.</summary>
    private static ulong UmaRamIfReleased(HardwareInfo loaded, Memory.MemorySnapshot s, ulong hog)
    {
        if (!loaded.Uma || s.RamAvailable == 0)
        {
            return loaded.RamAvailable;
        }
        ulong ours = s.WorkingSet + s.VramUsage + s.NonLocalUsage;
        ours = ours > hog ? ours - hog : 0;
        return s.RamAvailable + ours;
    }

    /// <summary>The plan for the memory <paramref name="s"/> reports free to this process if it released its model
    /// (what other processes hold, from PDH, plus an in-process VRAM hog), with <paramref name="extraReserve"/> more
    /// left free; and the usable VRAM it planned with. Null without a GPU build to plan from.</summary>
    private (PlacementPlan? Plan, ulong Usable) PlanFor(Memory.MemorySnapshot s, ulong extraReserve)
    {
        if (Model.Hardware is not { } loaded)
        {
            return (null, 0);
        }
        ulong hog = (ulong)Math.Max(0, Options.Debug.VramHog);
        HardwareInfo hw = _build.Limit(loaded with
        {
            VramBudget = s.VramBudget > 0 ? s.VramBudget : loaded.VramBudget,
            VramUsage = hog,
            AdapterDedicatedUsed = s.OthersDedicated is { } others ? others + hog : loaded.AdapterDedicatedUsed,
            VramReserve = extraReserve > 0 ? loaded.VramMargin + extraReserve : loaded.VramReserve,
            RamAvailable = UmaRamIfReleased(loaded, s, hog),
        });
        try
        {
            PlanReport report = ModelBuilder.PlanOn(File, WithPrefixStore(_build), hw, gpu: true);
            return (report.Plan, hw.UsableVram);
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            _log($"warning: memory: planning a layer rebuild failed ({e.Message})");
            return (null, 0);
        }
    }

    /// <summary>The request last said to wait (<see cref="ConsiderRebuild"/>): said once.</summary>
    private Memory.RebuildRequest? _postponed;

    /// <summary>At the start of a turn of <paramref name="starting"/>, under the gate: plans for the memory free now and
    /// rebuilds when <see cref="Memory.MemoryPolicy.RebuildRefusal"/> has no objection. Not while another session replies
    /// beside a held conversation: the rebuild would end the hold, and the reply would go on in the wrong cache. The request
    /// stays pending for the next turn.</summary>
    private void ConsiderRebuild(Memory.RebuildRequest request, Session starting)
    {
        Memory.LayerRebuildMonitor monitor = _rebuild!;
        if (LiveSessions().Any(s => s != starting && s.InTurn && s.HeldTokens > 0))
        {
            if (_postponed != request)
            {
                _postponed = request;
                _log($"memory: no layer rebuild yet ({request.Reason}): another session replies beside a held conversation");
            }
            return;
        }
        if (Placement is not { } live || Model.Memory is not { } governor)
        {
            monitor.Refused(request, "no GPU placement");
            return;
        }
        Memory.MemorySnapshot s = governor.Sample();
        // Fewer layers: the dense weights and KV Windows demoted did not fit beside what the other processes hold,
        // though the budget and the physically free figure said they would (Windows refuses a large buffer while
        // smaller ones still fit, docs/design-memory.md, "Where the card refuses a buffer"), so the plan leaves that
        // much more free; planned as before it kept every layer (Qwen3.5-0.8B at hog-vram=13G with 1 GiB weight chunks:
        // 0.7 GiB demoted).
        ulong demoted = request.More ? 0 : s.KmtDemotedCritical ?? 0;
        (PlacementPlan? candidate, ulong usable) = PlanFor(s, demoted);
        PlacementPlan? band = request.More ? PlanFor(s, monitor.Policy.RebuildMargin).Plan : null;
        // A speed measured before the pressure began (or before the memory came back) is not the model's speed now.
        double? measured = monitor.MeasuredFor(request);
        string? refusal = monitor.Policy.RebuildRefusal(request.More, live, candidate, band, measured, s);
        if (refusal is not null)
        {
            // Said once per reason while the condition holds; the retries back off.
            if (monitor.Refused(request, refusal))
            {
                _log($"memory: no layer rebuild ({request.Reason}): {refusal}; next check in " +
                     $"{monitor.Retry(request.More).TotalSeconds:F0} s");
            }
            return;
        }
        // The cap counts what this process holds (the VRAM limit's convention), so an in-process hog stays outside it.
        ulong hog = (ulong)Math.Max(0, Options.Debug.VramHog);
        RebuildLayers(request.More, usable + hog, $"{request.Reason}; planned {candidate!.PlacedText} at " +
            candidate.SpeedText + (measured is { } m ? $", measured {m:F1}" : ""));
    }

    /// <summary>Rebuilds the model with VRAM capped at <paramref name="vramCap"/> (0 = as free), keeping every session:
    /// each one's KV cache, recurrent states with their checkpoints, token log and draft-head cache are copied to the
    /// host, the model is replaced (<see cref="SwapModel"/>: planned against the memory free now, rolling back to the
    /// current placement, then the CPU, if that build fails), and the states are copied into the new
    /// model's caches on whatever devices their layers moved to. Under the gate, between forward passes. Raises a
    /// <see cref="Memory.MemoryEventKind.Rebuild"/> event.</summary>
    internal void RebuildLayers(bool more, ulong vramCap, string reason)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        PlacementPlan? previous = Placement;
        List<Session> sessions = LiveSessions();
        foreach (Session session in sessions)
        {
            session.PrepareForRebuild();
        }
        Model.FlushDevices();
        var states = sessions.Select(x => (Session: x, State: x.SaveForRebuild())).ToList();
        long moved = states.Sum(p => p.State?.Bytes ?? 0);
        _rebuildCopies = moved;
        try
        {
            SwapModel("a layer rebuild", vramCap, previous, inheritMemory: true);
        }
        finally
        {
            _rebuildCopies = 0;
        }
        foreach ((Session session, PrefixCache.SessionSnapshot? state) in states)
        {
            try
            {
                session.RestoreAfterRebuild(state);
            }
            catch (Exception e) when (e is not DeviceRemovedException)
            {
                _log($"warning: a session could not get a KV cache after the rebuild ({e.Message}); it starts over");
            }
        }
        _rebuild?.Rebuilt(more);
        int after = Placement?.GpuLayers ?? 0;
        static string Placed(PlacementPlan? p) => p?.PlacedText ?? "no GPU layers";
        string message = $"rebuilt the model with {Placed(Placement)} (was {Placed(previous)}; " +
                         $"{reason}); moved {moved >> 20} MiB of state of {states.Count(p => p.State is not null)} " +
                         $"sessions in {sw.Elapsed.TotalSeconds:F1} s";
        if (Model.Memory is { } governor)
        {
            governor.Record(Memory.MemoryEventKind.Rebuild, (ulong)moved, after, Config.LayerCount, message);
        }
        else
        {
            _log("memory: " + message);
        }
    }

    // ------------------------------------------------------------------ device loss

    /// <summary>Called (inside an exception filter, under <see cref="Gate"/>) when a forward pass failed. Returns
    /// true when the failure means the device is lost; the engine then invalidates every session's KV.</summary>
    internal bool OnForwardFailed(Exception e)
    {
        if (e is DeviceRemovedException || FindGpu()?.Device.IsLost == true)
        {
            if (!_deviceLost)
            {
                _deviceLost = true;
                Interlocked.Increment(ref _generation);
                _log($"warning: GPU device lost ({e.Message}); sessions are reset");
            }
            return true;
        }
        return false;
    }

    /// <summary>Rebuilds the model after device loss: disposes the old one, creates a new GPU device and uploads
    /// the weights again (re-planning against the current budget), or falls back to the CPU if that fails. Every
    /// session's KV cache is invalidated; sessions re-prefill on their next request. Returns true if the model runs
    /// on the GPU afterwards. Does nothing (returns the current state) if the device is not lost, unless
    /// <paramref name="force"/> or the engine is faulted (<see cref="IsFaulted"/>: this tries to build a model
    /// again). Throws <see cref="EngineFaultedException"/> when no build succeeds.</summary>
    internal bool RecoverDevice(bool force = false)
    {
        using (Gate.Enter())
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_deviceLost || force || _fault is not null)
            {
                RecoverCore();
            }
            return Placement is not null;
        }
    }

    private void RecoverCore()
    {
        SwapModel("recovering from device loss", 0, previous: null, inheritMemory: false);
        _deviceLost = false;
        Recoveries++;
        _log($"recovered from device loss: now {DeviceSummary}");
    }

    private GpuBackend? FindGpu() => Model.Owned.OfType<GpuBackend>().FirstOrDefault();

    /// <summary>Test hook: makes the GPU device behave as removed (the next forward pass fails with
    /// <see cref="DeviceRemovedException"/>). Returns false on a CPU-only engine.</summary>
    internal bool SimulateDeviceLoss()
    {
        using (Gate.Enter())
        {
            if (FindGpu() is not { } gpu)
            {
                return false;
            }
            gpu.Device.SimulateDeviceLoss();
            return true;
        }
    }
}
