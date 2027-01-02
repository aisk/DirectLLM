using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Runtime;

// Session: a long conversation held in VRAM while shorter requests run in a temporary KV beside it
// (docs/design-prefix-cache.md, "Held conversations").
public sealed partial class Session
{
    /// <summary>A conversation set aside in VRAM: the session's fields of its state, untouched until they come back. The
    /// session's current state is then the temporary KV, which is truncated, parked, restored into and replaced like any
    /// live state.</summary>
    private sealed record HeldState(KvCache Kv, MtpSpeculator? Spec, List<PrefixAnchor> Anchors, int PromptLength,
        bool NoDisk, float[]? LastLogits)
    {
        /// <summary>Bytes of its caches, taken when it was set aside (readable from any thread, as its length is).</summary>
        public long Bytes { get; init; }

        /// <summary><see cref="_displaced"/> and <see cref="_returned"/>.</summary>
        public bool Displaced { get; init; }
        public bool Returned { get; init; }

        /// <summary><see cref="_idleWrite"/>.</summary>
        public (int Length, UInt128 Hash, DiskTriggers Why)? IdleWrite { get; init; }

        /// <summary>When it was set aside, or last found no place outside VRAM (a timestamp of the store's clock).</summary>
        public long Since { get; init; }
    }

    private HeldState? _held;

    /// <summary>Whether a request runs on this session, also between its forward passes.</summary>
    internal bool InTurn => _inTurn;

    /// <summary>A reply is being generated: between its forward passes the gate is free, but the state is in use.</summary>
    private volatile bool _inTurn;

    /// <summary>The policy's entry id of the held conversation.</summary>
    private const long HeldEntryId = -2;

    /// <summary>Reply tokens a temporary KV is sized for when the request sets no lower limit.</summary>
    private const int HoldReplyTokens = 4096;

    /// <summary>Tokens of the conversation held in VRAM beside the current state; 0 when none is.</summary>
    internal int HeldTokens => Held.Tokens;

    /// <summary>Tokens and bytes of the held conversation; readable from any thread.</summary>
    internal (int Tokens, long Bytes) Held => _held is { } h ? (h.Kv.Length, h.Bytes) : default;

    /// <summary>Test hook: the bytes a temporary KV may take, in VRAM and RAM (null: what the devices have).</summary>
    internal long? SideKvRoomForTest { get; set; }

    /// <summary>Test hook: the next hold fails once its temporary KV is allocated, as an allocation would.</summary>
    internal bool FailHoldForTest { get; set; }

    /// <summary>Test hook: the temporary KV cannot grow past this many tokens, as when no video memory is left.</summary>
    internal int? FailSideGrowthAtForTest { get; set; }

    private GpuBackend? GpuOfModel => _engine.Model.Owned.OfType<GpuBackend>().FirstOrDefault();

    /// <summary>Positions a temporary KV needs for a prompt of <paramref name="prompt"/> tokens, its reply and the state
    /// of <paramref name="restore"/> tokens it may be restored from.</summary>
    private int SidePositions(int prompt, int? maxTokens, int restore) =>
        (int)Math.Min(_kv.Capacity, Math.Max((long)prompt + Math.Clamp(maxTokens ?? HoldReplyTokens, 0, HoldReplyTokens), restore));

    /// <summary>Whether a temporary KV takes VRAM from an expert cache.</summary>
    private bool TakesFromExperts => TakesFromExpertsForTest ?? GpuOfModel?.KvShareOthers?.Invoke() > 0;

    /// <summary>Test hook: <see cref="TakesFromExperts"/> without a GPU.</summary>
    internal bool? TakesFromExpertsForTest { get; set; }

    /// <summary>Whether the live state, which a request replaces, should rather be held in VRAM than parked: it is large
    /// (<see cref="PrefixCacheOptions.HoldMinBytes"/>) or over the budget; without any RAM budget, when it loses
    /// <see cref="PrefixCacheOptions.NoRamHoldMinTokens"/> (or <see cref="PrefixCacheOptions.NoRamHoldMinTokensBesideExperts"/>).
    /// The temporary KV starts empty, so not when the
    /// request would reuse so much of the state (an agent's long system block) that reading that again takes longer than
    /// what the hold avoids: the park and the restore, or, when it cannot be parked, reading the lost rest again.</summary>
    private bool PrefersHold(PrefixStore store, in Lookup l)
    {
        if (!_engine.Options.KvFirst || !_engine.Options.Debug.PrefixHold ||
            l.Live.Bytes <= Math.Min(store.BudgetBytes, store.Options.HoldMinBytes) ||
            (store.BudgetBytes == 0 && l.Lost < (TakesFromExperts
                ? store.Options.NoRamHoldMinTokensBesideExperts
                : store.Options.NoRamHoldMinTokens)))
        {
            return false;
        }
        int reused = l.CachePrompt ? l.Live.Keep - l.BestEntryKeep : 0;
        if (reused <= 0)
        {
            return true;
        }
        if (!l.Decision.ParkLive)
        {
            return reused <= l.Lost;
        }
        PrefixRates rates = _engine.PrefixRates;
        return PrefixScore.Prefill(reused, rates.PrefillTokensPerSecond) <=
            2 * PrefixScore.Transfer(l.Live.Bytes, rates.UploadBytesPerSecond);
    }

    /// <summary>Why a temporary KV of <paramref name="positions"/> positions does not fit beside the long conversation, or
    /// null. With a conversation held already, the temporary KV exists and only its growth counts.</summary>
    private string? SideKvRefusal(PrefixStore store, int positions)
    {
        NewCacheBytes need = SideKvBytes(positions);
        ulong has = _held is null ? 0 : _kv.VramBytes + (_spec?.Kv.VramBytes ?? 0);
        ulong vram = need.Vram > has ? need.Vram - has : 0;
        if (SideKvRoomForTest is { } test)
        {
            return need.Vram + need.Host <= (ulong)test ? null : TooLarge(need.Vram + need.Host, (ulong)test);
        }
        if (vram > 0 && GpuOfModel is { } gpu)
        {
            // A plan that lends nothing keeps the whole KV of the conversation free; the temporary KV leaves it that.
            ulong owed = 0;
            if (_engine.Placement is { KvLendsToCache: false } plan)
            {
                ulong held = gpu.KvHeldBytes - has, planned = plan.KvBytes + plan.MtpKvBytes;
                owed = planned > held ? planned - held : 0;
            }
            ulong room = gpu.SideKvRoom(owed);
            if (vram > room)
            {
                return TooLarge(vram, room);
            }
        }
        if (_held is null && need.HostCommit > 0 && SystemMemory.Query() is { Total: > 0 } ram)
        {
            ulong reserve = store.Options.CommitReserve, available = ram.Available + ram.SharedWorkingSet;
            if (ram.CommitAvailable < need.HostCommit + reserve || available < need.Host + reserve)
            {
                return $"its layers in RAM need {Gib((long)need.HostCommit)} of commit and {Gib((long)need.Host)} of memory above " +
                       $"the {Gib((long)reserve)} reserve, {Gib((long)ram.CommitAvailable)} and {Gib((long)available)} are available";
            }
        }
        return null;

        string TooLarge(ulong bytes, ulong room) =>
            $"a temporary KV of {positions} tokens needs {bytes >> 20} MiB, {room >> 20} MiB may be taken";
    }

    private NewCacheBytes SideKvBytes(int positions) =>
        _kv.SizeOfNew(positions) + (_spec?.Kv.SizeOfNew(positions) ?? default);

    /// <summary>Under the gate: sets the live conversation aside in VRAM and makes an empty temporary KV of
    /// <paramref name="positions"/> positions the current state. Returns null, or why it cannot; then nothing changed
    /// and what the attempt took is given back.</summary>
    private string? TryHold(PrefixStore store, int positions)
    {
        if (SideKvRefusal(store, positions) is { } refusal)
        {
            return refusal;
        }
        Transformer model = _engine.Model;
        GpuBackend? gpu = GpuOfModel;
        ulong released = 0;
        KvCache? kv = null;
        MtpSpeculator? spec = null;
        bool done = false;
        try
        {
            // The long conversation's work goes out first: discarded work of the temporary KV must not take it along, and
            // its feature rows are read back.
            model.FlushDevices();
            // What the cache takes at once (8 copies of every recurrent state) is freed before it is allocated.
            ulong start = SideKvBytes(positions).VramStart;
            if (gpu is not null && gpu.KvShortfall(start) is > 0 and var missing)
            {
                released = model.KvReclaim?.Reclaim(missing, "a temporary KV beside a long conversation") ?? 0;
                if (gpu.KvShortfall(start) > 0)
                {
                    return $"{start >> 20} MiB of video memory could not be freed";
                }
            }
            kv = model.CreateKvCache(_kv.Capacity, reclaim: false);
            spec = CreateSpeculator(kv);
            if (FailHoldForTest)
            {
                FailHoldForTest = false;
                throw new OutOfVideoMemoryException("a failure injected by a test");
            }
            // All of it now: a growth refused later would fail the request, here the conversation is parked instead.
            kv.Reserve(positions);
            spec?.Reserve(positions);
            _spec?.SetAside();
            done = true;
        }
        catch (Exception e) when (e is OutOfVideoMemoryException or OutOfMemoryException or ContextOverflowException)
        {
            return e.Message;
        }
        finally
        {
            if (!done)
            {
                spec?.Dispose();
                kv?.Dispose();
                if (gpu is { Device.IsLost: false } && (released > 0 || kv is not null))
                {
                    model.KvReclaim?.Returned(released);
                }
            }
        }
        _held = CurrentState() with { Bytes = _kv.AllocatedBytes + (_spec?.Kv.AllocatedBytes ?? 0), Since = store.Time.GetTimestamp(), Displaced = true };
        UseState(new HeldState(kv, spec, [], 0, false, null));
        _engine.Log($"prefix-cache: holding {_held.Kv.Length} tokens in VRAM, this request runs in a temporary KV " +
                    $"({(SideKvBytes(positions) is var size ? size.Vram + size.Host : 0) >> 20} MiB)");
        return null;
    }

    /// <summary>The session's fields of its current state. A shared logits buffer is copied: the next decode step writes
    /// it.</summary>
    private HeldState CurrentState() => new(_kv, _spec, _anchors, _livePromptLength, _liveNoDisk,
        _lastLogitsShared ? (float[]?)_lastLogits?.Clone() : _lastLogits)
    {
        Displaced = _displaced, Returned = _returned, IdleWrite = _idleWrite,
    };

    private void UseState(HeldState s)
    {
        (_kv, _spec, _anchors) = (s.Kv, s.Spec, s.Anchors);
        (_livePromptLength, _liveNoDisk) = (s.PromptLength, s.NoDisk);
        (_displaced, _returned, _idleWrite) = (s.Displaced, s.Returned, s.IdleWrite);
        (_lastLogits, _lastLogitsShared) = (s.LastLogits, false);
    }

    /// <summary>Before a forward pass of <paramref name="tokens"/> tokens: when the temporary KV cannot grow for it (a reply
    /// past what it was sized for), the held conversation gives way (<see cref="GiveWay"/>), so the request never fails for
    /// a hold. The time of that is no prefill time.</summary>
    private void GrowBesideHeld(int tokens, CancellationToken ct)
    {
        if (_held is null)
        {
            return;
        }
        int positions = _kv.Length + tokens;
        try
        {
            if (positions > FailSideGrowthAtForTest)
            {
                throw new ContextOverflowException("a failure injected by a test");
            }
            _kv.Reserve(positions);
            _spec?.Reserve(positions);
            return;
        }
        catch (ContextOverflowException e)
        {
            var evicted = new List<Eviction>();
            var ev = new PrefixEvent();
            TimeProvider time = _engine.PrefixStore?.Time ?? TimeProvider.System;
            long start = time.GetTimestamp();
            using Engine.WriteScope wait = WaitForWrites(ct);
            GiveWay(positions, e.Message, evicted, ref ev, ct);
            LogEvictions(evicted);
            _lastPrefix = _lastPrefix with
            {
                SwapSeconds = _lastPrefix.SwapSeconds + time.GetElapsedTime(start).TotalSeconds,
            };
        }
    }

    /// <summary>Under the gate: ends the hold in favour of the temporary KV, which stays the current state and grows to
    /// <paramref name="positions"/> positions if it can. The held conversation goes through the same steps as any
    /// displaced one (<see cref="KeepOrDrop"/>), and its memory is released. When <paramref name="ct"/> ends its write to
    /// disk it stays held: the request ends there. It also does, without <paramref name="mayDrop"/>, when neither RAM nor
    /// disk takes it. Not through <see cref="WithHeld"/>, which keeps both states: here the held one is released before the
    /// temporary KV takes up its work again, and after a failure such as a device loss nothing more runs for it.</summary>
    private void GiveWay(int positions, string why, List<Eviction> evicted, ref PrefixEvent ev, CancellationToken ct,
        bool mayDrop = true)
    {
        HeldState held = _held!;
        _engine.Log($"prefix-cache: the held conversation gives way ({why})");
        _engine.Model.FlushDevices();
        _spec?.SetAside();
        HeldState side = CurrentState();
        UseState(held);
        bool stays = false;
        long since = held.Since;
        try
        {
            if (_engine.PrefixStore is { } store)
            {
                _spec?.Resume();
                bool kept = ParkCurrent(store, null, evicted, ref ev, ct, mayDrop: mayDrop);
                _engine.Model.FlushDevices();
                if (!kept && !mayDrop)
                {
                    _spec?.SetAside();
                    (stays, since) = (true, store.Time.GetTimestamp());
                }
            }
        }
        catch (OperationCanceledException)
        {
            _engine.Model.FlushDevices();
            _spec?.SetAside();
            stays = true;
            throw;
        }
        finally
        {
            _held = CurrentState() with { Bytes = held.Bytes, Since = since };
            UseState(side);
            ulong freed = stays ? 0 : DropHeld(giveBack: false);
            try
            {
                _spec?.Resume();
                if (!stays)
                {
                    // Before the expert cache grows back into what was freed.
                    _kv.Reserve(positions);
                    _spec?.Reserve(positions);
                }
            }
            catch (ContextOverflowException)
            {
                // The forward pass that needs the positions reports it.
            }
            finally
            {
                GiveBack(freed);
            }
        }
    }

    /// <summary>Under a background lease: a held conversation that nobody returned to for
    /// <see cref="PrefixCacheOptions.HoldLimit"/> goes to RAM or disk and frees its VRAM, or stays held when neither takes it.
    /// Not during a turn, and never before a request, which would wait for another conversation's write. A request that
    /// arrives cancels <paramref name="ct"/> before the next block: it stays held, and the next time goes on after
    /// the files written.</summary>
    internal void ExpireHold(CancellationToken ct)
    {
        if (_disposed || _inTurn || _generation != _engine.Generation || _engine.PrefixStore is not { } store ||
            _held is not { } held || store.Time.GetElapsedTime(held.Since) < store.Options.HoldLimit)
        {
            return;
        }
        var evicted = new List<Eviction>();
        var ev = new PrefixEvent();
        using Engine.WriteScope wait = _engine.WaitForWrites(ct, new DiskWaits(), inFile: true);
        try
        {
            GiveWay(_kv.Length, $"nobody returned to it for {store.Options.HoldLimit.TotalMinutes:F0} minutes", evicted, ref ev,
                ct, mayDrop: false);
        }
        catch (OperationCanceledException)
        {
            _engine.Log("prefix-cache: interrupted, the conversation stays held for now");
        }
        catch (DeviceRemovedException e)
        {
            _engine.OnForwardFailed(e);
        }
        LogEvictions(evicted);
    }

    /// <summary>Tells the expert cache that <paramref name="vram"/> bytes of a session's caches are free again.</summary>
    private void GiveBack(ulong vram)
    {
        if (vram > 0 && _generation == _engine.Generation && !_engine.IsDeviceLost && !_engine.IsDisposed &&
            GpuOfModel is { Device.IsLost: false })
        {
            _engine.Model.KvReclaim?.Returned(vram);
        }
    }

    /// <summary>Under the gate: releases the temporary KV and makes the held conversation the current state again.</summary>
    private void ReturnToHeld()
    {
        HeldState held = _held!;
        ulong vram = _kv.VramBytes + (_spec?.Kv.VramBytes ?? 0);
        SetLiveAnchors([]);
        (KvCache kv, MtpSpeculator? spec) = (_kv, _spec);
        UseState(held);
        _held = null;
        try
        {
            // Recorded work still reads the temporary KV's buffers and writes the head's features.
            _engine.Model.FlushDevices();
        }
        finally
        {
            spec?.Dispose();
            kv.Dispose();
            _spec?.Resume();
        }
        if (_kv.IsRecurrent && !_kv.HoldsLength)
        {
            Truncate(_kv.Length);
        }
        GiveBack(vram);
        _engine.Log($"prefix-cache: back on the held conversation ({_kv.Length} tokens, kept in VRAM)");
    }

    /// <summary>Under the gate: ends a hold, if there is one, with the temporary state kept outside VRAM when it is long
    /// enough; not on disk without <paramref name="spill"/>.</summary>
    private void EndHold(bool spill = true)
    {
        if (_held is null)
        {
            return;
        }
        if (_engine.PrefixStore is { } store && _kv.Length >= store.Options.MinParkTokens)
        {
            var evicted = new List<Eviction>();
            var ev = new PrefixEvent();
            using Engine.WriteScope wait = _engine.Waits is null ? _engine.WaitForWrites(default, new DiskWaits(), inFile: false) : default;
            ParkCurrent(store, null, evicted, ref ev, default, spill);
            LogEvictions(evicted);
        }
        ReturnToHeld();
    }

    /// <summary>Keeps the current state outside VRAM (<see cref="KeepOrDrop"/>) unless an entry covers it. False when it is
    /// kept nowhere.</summary>
    private bool ParkCurrent(PrefixStore store, PrefixEntry? target, List<Eviction> evicted, ref PrefixEvent ev,
        CancellationToken ct, bool spill = true, bool mayDrop = true)
    {
        if (store.Entries.Any(e => CoversLive(e.Snapshot, store.Options.ContinuationSlack)))
        {
            return true;
        }
        return KeepOrDrop(store, ParkBytes(), _kv.Length, target, [], evicted, ref ev, ct, spill, mayDrop);
    }

    /// <summary>At the end of a request, also a failed or cancelled one: a temporary state too short to park (a title) goes at
    /// once and the held conversation is current again; a longer one (a sub-agent's) stays for its next turn. A device loss
    /// that ended the request outside a forward pass (<paramref name="failure"/>: a truncation, a restore) is recorded here,
    /// so the next request recovers the device.</summary>
    private void EndTurn(Exception? failure = null)
    {
        _inTurn = false;
        if (_held is null && failure is not DeviceRemovedException)
        {
            return;
        }
        using (_engine.Gate.Enter())
        {
            if (_disposed || _engine.DisposeToken.IsCancellationRequested)
            {
                return; // the engine is going or gone: the session's Dispose releases both states
            }
            if (failure is DeviceRemovedException && _generation == _engine.Generation)
            {
                _engine.OnForwardFailed(failure);
            }
            if (!HeldIsGone && _engine.PrefixStore is { } store && _kv.Length >= store.Options.MinParkTokens)
            {
                return;
            }
            try
            {
                ReturnOrDropHeld();
            }
            catch (DeviceRemovedException)
            {
                // Recorded when the return met it; when the held state was gone already, so was the device or its model.
            }
        }
    }

    /// <summary>The held conversation went with its device or its model.</summary>
    private bool HeldIsGone => _engine.IsDeviceLost || _generation != _engine.Generation;

    /// <summary>Under the gate: ends a hold, if there is one, without keeping the temporary state: back to the held
    /// conversation, or dropped when that is gone (<see cref="HeldIsGone"/>). A device loss is recorded and rethrown.</summary>
    private void ReturnOrDropHeld()
    {
        if (_held is null)
        {
            return;
        }
        if (HeldIsGone)
        {
            DropHeld();
            return;
        }
        try
        {
            ReturnToHeld();
        }
        catch (DeviceRemovedException e)
        {
            _engine.OnForwardFailed(e);
            throw;
        }
    }

    /// <summary>Releases the held conversation (it gave way, its device was lost, or the session ends) and returns its
    /// bytes of VRAM; <paramref name="giveBack"/>: the expert cache grows back into them now.</summary>
    private ulong DropHeld(bool giveBack = true)
    {
        if (_held is not { } held)
        {
            return 0;
        }
        _held = null;
        ulong vram = held.Kv.VramBytes + (held.Spec?.Kv.VramBytes ?? 0);
        foreach (PrefixAnchor a in held.Anchors)
        {
            _engine.PrefixStore?.ReleaseLive(a);
        }
        held.Spec?.Dispose();
        held.Kv.Dispose();
        if (giveBack)
        {
            GiveBack(vram);
        }
        return vram;
    }
}
