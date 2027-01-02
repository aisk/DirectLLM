using System.Diagnostics;
using DirectLLM.Model;
using DirectLLM.Runtime.Memory;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Runtime;

// Session: the disk tier (docs/design-prefix-cache.md, "Restore from disk", "Write triggers"): the restore plan beside
// the RAM tier's entries, the restore from disk, the writes a turn queues (T1, T2) or a park hands over (T3), and the
// conversation that neither VRAM nor RAM can keep, written from the live cache while the request that replaces it
// waits (T6).
public sealed partial class Session
{
    /// <summary>The policy's entry id of a restore from disk.</summary>
    private const long DiskEntryId = -1;

    /// <summary>Whether the live state came from a request with <c>cache_prompt: false</c>: it is never written.</summary>
    private bool _liveNoDisk;

    /// <summary>Where the last prompt diverged from a state it shared a prefix with (live or parked), 0 when it only
    /// continued one: the doorkeeper's second sighting (T2).</summary>
    private int _divergence;

    private DiskPlan? _diskPlan;
    private double _diskPrefill;

    /// <summary>Whether the last restore read from disk (for its log line).</summary>
    private bool _restoredFromDisk;

    private DiskReadResult? _diskRead;

    /// <summary>The last read of a restore (tests).</summary>
    internal DiskReadResult? DiskReadForTest => _diskRead;

    /// <summary>The disk tier's best candidate for the running prompt beyond <paramref name="keepBest"/> (what the live
    /// state or a RAM entry keeps), when the cost model accepts it (<see cref="DiskRestorePolicy"/>).</summary>
    private DiskCandidate? PlanDisk(PrefixStore store, int keepBest, int promptLength)
    {
        _diskPlan = null;
        if (_engine.DiskStore is not { Ready: true } disk || _prompt is not { } prompt || !_engine.Options.Debug.PrefixDisk)
        {
            return null;
        }
        DiskPlan plan = disk.Plan(prompt.HashAt, promptLength - 1, _kv.IsRecurrent);
        if (plan.Empty || plan.Candidates[^1].Position < keepBest + store.Options.MinRestoreGain)
        {
            return null;
        }
        disk.MeasureIfUnknown();
        DiskCandidate? c = DiskRestorePolicy.Choose(plan, keepBest, store.Options.MinRestoreGain, _engine.PrefixRates,
            disk.Options, out double cost, out double prefill, out string? refusal);
        if (c is null)
        {
            if (refusal is not null)
            {
                _engine.Log($"prefix-cache: not restored from disk ({refusal})");
            }
            return null;
        }
        (_diskPlan, _diskPrefill) = (plan, prefill);
        return c;
    }

    /// <summary>Reads <paramref name="c"/> from disk into the live cache, one extent's rows at a time. The live state (saved
    /// or given up by now) is untouched until the first of them were checked, and when the files there promise no more than the
    /// <paramref name="keepLive"/> tokens it would keep (<see cref="DiskPrefixStore.Expected"/>). A read that ends early leaves the rows that
    /// arrived, on a hybrid model up to the last anchor below their end, in RAM or on disk; the rest of the prompt is
    /// prefilled. When <paramref name="ct"/> ends it the cache is empty or untouched.</summary>
    private PrefixEvent RestoreFromDisk(PrefixStore store, DiskCandidate c, ReadOnlySpan<int> prompt, PromptMedia? media,
        int keepLive, PrefixEvent ev, CancellationToken ct)
    {
        DiskPrefixStore disk = _engine.DiskStore!;
        var sw = Stopwatch.StartNew();
        double deadline = disk.Options.RestoreCostShare * _diskPrefill;
        if (WindowRefusal() is { } refusal)
        {
            _engine.Log($"prefix-cache: not restored from disk ({refusal}); reading the prompt again");
            return ev;
        }
        List<DiskCandidate> fallbacks = c.Anchor is null ? [] : _diskPlan!.Candidates.Where(x => x.Position < c.Position).ToList();
        // Anchors in RAM on this prompt's prefix: the rows from disk below them are as good as those they were taken on.
        List<PrefixAnchor> inRam = c.Anchor is null ? []
            : store.Anchors.Where(a => a.IsAlive && a.Position <= c.Position && a.Hash == _prompt!.HashAt(a.Position)).ToList();
        int expected = disk.Expected(c, fallbacks, _kv.Layouts, inRam.Select(a => a.Position), out string? problem);
        if (expected < keepLive + store.Options.MinRestoreGain)
        {
            _engine.Log($"prefix-cache: not restored from disk ({problem}): {expected} of {c.Position} tokens are left, the live state keeps {keepLive}");
            return ev;
        }
        bool opened = false, failed = true, lost = false;
        DiskReadResult r;
        int p;
        try
        {
            using var linked = CancellationTokenSource.CreateLinkedTokenSource(ct, _engine.DisposeToken);
            r = disk.Read(c, fallbacks, _kv.Layouts, _spec?.Kv.Layouts, deadline, (main, draft) =>
            {
                if (!opened)
                {
                    opened = true;
                    OpenLive(c.Position, draft is not null);
                }
                // The next range overwrites these arrays: LoadRows has read them when it returns (GpuDevice.Upload copies them).
                _kv.LoadRows(main);
                if (draft is not null)
                {
                    _spec!.Kv.LoadRows(draft);
                }
            }, linked.Token, rowsAlone: inRam.Count > 0);
            _diskRead = r;
            p = r.Position;
            PrefixAnchor? anchor = inRam.Where(a => a.Position <= r.Rows && a.Position > r.Position).MaxBy(a => a.Position);
            if (anchor is not null)
            {
                p = anchor.Position;
                store.UseAnchor(anchor);
            }
            else if (r.States is not null && r.Anchor is not null)
            {
                anchor = store.AddAnchor(new PrefixAnchor(p, r.Anchor.Name, r.States, AnchorKind.Tail)
                {
                    Created = store.Time.GetUtcNow(),
                    OnDisk = true,
                });
            }
            if (r.Deadline || r.Problem is not null)
            {
                string why = r.Problem is null ? "the read stopped at its deadline" : $"the read failed ({r.Problem})";
                _engine.Log($"prefix-cache: {why}: {(opened ? p : 0)} of {c.Position} tokens restored, the rest is read again");
            }
            if (!opened || p == 0)
            {
                return ev;
            }
            int[] log = prompt[..p].ToArray();
            _kv.Adopt(log, anchor?.States, media);
            if (r.HasDraft && _spec is not null)
            {
                _spec.Adopt(log);
            }
            else
            {
                _spec?.Restore(null, p);
            }
            _livePromptLength = p;
            SetLiveAnchors(anchor is null ? [] : [anchor]);
            failed = false;
        }
        catch (Exception e) when (e is not (Gpu.DeviceRemovedException or OperationCanceledException))
        {
            _engine.LogWarning($"prefix-cache: restoring {c.Position} tokens from disk failed ({e.Message}); reading the prompt again");
            return ev;
        }
        catch (Gpu.DeviceRemovedException)
        {
            lost = true;
            throw;
        }
        finally
        {
            if (opened && failed)
            {
                try
                {
                    ClearLive();
                }
                catch (Exception e) when (lost)
                {
                    // The loss is the error to report; the caches go with the device.
                    _engine.LogWarning($"prefix-cache: the caches of a lost device could not be cleared ({e.Message})");
                }
            }
        }
        KeepStoreBudget(store); // the anchor joined it
        _restoreSeconds = sw.Elapsed.TotalSeconds;
        _restoreLength = p;
        _restoredFromDisk = true;
        // A conversation's end, not a prefix that several share: those are written up to a block boundary (T1, T2).
        _displaced = p % PrefixChain.BlockTokens != 0;
        return ev with { Source = PrefixSource.Disk, RestoredBytes = r.Bytes, DiskReadSeconds = r.Seconds };
    }

    /// <summary>Empties the current caches for a prefix of <paramref name="positions"/> positions that arrives in ranges of
    /// rows.</summary>
    private void OpenLive(int positions, bool draft)
    {
        _lastLogits = null;
        _livePromptLength = 0;
        _displaced = _returned = false;
        _engine.Model.FlushDevices();
        _kv.BeginLoad(positions);
        if (draft)
        {
            _spec!.Kv.BeginLoad(positions);
        }
        _engine.Model.FlushDevices();
    }

    /// <summary>Why this PC has no RAM for the rows on their way to or from the disk (<see cref="DiskFormat.WindowBytes"/>),
    /// whatever the length of the conversation; null: it has. Asked before a spill as before a restore.</summary>
    private string? WindowRefusal()
    {
        long need = DiskFormat.WindowBytes(_kv.Layouts, _spec?.Kv.Layouts);
        if (RamForTest is null && SystemMemory.Query() is not { Total: > 0 })
        {
            return null;
        }
        SystemMemory.Info ram = SystemMemory.Query();
        long available = RamForTest ?? (long)Math.Min(ram.CommitAvailable, ram.Available + ram.SharedWorkingSet);
        return available >= need ? null : $"it takes {DiskPrefixStore.MiB(need)} of RAM, {DiskPrefixStore.MiB(available)} is available";
    }

    /// <summary>Test hook: the RAM available to <see cref="WindowRefusal"/>.</summary>
    internal long? RamForTest { get; set; }

    /// <summary>The disk line of <see cref="LogRestore"/>.</summary>
    private string DiskRestoreLine(int kept)
    {
        DiskReadResult r = _diskRead!;
        double rate = r.Seconds > 0 ? r.Bytes / r.Seconds : 0;
        return $"prefix-cache: restored {kept} of {_restoreLength} tokens from disk ({DiskPrefixStore.MiB(r.Bytes)}, " +
               $"{r.Seconds:F2} s read at {rate / 1e9:F1} GB/s, {_restoreSeconds - r.Seconds:F2} s upload)";
    }

    // ------------------------------------------------------------------ writes

    /// <summary>After a generation (under the gate): T1, the prompt's stable head (up to its first template mark), and
    /// T2, the position where it diverged from another conversation, when not on disk yet: a readback of their rows and
    /// a job for the writer, or, when they are too large for that, a write once the engine is idle
    /// (<see cref="WriteWhenIdle"/>). Nothing for a request with <c>cache_prompt: false</c>.</summary>
    private void QueueTurnWrites(bool cachePrompt)
    {
        if (!cachePrompt || _engine.DiskStore is not { Ready: true } disk || _prompt is not { } prompt ||
            !_engine.Options.Debug.PrefixDisk || _engine.PrefixStore is null)
        {
            return;
        }
        DiskTriggers triggers = _engine.DiskTriggersInUse;
        int target = 0;
        DiskTriggers why = DiskTriggers.None;
        if ((triggers & DiskTriggers.StableHead) != 0 &&
            TemplateMarks.Find(prompt.Tokens, _engine.TurnEndTokens) is { Length: > 0 } marks)
        {
            int head = marks[0] / PrefixChain.BlockTokens * PrefixChain.BlockTokens;
            if (head >= disk.Options.MinDiskTokens && Writable(head))
            {
                (target, why) = (head, DiskTriggers.StableHead);
            }
        }
        int q = _divergence / PrefixChain.BlockTokens * PrefixChain.BlockTokens;
        if ((triggers & DiskTriggers.SeenTwice) != 0 && q >= disk.Options.MinDiskTokens && q > target)
        {
            disk.Seen(prompt.HashAt(q));
            if (Writable(q))
            {
                (target, why) = (q, DiskTriggers.SeenTwice);
            }
        }
        if (target == 0 || OnDisk(disk, prompt, target))
        {
            return;
        }
        bool withDraft = _spec is { } spec && spec.Kv.Length >= target;
        long bytes = target * (DiskFormat.BlockBytes(_kv.Layouts, withDraft ? _spec!.Kv.Layouts : null) / PrefixChain.BlockTokens);
        long budget = _engine.PrefixStore.BudgetBytes, most = Math.Max(disk.Options.QueueLimit(budget), budget);
        if (bytes > most)
        {
            // Too large for a host copy that waits for the writer, and the client waits for the end of this request.
            _idleWrite = (target, prompt.HashAt(target), why);
            _engine.ScheduleIdleWrites();
            return;
        }
        if (!disk.HasRoomFor(bytes, most))
        {
            return; // the next turn tries again
        }
        _engine.Model.FlushDevices();
        KvCacheState main = _kv.SavePrefix(target);
        KvCacheState? draft = withDraft ? _spec!.Kv.SavePrefix(target) : null;
        var job = new DiskWriteJob
        {
            Rows = DiskWriteJob.RowsOf(main, draft),
            Layouts = _kv.Layouts,
            DraftLayouts = draft is null ? null : _spec!.Kv.Layouts,
            Length = target,
            Root = prompt.Chain.Root,
            Boundaries = prompt.Boundaries,
            EndHash = prompt.HashAt(target),
            Anchors = _anchors.Where(a => a.Position <= target && a.IsAlive)
                .Select(a => (a.Position, a.Hash, a.States!)).ToList(),
            Trigger = why,
            PrefillTokensPerSecond = _engine.PrefixRates.PrefillTokensPerSecond,
            HasMedia = prompt.Media is not null,
            HostBytes = main.Bytes + (draft?.Bytes ?? 0),
            NotBefore = _engine.PrefixStore.Time.GetUtcNow(),
        };
        if (disk.Enqueue(job) && LastStats is { } stats)
        {
            stats.DiskQueuedBytes = job.HostBytes;
        }
    }

    /// <summary>The prefix of the current state (its length, chain hash and trigger) to write from its cache when the engine is
    /// idle.</summary>
    private (int Length, UInt128 Hash, DiskTriggers Why)? _idleWrite;

    /// <summary>Under the gate: writes the prefixes <see cref="QueueTurnWrites"/> left for now, if the live cache still holds
    /// them, and the one of the conversation held beside it, for at most <paramref name="seconds"/> together at unload (null: a
    /// spill's limits). True when it has to go on later, from the files written: a reply is under way, or <paramref name="ct"/>
    /// ended it (a request arrived).</summary>
    internal bool WriteWhenIdle(CancellationToken ct, double? seconds = null)
    {
        if (_idleWrite is null && _held?.IdleWrite is null)
        {
            return false;
        }
        if (_inTurn)
        {
            return true;
        }
        var waits = new DiskWaits();
        bool again = WriteIdlePrefix(ct, seconds, waits);
        if (_held is { IdleWrite: not null } held && !_disposed && _generation == _engine.Generation)
        {
            try
            {
                again |= WithHeld(held, () => WriteIdlePrefix(ct, seconds, waits));
            }
            catch (Gpu.DeviceRemovedException e)
            {
                _engine.OnForwardFailed(e);
            }
        }
        return again;
    }

    private bool WriteIdlePrefix(CancellationToken ct, double? seconds, DiskWaits waits)
    {
        if (_idleWrite is not { } w)
        {
            return false;
        }
        if (_disposed || _liveNoDisk || _generation != _engine.Generation || _engine.DiskStore is not { } disk || !Writable(w.Length) ||
            disk.Chain.At(_kv.History(w.Length), _kv.HasMedia ? _kv.MediaKey : null, [w.Length])[0] != w.Hash)
        {
            _idleWrite = null;
            return false;
        }
        try
        {
            DiskWriteLimits limits = Waiting(disk, ct);
            DiskWriteResult r = WriteLive(disk, w.Length, w.Why, limits with
            {
                Waits = waits, Seconds = seconds ?? limits.Seconds, CancelInFile = true,
            });
            if (r.Refusal is not null && seconds is null && ct.IsCancellationRequested)
            {
                return true;
            }
            if (r is { Refusal: { } refusal, Bytes: 0 })
            {
                _engine.Log($"prefix-cache: not written to disk ({w.Length} tokens): {refusal}");
            }
        }
        catch (Gpu.DeviceRemovedException e)
        {
            _engine.OnForwardFailed(e);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or OutOfMemoryException or InvalidOperationException)
        {
            _engine.LogWarning($"prefix-cache: not written to disk ({e.Message})");
        }
        _idleWrite = null;
        return false;
    }

    /// <summary>Whether the live cache can supply prefix [0, <paramref name="p"/>): it holds it, and on a hybrid model
    /// an anchor sits exactly there. Not once a sliding-window layer dropped rows: a file's blocks start at 0.</summary>
    private bool Writable(int p) =>
        _kv.Length >= p && _kv.Origin == 0 && (!_kv.IsRecurrent || _anchors.Any(a => a.Position == p && a.IsAlive));

    private bool OnDisk(DiskPrefixStore disk, PromptChain prompt, int p) =>
        disk.Has(DiskNodeKind.Extent, prompt.HashAt(p)) &&
        (!_kv.IsRecurrent || disk.Has(DiskNodeKind.Anchor, prompt.HashAt(p)));

    /// <summary>T3: a parked conversation that a request returned to is written (its rows not on disk yet)
    /// <see cref="DiskTierOptions.ReturnWriteDelaySeconds"/> later: the <paramref name="first"/> time, and after that only when
    /// reading again what is not on disk takes <see cref="DiskTierOptions.SpillUnprovenSeconds"/>. Otherwise conversations
    /// that alternate would be written at every switch, on a hybrid model with a copy of the recurrent states each.</summary>
    private void QueueReturnedTo(PrefixEntry entry, bool first)
    {
        if (_engine.DiskStore is not { } disk || (_engine.DiskTriggersInUse & DiskTriggers.ReturnedTo) == 0 || entry.Snapshot.NoDisk ||
            _engine.PrefixStore is not { } store)
        {
            return;
        }
        DateTimeOffset when = store.Time.GetUtcNow().AddSeconds(disk.Options.ReturnWriteDelaySeconds);
        if (entry.Snapshot.Bytes > disk.Options.EvictionQueue(store.BudgetBytes))
        {
            WriteFromEntry(entry, disk, _engine.PrefixRates.PrefillTokensPerSecond, when, disk.Options.SpillUnprovenSeconds);
            return;
        }
        if (JobFor(entry.Snapshot, disk, DiskTriggers.ReturnedTo, _engine.PrefixRates.PrefillTokensPerSecond, when, out _) is not { } job ||
            (!first && (!disk.Ready || PrefixScore.Prefill(job.Length - disk.OnDisk(job), job.PrefillTokensPerSecond) < disk.Options.SpillUnprovenSeconds)))
        {
            return;
        }
        if (!disk.Enqueue(job, disk.Options.EvictionQueue(store.BudgetBytes)))
        {
            _engine.Log($"prefix-cache: not written to disk ({job.Length} tokens): the queue has no room; it stays in RAM");
        }
    }

    /// <summary>T3 for a conversation larger than the queue: a job that reads the states of <paramref name="entry"/> itself, so
    /// that RAM holds no second copy, if reading again what is not on disk takes <paramref name="atLeast"/> seconds. It ends
    /// with the entry (<see cref="DiskPrefixStore.Withdraw"/>); files written by then stay.</summary>
    internal static void WriteFromEntry(PrefixEntry entry, DiskPrefixStore disk, double prefillRate, DateTimeOffset due, double atLeast = 0)
    {
        if (JobFor(entry.Snapshot, disk, DiskTriggers.ReturnedTo, prefillRate, due, out _, disk.Options.LargeReturnCapShare, entry.Id) is { } job &&
            (atLeast <= 0 || (disk.Ready && PrefixScore.Prefill(job.Length - disk.OnDisk(job), prefillRate) >= atLeast)))
        {
            disk.Enqueue(job);
        }
    }

    // ------------------------------------------------------------------ from the live cache

    /// <summary>Why a conversation that leaves VRAM (T6) or RAM (T4) for good is not worth the disk; null: it is. Both ways
    /// follow this one rule, so that a small RAM budget neither writes more nor loses more than none: a request
    /// <paramref name="returned"/> to it after it was displaced, or reading its <paramref name="length"/> tokens again takes
    /// <see cref="DiskTierOptions.SpillUnprovenSeconds"/>.</summary>
    internal static string? NotWorthWriting(int length, bool returned, double prefillRate, DiskTierOptions o)
    {
        double again = PrefixScore.Prefill(length, prefillRate);
        return returned || again >= o.SpillUnprovenSeconds ? null
            : string.Create(System.Globalization.CultureInfo.InvariantCulture,
                $"no request returned to it so far, and reading its {length} tokens again takes {again:F1} s, under {o.SpillUnprovenSeconds:F0} s");
    }

    /// <summary>The share of the day's cap such a conversation may be written in.</summary>
    internal static double CapShareOf(bool returned, DiskTierOptions o) => returned ? 1 : o.SpillUnprovenCapShare;

    /// <summary>What the running request waited for writes (<see cref="WaitForWrites"/>).</summary>
    private DiskWaits _waits = new();

    /// <summary>Under the gate: until the result is disposed, what leaves VRAM or RAM is written within the limits of this
    /// request, all of it together, and <paramref name="ct"/> ends it.</summary>
    private Engine.WriteScope WaitForWrites(CancellationToken ct) => _engine.WaitForWrites(ct, _waits, inFile: true);

    /// <summary>The limits of a write that a request waits for.</summary>
    internal static DiskWriteLimits Waiting(DiskPrefixStore disk, CancellationToken ct) => new()
    {
        CostShare = disk.Options.SpillCostShare, Seconds = disk.Options.SpillSeconds, Cancellation = ct,
    };

    /// <summary>T6, under the gate: writes the current state (a conversation about to be replaced, or a held one that gives
    /// way), which neither VRAM nor RAM keeps, to disk up to the point where its next prompt likely diverges.
    /// Returns null when the disk holds it, else why not. Throws when the request or the engine's end cancels it; the
    /// conversation is still in the cache then.</summary>
    private string? SpillLive(ref PrefixEvent ev, CancellationToken ct)
    {
        if (_engine.DiskStore is not { } disk)
        {
            return "off";
        }
        DiskWriteLimits limits = _engine.Waits ?? Waiting(disk, ct);
        DiskWriteResult r = WriteConversation(disk, DiskTriggers.Replaced, limits);
        limits.Cancellation.ThrowIfCancellationRequested();
        ev = ev with { WrittenBytes = ev.WrittenBytes + r.Bytes };
        return r.Refusal is null ? null : r.Position > 0 ? $"only {r.Position} tokens of it: {r.Refusal}" : r.Refusal;
    }

    /// <summary>Where the next prompt of the live conversation likely resumes, as <see cref="SessionSnapshot.ResumeLength"/>.</summary>
    private int LiveResumeLength()
    {
        int want = SessionSnapshot.ResumeTarget(_livePromptLength, _kv.Length);
        return Math.Max(_kv.SettledLength(want), LiveAnchorAt(want)?.Position ?? 0);
    }

    /// <summary>The current state up to its restore point (the rule of <see cref="JobFor"/>), written from the cache. On a
    /// hybrid model the cache is cut to that point for the states there, once all rows are written: a refusal leaves it
    /// whole.</summary>
    private DiskWriteResult WriteConversation(DiskPrefixStore disk, DiskTriggers trigger, DiskWriteLimits limits)
    {
        static DiskWriteResult Refused(string why) => new(0, -1, why);
        if ((_engine.DiskTriggersInUse & trigger) == 0)
        {
            return Refused("conversations are not kept there");
        }
        if (_liveNoDisk)
        {
            return Refused("cache_prompt was false");
        }
        if (_kv.Origin > 0)
        {
            return Refused("its first rows left the sliding window");
        }
        int length = LiveResumeLength();
        if (length < disk.Options.MinDiskTokens)
        {
            return Refused($"{length} tokens can be restored, under {disk.Options.MinDiskTokens}") with { NotWorth = true };
        }
        if (!disk.Ready)
        {
            return Refused("its index is still loading");
        }
        if (trigger == DiskTriggers.Replaced)
        {
            if (NotWorthWriting(length, _returned, _engine.PrefixRates.PrefillTokensPerSecond, disk.Options) is { } reason)
            {
                return Refused(reason);
            }
            limits = limits with { CapShare = CapShareOf(_returned, disk.Options) };
        }
        try
        {
            _spec?.CatchUpPending();
            DiskWriteResult r = WriteLive(disk, length, trigger, limits);
            if (r is { Refusal: null, Bytes: 0 })
            {
                _engine.Log($"prefix-cache: kept on disk: {length} tokens, all of them there already");
            }
            return r;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or OutOfMemoryException or
                                      (InvalidOperationException and not Gpu.DeviceRemovedException))
        {
            return Refused(e.Message);
        }
    }

    /// <summary>Writes the prefix [0, <paramref name="length"/>) of the live cache on this thread, one extent's rows at a
    /// time: host memory holds at most two of those ranges (256 MiB each at most) and, on a hybrid model without an anchor
    /// at <paramref name="length"/>, which the cache must be able to return to, one copy of the states there.</summary>
    private DiskWriteResult WriteLive(DiskPrefixStore disk, int length, DiskTriggers trigger, DiskWriteLimits limits)
    {
        if (WindowRefusal() is { } refusal)
        {
            return new DiskWriteResult(0, 0, refusal);
        }
        _engine.Model.FlushDevices();
        int[] tokens = _kv.History(length).ToArray();
        Func<int, ulong>? key = _kv.HasMedia ? _kv.MediaKey : null;
        UInt128[] boundaries = disk.Chain.Boundaries(tokens, key);
        UInt128 end = disk.Chain.At(boundaries, tokens, key, length);
        List<(int Position, UInt128 Hash, float[]?[] States)> anchors =
            _anchors.Where(a => a.IsAlive && a.Position <= length).Select(a => (a.Position, a.Hash, a.States!)).ToList();
        bool tail = _kv.IsRecurrent && anchors.All(a => a.Position != length);
        KvCache? draftKv = _spec is { } s && s.Kv.Length >= length ? s.Kv : null;
        KvLayerState[]? main = null, draft = null;
        int size = 0;
        return disk.WriteNow(new DiskWriteJob
        {
            Rows = (first, to) =>
            {
                if (to - first != size)
                {
                    (main, draft, size) = (null, null, to - first);
                }
                main = _kv.SaveRows(first, to, main);
                draft = draftKv?.SaveRows(first, to, draft);
                return (main, draft);
            },
            Layouts = _kv.Layouts,
            DraftLayouts = draftKv?.Layouts,
            Length = length,
            Root = disk.Chain.Root,
            Boundaries = boundaries,
            EndHash = end,
            Anchors = anchors,
            TailStates = tail ? StatesAt : null,
            Trigger = trigger,
            PrefillTokensPerSecond = _engine.PrefixRates.PrefillTokensPerSecond,
            HasMedia = key is not null,
        }, limits);

        float[]?[] StatesAt()
        {
            Truncate(length);
            if (_kv.Length != length)
            {
                throw new InvalidOperationException($"no recurrent states at {length}, the cache returned to {_kv.Length}");
            }
            _engine.Model.FlushDevices();
            return _kv.SaveRecurrent();
        }
    }

    /// <summary>T5: the session's conversations, the current one and the one held beside it, to be written from their caches
    /// (<see cref="Engine.SaveAtUnload"/>). None of a request with <c>cache_prompt: false</c>. Which of
    /// <paramref name="parked"/> they continue is read here, under the gate: a request or the end of a hold changes the
    /// caches.</summary>
    internal List<UnloadSave> UnloadSaves(DiskPrefixStore disk, IReadOnlyList<PrefixEntry> parked)
    {
        using (_engine.Gate.Enter())
        {
            var saves = new List<UnloadSave>();
            if (_disposed || _generation != _engine.Generation || (_engine.DiskTriggersInUse & DiskTriggers.Unload) == 0)
            {
                return saves;
            }
            void Add(KvCache kv, int promptLength, bool noDisk, bool returned, bool held)
            {
                // An estimate, for the order of the saves and their time: a hybrid state may have to resume before it.
                int tokens = SessionSnapshot.ResumeTarget(promptLength, kv.Length);
                if (tokens > 0 && !noDisk)
                {
                    saves.Add(new UnloadSave(tokens, returned, limits => WriteAtUnload(disk, held, limits))
                    {
                        Live = true, Continues = [.. parked.Where(e => Continues(kv, e.Snapshot))],
                    });
                }
            }
            Add(_kv, _livePromptLength, _liveNoDisk, _returned, held: false);
            if (_held is { } h)
            {
                Add(h.Kv, h.PromptLength, h.NoDisk, h.Returned, held: true);
            }
            return saves;
        }
    }

    /// <summary>Whether <paramref name="kv"/> holds what <paramref name="parked"/> has up to its restore point.</summary>
    private static bool Continues(KvCache kv, SessionSnapshot parked)
    {
        int length = parked.ResumeLength;
        if (kv.Length < length || !kv.History(length).SequenceEqual(parked.Tokens[..length]))
        {
            return false;
        }
        for (int i = 0; (kv.HasMedia || parked.Main.Keys is not null) && i < length; i++)
        {
            if (kv.MediaKey(i) != parked.MediaKey(i))
            {
                return false;
            }
        }
        return true;
    }

    private DiskWriteResult WriteAtUnload(DiskPrefixStore disk, bool held, DiskWriteLimits limits)
    {
        using (_engine.Gate.Enter())
        {
            if (_disposed || _generation != _engine.Generation)
            {
                return new DiskWriteResult(0, -1, "the device was lost");
            }
            try
            {
                return held && _held is { } h ? WithHeld(h, () => WriteConversation(disk, DiskTriggers.Unload, limits))
                    : WriteConversation(disk, DiskTriggers.Unload, limits);
            }
            catch (Gpu.DeviceRemovedException e)
            {
                _engine.OnForwardFailed(e);
                throw;
            }
        }
    }

    /// <summary>Under the gate, outside a turn: runs <paramref name="write"/> with the held conversation as the current
    /// state.</summary>
    private T WithHeld<T>(HeldState held, Func<T> write)
    {
        _engine.Model.FlushDevices();
        _spec?.SetAside();
        HeldState side = CurrentState();
        UseState(held);
        try
        {
            _spec?.Resume();
            try
            {
                return write();
            }
            finally
            {
                _engine.Model.FlushDevices();
                _spec?.SetAside();
            }
        }
        finally
        {
            _held = CurrentState() with { Bytes = held.Bytes, Since = held.Since };
            UseState(side);
            if (GpuOfModel is not { Device.IsLost: true })
            {
                _spec?.Resume();
            }
        }
    }

    /// <summary>A job for a parked state (T3 to T5): its rows up to the restore point where the next prompt of the
    /// conversation likely diverges (the checkpoint before the generation prompt), its anchors, and on a hybrid model
    /// the states at that point as a tail anchor. Null, with the reason in <paramref name="refusal"/>, when it holds no
    /// restore point of <see cref="DiskTierOptions.MinDiskTokens"/> or more, or dropped the first rows of a sliding-window
    /// layer. With <paramref name="entryId"/> the states stay the entry's (<see cref="DiskWriteJob.EntryId"/>).</summary>
    internal static DiskWriteJob? JobFor(SessionSnapshot s, DiskPrefixStore disk, DiskTriggers trigger, double prefillRate,
        DateTimeOffset notBefore, out string? refusal, double capShare = 1, long entryId = 0)
    {
        refusal = s.NoDisk ? "cache_prompt was false" : s.FromStart ? null : "its first rows left the sliding window";
        if (s.Layouts is not { } layouts || refusal is not null)
        {
            refusal ??= "its layout is unknown";
            return null;
        }
        bool recurrent = layouts.Any(l => l.Kind == KvLayerKind.Recurrent);
        int length = s.ResumeLength;
        if (length < disk.Options.MinDiskTokens)
        {
            refusal = $"{length} tokens can be restored, under {disk.Options.MinDiskTokens}";
            return null;
        }
        int[] tokens = s.Tokens[..length].ToArray();
        Func<int, ulong>? key = s.Main.Keys is null ? null : s.MediaKey;
        UInt128[] boundaries = disk.Chain.Boundaries(tokens, key);
        UInt128 end = disk.Chain.At(boundaries, tokens, key, length);
        var anchors = s.Anchors.Where(a => a.IsAlive && a.Position <= length).Select(a => (a.Position, a.Hash, a.States!)).ToList();
        if (recurrent && anchors.All(a => a.Position != length))
        {
            if (s.StatesAt(length) is not { } tail)
            {
                refusal = $"no recurrent states at {length}";
                return null;
            }
            anchors.Add((length, end, tail));
        }
        return new DiskWriteJob
        {
            Rows = DiskWriteJob.RowsOf(s.Main, s.Draft),
            Layouts = layouts,
            DraftLayouts = s.Draft is { } d && d.Length >= length ? s.DraftLayouts : null,
            Length = length,
            Root = disk.Chain.Root,
            Boundaries = boundaries,
            EndHash = end,
            Anchors = anchors,
            Trigger = trigger,
            CapShare = capShare,
            NotBefore = notBefore,
            PrefillTokensPerSecond = prefillRate,
            HasMedia = key is not null,
            HostBytes = entryId == 0 ? s.Bytes : 0,
            EntryId = entryId,
            EntryBytes = entryId == 0 ? 0 : s.Bytes,
        };
    }
}
