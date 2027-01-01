using System.Diagnostics;
using DirectLLM.Model;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Runtime;

// Session: the disk tier (docs/design-prefix-cache.md, "Restore from disk", "Write triggers"): the restore plan beside
// the RAM tier's entries, the restore from disk, and the writes a turn queues (T1, T2) or a park hands over (T3).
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

    /// <summary>Reads <paramref name="c"/> from disk and makes the live cache hold it: reads everything, assembles
    /// a snapshot and resumes it. The live state is untouched until the read succeeded; a shorter read restores what
    /// arrived whole.</summary>
    private PrefixEvent RestoreFromDisk(PrefixStore store, DiskCandidate c, ReadOnlySpan<int> prompt, PromptMedia? media,
        int keepLive, PrefixEvent ev)
    {
        DiskPrefixStore disk = _engine.DiskStore!;
        var sw = Stopwatch.StartNew();
        double deadline = disk.Options.DiskCostShare * _diskPrefill;
        List<DiskCandidate> fallbacks = c.Anchor is null ? [] : _diskPlan!.Candidates.Where(x => x.Position < c.Position).ToList();
        DiskReadResult r = disk.Read(c, fallbacks, _kv.Layouts, _spec?.Kv.Layouts, deadline);
        _diskRead = r;
        if (r.Deadline)
        {
            _engine.Log($"prefix-cache: disk read stopped at its deadline after {r.Position} of {c.Position} tokens");
        }
        if (r.Position < keepLive + store.Options.MinRestoreGain)
        {
            if (r.Problem is not null || r.Position < c.Position)
            {
                _engine.Log($"prefix-cache: not restored from disk ({r.Problem ?? "deadline"}); reading the prompt again");
            }
            return ev;
        }
        int p = r.Position;
        int[] log = prompt[..p].ToArray();
        var main = new KvCacheState
        {
            Length = p,
            Capacity = p,
            FirstLayer = _kv.FirstLayer,
            Log = log,
            Layers = r.Main.States(p, r.States),
        };
        KvCacheState? draft = r.HasDraft && _spec is not null
            ? new KvCacheState { Length = p, Capacity = p, FirstLayer = _spec.Kv.FirstLayer, Log = log, Layers = r.Draft!.States(p, null) }
            : null;
        var anchors = new List<PrefixAnchor>();
        if (r.States is not null && r.Anchor is not null)
        {
            PrefixAnchor a = store.AddAnchor(new PrefixAnchor(p, r.Anchor.Name, r.States, AnchorKind.Tail)
            {
                Created = store.Time.GetUtcNow(),
                OnDisk = true,
            });
            anchors.Add(a);
        }
        var snapshot = new SessionSnapshot(main, draft, p, anchors, _kv.Layouts);
        _restoreMedia = media;
        try
        {
            Resume(snapshot);
        }
        catch (Exception e) when (e is not Gpu.DeviceRemovedException)
        {
            _engine.LogWarning($"prefix-cache: restoring {p} tokens from disk failed ({e.Message}); reading the prompt again");
            return ev;
        }
        finally
        {
            _restoreMedia = null;
        }
        _restoreSeconds = sw.Elapsed.TotalSeconds;
        _restoreLength = p;
        _restoredFromDisk = true;
        return ev with { Source = PrefixSource.Disk, RestoredBytes = r.Bytes, DiskReadSeconds = r.Seconds };
    }

    /// <summary>The disk line of <see cref="LogRestore"/>.</summary>
    private string DiskRestoreLine(int kept)
    {
        DiskReadResult r = _diskRead!;
        double rate = r.Seconds > 0 ? r.Bytes / r.Seconds : 0;
        return $"prefix-cache: restored {kept} of {_restoreLength} tokens from disk ({DiskPrefixStore.MiB(r.Bytes)}, " +
               $"{r.Seconds:F2} s read at {rate / 1e9:F1} GB/s, {_restoreSeconds - r.Seconds:F2} s upload)";
    }

    // ------------------------------------------------------------------ writes

    /// <summary>The triggers this engine writes on (the debug key, else the scope).</summary>
    private DiskTriggers Triggers => _engine.Options.Debug.PrefixDiskWrite ??
        (_engine.Options.PrefixCacheDiskScope == PrefixDiskScope.Heads ? DiskTriggers.Heads : DiskTriggers.All);

    /// <summary>After a generation (under the gate): T1, the prompt's stable head (up to its first template mark), and
    /// T2, the position where it diverged from another conversation, when not on disk yet: a readback of their rows and
    /// a job for the writer. Nothing for a request with <c>cache_prompt: false</c>.</summary>
    private void QueueTurnWrites(bool cachePrompt)
    {
        if (!cachePrompt || _engine.DiskStore is not { Ready: true } disk || _prompt is not { } prompt ||
            !_engine.Options.Debug.PrefixDisk || _engine.PrefixStore is null)
        {
            return;
        }
        DiskTriggers triggers = Triggers;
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
        _engine.Model.FlushDevices();
        KvCacheState main = _kv.SavePrefix(target);
        KvCacheState? draft = _spec is { } s && s.Kv.Length >= target ? s.Kv.SavePrefix(target) : null;
        var job = new DiskWriteJob
        {
            Main = main,
            Draft = draft,
            Layouts = _kv.Layouts,
            DraftLayouts = _spec?.Kv.Layouts,
            Length = target,
            Root = prompt.Chain.Root,
            Boundaries = prompt.Boundaries,
            EndHash = prompt.HashAt(target),
            Anchors = _anchors.Where(a => a.Position <= target && a.IsAlive)
                .Select(a => (a.Position, a.Hash, a.States!)).ToList(),
            Trigger = why,
            PrefillTokensPerSecond = _engine.PrefixRates.PrefillTokensPerSecond,
            HasMedia = prompt.Media is not null,
            HeldBytes = main.Bytes + (draft?.Bytes ?? 0),
            NotBefore = _engine.PrefixStore.Time.GetUtcNow(),
        };
        if (disk.Enqueue(job) && LastStats is { } stats)
        {
            stats.DiskQueuedBytes = job.HeldBytes;
        }
    }

    /// <summary>Whether the live cache can supply prefix [0, <paramref name="p"/>): it holds it, and on a hybrid model
    /// an anchor sits exactly there. Not once a sliding-window layer dropped rows: a file's blocks start at 0.</summary>
    private bool Writable(int p) =>
        _kv.Length >= p && _kv.Origin == 0 && (!_kv.IsRecurrent || _anchors.Any(a => a.Position == p && a.IsAlive));

    private bool OnDisk(DiskPrefixStore disk, PromptChain prompt, int p) =>
        disk.Has(DiskNodeKind.Extent, prompt.HashAt(p)) &&
        (!_kv.IsRecurrent || disk.Has(DiskNodeKind.Anchor, prompt.HashAt(p)));

    /// <summary>T3: a parked conversation restored from RAM for the first time is written (its rows not on disk yet)
    /// <see cref="DiskTierOptions.ParkWriteDelaySeconds"/> later.</summary>
    private void QueueReturnedTo(PrefixEntry entry)
    {
        if (_engine.DiskStore is not { } disk || (Triggers & DiskTriggers.ReturnedTo) == 0 || entry.Snapshot.NoDisk ||
            _engine.PrefixStore is not { } store)
        {
            return;
        }
        DateTimeOffset when = store.Time.GetUtcNow().AddSeconds(disk.Options.ParkWriteDelaySeconds);
        if (JobFor(entry.Snapshot, disk, DiskTriggers.ReturnedTo, _engine.PrefixRates.PrefillTokensPerSecond, when) is { } job)
        {
            disk.Enqueue(job);
        }
    }

    /// <summary>T5: the live conversation as a job (a readback), or null (empty, <c>cache_prompt: false</c>, too short).</summary>
    internal DiskWriteJob? UnloadJob()
    {
        using (_engine.Gate.Enter())
        {
            if (!_disposed && _generation == _engine.Generation)
            {
                EndHold(); // the long conversation is the one written; the other joins the parked ones
            }
            if (_disposed || _generation != _engine.Generation || _kv.Length == 0 || _liveNoDisk ||
                _engine.DiskStore is not { } disk || (Triggers & DiskTriggers.Unload) == 0)
            {
                return null;
            }
            SessionSnapshot s = Park();
            s.Chain = disk.Chain;
            return JobFor(s, disk, DiskTriggers.Unload, _engine.PrefixRates.PrefillTokensPerSecond, default);
        }
    }

    /// <summary>A job for a parked state (T3 to T5): its rows up to the restore point where the next prompt of the
    /// conversation likely diverges (the checkpoint before the generation prompt), its anchors, and on a hybrid model
    /// the states at that point as a tail anchor. Null when it holds no restore point of
    /// <see cref="DiskTierOptions.MinDiskTokens"/> or more, or dropped the first rows of a sliding-window layer.</summary>
    internal static DiskWriteJob? JobFor(SessionSnapshot s, DiskPrefixStore disk, DiskTriggers trigger, double prefillRate,
        DateTimeOffset notBefore)
    {
        if (s.Layouts is not { } layouts || s.NoDisk || !s.FromStart)
        {
            return null;
        }
        bool recurrent = layouts.Any(l => l.Kind == KvLayerKind.Recurrent);
        int want = s.PromptLength > 0 ? Math.Max(0, s.PromptLength - RecurrentCheckpointTail) : s.Length;
        int length = Math.Min(s.Length, s.SettledLength(Math.Min(want, s.Length)));
        if (length < disk.Options.MinDiskTokens)
        {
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
                return null;
            }
            anchors.Add((length, end, tail));
        }
        return new DiskWriteJob
        {
            Main = s.Main,
            Draft = s.Draft,
            Layouts = layouts,
            DraftLayouts = s.Draft is null ? null : DraftLayouts(s),
            Length = length,
            Root = disk.Chain.Root,
            Boundaries = boundaries,
            EndHash = end,
            Anchors = anchors,
            Trigger = trigger,
            NotBefore = notBefore,
            PrefillTokensPerSecond = prefillRate,
            HasMedia = key is not null,
            HeldBytes = s.Bytes,
        };
    }

    /// <summary>The draft head's row layouts of a snapshot (from its saved rows: one KV layer per state).</summary>
    private static KvRowLayout[]? DraftLayouts(SessionSnapshot s) => s.DraftLayouts;
}
