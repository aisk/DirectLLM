using System.Diagnostics;
using System.Security.Cryptography;
using DirectLLM.Model;
using Microsoft.Win32.SafeHandles;

namespace DirectLLM.Runtime.PrefixCache;

// DiskPrefixStore: the write queue, the writer thread and the files it writes.
internal sealed partial class DiskPrefixStore
{
    /// <summary>Queues a write; a job beyond <paramref name="maxQueuedBytes"/> of held memory is dropped (T4's bound).</summary>
    public bool Enqueue(DiskWriteJob job, long maxQueuedBytes = long.MaxValue)
    {
        lock (_jobs)
        {
            if (_stopping || _queuedBytes + job.HostBytes > maxQueuedBytes)
            {
                return false;
            }
            if (job.EntryId != 0 && (_jobs.Any(j => j.EntryId == job.EntryId) || _current is { Stop: DiskJobStop.None } c && c.EntryId == job.EntryId))
            {
                return true; // that entry's write is under way
            }
            _jobs.Add(job);
            _queuedBytes += job.HostBytes;
            _evictedBytes += EvictedBytes(job);
            Monitor.PulseAll(_jobs);
        }
        return true;
    }

    /// <summary>Under the lock of <see cref="_jobs"/>: what the writer thread is at, also while it makes way.</summary>
    private DiskWriteJob? _current;

    /// <summary>Entry <paramref name="entry"/> leaves the RAM tier, and a job that reads its states ends: a queued one now, one
    /// under way after its file, its bytes counting in <see cref="EvictedBytesQueued"/> until then and
    /// <paramref name="released"/> called after. Returns when the job was due, null without one that had something left.
    /// Callers hold the engine's gate, which the writer never takes.</summary>
    public DateTimeOffset? Withdraw(long entry, Action? released = null)
    {
        lock (_jobs)
        {
            if (_jobs.Find(j => j.EntryId == entry) is { } queued)
            {
                _jobs.Remove(queued);
                Monitor.PulseAll(_jobs);
                return queued.NotBefore;
            }
            if (_current is not { } job || job.EntryId != entry || job.EntryLeft)
            {
                return null;
            }
            job.EntryLeft = true;
            _evictedBytes += job.EntryBytes;
            job.Released = released;
            if (job.Stop != DiskJobStop.None)
            {
                return null;
            }
            job.Stop = DiskJobStop.AfterFile;
            return job.NotBefore;
        }
    }

    /// <summary>Ends the jobs that read entries of the RAM tier, one under way after its file: the engine goes, and so must
    /// their memory.</summary>
    public void DropBorrowed()
    {
        lock (_jobs)
        {
            _jobs.RemoveAll(j => j.EntryId != 0);
            StopBorrowed(DiskJobStop.AfterFile);
            Monitor.PulseAll(_jobs);
        }
    }

    /// <summary>Under the lock: the job under way ends if it reads an entry of the RAM tier. Returns whether it did not
    /// before.</summary>
    private bool StopBorrowed(DiskJobStop stop)
    {
        if (_current is not { EntryId: not 0 } job || job.Stop >= stop)
        {
            return false;
        }
        job.Stop = stop;
        return true;
    }

    private DiskJobStop StopOf(DiskWriteJob job)
    {
        lock (_jobs)
        {
            return job.Stop;
        }
    }

    private static long EvictedBytes(DiskWriteJob job) => job.Trigger == DiskTriggers.Evicted ? job.HostBytes : 0;

    /// <summary>Host bytes of conversations that left the RAM tier and are freed once the writer has written them.</summary>
    public long EvictedBytesQueued
    {
        get
        {
            lock (_jobs)
            {
                return _evictedBytes;
            }
        }
    }

    /// <summary>Drops every queued job, for the memory they hold. The one being written goes on, unless it reads an entry of the
    /// RAM tier: that one ends before its next block. Returns the host bytes of the dropped ones.</summary>
    public long DropQueued()
    {
        int count;
        long bytes;
        lock (_jobs)
        {
            (count, bytes) = (_jobs.Count, _queuedBytes);
            _evictedBytes -= _jobs.Sum(EvictedBytes);
            _jobs.Clear();
            _queuedBytes = 0;
            count += StopBorrowed(DiskJobStop.NextBlock) ? 1 : 0;
            Monitor.PulseAll(_jobs);
        }
        if (count > 0)
        {
            _log($"prefix-cache: {count} {(count == 1 ? "write" : "writes")} to disk dropped ({MiB(bytes)}): RAM is critically short");
        }
        return bytes;
    }

    /// <summary>Whether a job of <paramref name="bytes"/> fits a queue of <paramref name="maxQueuedBytes"/> now.</summary>
    public bool HasRoomFor(long bytes, long maxQueuedBytes)
    {
        lock (_jobs)
        {
            return _queuedBytes + bytes <= maxQueuedBytes;
        }
    }

    /// <summary>Jobs queued and not yet written.</summary>
    public int Pending
    {
        get
        {
            lock (_jobs)
            {
                return _jobs.Count + (_writing ? 1 : 0);
            }
        }
    }

    /// <summary>Waits until the queue is empty (delays ignored when <paramref name="now"/>) or the timeout passes.</summary>
    public bool Drain(TimeSpan timeout, bool now = false)
    {
        var sw = Stopwatch.StartNew();
        lock (_jobs)
        {
            _drainNow |= now;
            Monitor.PulseAll(_jobs);
            while (_jobs.Count > 0 || _writing)
            {
                TimeSpan left = timeout - sw.Elapsed;
                if (left <= TimeSpan.Zero)
                {
                    _drainNow = false;
                    return false;
                }
                Monitor.Wait(_jobs, left);
            }
            _drainNow = false;
        }
        return true;
    }

    private void WriterLoop()
    {
        DiskFiles.BackgroundMode();
        _ready.Wait();
        while (true)
        {
            DiskWriteJob? job;
            lock (_jobs)
            {
                while (true)
                {
                    if (_abort || (_stopping && _jobs.Count == 0))
                    {
                        Monitor.PulseAll(_jobs);
                        return;
                    }
                    if (_writingNow && !_stopping)
                    {
                        Monitor.Wait(_jobs);
                        continue;
                    }
                    if (_jobs.Count > 0)
                    {
                        job = _jobs.MinBy(j => j.NotBefore)!;
                        TimeSpan wait = job.NotBefore - Time.GetUtcNow();
                        if (wait <= TimeSpan.Zero || _stopping || _drainNow)
                        {
                            _jobs.Remove(job);
                            _queuedBytes -= job.HostBytes;
                            _writing = true;
                            _current = job;
                            break;
                        }
                        job = null;
                        Monitor.Wait(_jobs, wait < TimeSpan.FromSeconds(1) ? wait : TimeSpan.FromSeconds(1));
                        continue;
                    }
                    Monitor.Wait(_jobs);
                }
            }
            bool yielded = false;
            Action? released = null;
            try
            {
                DiskWriteResult r = Write(job, null);
                yielded = r.Yielded;
                if (_abort && !yielded && r is { Refusal: { } why, NotWorth: false })
                {
                    WarnNotSaved(job, why);
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidOperationException)
            {
                _warn($"prefix-cache: writing {job.Length} tokens to disk failed ({e.Message})");
            }
            finally
            {
                lock (_jobs)
                {
                    _writing = false;
                    _current = null;
                    if (yielded && job.Stop == DiskJobStop.None)
                    {
                        _jobs.Add(job); // its files so far are skipped then
                        _queuedBytes += job.HostBytes;
                    }
                    else
                    {
                        _evictedBytes -= job.EntryLeft ? job.EntryBytes : EvictedBytes(job);
                        released = job.Released;
                        job.Forget(); // its states are garbage from here on, if no entry has them
                    }
                    Monitor.PulseAll(_jobs);
                }
            }
            job = null;
            released?.Invoke();
        }
    }

    /// <summary>Writes <paramref name="job"/> on the calling thread, for a request that waits: the writer thread makes way
    /// after the file it is at, and the write stops at its deadline or when it is cancelled, after the last whole file (a
    /// file under way at the deadline is given up). The limits hold for it and the writes before it with the same
    /// <see cref="DiskWriteLimits.Waits"/>. Throws as file IO does.</summary>
    internal DiskWriteResult WriteNow(DiskWriteJob job, DiskWriteLimits limits)
    {
        if (!limits.AtUnload)
        {
            return WriteWaiting(job, limits);
        }
        DiskWriteResult r;
        try
        {
            r = limits.Cancellation.IsCancellationRequested ? new DiskWriteResult(0, 0, CutShort)
                : limits.Seconds <= 0 ? new DiskWriteResult(0, 0, "no time was left for it")
                : WriteWaiting(job, limits);
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            r = new DiskWriteResult(0, 0, e.Message);
        }
        return r.Refusal is null ? r : r with { Position = Math.Max(r.Position, Restorable(job)) };
    }

    private const string CutShort = "cut short", Closes = "the disk cache closes";

    private static string StopText(DiskJobStop stop) => stop == DiskJobStop.NextBlock ? "RAM is critically short" : "that copy leaves RAM";

    private DiskWriteResult WriteWaiting(DiskWriteJob job, DiskWriteLimits limits)
    {
        long start = Time.GetTimestamp();
        try
        {
            return WriteNow(job, limits, start);
        }
        finally
        {
            limits.Waits.Waited += Time.GetElapsedTime(start).TotalSeconds;
        }
    }

    private DiskWriteResult WriteNow(DiskWriteJob job, DiskWriteLimits limits, long start)
    {
        double left = limits.Seconds - limits.Waits.Waited;
        if (left <= 0)
        {
            return new DiskWriteResult(0, 0, WaitedEnough(limits.Waits));
        }
        lock (_jobs)
        {
            _writingNow = true;
            try
            {
                while (_writing && !limits.Cancellation.IsCancellationRequested)
                {
                    if (Time.GetElapsedTime(start).TotalSeconds >= left)
                    {
                        _writingNow = false;
                        Monitor.PulseAll(_jobs);
                        return new DiskWriteResult(0, 0, "another write is under way");
                    }
                    Monitor.Wait(_jobs, 50);
                }
            }
            catch
            {
                _writingNow = false;
                throw;
            }
            if (limits.Cancellation.IsCancellationRequested)
            {
                // Perhaps with the writer still at its file; nothing may be reserved or evicted for this write.
                _writingNow = false;
                Monitor.PulseAll(_jobs);
                return new DiskWriteResult(0, 0, limits.AtUnload ? CutShort : "cancelled");
            }
        }
        try
        {
            return Write(job, limits with { Seconds = Math.Max(0, left - Time.GetElapsedTime(start).TotalSeconds) });
        }
        finally
        {
            lock (_jobs)
            {
                _writingNow = false;
                Monitor.PulseAll(_jobs);
            }
        }
    }

    /// <summary>Why a write stops before its next file; null: it goes on.</summary>
    private string? StopReason(DiskWriteJob job, DiskWriteLimits? limits, long start, double deadline) =>
        _abort ? Closes
        : limits is null && StopOf(job) is not DiskJobStop.None and var stop ? StopText(stop)
        : limits is null ? (_writingNow && !_stopping ? "a request waits for another write" : null)
        : limits.Cancellation.IsCancellationRequested ? (limits.AtUnload ? CutShort : "cancelled")
        : Time.GetElapsedTime(start).TotalSeconds >= deadline ? SlowDisk(deadline) : null;

    /// <summary>Why a write gives up the file it is at; null: it goes on.</summary>
    private string? StopInFile(DiskWriteJob job, DiskWriteLimits? limits, long start, double deadline) =>
        _giveUp ? Closes
        : limits is null ? (StopOf(job) == DiskJobStop.NextBlock ? StopText(DiskJobStop.NextBlock) : null)
        : (limits.AtUnload || limits.CancelInFile) && limits.Cancellation.IsCancellationRequested ? (limits.AtUnload ? CutShort : "cancelled")
        : Time.GetElapsedTime(start).TotalSeconds >= deadline ? SlowDisk(deadline) : null;

    private static string WaitedEnough(DiskWaits waits) => waits.Waited <= 0 ? "no time was left for it"
        : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"the request waited {waits.Waited:F0} s for other writes");

    private static string SlowDisk(double deadline) =>
        string.Create(System.Globalization.CultureInfo.InvariantCulture, $"the disk took longer than {deadline:F0} s");

    /// <summary>Ends a write within a file (<see cref="Write(DiskWriteJob, DiskWriteLimits?, bool)"/> catches it).</summary>
    private sealed class StopException(string reason) : Exception(reason);

    /// <summary>Whether a request writes or waits for the writer thread to make way (tests).</summary>
    internal bool IsWritingNow => _writingNow;

    /// <summary>Called with every file named (tests).</summary>
    internal Action<DiskNode>? FileWrittenForTest { get; set; }

    /// <summary>The disk-write admission (length, gain) of docs/design-prefix-cache.md, "Write triggers";
    /// pure.</summary>
    public static bool Admits(int length, long bytes, double prefillRate, double diskRate, DiskTierOptions o,
        out string? refusal)
    {
        refusal = null;
        if (length < o.MinDiskTokens)
        {
            refusal = $"under {o.MinDiskTokens} tokens";
            return false;
        }
        double gain = PrefixScore.Prefill(length, prefillRate) - PrefixScore.Transfer(bytes, diskRate);
        if (gain < o.MinDiskGainSeconds)
        {
            refusal = $"a restore would save {gain:F1} s";
            return false;
        }
        return true;
    }

    /// <summary>Writes a job's new extents and anchors (skipping what the folder holds) and returns the bytes written.</summary>
    internal long Write(DiskWriteJob job) => Write(job, null).Bytes;

    /// <summary>Writes a job's new extents and anchors (skipping what the folder holds), an anchor once the extents before
    /// it are there, so a write that stops leaves prefixes that can be restored. With <paramref name="limits"/> a request
    /// waits for it (<see cref="WriteNow"/>); without, refusals are logged here.</summary>
    private DiskWriteResult Write(DiskWriteJob job, DiskWriteLimits? limits, bool aim = true)
    {
        long start = Time.GetTimestamp();
        // once: the next turns of a conversation repeat the reason, but an evicted one is lost here.
        DiskWriteResult Refused(string reason, bool once = false)
        {
            if (limits is null && (!once || job.Trigger == DiskTriggers.Evicted || FirstRefusal(job)))
            {
                _log($"prefix-cache: not written to disk ({job.Length} tokens): {reason}");
            }
            return new DiskWriteResult(0, 0, reason);
        }

        KvRowLayout[]? draftLayouts = job.DraftLayouts is { Length: > 0 } d ? d : null;
        long blockBytes = DiskFormat.Pad(DiskFormat.BlockBytes(job.Layouts, draftLayouts));
        int blocks = (job.Length + DiskFormat.BlockTokens - 1) / DiskFormat.BlockTokens;
        long tailBytes = job.TailStates is null ? 0 : DiskFormat.StateBytes(job.Layouts);
        long estimate = blocks * blockBytes + job.Anchors.Sum(a => a.States.Sum(s => 4L * (s?.Length ?? 0))) + tailBytes;
        int perExtent = DiskFormat.ExtentBlocks(blockBytes);
        if (!Admits(job.Length, estimate, job.PrefillTokensPerSecond, ReadBytesPerSecond ?? 1e9, Options, out string? refusal))
        {
            return Refused(refusal!, once: true) with { NotWorth = true };
        }
        var rates = new PrefixRates(job.PrefillTokensPerSecond, PrefixRates.Default.UploadBytesPerSecond,
            ReadBytesPerSecond ?? (limits is null ? 1e9 : SlowBytesPerSecond), LatencySeconds);
        long read = blocks * blockBytes + DiskFormat.StateBytes(job.Layouts); // with the anchor at its end only
        if (!DiskRestorePolicy.Accepts(job.Length, read, (blocks + perExtent - 1) / perExtent + 1, rates, Options,
            out double cost, out double saved))
        {
            return Refused($"it would not be restored: {DiskRestorePolicy.Estimate(cost, saved)}", once: true) with { NotWorth = true };
        }
        // Where this chain's whole blocks already on disk end; the tail block is rewritten as part of the new extents.
        (int covered, HashSet<DiskNode> extended) = Covered(job);
        int alignedEnd = job.Length / DiskFormat.BlockTokens * DiskFormat.BlockTokens;
        bool tailOnDisk = job.Length == alignedEnd ? covered >= job.Length : Has(DiskNodeKind.Extent, job.EndHash);
        var anchors = job.Anchors.Where(a => a.Position <= job.Length && a.Position > 0 && !Has(DiskNodeKind.Anchor, a.Hash)).ToList();
        if (tailOnDisk)
        {
            lock (_sync)
            {
                // The new anchors stand on it.
                if (_byBlock.TryGetValue(job.EndHash, out DiskNode? last))
                {
                    extended.Add(last);
                }
            }
        }
        bool tail = job.TailStates is not null && !Has(DiskNodeKind.Anchor, job.EndHash);
        if (covered >= alignedEnd && tailOnDisk && anchors.Count == 0 && !tail)
        {
            return new DiskWriteResult(0, job.Length, null);
        }
        // The bytes of a write that ends at an anchor: the rows and anchors up to it that are not on disk.
        long BytesTo(int position, UInt128 hash)
        {
            int rows = Has(DiskNodeKind.Extent, hash) ? 0
                : Math.Max(0, (position + DiskFormat.BlockTokens - 1) / DiskFormat.BlockTokens - covered / DiskFormat.BlockTokens);
            return rows * blockBytes + (rows + perExtent - 1) / perExtent * (long)DiskFormat.Page + anchors.Where(a => a.Position <= position)
                .Sum(a => DiskFormat.Pad(a.States.Sum(s => 4L * (s?.Length ?? 0))) + DiskFormat.Page);
        }
        int newBlocks = tailOnDisk ? 0 : blocks - covered / DiskFormat.BlockTokens;
        long need = newBlocks * blockBytes + (newBlocks + perExtent - 1) / perExtent * (long)DiskFormat.Page +
                    anchors.Sum(a => DiskFormat.Pad(a.States.Sum(s => 4L * (s?.Length ?? 0))) + DiskFormat.Page) +
                    (tail ? DiskFormat.Pad(tailBytes) + DiskFormat.Page : 0);
        double deadline = double.PositiveInfinity;
        DiskWaits waits = limits?.Waits ?? new DiskWaits();
        double seconds = PrefixScore.Transfer(need, WriteRateEstimate);
        if (limits is { AtUnload: true })
        {
            if (seconds > limits.Seconds && job.Layouts.Any(l => l.Kind == KvLayerKind.Recurrent))
            {
                // Rows without an anchor after them cannot be restored: to the last one that is worth it instead, or nothing.
                string late = string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"writing {MiB(need)} would take about {seconds:F0} s, and there are {limits.Seconds:F0} s for it");
                long room = (long)(limits.Seconds * WriteRateEstimate);
                int reach = aim ? job.Anchors.Where(a => a.Position < job.Length &&
                    PrefixScore.Prefill(a.Position, job.PrefillTokensPerSecond) >= Options.SpillUnprovenSeconds &&
                    BytesTo(a.Position, a.Hash) <= room).Select(a => a.Position).DefaultIfEmpty(0).Max() : 0;
                if (reach == 0)
                {
                    return Refused(late);
                }
                DiskWriteResult r = Write(job.Until(reach, job.Anchors.First(a => a.Position == reach).Hash), limits, aim: false);
                return r with { Refusal = r.Refusal ?? late };
            }
            deadline = Math.Max(limits.Seconds, Math.Min(limits.LongestSeconds, 2 * seconds));
        }
        else if (limits is not null)
        {
            double prefill = PrefixScore.Prefill(job.Length, job.PrefillTokensPerSecond);
            if (waits.Writing + seconds > limits.CostShare * (waits.Prefill + prefill))
            {
                return Refused(string.Create(System.Globalization.CultureInfo.InvariantCulture,
                    $"writing {MiB(need)} would take {seconds:F1} s against a {prefill:F1} s prefill") +
                    (waits.Writing > 0 ? ", after the request's other writes" : ""));
            }
            double longest = Math.Max(2 * (waits.Estimated + seconds), limits.CostShare * (waits.Prefill + prefill));
            deadline = Math.Min(limits.Seconds, Math.Max(1, longest) - waits.Writing);
        }
        DateOnly day = Today;
        bool exempt = job.Trigger == DiskTriggers.StableHead && !Options.HardWriteCap;
        double share = Math.Min(limits?.CapShare ?? 1, job.CapShare);
        if (!Ledger.TryReserve(need, share < 1 ? (long)(share * WriteCapBytes) : WriteCapBytes, day, exempt, out refusal))
        {
            return Refused(share < 1 ? $"{refusal}; the rest is for {(job.Trigger == DiskTriggers.ReturnedTo ? "other writes" : "conversations that came back")}" : refusal!);
        }
        long written = 0, spent = 0;
        double lastFile = 0; // when the last whole file was there
        int files = 0, previousPosition = 0;
        int reached = tailOnDisk ? job.Length : covered; // the end of the rows on disk
        string? stopped = null;
        var todo = new Queue<(int Position, UInt128 Hash, float[]?[] States)>(anchors.OrderBy(a => a.Position));
        try
        {
            if (!MakeRoom(need, extended, out refusal))
            {
                return Refused(refusal!);
            }
            if (limits is { AtUnload: true })
            {
                _log(SavingLine(job.Length, seconds));
            }
            while ((stopped = StopReason(job, limits, start, deadline)) is null)
            {
                if (todo.TryPeek(out var a) && a.Position <= reached)
                {
                    written += WriteAnchor(job, a.Position, a.Hash, a.States,
                        (a.Position - previousPosition) / Math.Max(1, job.PrefillTokensPerSecond), ref spent);
                    previousPosition = a.Position;
                    todo.Dequeue();
                }
                else if (reached < job.Length)
                {
                    int end = Math.Min(job.Length, reached + perExtent * DiskFormat.BlockTokens);
                    written += WriteExtent(job, reached, end, draftLayouts,
                        () => StopInFile(job, limits, start, deadline), ref spent);
                    reached = end;
                }
                else if (tail)
                {
                    written += WriteAnchor(job, job.Length, job.EndHash, job.TailStates!(),
                        (job.Length - previousPosition) / Math.Max(1, job.PrefillTokensPerSecond), ref spent);
                    tail = false;
                }
                else
                {
                    break;
                }
                files++;
                lastFile = Time.GetElapsedTime(start).TotalSeconds;
            }
        }
        catch (StopException e)
        {
            stopped = e.Message;
        }
        finally
        {
            waits.Writing += Time.GetElapsedTime(start).TotalSeconds;
            waits.Estimated += spent > 0 ? seconds : 0;
            Ledger.Settle(spent - need, day);
        }
        if (reached >= job.Length && todo.Count == 0 && !tail)
        {
            stopped = null; // with the last file
        }
        double elapsed = Time.GetElapsedTime(start).TotalSeconds;
        if (limits is not null)
        {
            RecordWriteRate(written, lastFile); // not the file that was given up
        }
        int position = stopped is null ? job.Length
            : !job.Layouts.Any(l => l.Kind == KvLayerKind.Recurrent) ? reached
            : job.Anchors.Where(a => a.Position <= reached && todo.All(t => t.Position != a.Position))
                .Select(a => a.Position).DefaultIfEmpty(0).Max();
        if (written > 0)
        {
            waits.Prefill += PrefixScore.Prefill(position, job.PrefillTokensPerSecond);
            string why = job.Trigger switch
            {
                DiskTriggers.StableHead => "stable head",
                DiskTriggers.SeenTwice => "seen twice",
                DiskTriggers.ReturnedTo => "returned to",
                DiskTriggers.Evicted => "evicted from RAM",
                DiskTriggers.Unload => "unload",
                DiskTriggers.Replaced => "replaced",
                _ => job.Trigger.ToString(),
            };
            _log($"prefix-cache: wrote {(stopped is null ? "" : $"{position} of ")}{job.Length} tokens to disk ({MiB(written)} in {files} {(files == 1 ? "file" : "files")}, " +
                 $"{elapsed:F2} s): {why}" + (stopped is null ? "" : $", stopped: {stopped}"));
        }
        return new DiskWriteResult(written, position, stopped) { Yielded = stopped is not null && limits is null && !_abort };
    }

    internal const string LogPrefix = "prefix-cache: ", SavingPrefix = LogPrefix + "saving ";

    /// <summary>What an unload says before it writes a conversation; hosts show it by <see cref="SavingPrefix"/>.</summary>
    internal static string SavingLine(int tokens, double seconds) =>
        $"{SavingPrefix}a conversation of {tokens} tokens to disk, " + (seconds < 1 ? "under 1 s" : $"about {Math.Ceiling(seconds):F0} s");

    /// <summary>The warning about a conversation that the next load does not find whole; <paramref name="restorable"/> is
    /// negative when that is not known.</summary>
    internal static string NotSavedLine(int tokens, int restorable, string why) =>
        $"prefix-cache: a conversation of {tokens} tokens was not saved whole ({why})" +
        (restorable < 0 ? "" : $": the next load can restore {restorable} tokens of it");

    private void WarnNotSaved(DiskWriteJob job, string why)
    {
        if (job.Trigger is DiskTriggers.Evicted or DiskTriggers.ReturnedTo && Restorable(job) is var kept && kept < job.Length)
        {
            _warn(NotSavedLine(job.Length, kept, why));
        }
    }

    /// <summary>The longest prefix of <paramref name="job"/>'s conversation that the folder can restore now.</summary>
    internal int Restorable(DiskWriteJob job)
    {
        int rows = job.Length % DiskFormat.BlockTokens != 0 && Has(DiskNodeKind.Extent, job.EndHash) ? job.Length : Covered(job).End;
        return !job.Layouts.Any(l => l.Kind == KvLayerKind.Recurrent) ? rows
            : rows >= job.Length && Has(DiskNodeKind.Anchor, job.EndHash) ? job.Length
            : job.Anchors.Where(a => a.Position <= rows && Has(DiskNodeKind.Anchor, a.Hash)).Select(a => a.Position).DefaultIfEmpty(0).Max();
    }

    /// <summary>Takes the conversations out of the queue (T3, T4) for an unload, which writes the most valuable first. Jobs that
    /// read entries of the RAM tier end and are not returned: the unload writes the entries themselves.</summary>
    internal List<DiskWriteJob> TakeConversations()
    {
        lock (_jobs)
        {
            DropBorrowed();
            List<DiskWriteJob> taken = _jobs.Where(j => j.Trigger is DiskTriggers.Evicted or DiskTriggers.ReturnedTo).ToList();
            foreach (DiskWriteJob j in taken)
            {
                _jobs.Remove(j);
                _queuedBytes -= j.HostBytes;
                _evictedBytes -= EvictedBytes(j);
            }
            return taken;
        }
    }

    /// <summary>The ends of the background jobs that the gain or the restore rule refused, by trigger.</summary>
    private readonly HashSet<(DiskTriggers, UInt128)> _refused = [];

    /// <summary>Whether no shorter state of the job's conversation was refused before: its turns repeat the log line
    /// otherwise.</summary>
    private bool FirstRefusal(DiskWriteJob job)
    {
        lock (_refused)
        {
            for (int p = DiskFormat.BlockTokens; p <= job.Length; p += DiskFormat.BlockTokens)
            {
                if (_refused.Contains((job.Trigger, job.HashAt(p))))
                {
                    return false;
                }
            }
            if (_refused.Count >= 1024)
            {
                _refused.Clear();
            }
            int end = job.Length / DiskFormat.BlockTokens * DiskFormat.BlockTokens;
            return _refused.Add((job.Trigger, job.HashAt(end > 0 ? end : job.Length)));
        }
    }

    /// <summary>How far the job's chain has whole blocks on disk from position 0, and the extents that hold them.</summary>
    private (int End, HashSet<DiskNode> Extents) Covered(DiskWriteJob job)
    {
        var extents = new HashSet<DiskNode>();
        lock (_sync)
        {
            int pos = 0;
            UInt128 h = job.Root;
            while (pos + DiskFormat.BlockTokens <= job.Length && _byParent.TryGetValue(h, out List<DiskNode>? list))
            {
                int best = 0;
                DiskNode? extent = null;
                foreach (DiskNode e in list.Where(e => e.First == pos))
                {
                    (int full, _) = Match(e, job.HashAt, job.Length);
                    if (full > best)
                    {
                        (best, extent) = (full, e);
                    }
                }
                if (extent is null)
                {
                    break;
                }
                extents.Add(extent);
                pos += best * DiskFormat.BlockTokens;
                h = job.HashAt(pos);
            }
            return (pos, extents);
        }
    }

    /// <summary>The tokens of <paramref name="job"/>'s prefix whose whole blocks are on disk.</summary>
    public int OnDisk(DiskWriteJob job) => Covered(job).End;

    private long WriteExtent(DiskWriteJob job, int first, int end, KvRowLayout[]? draftLayouts, Func<string?> stop,
        ref long spent)
    {
        int count = (end - first + DiskFormat.BlockTokens - 1) / DiskFormat.BlockTokens;
        int lastTokens = end - (first + (count - 1) * DiskFormat.BlockTokens);
        var hashes = new UInt128[count];
        for (int i = 0; i < count; i++)
        {
            hashes[i] = job.HashAt(Math.Min(end, first + (i + 1) * DiskFormat.BlockTokens));
        }
        var header = new ExtentHeader(IdentityBits, first, count, lastTokens, job.HashAt(first), draftLayouts is null ? 0 : job.Length,
            job.Layouts, draftLayouts, hashes, new ulong[count], job.HasMedia);
        string final = Path.Combine(Folder, DiskNode.PathOf(DiskNodeKind.Extent, header.EndHash));
        (KvLayerState[] main, KvLayerState[]? draft) = job.Rows(first, end);
        long mainBytes = DiskFormat.BlockBytes(job.Layouts, null);
        long fileBytes = WriteFile(final, header.FileBytes, (h, buffer) =>
        {
            for (int i = 0; i < count; i++)
            {
                if (stop() is { } reason)
                {
                    throw new StopException(reason);
                }
                Span<byte> block = buffer.Get(header.PaddedBlockBytes);
                block.Clear();
                int start = first + i * DiskFormat.BlockTokens;
                int rows = header.TokensOf(i);
                DiskFormat.PackBlock(main, job.Layouts, start, rows, block[..(int)mainBytes]);
                if (draftLayouts is not null)
                {
                    DiskFormat.PackBlock(draft!, draftLayouts, start, rows, block[(int)mainBytes..(int)header.BlockBytes]);
                }
                header.BlockChecksums[i] = DiskFormat.Checksum(block[..(int)header.BlockBytes]);
                RandomAccess.Write(h, block, header.OffsetOf(i));
            }
            byte[] encoded = header.Encode();
            Span<byte> hb = buffer.Get(encoded.Length);
            encoded.CopyTo(hb);
            RandomAccess.Write(h, hb, 0);
        }, ref spent);
        if (fileBytes < 0)
        {
            return 0;
        }
        DateTimeOffset now = Time.GetUtcNow();
        Added(new DiskNode
        {
            Kind = DiskNodeKind.Extent,
            Name = header.EndHash,
            Parent = header.Parent,
            First = first,
            End = end,
            Bytes = header.FileBytes,
            BlockBytes = header.PaddedBlockBytes,
            Saved = (end - first) / Math.Max(1, job.PrefillTokensPerSecond),
            Uses = UseCount.First(now),
            Created = now,
            Blocks = hashes,
        });
        return fileBytes;
    }

    private long WriteAnchor(DiskWriteJob job, int position, UInt128 hash, float[]?[] states, double saved,
        ref long spent)
    {
        int[] index = Enumerable.Range(0, states.Length).Where(i => states[i] is not null).ToArray();
        long[] floats = index.Select(i => (long)states[i]!.Length).ToArray();
        var probe = new AnchorHeader(IdentityBits, position, hash, index, floats, 0);
        long stateBytes = probe.StateBytes;
        string final = Path.Combine(Folder, DiskNode.PathOf(DiskNodeKind.Anchor, hash));
        long fileBytes = WriteFile(final, probe.FileBytes, (h, buffer) =>
        {
            Span<byte> data = buffer.Get(DiskFormat.Pad(stateBytes));
            data.Clear();
            int at = 0;
            foreach (int i in index)
            {
                ReadOnlySpan<byte> s = System.Runtime.InteropServices.MemoryMarshal.AsBytes(states[i].AsSpan());
                s.CopyTo(data[at..]);
                at += s.Length;
            }
            ulong sum = DiskFormat.Checksum(data[..(int)stateBytes]);
            RandomAccess.Write(h, data, probe.HeaderBytes);
            byte[] encoded = (probe with { StatesChecksum = sum }).Encode();
            Span<byte> hb = buffer.Get(encoded.Length);
            encoded.CopyTo(hb);
            RandomAccess.Write(h, hb, 0);
        }, ref spent);
        if (fileBytes < 0)
        {
            return 0;
        }
        DateTimeOffset now = Time.GetUtcNow();
        Added(new DiskNode
        {
            Kind = DiskNodeKind.Anchor,
            Name = hash,
            First = position,
            End = position,
            Bytes = probe.FileBytes,
            Saved = Math.Max(saved, 1e-3),
            Uses = UseCount.First(now),
            Created = now,
        });
        return fileBytes;
    }

    /// <summary>Writes a file through <c>name.tmp</c> (unbuffered), flushes it and renames it; returns its length, or -1
    /// when another process named it first (same name, same content: the temporary file is deleted). Adds to
    /// <paramref name="spent"/> what went to the drive, a file that was given up included.</summary>
    private long WriteFile(string final, long length, Action<SafeFileHandle, DiskFiles.Buffer> fill, ref long spent)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(final)!);
        if (File.Exists(final))
        {
            return -1;
        }
        string tmp = $"{final}.{Environment.ProcessId}-{RandomNumberGenerator.GetHexString(6, lowercase: true)}.tmp";
        try
        {
            using (var buffer = new DiskFiles.Buffer())
            using (SafeFileHandle h = DiskFiles.CreateWrite(tmp, length))
            {
                spent += length;
                CountWritten(length);
                fill(h, buffer);
                DiskFiles.Flush(h);
            }
            try
            {
                File.Move(tmp, final, overwrite: false);
            }
            catch (IOException) when (File.Exists(final))
            {
                TryDelete(tmp);
                return -1;
            }
            return length;
        }
        catch
        {
            TryDelete(tmp);
            throw;
        }
    }

    private void Added(DiskNode n)
    {
        lock (_sync)
        {
            if (_index.Nodes.ContainsKey(n.Key))
            {
                return;
            }
            _index.Nodes[n.Key] = n;
            AddToMaps(n);
        }
        FileWrittenForTest?.Invoke(n);
        AppendJournal(DiskIndex.EncodeAdd(n));
        if (_journal is { } j && j.Length > Options.CompactJournalBytes)
        {
            using GcLock? gc = GcLock.TryTake(Root);
            if (gc is not null)
            {
                Compact(Journals(Folder));
            }
        }
    }
}
