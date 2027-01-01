using System.Diagnostics;
using System.Globalization;
using DirectLLM.Gpu;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Runtime;

/// <summary>The hot-expert preload (<see cref="EngineOptions.PreloadHotExperts"/>): the VRAM expert cache's experts
/// are kept in a list per model under <see cref="EngineOptions.CacheDirectory"/> (<see cref="HotExpertFile"/>), and
/// after a load they are uploaded while the engine is idle. Both the preload and the list's periodic write are
/// background jobs (<see cref="EngineBackground"/>).</summary>
public sealed partial class Engine
{
    /// <summary>How long after the engine's last work (a foreground lease released) the preload and the list write
    /// may run: the gaps between the steps of a generation (sampling, the caller's handling of a token) are far
    /// shorter.</summary>
    internal static readonly TimeSpan PreloadIdle = TimeSpan.FromMilliseconds(500);

    /// <summary>How long the preload waits when a step started nothing (every staging buffer busy).</summary>
    private static readonly TimeSpan PreloadRetry = TimeSpan.FromMilliseconds(50);

    /// <summary>Experts whose pages are asked for ahead of their memcpy (about 3 MiB each on Qwen3-30B-A3B).</summary>
    private const int PreloadPrefetchWindow = 32;

    /// <summary>How long after the model was first used since the last write the list is written again (also at
    /// unload and before a rebuild).</summary>
    internal static readonly TimeSpan HotExpertSaveInterval = TimeSpan.FromMinutes(5);

    /// <summary>How often the list job looks whether the model was used, while it was not.</summary>
    internal static readonly TimeSpan HotExpertCheckInterval = TimeSpan.FromSeconds(10);

    private string? _hotPath, _hotIdentity;

    /// <summary>The list read at load or last written: what a later save appends after the cache's own experts.</summary>
    private List<HotExpert> _hotList = [];

    private bool _hotDirty;
    private long _hotDirtySince; // Stopwatch timestamp of the first forward pass since the last write
    private PreloadRun? _preload;
    private BackgroundJob? _preloadJob, _hotListJob;

    /// <summary>The preload of the current model: completes when it ends or is stopped (at once when none runs), for
    /// tests.</summary>
    internal Task HotExpertPreload => _preload?.Completion ?? Task.CompletedTask;

    /// <summary>Where the list of this model is kept; null when the preload is off.</summary>
    internal string? HotExpertPath => _hotPath;

    private GpuMoeShared? FindMoe() => _fault is null ? Model.Owned.OfType<GpuMoeShared>().FirstOrDefault() : null;

    /// <summary>After a load or a rebuild (under the gate, or before the scheduler starts): reads this model's list (at
    /// the first call) and adds the preload and the list's periodic write to the background work when the model
    /// caches experts on the GPU for decode.</summary>
    private void StartHotExperts()
    {
        try
        {
            StartHotExpertsCore();
        }
        catch (Exception e)
        {
            // An optional feature: a load never fails because of it.
            _log($"warning: experts: the hot-expert preload is off: {e.Message}");
        }
    }

    private void StartHotExpertsCore()
    {
        if (!Options.PreloadHotExperts || FindMoe() is not { KeepsHotExperts: true } moe)
        {
            return;
        }
        if (_hotPath is null)
        {
            _hotIdentity = SnapshotIdentity.Of(File, [], Config.Kv).ModelHash;
            _hotPath = HotExpertFile.PathFor(Options.Cache.HotExperts, _hotIdentity);
            _hotList = HotExpertFile.TryRead(_hotPath, _hotIdentity, Config.LayerCount, Config.ExpertCount,
                out string? problem) ?? [];
            if (problem is not null)
            {
                _log($"warning: experts: the hot-expert list {_hotPath} is not used: {problem}");
            }
        }
        // No idle threshold: a server that is never idle for long still writes, in a gap between two steps (the step is
        // one merge under a background lease, which never queues; the file is written outside the gate).
        _hotListJob = new BackgroundJob("hot-expert list", EngineBackground.Priorities.HotList, TimeSpan.Zero, SaveStep);
        Background.Add(_hotListJob, HotExpertCheckInterval);
        if (_hotList.Count == 0)
        {
            return;
        }
        PreloadRun run = _preload = new PreloadRun(this, moe, _hotList);
        _preloadJob = new BackgroundJob("hot-expert preload", EngineBackground.Priorities.Preload, PreloadIdle,
            run.Step, run.Ended);
        Background.Add(_preloadJob);
    }

    /// <summary>Under the gate, before every forward pass: the list has changed since it was written.</summary>
    private void OnForwardStarting()
    {
        if (_hotPath is not null && !_hotDirty)
        {
            _hotDirty = true;
            _hotDirtySince = Stopwatch.GetTimestamp();
        }
    }

    /// <summary>Under the gate, before the model goes (unload, rebuild, recovery): takes the preload and the list
    /// write out of the background work and waits for what they do outside the gate (prefetching the model's file,
    /// waiting for copies, writing the file: the model must outlive that), then, with <paramref name="save"/>, writes
    /// the list when the model was used since the last write.</summary>
    private void StopHotExperts(bool save)
    {
        if (!Background.Remove(_preloadJob, BackgroundStopTimeout) |
            !Background.Remove(_hotListJob, BackgroundStopTimeout))
        {
            _log("warning: experts: the hot-expert preload did not stop in time");
        }
        (_preload, _preloadJob, _hotListJob) = (null, null, null);
        if (save && _hotDirty)
        {
            try
            {
                SaveHotExperts()?.Invoke();
            }
            catch (Exception e)
            {
                // An optional feature: an unload or a rebuild never fails because of it.
                _log($"warning: experts: saving the hot-expert list failed: {e.Message}");
            }
        }
    }

    /// <summary>When the list job writes: null = now (the model was first used <paramref name="sinceUse"/> ago, at least
    /// <see cref="HotExpertSaveInterval"/>), else how long it waits: the rest of the interval, or
    /// <see cref="HotExpertCheckInterval"/> while the model is unused since the last write (<paramref name="sinceUse"/>
    /// null).</summary>
    internal static TimeSpan? HotListWait(TimeSpan? sinceUse) =>
        sinceUse is not { } t ? HotExpertCheckInterval
        : t >= HotExpertSaveInterval ? null
        : HotExpertSaveInterval - t;

    /// <summary>The list write's background step: <see cref="HotExpertSaveInterval"/> after the first forward pass
    /// since the last write, takes the list under the gate and writes it outside.</summary>
    private BackgroundStep SaveStep(CancellationToken ct)
    {
        if (_disposed)
        {
            return BackgroundStep.Done;
        }
        if (HotListWait(_hotDirty ? Stopwatch.GetElapsedTime(_hotDirtySince) : null) is { } wait)
        {
            return BackgroundStep.Again(wait);
        }
        Action? write;
        try
        {
            write = SaveHotExperts();
        }
        catch (Exception e)
        {
            _log($"warning: experts: saving the hot-expert list failed: {e.Message}");
            return BackgroundStep.Again(HotExpertSaveInterval);
        }
        return BackgroundStep.Again(HotExpertCheckInterval, write is null ? null : _ =>
        {
            write();
            return Task.CompletedTask;
        });
    }

    /// <summary>Under the gate: the cache's experts, most recent first, then the rest of the last list (up to the
    /// cache's slots). Returns the write of the file (a failure is a warning), or null when there is nothing to
    /// write.</summary>
    private Action? SaveHotExperts()
    {
        if (_hotPath is not { } path || _hotIdentity is not { } identity || FindMoe() is not { KeepsHotExperts: true } moe)
        {
            return null;
        }
        List<HotExpert> list = HotExpertFile.Merge(moe.Preload!.HotExperts(), _hotList, moe.Cache!.Slots);
        _hotDirty = false;
        if (list.Count == 0)
        {
            return null;
        }
        _hotList = list;
        int layers = Config.LayerCount, experts = Config.ExpertCount;
        return () =>
        {
            try
            {
                HotExpertFile.Write(path, identity, layers, experts, list);
            }
            catch (Exception e)
            {
                _log($"warning: experts: writing the hot-expert list {path} failed: {e.Message}");
            }
        };
    }

    /// <summary>The preload of one model: uploads its list into the free slots of the cache, most recent first, one
    /// short step under the gate per background turn; the memcpy of each expert runs outside the gate. Ends when the
    /// list is done, the cache is full, the model is replaced or the engine is disposed.</summary>
    private sealed class PreloadRun(Engine engine, GpuMoeShared moe, List<HotExpert> list)
    {
        private readonly TaskCompletionSource _done = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly long _start = Stopwatch.GetTimestamp();
        private readonly HotExpertPreload _preload = moe.Preload!;
        private readonly int _before = moe.Preload!.Experts;
        private readonly long _bytesBefore = moe.Preload!.Bytes;
        private int _next, _prefetched;

        private readonly PreloadPauses _pauses = new();

        public Task Completion => _done.Task;

        /// <summary>The job left the background work: it ended, failed, was taken out (<see cref="StopHotExperts"/>) or
        /// the scheduler stopped.</summary>
        public void Ended() => _done.TrySetResult();

        public BackgroundStep Step(CancellationToken ct)
        {
            if (ct.IsCancellationRequested || engine._disposed || engine._fault is not null || engine._deviceLost ||
                !ReferenceEquals(engine.FindMoe(), moe))
            {
                return End(log: false);
            }
            _pauses.StepStarting(engine.Gate.LastRelease, Stopwatch.GetTimestamp());
            int stepStart = _next;
            bool more;
            try
            {
                more = _preload.Step(list, ref _next);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                if (!engine.OnForwardFailed(e))
                {
                    moe.Gpu.AbortForward(); // as a failed forward pass: nothing recorded is left behind
                    engine._log($"warning: experts: the hot-expert preload stopped: {e.Message}");
                }
                return End(log: false);
            }
            if (!more)
            {
                return End(log: true);
            }
            Task copies = moe.Uploader!.WhenCopied();
            int from = 0, count = 0;
            if (_prefetched < _next + PreloadPrefetchWindow / 2)
            {
                from = Math.Max(_prefetched, _next);
                count = _next + PreloadPrefetchWindow - from;
                _prefetched = _next + PreloadPrefetchWindow;
            }
            // Nothing started (every staging buffer busy with the decode's own uploads): look again later.
            TimeSpan again = copies.IsCompleted && _next == stepStart ? PreloadRetry : TimeSpan.Zero;
            return BackgroundStep.Again(again, async _ =>
            {
                if (count > 0)
                {
                    _preload.Prefetch(list, from, count);
                }
                await copies.ConfigureAwait(false);
                _pauses.StepDone(Stopwatch.GetTimestamp());
            });
        }

        private BackgroundStep End(bool log)
        {
            int count = _preload.Experts - _before;
            if (log && count > 0)
            {
                engine._log($"experts: preloaded {count} hot experts ({(_preload.Bytes - _bytesBefore) >> 20} MiB) " +
                            $"in {Stopwatch.GetElapsedTime(_start).TotalSeconds:F1} s{_pauses.Describe()}");
            }
            _done.TrySetResult();
            return BackgroundStep.Done;
        }
    }
}

/// <summary>How long the hot-expert preload waited for the engine's own work: a step that finds a foreground lease
/// released since the previous one (<see cref="EngineGate.LastRelease"/>) was held off, so the gap since the previous
/// step's outside work ended counts. Times are <see cref="Stopwatch"/> timestamps.</summary>
internal sealed class PreloadPauses
{
    private long? _release;
    private long _stepEnd;

    /// <summary>The time the preload waited for foreground work in all.</summary>
    public TimeSpan Paused { get; private set; }

    /// <summary>A step starts at <paramref name="now"/>; the gate's last foreground release is
    /// <paramref name="release"/>.</summary>
    public void StepStarting(long release, long now)
    {
        if (_release is { } previous && release != previous)
        {
            Paused += Stopwatch.GetElapsedTime(_stepEnd, now);
        }
        _release = release;
        _stepEnd = now;
    }

    /// <summary>The step's work outside the gate (its copies) ended at <paramref name="now"/>.</summary>
    public void StepDone(long now) => _stepEnd = now;

    /// <summary>The log's suffix: empty unless the preload waited longer than twice the idle threshold. A host's calls
    /// right after the load (creating its session) hold one step off for the threshold; only a longer wait is a
    /// request the preload paused for.</summary>
    public string Describe() => Paused > 2 * Engine.PreloadIdle
        ? string.Create(CultureInfo.InvariantCulture, $", {Paused.TotalSeconds:F1} s of it paused while the engine was busy")
        : "";
}
