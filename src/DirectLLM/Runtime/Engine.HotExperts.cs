using System.Diagnostics;
using DirectLLM.Gpu;
using DirectLLM.Runtime.PrefixCache;

namespace DirectLLM.Runtime;

/// <summary>The hot-expert preload (<see cref="EngineOptions.PreloadHotExperts"/>): the VRAM expert cache's experts
/// are kept in a list per model under <see cref="EngineOptions.CacheDirectory"/> (<see cref="HotExpertFile"/>), and
/// after a load they are uploaded while the engine is idle.</summary>
public sealed partial class Engine
{
    /// <summary>How long after the last forward pass the engine counts as idle for the preload: the gaps between the
    /// steps of a generation (sampling, the caller's handling of a token) are far shorter.</summary>
    internal const int PreloadIdleMilliseconds = 500;

    /// <summary>How often the preload looks whether the engine is idle again.</summary>
    private const int PreloadPollMilliseconds = 50;

    /// <summary>Experts whose pages are asked for ahead of their memcpy (about 3 MiB each on Qwen3-30B-A3B).</summary>
    private const int PreloadPrefetchWindow = 32;

    /// <summary>How long stopping the preload waits for it: one step's copies, far shorter than this.</summary>
    private static readonly TimeSpan PreloadStopTimeout = TimeSpan.FromSeconds(10);

    /// <summary>How often the list is written while the model is used (also at unload and before a rebuild).</summary>
    private static readonly TimeSpan HotExpertSaveInterval = TimeSpan.FromMinutes(5);

    private string? _hotPath, _hotIdentity;

    /// <summary>The list read at load or last written: what a later save appends after the cache's own experts.</summary>
    private List<HotExpert> _hotList = [];

    private long _lastForward = long.MinValue / 2;
    private long _hotSavedAt;
    private bool _hotDirty;
    private CancellationTokenSource? _preloadCts;
    private Task _preload = Task.CompletedTask;
    private Task _hotWrite = Task.CompletedTask;

    /// <summary>The preload of the current model (completed when none runs), for tests.</summary>
    internal Task HotExpertPreload => _preload;

    /// <summary>Where the list of this model is kept; null when the preload is off.</summary>
    internal string? HotExpertPath => _hotPath;

    /// <summary>Where the lists of every engine of this process go instead of <see cref="EngineOptions.CacheDirectory"/>
    /// (null: there), as <see cref="HardwareCalibration.Directory"/> for the calibration: the hosts' tests point it at
    /// a temporary folder.</summary>
    internal static string? HotExpertDirectory { get; set; }

    private GpuMoeShared? FindMoe() => _fault is null ? Model.Owned.OfType<GpuMoeShared>().FirstOrDefault() : null;

    /// <summary>After a load or a rebuild: reads this model's list (at the first call) and starts the preload when the
    /// model caches experts on the GPU for decode.</summary>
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
        if (!Options.PreloadHotExperts || Options.CacheDirectory is not { } dir || FindMoe() is not { KeepsHotExperts: true } moe)
        {
            return;
        }
        if (_hotPath is null)
        {
            _hotIdentity = SnapshotIdentity.Of(File, []).ModelHash;
            _hotPath = HotExpertDirectory is { } folder
                ? Path.Combine(folder, _hotIdentity + ".bin")
                : HotExpertFile.PathFor(dir, _hotIdentity);
            _hotList = HotExpertFile.TryRead(_hotPath, _hotIdentity, Config.LayerCount, Config.ExpertCount,
                out string? problem) ?? [];
            if (problem is not null)
            {
                _log($"warning: experts: the hot-expert list {_hotPath} is not used: {problem}");
            }
            _hotSavedAt = Stopwatch.GetTimestamp();
        }
        if (_hotList.Count == 0)
        {
            return;
        }
        var cts = CancellationTokenSource.CreateLinkedTokenSource(DisposeToken);
        _preloadCts = cts;
        List<HotExpert> list = _hotList;
        _preload = Task.Run(async () =>
        {
            try
            {
                await PreloadAsync(moe, list, cts.Token).ConfigureAwait(false);
            }
            finally
            {
                cts.Dispose(); // the preload owns its token source; StopHotExperts only cancels it
            }
        }, CancellationToken.None);
    }

    /// <summary>Under the gate, before every forward pass: marks the engine busy (the preload waits until it has been
    /// idle for <see cref="PreloadIdleMilliseconds"/>) and writes the list every
    /// <see cref="HotExpertSaveInterval"/> of use.</summary>
    private void OnForwardStarting()
    {
        Volatile.Write(ref _lastForward, Environment.TickCount64);
        if (_hotPath is null)
        {
            return;
        }
        _hotDirty = true;
        if (Stopwatch.GetElapsedTime(_hotSavedAt) >= HotExpertSaveInterval)
        {
            SaveHotExperts(wait: false);
        }
    }

    /// <summary>Under the gate, before the model goes (unload, rebuild, recovery): stops the preload and waits for it
    /// (it may be outside the gate, prefetching the model's file or waiting for its copies: the model must outlive
    /// that), then, with <paramref name="save"/>, writes the list when the model was used since the last write.</summary>
    private void StopHotExperts(bool save)
    {
        try
        {
            _preloadCts?.Cancel();
        }
        catch (ObjectDisposedException)
        {
            // The preload ended and released it.
        }
        _preloadCts = null;
        if (!_preload.Wait(PreloadStopTimeout))
        {
            _log("warning: experts: the hot-expert preload did not stop in time");
        }
        if (save && _hotDirty)
        {
            SaveHotExperts(wait: true);
        }
    }

    /// <summary>Under the gate: the cache's experts, most recent first, then the rest of the last list (up to the
    /// cache's slots), written on a worker thread (<paramref name="wait"/>: and waited for, at unload).</summary>
    private void SaveHotExperts(bool wait)
    {
        try
        {
            SaveHotExpertsCore(wait);
        }
        catch (Exception e)
        {
            // An optional feature: an unload, a rebuild or a forward pass never fails because of it.
            _log($"warning: experts: saving the hot-expert list failed: {e.Message}");
        }
    }

    private void SaveHotExpertsCore(bool wait)
    {
        if (_hotPath is not { } path || _hotIdentity is not { } identity || FindMoe() is not { KeepsHotExperts: true } moe)
        {
            return;
        }
        List<HotExpert> list = HotExpertFile.Merge(moe.HotExperts(), _hotList, moe.Cache!.Slots);
        _hotSavedAt = Stopwatch.GetTimestamp();
        _hotDirty = false;
        if (list.Count == 0)
        {
            return;
        }
        _hotList = list;
        int layers = Config.LayerCount, experts = Config.ExpertCount;
        _hotWrite = _hotWrite.ContinueWith(_ =>
        {
            try
            {
                HotExpertFile.Write(path, identity, layers, experts, list);
            }
            catch (Exception e)
            {
                _log($"warning: experts: writing the hot-expert list {path} failed: {e.Message}");
            }
        }, CancellationToken.None, TaskContinuationOptions.None, TaskScheduler.Default);
        if (wait)
        {
            _hotWrite.Wait();
        }
    }

    /// <summary>Whether nobody waits for the gate and the engine's last work (a forward pass started, or any lease
    /// but the preload's released) is <see cref="PreloadIdleMilliseconds"/> old.</summary>
    private bool IdleForPreload() => Gate.Waiting == 0 &&
        Environment.TickCount64 - Math.Max(Volatile.Read(ref _lastForward), Gate.LastRelease) >= PreloadIdleMilliseconds;

    /// <summary>Uploads <paramref name="list"/> into the free slots of <paramref name="moe"/>'s cache, most recent
    /// first, in short steps under the gate whenever the engine is idle; the memcpy of each expert runs outside the
    /// gate. Ends when the list is done, the cache is full, the model is replaced or the engine is disposed.</summary>
    private async Task PreloadAsync(GpuMoeShared moe, List<HotExpert> list, CancellationToken ct)
    {
        long start = Stopwatch.GetTimestamp();
        int next = 0, prefetched = 0, before = moe.PreloadedExperts;
        long bytesBefore = moe.PreloadedBytes;
        bool waited = false;
        int stepStart;
        try
        {
            while (true)
            {
                while (Gate.IsHeld || !IdleForPreload())
                {
                    waited |= next > 0; // the wait before the first step is the idle delay, not a pause
                    await Task.Delay(PreloadPollMilliseconds, ct).ConfigureAwait(false);
                }
                Task copies;
                using (EngineGate.Lease lease = await Gate.EnterAsync(ct).ConfigureAwait(false))
                {
                    lease.Background = true;
                    if (!IdleForPreload())
                    {
                        continue; // a forward pass came first, or is queued: give the gate back at once
                    }
                    if (ct.IsCancellationRequested || _disposed || _fault is not null || _deviceLost ||
                        !ReferenceEquals(FindMoe(), moe))
                    {
                        return;
                    }
                    bool more;
                    stepStart = next;
                    try
                    {
                        more = lease.Run(() => moe.PreloadStep(list, ref next));
                    }
                    catch (Exception e) when (e is not OperationCanceledException)
                    {
                        if (!OnForwardFailed(e))
                        {
                            moe.Gpu.AbortForward(); // as a failed forward pass: nothing recorded is left behind
                            _log($"warning: experts: the hot-expert preload stopped: {e.Message}");
                        }
                        return;
                    }
                    if (!more)
                    {
                        break;
                    }
                    copies = moe.Uploader!.WhenCopied();
                }
                if (prefetched < next + PreloadPrefetchWindow / 2)
                {
                    int from = Math.Max(prefetched, next);
                    moe.PrefetchPreload(list, from, next + PreloadPrefetchWindow - from);
                    prefetched = next + PreloadPrefetchWindow;
                }
                if (copies.IsCompleted && next == stepStart)
                {
                    // Nothing started (every staging buffer busy with the decode's own uploads): look again later.
                    await Task.Delay(PreloadPollMilliseconds, ct).ConfigureAwait(false);
                }
                await copies.ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException)
        {
            return;
        }
        catch (Exception e)
        {
            _log($"warning: experts: the hot-expert preload stopped: {e.Message}");
            return;
        }
        int count = moe.PreloadedExperts - before;
        if (count > 0)
        {
            _log($"experts: preloaded {count} hot experts ({(moe.PreloadedBytes - bytesBefore) >> 20} MiB) in " +
                 $"{Stopwatch.GetElapsedTime(start).TotalSeconds:F1} s{(waited ? ", paused while the engine was busy" : "")}");
        }
    }
}
