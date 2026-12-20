using System.Diagnostics;

namespace DirectLLM.Runtime.Memory;

/// <summary>A rebuild the engine should consider at its next turn boundary: to fewer GPU layers (pressure the expert
/// cache could not absorb) or to more (memory came back).</summary>
internal sealed record RebuildRequest(bool More, string Reason);

/// <summary>Decides when the engine rebuilds its model with another number of GPU layers (docs/design-memory.md
/// 5). Owned by the engine, so its state outlives the models it rebuilds; fed by the governor's
/// samples on the forward thread (<see cref="OnSample"/>), it only raises a request (<see cref="Pending"/>). The
/// engine acts on it where a session starts a turn, after planning against the memory free then and checking
/// <see cref="MemoryPolicy.RebuildRefusal"/>.
///
/// Fewer layers: <see cref="MemoryPolicy.RebuildSamples"/> samples in a row with
/// <see cref="MemoryPolicy.RebuildSignal"/>. More layers: after the quiet period since the last rebuild
/// (<see cref="MemoryPolicy.RebuildQuiet"/>, doubled when fewer layers followed more within
/// <see cref="MemoryPolicy.GrowSurvival"/>), at most every <see cref="MemoryPolicy.RebuildRetry"/>, while the model
/// has CPU layers, nothing of ours is demoted and physically free VRAM is at least the dead band
/// (<see cref="MemoryPolicy.RebuildMargin"/>).</summary>
internal sealed class LayerRebuildMonitor
{
    private readonly Func<long> _clock;
    private int _streak;
    private int _optionalReleases;
    private long _lastRebuild;
    private long _lastMore = long.MinValue;
    private long _nextMore;
    private long _nextFewer;
    private TimeSpan _quiet;

    /// <param name="clock">Stopwatch ticks (tests pass a fake clock).</param>
    public LayerRebuildMonitor(MemoryPolicy policy, Func<long>? clock = null)
    {
        _policy = policy;
        _clock = clock ?? Stopwatch.GetTimestamp;
        _quiet = policy.RebuildQuiet;
        _lastRebuild = _clock();
    }

    /// <summary>The thresholds; setting it restarts the quiet period at its <see cref="MemoryPolicy.RebuildQuiet"/>.</summary>
    public MemoryPolicy Policy
    {
        get => _policy;
        set
        {
            _policy = value;
            _quiet = value.RebuildQuiet;
        }
    }

    private MemoryPolicy _policy;

    /// <summary>The request the engine has not acted on yet (null = none).</summary>
    public RebuildRequest? Pending { get; private set; }

    /// <summary>The quiet period before a rebuild to more layers.</summary>
    public TimeSpan Quiet => _quiet;

    /// <summary>Rebuilds done, by direction.</summary>
    public int Fewer { get; private set; }
    public int More { get; private set; }

    /// <summary>The decode speed of the last reply long enough to measure (tok/s; null = none since the last
    /// rebuild): the guard of <see cref="MemoryPolicy.RebuildRefusal"/>.</summary>
    public double? Measured { get; set; }

    /// <summary>One governor sample of a model with <paramref name="gpuLayers"/> of <paramref name="layerCount"/>
    /// layers on the GPU and <paramref name="liveVramUnits"/> expert-cache pages live. <paramref name="optionalReleases"/>
    /// is the governor's count of shrink level 3 releases (<see cref="MemoryGovernor.OptionalReleases"/>): when it moved,
    /// the optional items just went before any layer, and the count of demoted samples starts again.</summary>
    public void OnSample(MemorySnapshot s, int liveVramUnits, int gpuLayers, int layerCount, int optionalReleases = 0)
    {
        if (optionalReleases != _optionalReleases)
        {
            _optionalReleases = optionalReleases;
            _streak = 0;
            return;
        }
        if (!Policy.Rebuild || Pending is not null || gpuLayers == 0)
        {
            return;
        }
        long now = _clock();
        if (Policy.RebuildSignal(s, liveVramUnits) is { } why)
        {
            if (++_streak >= Policy.RebuildSamples && now >= _nextFewer && gpuLayers > 1)
            {
                Pending = new RebuildRequest(false, $"{why} for {_streak} samples");
            }
            return;
        }
        _streak = 0;
        if (gpuLayers < layerCount && now >= _nextMore && now - _lastRebuild >= Ticks(_quiet) &&
            s.KmtDemoted is not > 0 && s.PhysicalFree is { } free && free >= Policy.RebuildMargin)
        {
            _nextMore = now + Ticks(Policy.RebuildRetry);
            Pending = new RebuildRequest(true, $"{free / (double)(1UL << 30):F1} GiB of VRAM physically free");
        }
    }

    /// <summary>The engine took <see cref="Pending"/> and did not rebuild: the same direction is not asked again for
    /// <see cref="MemoryPolicy.RebuildRetry"/>.</summary>
    public void Refused(RebuildRequest request)
    {
        Pending = null;
        long next = _clock() + Ticks(Policy.RebuildRetry);
        if (request.More)
        {
            _nextMore = next;
        }
        else
        {
            _nextFewer = next;
            _streak = 0;
        }
    }

    /// <summary>The engine rebuilt the model (<paramref name="more"/>: with more GPU layers). Fewer layers soon after
    /// more doubles the quiet period; more layers that lasted <see cref="MemoryPolicy.GrowSurvival"/> reset it.</summary>
    public void Rebuilt(bool more)
    {
        long now = _clock();
        Pending = null;
        _streak = 0;
        Measured = null;
        if (more)
        {
            More++;
            _lastMore = now;
        }
        else
        {
            Fewer++;
            if (_lastMore != long.MinValue)
            {
                _quiet = now - _lastMore < Ticks(Policy.GrowSurvival) ? Policy.Longer(_quiet) : Policy.RebuildQuiet;
            }
        }
        _lastRebuild = now;
    }

    private static long Ticks(TimeSpan t) => (long)(t.TotalSeconds * Stopwatch.Frequency);
}
