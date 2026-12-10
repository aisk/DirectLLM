using System.Diagnostics;

namespace DirectLLM.Runtime.Memory;

/// <summary>Watches the memory signals at step boundaries and shrinks elastic memory that Windows demoted
/// (docs/research/adaptive-memory.md 4.2, 4.3 level 1). Runs on the forward thread under the engine gate, so it never
/// races the device: <see cref="OnStepBoundary"/> is a timestamp compare except about once a second, when it samples
/// the probe and asks <see cref="MemoryPolicy.Decide"/> whether a read probe is due; a probe releases the
/// expert-cache pages found in system memory at once (a demoted page is worse than none: its hits read over PCIe at
/// about 10 GB/s, a miss runs on the CPU at 25). It never touches KV or recurrent state, and it does not grow back
/// (a later phase). Every action is logged and counted in <see cref="Status"/>.
///
/// Limits the user sets (a VRAM limit or reserve, docs/reviews/options-review.md 5.1) enter through the policy's
/// <see cref="MemoryPolicy.PhysicalFreeFloor"/> and the planner's <see cref="HardwareInfo"/>; the governor itself
/// only reacts to what the machine reports.</summary>
public sealed class MemoryGovernor : IDisposable
{
    private readonly IMemoryProbe _probe;
    private readonly Action<string> _log;
    private readonly Func<long> _clock;
    private readonly List<IElasticMemory> _items = new();
    private volatile object _last; // the last MemorySnapshot, boxed: Status reads it from any thread
    private MemorySnapshot _best;
    private long _nextSample;
    private long _lastVerify;
    private bool _failed;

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
        _nextSample = _lastVerify + Ticks(policy.SampleInterval);
    }

    public MemoryPolicy Policy { get; }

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

    public void Register(IElasticMemory item) => _items.Add(item);

    /// <summary>Called before every forward step (<c>Session.BeginForward</c>).</summary>
    public void OnStepBoundary()
    {
        if (!Policy.Enabled || _failed)
        {
            return;
        }
        long now = _clock();
        if (now < _nextSample)
        {
            return;
        }
        _nextSample = now + Ticks(Policy.SampleInterval);
        try
        {
            MemorySnapshot s = _probe.Sample();
            _last = s;
            string? reason = _items.Count == 0 ? null
                : Policy.Decide(s, _best, TimeSpan.FromSeconds((now - _lastVerify) / (double)Stopwatch.Frequency));
            if (reason is null)
            {
                _best = MemoryPolicy.Best(_best, s);
                return;
            }
            Verify(reason, s);
        }
        catch (Exception e)
        {
            // A failing probe must not fail generation: stop governing this model. Device loss surfaces in the
            // forward pass that follows.
            _failed = true;
            _log($"warning: memory governor stopped ({e.GetType().Name}: {e.Message})");
        }
    }

    /// <summary>Probes every item now and releases what is demoted (after load, and when the policy asks).
    /// Returns the bytes released.</summary>
    public ulong Verify(string reason) => Verify(reason, _probe.Sample());

    private ulong Verify(string reason, MemorySnapshot s)
    {
        _last = s;
        Checks++;
        ulong released = 0;
        // D3DKMT reads exactly 0 when nothing of ours is demoted: then a slow probe is noise, not placement.
        bool trust = s.KmtDemoted is not 0UL;
        foreach (IElasticMemory item in _items)
        {
            if (item.LiveUnits == 0)
            {
                continue;
            }
            ElasticCheck c = item.DropDemoted(trust);
            _lastBandwidth = new Dictionary<string, IReadOnlyList<double>>(_lastBandwidth) { [item.Name] = c.Bandwidth };
            if (c.Released.Count > 0)
            {
                released += c.ReleasedBytes;
                UnitsReleased += c.Released.Count;
                BytesReleased += c.ReleasedBytes;
                Act($"dropped {item.Name} pages {string.Join(",", c.Released)} ({Gib(c.ReleasedBytes)} in system " +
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

    /// <summary>The high-priority bytes D3DKMT reported demoted at the last warning (0 = none).</summary>
    private ulong _criticalWarned;

    /// <summary>Warns once per rise when buffers of the high priority classes (dense weights, KV, scratch) sit in
    /// system memory: the expert cache, below normal priority, should have gone first, and dropping its pages cannot
    /// bring them back. A layer rebuild is the remedy (docs/research/adaptive-memory.md 4.3 level 4).</summary>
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
            Act($"{Gib(c)} of high-priority buffers (dense weights, KV) are in system memory{Others(s)}; " +
                "the expert cache cannot absorb it");
        }
    }

    /// <summary>Releases elastic VRAM for an allocation that failed (a new session's KV): up to
    /// <paramref name="bytes"/> from the items' ends. Returns the bytes released (0 = nothing left).</summary>
    public ulong Release(ulong bytes, string reason)
    {
        ulong released = 0;
        foreach (IElasticMemory item in _items)
        {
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
                Act($"released {Gib(r)} of {item.Name} ({reason}); {item.LiveUnits}/{item.Units} pages left");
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
            Items = _items.Select(i => new ElasticStatus(i.Name, i.Bytes, i.MaxBytes, i.LiveUnits, i.Units,
                _lastBandwidth.GetValueOrDefault(i.Name))).ToArray(),
            Checks = Checks,
            UnitsReleased = UnitsReleased,
            BytesReleased = BytesReleased,
            LastAction = LastAction,
            LastActionTime = LastActionTime,
        };
    }

    private void Act(string message)
    {
        LastAction = message;
        LastActionTime = DateTime.Now;
        _log("memory: " + message);
    }

    private static string Others(MemorySnapshot s) =>
        s.OthersDedicated is { } o ? $"; {Gib(o)} of VRAM held by other processes" : "";

    private static string Gib(ulong b) => $"{b / (double)(1UL << 30):F1} GiB";

    private static long Ticks(TimeSpan t) => (long)(t.TotalSeconds * Stopwatch.Frequency);

    public void Dispose() => _probe.Dispose();
}

/// <summary>One elastic item in <see cref="MemoryStatus"/>: live and built bytes and units, the last probe's
/// bandwidth per unit (bytes/s; null = never probed).</summary>
public sealed record ElasticStatus(string Name, ulong Bytes, ulong MaxBytes, int LiveUnits, int Units,
    IReadOnlyList<double>? LastBandwidth);

/// <summary>What the memory governor knows: the last snapshot, the elastic items and what it did.</summary>
public sealed record MemoryStatus
{
    public required MemorySnapshot Snapshot { get; init; }
    public required string Sources { get; init; }
    public bool Enabled { get; init; }
    public IReadOnlyList<ElasticStatus> Items { get; init; } = [];
    public int Checks { get; init; }
    public int UnitsReleased { get; init; }
    public ulong BytesReleased { get; init; }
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
            lines.Add($"memory: {i.Name} {i.LiveUnits}/{i.Units} pages ({i.Bytes >> 20}/{i.MaxBytes >> 20} MiB){probe}");
        }
        lines.Add($"memory: governor {(Enabled ? "on" : "off")} ({Sources}), {Checks} checks, " +
                  $"{UnitsReleased} pages released ({BytesReleased >> 20} MiB)" +
                  (LastAction is { } a ? $"; last: {a} at {LastActionTime:HH:mm:ss}" : ""));
        return string.Join(Environment.NewLine, lines);
    }
}
