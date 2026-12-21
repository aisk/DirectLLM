namespace DirectLLM.Storage;

internal sealed record ExpertStoreOptions
{
    /// <summary>Arena slots (one expert each).</summary>
    public required int Slots { get; init; }

    /// <summary>Reads in flight (reader threads).</summary>
    public int QueueDepth { get; init; } = 4;

    /// <summary>Largest single read after merging adjacent extents.</summary>
    public int MaxReadBytes { get; init; } = 8 << 20;

    /// <summary>Bypass the OS page cache (falls back to buffered reads with a warning if refused).</summary>
    public bool Unbuffered { get; init; } = true;

    public PrefetchMode Prefetch { get; init; } = PrefetchMode.Auto;

    /// <summary>Auto prefetch turns on when the demand reads average at least this many bytes per decoded token.</summary>
    public long PrefetchMinBytesPerToken { get; init; } = 16L << 20;

    /// <summary>Random read rate of the SSD (bytes/s, from the calibration; 0 = unknown: auto prefetch stays off).</summary>
    public double SsdBandwidth { get; init; }

    /// <summary>Auto prefetch needs at least this SSD random read rate: below it the SSD is saturated by the demand
    /// reads alone, and a prefetch's wrong guesses and evictions only add traffic.</summary>
    public double PrefetchMinSsdBandwidth { get; init; } = 2e9;

    /// <summary>Experts predicted per layer by the lookahead router (top-k of the next layer's router).</summary>
    public int PrefetchPerLayer { get; init; }

    /// <summary>Prefetch reads in flight at most (loading slots cannot be evicted).</summary>
    public int MaxPrefetchInFlight { get; init; } = ExpertStore.DefaultMaxPrefetchInFlight;

    /// <summary>How long a demand reservation waits for prefetches in flight and background-upload holds to release
    /// a slot before it gives up (the arena is too small for the step).</summary>
    public TimeSpan SlotWaitTimeout { get; init; } = TimeSpan.FromSeconds(30);

    /// <summary>How long <see cref="ExpertStore.Dispose"/> waits for background-upload holds before it gives up and
    /// leaks the arena memory instead of freeing memory a copy may still read.</summary>
    public TimeSpan HoldDisposeTimeout { get; init; } = TimeSpan.FromSeconds(10);

    /// <summary>Demote experts of large (prefill) batches to the eviction end. Off by default: the experts of the
    /// last prefill batch are the ones the following decode is most likely to need, and the arena (unlike the VRAM
    /// cache) only sees each prefill expert once per batch anyway.</summary>
    public bool ScanDemotion { get; init; }

    public Action<string>? Log { get; init; }
}
