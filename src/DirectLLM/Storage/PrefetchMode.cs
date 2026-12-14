namespace DirectLLM.Storage;

/// <summary>Advisory read-ahead of the next layer's experts.</summary>
internal enum PrefetchMode
{
    /// <summary>On in decode when the SSD is fast (<see cref="ExpertStoreOptions.PrefetchMinSsdBandwidth"/>) and the
    /// measured demand volume is high enough to be worth hiding. On a bandwidth-bound SSD prefetch only adds reads
    /// (measured on a SATA SSD: 6% slower), so auto leaves it off there. An SSD that was never calibrated
    /// (<see cref="ExpertStoreOptions.SsdBandwidth"/> 0) counts as unknown and auto leaves prefetch off too, with a
    /// note at load: guessing "fast" would cost the measured 6% on the SATA SSDs where that guess is wrong.</summary>
    Auto,
    On,
    Off,
}
