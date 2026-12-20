namespace DirectLLM.Runtime.Memory;

/// <summary>Where an elastic item lives: VRAM (the expert cache's pages) or RAM (the host expert arena).</summary>
internal enum MemoryTier
{
    Vram,
    Ram,
}

/// <summary>Memory the governor may shrink and grow back: a cache of file data whose loss costs speed, never state
/// (the VRAM expert cache, the RAM expert arena). Every member is called on the forward thread under the engine gate,
/// between steps.</summary>
internal interface IElasticMemory
{
    string Name { get; }

    MemoryTier Tier { get; }

    /// <summary>Live bytes, and the bytes it was built with (the plan's size, which growing never exceeds).</summary>
    ulong Bytes { get; }
    ulong MaxBytes { get; }

    /// <summary>Units it is released and added in (expert-cache pages, arena slots): live and built.</summary>
    int LiveUnits { get; }
    int Units { get; }

    /// <summary>Bytes the next <see cref="Grow"/> adds (0 when it is at its maximum).</summary>
    ulong GrowBytes { get; }

    /// <summary>Whether shrink level 3 (docs/design-memory.md 4.3) releases it whole when buffers the expert cache
    /// cannot cover stay demoted, before the model loses GPU layers: the optional reservations
    /// (<see cref="ReservationMemory"/>) and a prefill-only expert cache.</summary>
    bool Optional => false;

    /// <summary>Whether it missed since the last <see cref="Grow"/> (a cache that holds everything it is asked for
    /// gains nothing from growing).</summary>
    bool WantsMore { get; }

    /// <summary>Finds the units Windows placed in system memory (a GPU read probe) and releases them. With
    /// <paramref name="trustProbe"/> false (D3DKMT says nothing of ours is demoted), slow units are only reported:
    /// the probe was disturbed. Returns what it found and did. RAM items return <see cref="ElasticCheck.None"/>.</summary>
    ElasticCheck DropDemoted(bool trustProbe);

    /// <summary>Releases units from the end until at least <paramref name="bytes"/> are freed (or none are left);
    /// returns the bytes released. Used when an allocation failed for lack of VRAM, and under RAM pressure.</summary>
    ulong Shrink(ulong bytes, string reason);

    /// <summary>Adds <see cref="GrowBytes"/> back (one unit, or for the arena one step of units). A VRAM unit is probed
    /// after it is allocated and released at once when Windows placed it in system memory. Returns what happened.</summary>
    ElasticGrow Grow();
}

/// <summary>The result of <see cref="IElasticMemory.DropDemoted"/>: the read bandwidth of each probed unit
/// (bytes/s, by unit index; NaN = not probed), the units released and their bytes.</summary>
internal sealed record ElasticCheck(IReadOnlyList<double> Bandwidth, IReadOnlyList<int> Released, ulong ReleasedBytes,
    double Milliseconds)
{
    public static readonly ElasticCheck None = new([], [], 0, 0);
}

/// <summary>The result of <see cref="IElasticMemory.Grow"/>: the units added (first index and count; Count 0 = none),
/// their bytes (0 = the grow failed: no memory, or it did not stay in VRAM), and why it failed.</summary>
internal sealed record ElasticGrow(int First, int Count, ulong Bytes, string? Failure = null)
{
    public static ElasticGrow Failed(string why) => new(-1, 0, 0, why);
}
