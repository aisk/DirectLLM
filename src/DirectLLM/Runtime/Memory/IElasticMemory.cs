namespace DirectLLM.Runtime.Memory;

/// <summary>Memory the governor may shrink: a cache of file data whose loss costs speed, never state (the VRAM
/// expert cache today). Every member is called on the forward thread under the engine gate, between steps.
/// Growing back is a later phase (docs/research/adaptive-memory.md 4.4).</summary>
public interface IElasticMemory
{
    string Name { get; }

    /// <summary>Live bytes, and the bytes it was built with.</summary>
    ulong Bytes { get; }
    ulong MaxBytes { get; }

    /// <summary>Units it is released in (expert-cache pages): live and built.</summary>
    int LiveUnits { get; }
    int Units { get; }

    /// <summary>Finds the units Windows placed in system memory (a GPU read probe) and releases them. With
    /// <paramref name="trustProbe"/> false (D3DKMT says nothing of ours is demoted), slow units are only reported:
    /// the probe was disturbed. Returns what it found and did.</summary>
    ElasticCheck DropDemoted(bool trustProbe);

    /// <summary>Releases units from the end until at least <paramref name="bytes"/> are freed (or none are left);
    /// returns the bytes released. Used when an allocation failed for lack of VRAM.</summary>
    ulong Shrink(ulong bytes, string reason);
}

/// <summary>The result of <see cref="IElasticMemory.DropDemoted"/>: the read bandwidth of each probed unit
/// (bytes/s, by unit index; NaN = not probed), the units released and their bytes.</summary>
public sealed record ElasticCheck(IReadOnlyList<double> Bandwidth, IReadOnlyList<int> Released, ulong ReleasedBytes,
    double Milliseconds)
{
    public static readonly ElasticCheck None = new([], [], 0, 0);
}
