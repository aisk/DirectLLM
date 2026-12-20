namespace DirectLLM.Runtime.Memory;

/// <summary>VRAM the plan set aside for an optional speed-up that the model also runs without: DirectML's prefill
/// attention, the prefill stream of the CPU layers. Called on the forward thread under the engine gate, between
/// steps.</summary>
internal interface IReservation
{
    /// <summary>VRAM it holds now (0 once released).</summary>
    ulong ReservedBytes { get; }

    /// <summary>Whether <see cref="Release"/> released it and <see cref="Restore"/> may bring it back (false for one
    /// that is held, or that stopped for good, such as DirectML attention after a DirectML failure).</summary>
    bool Released { get; }

    /// <summary>Releases its VRAM; the model runs without it from the next step. Returns the bytes released.</summary>
    ulong Release();

    /// <summary>Allocates it again. Returns null when it holds its VRAM again, else why not (no memory).</summary>
    string? Restore();
}

/// <summary>An <see cref="IReservation"/> as the governor's elastic item: one unit, released whole by shrink level 3
/// (<see cref="IElasticMemory.Optional"/>) and by an allocation that needs the VRAM, and restored under the grow rules
/// of docs/design-memory.md 4.4 like a cache page. It holds no file data, so the read probe never checks it.</summary>
internal sealed class ReservationMemory(string name, IReservation reservation) : IElasticMemory
{
    private readonly ulong _maxBytes = reservation.ReservedBytes;

    public string Name => name;
    public MemoryTier Tier => MemoryTier.Vram;
    public bool Optional => true;
    public ulong Bytes => reservation.ReservedBytes;
    public ulong MaxBytes => _maxBytes;
    public int LiveUnits => reservation.Released ? 0 : 1;
    public int Units => 1;
    public ulong GrowBytes => reservation.Released ? _maxBytes : 0;

    /// <summary>A released reservation always wants its memory back: every long prefill would have used it.</summary>
    public bool WantsMore => reservation.Released;

    public ElasticCheck DropDemoted(bool trustProbe) => ElasticCheck.None;

    public ulong Shrink(ulong bytes, string reason) => reservation.Released ? 0 : reservation.Release();

    public ElasticGrow Grow()
    {
        if (!reservation.Released)
        {
            return ElasticGrow.Failed("not released");
        }
        return reservation.Restore() is { } why ? ElasticGrow.Failed(why) : new ElasticGrow(0, 1, reservation.ReservedBytes);
    }
}
