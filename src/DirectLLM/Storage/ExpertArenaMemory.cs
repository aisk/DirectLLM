using DirectLLM.Runtime.Memory;

namespace DirectLLM.Storage;

/// <summary>The RAM expert arena as the memory governor's elastic item (docs/research/adaptive-memory.md 4.6): its
/// units are slots, released from the high end under RAM pressure (<see cref="HostExpertArena.Shrink"/>, never below
/// <see cref="ExpertStore.MinSlots"/>) and committed again <see cref="StepBytes"/> at a time when RAM is free and the
/// arena misses. A retired slot only costs speed: its expert is read from the SSD again when needed.</summary>
public sealed class ExpertArenaMemory(ExpertStore store, int minSlots) : IElasticMemory
{
    /// <summary>Bytes one grow commits (rounded to slots).</summary>
    public const ulong StepBytes = 1UL << 30;

    private readonly HostExpertArena _arena = store.Arena;
    private long _missesAtGrow = store.Stats.ArenaMisses;

    public string Name => "expert arena";
    public MemoryTier Tier => MemoryTier.Ram;
    public ulong Bytes => (ulong)_arena.Bytes;
    public ulong MaxBytes => (ulong)_arena.MaxBytes;
    public int LiveUnits => _arena.LiveSlots;
    public int Units => _arena.Slots;

    private int StepSlots => (int)Math.Max(1, (long)(StepBytes / (ulong)_arena.SlotBytes));

    public ulong GrowBytes => (ulong)(Math.Min(StepSlots, _arena.Slots - _arena.LiveSlots) * _arena.SlotBytes);

    public bool WantsMore => Interlocked.Read(ref store.Stats.ArenaMisses) != _missesAtGrow;

    public ElasticCheck DropDemoted(bool trustProbe) => ElasticCheck.None;

    public ulong Shrink(ulong bytes, string reason)
    {
        int slots = (int)Math.Min(_arena.Slots, (long)((bytes + (ulong)_arena.SlotBytes - 1) / (ulong)_arena.SlotBytes));
        return (ulong)(_arena.Shrink(slots, minSlots) * _arena.SlotBytes);
    }

    public ElasticGrow Grow()
    {
        _missesAtGrow = Interlocked.Read(ref store.Stats.ArenaMisses);
        int first = _arena.LiveSlots;
        int added = _arena.Grow(StepSlots);
        return added > 0
            ? new ElasticGrow(first, added, (ulong)(added * _arena.SlotBytes))
            : ElasticGrow.Failed("the commit failed");
    }
}
