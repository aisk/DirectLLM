namespace DirectLLM.Runtime.Memory;

/// <summary>What the memory governor did.</summary>
internal enum MemoryEventKind
{
    /// <summary>Released units: demoted pages dropped, VRAM given to a new KV cache, arena slots under RAM pressure.</summary>
    Shrink,

    /// <summary>Added units back.</summary>
    Grow,

    /// <summary>A grow that did not succeed or did not stay in VRAM; the quiet period doubled.</summary>
    GrowFailed,

    /// <summary>Something the governor cannot fix by itself (high-priority buffers demoted).</summary>
    Warning,

    /// <summary>The engine rebuilt the model with another number of GPU layers, moving every session's state
    /// (<see cref="MemoryEvent.LiveUnits"/>: GPU layers after it, <see cref="MemoryEvent.Units"/>: the model's layers,
    /// <see cref="MemoryEvent.Bytes"/>: session state moved).</summary>
    Rebuild,
}

/// <summary>One action of the memory governor, as the CLI logs it and the server's <c>/health</c> lists it (a
/// status bar shows the last ones). <see cref="Sequence"/> counts from 1 per model, so a poller sees which are new.
/// <see cref="Item"/> is null for a warning about the whole process; <see cref="LiveUnits"/> and
/// <see cref="Units"/> are the item's live and built units after the action.</summary>
internal sealed record MemoryEvent(long Sequence, DateTime Time, MemoryEventKind Kind, string? Item, MemoryTier? Tier,
    ulong Bytes, int LiveUnits, int Units, string Message);
